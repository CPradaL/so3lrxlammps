#include <Kokkos_Core.hpp>
#include "so3lr/pme/pme_workspace.hpp"
#include <cufft.h>
#include <cuda_runtime_api.h>
#define SO3LR_HD KOKKOS_INLINE_FUNCTION
#include "so3lr/pme/electrostatic_math.hpp"

#include "so3lr/pme/electrostatic_delta_math.hpp"
#define SO3LR_DEV10_HD KOKKOS_INLINE_FUNCTION
#include "so3lr/pme/real_moments.hpp"
#define SO3LR_DEV19_HD KOKKOS_INLINE_FUNCTION
#include "so3lr/pme/spectral_moments.hpp"
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace so3lr_pme {
using View=Kokkos::View<double*>;
using Index=Kokkos::View<std::uint64_t*>;
using Complex=Kokkos::View<cufftDoubleComplex*>;
using Exec=Kokkos::DefaultExecutionSpace;

struct Geometry { double cell[9], inverse[9], volume; int mesh[3]; };
struct Parameters { double sigma,smearing,on,cutoff,ke; };
struct Input {
  Geometry g{}; Parameters p{};
  std::uint64_t n=0,np=0;
  std::vector<double> positions,q;
  std::vector<std::uint64_t> i,j;
};
struct Result {
  double real_energy=0.,mesh_energy=0.;
  std::array<double,6> real_virial{},mesh_virial{};
  std::vector<double> real_force,mesh_force,real_dq,mesh_dq;
};

void require(bool condition,const std::string &message) {
  if(!condition) throw std::runtime_error(message);
}
void fft_check(cufftResult result,const char *message) {
  require(result==CUFFT_SUCCESS,std::string(message)+" cuFFT code="+std::to_string(result));
}
template<class T> void read(std::istream &s,T *v,std::size_t n) {
  s.read(reinterpret_cast<char*>(v),sizeof(T)*n);
  require(bool(s),"Truncated input");
}
template<class T> void write(std::ostream &s,const T *v,std::size_t n) {
  s.write(reinterpret_cast<const char*>(v),sizeof(T)*n);
  require(bool(s),"Output write failed");
}

Input load(const std::string &path) {
  require(std::endian::native==std::endian::little,"Little endian required for fixture format");
  std::ifstream f(path,std::ios::binary);
  require(bool(f),"Cannot open fixture");
  char magic[8]; read(f,magic,8);
  require(std::memcmp(magic,"S5PME002",8)==0,"Wrong fixture version");
  Input in; read(f,&in.n,1); read(f,&in.np,1);
  std::int32_t mesh[3]; read(f,mesh,3);
  double parameters[5]; read(f,parameters,5);
  in.p={parameters[0],parameters[1],parameters[2],parameters[3],parameters[4]};
  require(in.n>0 && in.n<=1000000 && in.np<=100000000,"Invalid fixture sizes");
  require(in.p.sigma>0 && in.p.smearing>0 && in.p.cutoff>in.p.on && in.p.ke>0,"Invalid parameters");
  read(f,in.g.cell,9);
  auto &a=in.g.cell; auto &b=in.g.inverse;
  const double det=a[0]*(a[4]*a[8]-a[5]*a[7])-a[1]*(a[3]*a[8]-a[5]*a[6])+a[2]*(a[3]*a[7]-a[4]*a[6]);
  require(det>0.,"Invalid cell orientation/volume"); in.g.volume=det;
  b[0]=(a[4]*a[8]-a[5]*a[7])/det; b[1]=(a[2]*a[7]-a[1]*a[8])/det; b[2]=(a[1]*a[5]-a[2]*a[4])/det;
  b[3]=(a[5]*a[6]-a[3]*a[8])/det; b[4]=(a[0]*a[8]-a[2]*a[6])/det; b[5]=(a[2]*a[3]-a[0]*a[5])/det;
  b[6]=(a[3]*a[7]-a[4]*a[6])/det; b[7]=(a[1]*a[6]-a[0]*a[7])/det; b[8]=(a[0]*a[4]-a[1]*a[3])/det;
  for(int axis=0;axis<3;++axis) {
    double reciprocal_norm2=0.; for(int c=0;c<3;++c) reciprocal_norm2+=b[3*c+axis]*b[3*c+axis];
    require(1./std::sqrt(reciprocal_norm2)>2.*in.p.cutoff,"Minimum-image fixture requires cell height > 2*cutoff");
  }
  for(int k=0;k<3;++k) { require(mesh[k]>=4 && mesh[k]<=512 && mesh[k]%2==0,"Invalid/even mesh required"); in.g.mesh[k]=mesh[k]; }
  in.positions.resize(3*in.n); in.q.resize(in.n); in.i.resize(in.np); in.j.resize(in.np);
  read(f,in.positions.data(),in.positions.size()); read(f,in.q.data(),in.q.size());
  read(f,in.i.data(),in.i.size()); read(f,in.j.data(),in.j.size());
  char extra; require(!f.read(&extra,1),"Unexpected trailing fixture bytes");
  double Q=0.;
  for(double q:in.q) { require(std::isfinite(q),"Nonfinite charge"); Q+=q; }
  require(std::abs(Q)<1.e-7,"dev_2 supports neutral 3D cells only");
  for(double x:in.positions) require(std::isfinite(x),"Nonfinite coordinate");
  for(std::size_t p=0;p<in.np;++p) require(in.i[p]<in.n && in.j[p]<in.n && in.i[p]!=in.j[p],"Invalid nonpadded pair");
  return in;
}

View device_values(const char *name,const std::vector<double> &values) {
  // Kokkos 5 accepts std::string labels, but rejects runtime const char* labels.
  View result(std::string(name),values.size()); auto host=Kokkos::create_mirror_view(result);
  for(std::size_t i=0;i<values.size();++i) host(i)=values[i];
  Kokkos::deep_copy(result,host); return result;
}
Index device_indices(const char *name,const std::vector<std::uint64_t> &values) {
  Index result(std::string(name),values.size()); auto host=Kokkos::create_mirror_view(result);
  for(std::size_t i=0;i<values.size();++i) host(i)=values[i];
  Kokkos::deep_copy(result,host); return result;
}
std::vector<double> host_values(View device) {
  auto host=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),device);
  std::vector<double> out(device.extent(0));
  for(std::size_t i=0;i<out.size();++i) { out[i]=host(i); require(std::isfinite(out[i]),"Nonfinite result"); }
  return out;
}

SO3LR_HD void assignment(const Geometry &g,const double *r,int indices[3][4],double w[3][4],double dw[3][4]) {
  for(int axis=0;axis<3;++axis) {
    double frac=0.; for(int c=0;c<3;++c) frac+=r[c]*g.inverse[3*c+axis];
    const double position=frac*g.mesh[axis], base=::floor(position);
    lagrange4(position-base-.5,w[axis],dw[axis]);
    for(int k=0;k<4;++k) indices[axis][k]=periodic_index(static_cast<int>(base)+k-1,g.mesh[axis]);
  }
}
SO3LR_HD void wavevector(std::size_t index,const Geometry &g,double *k,int &z) {
  const int half=g.mesh[2]/2+1;
  z=index%half; index/=half;
  int y=index%g.mesh[1]; int x=index/g.mesh[1];
  if(x>=g.mesh[0]/2) x-=g.mesh[0];
  if(y>=g.mesh[1]/2) y-=g.mesh[1];
  for(int c=0;c<3;++c) k[c]=2.*pi*(x*g.inverse[3*c]+y*g.inverse[3*c+1]+z*g.inverse[3*c+2]);
}

struct Dev19ElectroMode {
  Geometry g;
  Parameters p;
  SO3LR_HD void operator()(std::size_t index,const cufftDoubleComplex &rhohat,
                          double *values,double &kernel) const {
    double k[3];int z;wavevector(index,g,k,z);
    const double k2=k[0]*k[0]+k[1]*k[1]+k[2]*k[2];
    const double symmetry=(z==0||z==g.mesh[2]/2)?1.:2.;
    const double magnitude=rhohat.x*rhohat.x+rhohat.y*rhohat.y;
    so3lr_pme::spectral::electro_values(k,k2,symmetry,magnitude,p.smearing,g.volume,p.ke,values,kernel);
  }
};

Result evaluate_electrostatic_delta(const Input &in,so3lr_pme::workspace::Workspace &workspace) {
  ++workspace.dev10_electro_delta_calls;
  const auto dev9_start=workspace.mark();
  const Geometry g=in.g; const Parameters p=in.p;
  const std::size_t n=in.n,np=in.np;
  const View r=workspace.current_positions(),q=workspace.values("charges",in.q);
  const Index sender=workspace.active_sender(),receiver=workspace.active_receiver();
  View energy=workspace.real("real_energy",np),force=workspace.real("real_force",3*n),dq=workspace.real("real_dq",n),pairvirial=workspace.real("pairvirial",6*np);
  Kokkos::deep_copy(force,0.); Kokkos::deep_copy(dq,0.);
  Exec exec;
  const auto dev9_upload_done=workspace.mark();
  workspace.electro_timing.upload_ms+=workspace.elapsed(dev9_start,dev9_upload_done);
  ++workspace.dev10_electro_real_passes;
  Kokkos::parallel_for("dev10_real_coulomb_delta",Kokkos::RangePolicy<Exec>(exec,0,np),KOKKOS_LAMBDA(std::size_t pair) {
    const auto i=sender(pair),j=receiver(pair);
    double d[3],frac[3],image[3];
    for(int c=0;c<3;++c) d[c]=r(3*i+c)-r(3*j+c);
    for(int axis=0;axis<3;++axis) { frac[axis]=0.; for(int c=0;c<3;++c) frac[axis]+=d[c]*g.inverse[3*c+axis]; image[axis]=::nearbyint(frac[axis]); }
    for(int c=0;c<3;++c) for(int axis=0;axis<3;++axis) d[c]-=image[axis]*g.cell[3*axis+c];
    const double distance=::sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);
    double v,dv; so3lr_pme::real_reduction::real_delta(distance,p.smearing,p.on,p.cutoff,v,dv);
    energy(pair)=p.ke*q(i)*q(j)*v;
    Kokkos::atomic_add(&dq(i),p.ke*q(j)*v); Kokkos::atomic_add(&dq(j),p.ke*q(i)*v);
    const double scale=distance>1.e-12 ? -p.ke*q(i)*q(j)*dv/distance : 0.;
    double f[3];
    for(int c=0;c<3;++c) { f[c]=scale*d[c]; Kokkos::atomic_add(&force(3*i+c),f[c]); Kokkos::atomic_add(&force(3*j+c),-f[c]); }
    pairvirial(6*pair)=d[0]*f[0]; pairvirial(6*pair+1)=d[1]*f[1]; pairvirial(6*pair+2)=d[2]*f[2];
    pairvirial(6*pair+3)=.5*(d[0]*f[1]+d[1]*f[0]); pairvirial(6*pair+4)=.5*(d[0]*f[2]+d[2]*f[0]); pairvirial(6*pair+5)=.5*(d[1]*f[2]+d[2]*f[1]);
  });
  Result out;
  so3lr_pme::real_reduction::MomentPack<7> real_moments;
  Kokkos::parallel_reduce("dev10_electro_real_moments",Kokkos::RangePolicy<Exec>(exec,0,np),
      so3lr_pme::real_reduction::RealMoments<7,View>{energy,pairvirial},real_moments);
  ++workspace.dev10_electro_real_reductions;
  out.real_energy=real_moments.v[0];
  for(int a=0;a<6;++a) out.real_virial[a]=real_moments.v[a+1];
  out.real_force=host_values(force); out.real_dq=host_values(dq);
  out.mesh_force.assign(3*n,0.); out.mesh_dq.assign(n,0.);
  const auto dev9_real_done=workspace.mark();
  workspace.electro_timing.real_ms+=workspace.elapsed(dev9_upload_done,dev9_real_done);
  // Direct delta always includes the unchanged reciprocal contribution.

  const std::size_t points=std::size_t(g.mesh[0])*g.mesh[1]*g.mesh[2];
  const std::size_t frequencies=std::size_t(g.mesh[0])*g.mesh[1]*(g.mesh[2]/2+1);
  View rho=workspace.real("mesh_rho",points),phi=workspace.real("mesh_phi",points),mesh_energy=workspace.real("mesh_atom_energy",n),mf=workspace.real("mesh_force",3*n),mdq=workspace.real("mesh_dq",n);
  Complex spectrum=workspace.complex("mesh_spectrum",frequencies);
  Kokkos::deep_copy(rho,0.);
  Kokkos::parallel_for("lagrange_charge_assignment",Kokkos::RangePolicy<Exec>(exec,0,n),KOKKOS_LAMBDA(std::size_t i) {
    double pos[3]={r(3*i),r(3*i+1),r(3*i+2)},w[3][4],dw[3][4]; int indices[3][4];
    assignment(g,pos,indices,w,dw);
    for(int x=0;x<4;++x) for(int y=0;y<4;++y) for(int z=0;z<4;++z) {
      const std::size_t idx=(std::size_t(indices[0][x])*g.mesh[1]+indices[1][y])*g.mesh[2]+indices[2][z];
      Kokkos::atomic_add(&rho(idx),q(i)*w[0][x]*w[1][y]*w[2][z]);
    }
  });
  workspace.prepare_fft(g.mesh,exec.cuda_stream());
  const auto forward=workspace.forward(),backward=workspace.backward();
  exec.fence(); fft_check(cufftExecD2Z(forward,rho.data(),spectrum.data()),"forward"); exec.fence();
  const auto dev9_forward_done=workspace.mark();
  workspace.electro_timing.assignment_fft_ms+=workspace.elapsed(dev9_real_done,dev9_forward_done);
  double total_charge=0.; for(double c:in.q) total_charge+=c;
  const double bg_energy=-p.ke*pi*p.smearing*p.smearing*total_charge*total_charge/g.volume;
  // At fixed fractional coordinates assignment weights do not change under strain.
  // Differentiate both reciprocal wavevectors and 1/V; self term has no strain response.
  const auto dev19_spectral_start=workspace.mark();
  ++workspace.dev19_electro_calls;
  if(workspace.dev19_fused_spectral()) {
    so3lr_pme::spectral::VirialPack moments;
    Kokkos::parallel_reduce("dev19_electro_spectral_moments_and_kernel",
        Kokkos::RangePolicy<Exec>(exec,0,frequencies),
        so3lr_pme::spectral::SpectralMoments<Complex,Dev19ElectroMode>{spectrum,Dev19ElectroMode{g,p}},moments);
    for(int a=0;a<6;++a)out.mesh_virial[a]=moments.v[a]+(a<3?bg_energy:0.);
    ++workspace.dev19_electro_reductions;++workspace.dev19_electro_mesh_passes;
  }else{
  for(int a=0;a<6;++a) {
    const int aa=a<3?a:(a==3?0:(a==4?0:1));
    const int bb=a<3?a:(a==3?1:2);
    Kokkos::parallel_reduce("spectral_virial",Kokkos::RangePolicy<Exec>(exec,0,frequencies),KOKKOS_LAMBDA(std::size_t index,double &sum) {
      double k[3]; int z; wavevector(index,g,k,z);
      const double k2=k[0]*k[0]+k[1]*k[1]+k[2]*k[2];
      if(k2==0.) return;
      const double symmetry=(z==0 || z==g.mesh[2]/2)?1.:2.;
      const auto rhohat=spectrum(index);
      const double magnitude=rhohat.x*rhohat.x+rhohat.y*rhohat.y;
      const double kernel=4.*pi*::exp(-.5*p.smearing*p.smearing*k2)/k2;
      sum+=p.ke*.5/g.volume*symmetry*magnitude*kernel*((aa==bb?1.:0.)-(p.smearing*p.smearing+2./k2)*k[aa]*k[bb]);
    },out.mesh_virial[a]);
    if(a<3) out.mesh_virial[a]+=bg_energy;
  }
  Kokkos::parallel_for("gaussian_reciprocal_kernel",Kokkos::RangePolicy<Exec>(exec,0,frequencies),KOKKOS_LAMBDA(std::size_t index) {
    double k[3]; int z; wavevector(index,g,k,z);
    const double k2=k[0]*k[0]+k[1]*k[1]+k[2]*k[2];
    const double kernel=k2>0.?4.*pi*::exp(-.5*p.smearing*p.smearing*k2)/k2:0.;
    spectrum(index).x*=kernel; spectrum(index).y*=kernel;
  });
    workspace.dev19_electro_reductions+=6;workspace.dev19_electro_mesh_passes+=7;
  }
  workspace.dev19_electro_spectral_ms=workspace.elapsed(dev19_spectral_start,workspace.mark());
  exec.fence(); fft_check(cufftExecZ2D(backward,spectrum.data(),phi.data()),"backward"); exec.fence();
  const auto dev9_spectral_done=workspace.mark();
  workspace.electro_timing.spectral_inverse_ms+=workspace.elapsed(dev9_forward_done,dev9_spectral_done);
  const double self_coefficient=::sqrt(2./pi)/p.smearing;
  Kokkos::parallel_for("variational_mesh_gather",Kokkos::RangePolicy<Exec>(exec,0,n),KOKKOS_LAMBDA(std::size_t i) {
    double pos[3]={r(3*i),r(3*i+1),r(3*i+2)},w[3][4],dw[3][4],gradient_grid[3]={0.,0.,0.}; int indices[3][4];
    assignment(g,pos,indices,w,dw);
    double potential=0.;
    for(int x=0;x<4;++x) for(int y=0;y<4;++y) for(int z=0;z<4;++z) {
      const std::size_t idx=(std::size_t(indices[0][x])*g.mesh[1]+indices[1][y])*g.mesh[2]+indices[2][z];
      const double value=phi(idx);
      potential+=value*w[0][x]*w[1][y]*w[2][z];
      gradient_grid[0]+=value*dw[0][x]*w[1][y]*w[2][z];
      gradient_grid[1]+=value*w[0][x]*dw[1][y]*w[2][z];
      gradient_grid[2]+=value*w[0][x]*w[1][y]*dw[2][z];
    }
    const double raw=potential/g.volume;
    const double correction=-self_coefficient*q(i)-2.*pi*p.smearing*p.smearing*total_charge/g.volume;
    mesh_energy(i)=.5*p.ke*q(i)*(raw+correction);
    mdq(i)=p.ke*(raw+correction);
    for(int c=0;c<3;++c) {
      double gradient=0.; for(int axis=0;axis<3;++axis) gradient+=gradient_grid[axis]*g.mesh[axis]*g.inverse[3*c+axis];
      mf(3*i+c)=-p.ke*q(i)*gradient/g.volume;
    }
  });
  Kokkos::parallel_reduce("mesh_energy_sum",Kokkos::RangePolicy<Exec>(exec,0,n),KOKKOS_LAMBDA(std::size_t i,double &s) { s+=mesh_energy(i); },out.mesh_energy);
  out.mesh_force=host_values(mf); out.mesh_dq=host_values(mdq);
  workspace.electro_timing.gather_download_ms+=workspace.elapsed(dev9_spectral_done,workspace.mark());
  return out;
}

void save(const std::string &path,const Result &out,std::uint64_t n) {
  require(std::isfinite(out.real_energy) && std::isfinite(out.mesh_energy),"Nonfinite energy");
  for(double v:out.real_virial) require(std::isfinite(v),"Nonfinite real virial");
  for(double v:out.mesh_virial) require(std::isfinite(v),"Nonfinite mesh virial");
  std::ofstream f(path,std::ios::binary); require(bool(f),"Cannot open output");
  write(f,"S5OUT002",8); write(f,&n,1);
  write(f,&out.real_energy,1); write(f,&out.mesh_energy,1);
  write(f,out.real_virial.data(),6); write(f,out.mesh_virial.data(),6);
  write(f,out.real_force.data(),out.real_force.size()); write(f,out.mesh_force.data(),out.mesh_force.size());
  write(f,out.real_dq.data(),out.real_dq.size()); write(f,out.mesh_dq.data(),out.mesh_dq.size());
}
} // namespace so3lr_pme

