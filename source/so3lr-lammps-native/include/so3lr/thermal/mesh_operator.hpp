#pragma once
// Correctness prototype: distributed assignment + replicated cuFFT, not a
// distributed-FFT production backend or a microscopic heat-current gauge.
#include <Kokkos_Core.hpp>
#define SO3LR_HD KOKKOS_INLINE_FUNCTION
#define SO3LR_MESH_HD KOKKOS_INLINE_FUNCTION
#include "mesh_math.hpp"
#include "so3lr/pme/pme_workspace.hpp"
#include "so3lr/native_model.hpp"
#include <mpi.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <numeric>
#include <set>
#include <sstream>

namespace mesh25 {
using View=Kokkos::View<double*>;using Complex=Kokkos::View<cufftDoubleComplex*>;
using Exec=Kokkos::DefaultExecutionSpace;
int rank_id=0,ranks=1;
// dev_31_thermo: replicated mesh phase (every rank assigns all atoms; no reductions).
bool replicated=false;
inline bool replicated_mesh_enabled(){
  const char* p=std::getenv("SO3LR_CURRENT_REPLICATED_MESH");
  if(!p||(p[0]=='1'&&p[1]=='\0'))return true;
  if(p[0]=='0'&&p[1]=='\0')return false;
  throw std::runtime_error("SO3LR_CURRENT_REPLICATED_MESH must be 0 or 1");
}
void mpi(int rc,const char* what){if(rc!=MPI_SUCCESS)throw std::runtime_error(what);}
void cuda_check(cudaError_t rc,const char* what){if(rc!=cudaSuccess)throw std::runtime_error(std::string(what)+cudaGetErrorString(rc));}
void fft(cufftResult rc){if(rc!=CUFFT_SUCCESS)throw std::runtime_error("cuFFT failure "+std::to_string(rc));}
std::string text(const char* p){std::ifstream f(p);if(!f)throw std::runtime_error("cannot open input");return {std::istreambuf_iterator<char>(f),std::istreambuf_iterator<char>()};}
void flatten(const so3lr::Json& j,std::vector<double>& out){double x;try{x=j.number();}catch(const std::runtime_error&){for(const auto& q:j.array())flatten(q,out);return;}if(!std::isfinite(x))throw std::runtime_error("nonfinite input");out.push_back(x);}
std::vector<double> numbers(const so3lr::Json& j){std::vector<double> x;flatten(j,x);return x;}
void upload(View v,const std::vector<double>& a){if(v.extent(0)!=a.size())throw std::runtime_error("upload shape");auto h=Kokkos::create_mirror_view(v);for(std::size_t i=0;i<a.size();++i)h(i)=a[i];Kokkos::deep_copy(v,h);}
std::vector<double> host(View v){auto h=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),v);std::vector<double>a(v.extent(0));for(std::size_t i=0;i<a.size();++i)a[i]=h(i);return a;}
std::vector<double> sum(const std::vector<double>& a){if(replicated)return a;  // dev_31_thermo
  std::vector<double>b(a.size());mpi(MPI_Allreduce(a.data(),b.data(),int(a.size()),MPI_DOUBLE,MPI_SUM,so3lr_thermal_world),"allreduce");return b;}
void reduce_density(View v){if(replicated)return;auto a=sum(host(v));upload(v,a);}  // dev_31_thermo
double compare(const std::vector<double>& a,const std::vector<double>& b,const std::string& label){
  if(a.size()!=b.size())throw std::runtime_error(label+" shape");double worst=0.;
  for(std::size_t i=0;i<a.size();++i){double d=std::abs(a[i]-b[i]);worst=std::max(worst,d);if(!std::isfinite(a[i])||!std::isfinite(b[i])||d>1e-8+1e-9*std::abs(b[i]))
    throw std::runtime_error(label+" mismatch index="+std::to_string(i)+" error="+std::to_string(d));}return worst;
}
void array(std::ostream& o,const char* name,const std::vector<double>& a){o<<",\""<<name<<"\":[";for(std::size_t i=0;i<a.size();++i)o<<(i?",":"")<<a[i];o<<"]";}
std::string uuid(const char* p){std::ostringstream o;o<<std::hex<<std::setfill('0');for(int i=0;i<16;++i)o<<std::setw(2)<<int(static_cast<unsigned char>(p[i]));return o.str();}
struct Result {std::vector<double> E,L,G,Gw,H,GB,W;double adjoint_gap=0.;};

Result evaluate(so3lr_pme::workspace::Workspace& ws,const thermal19::Geometry& g,int mode,
    const std::vector<double>& R,const std::vector<double>& B,const std::vector<double>& field,
    const std::vector<double>& chain,const std::vector<double>& weights,const std::vector<double>& owners,double smearing){
  const std::size_t n=field.size(),nseeds=1,points=std::size_t(g.mesh[0])*g.mesh[1]*g.mesh[2],freq=std::size_t(g.mesh[0])*g.mesh[1]*(g.mesh[2]/2+1);
  const double unit=mode?.5291772105638411:1.,sign=mode?-27.211386024367243:14.399645351950548,sigma=smearing/unit;
  std::vector<double> positions(R);for(auto& x:positions)x/=unit;
  View r=ws.values("19_R",positions),w=ws.values("19_w",field),own=ws.values("19_owner",owners),a=ws.values("19_weights",weights);
  View rho=ws.real("19_rho",points),arho=ws.real("19_arho",points),phi=ws.real("19_phi",points),aphi=ws.real("19_aphi",points);
  Complex spectrum=ws.complex("19_spectrum",freq),aspectrum=ws.complex("19_aspectrum",freq),filtered=ws.complex("19_filtered",freq);
  Exec exec;ws.prepare_fft(g.mesh,exec.cuda_stream());const int me=rank_id,nr=ranks;
  auto assign=[&](View grid,int seed){Kokkos::deep_copy(grid,0.);
    Kokkos::parallel_for("dev19_owned_assignment",Kokkos::RangePolicy<Exec>(exec,0,n),KOKKOS_LAMBDA(std::size_t i){
      if(int(own(i))!=me)return;double pos[3]={r(3*i),r(3*i+1),r(3*i+2)},b[3][4],db[3][4];int ids[3][4];thermal19::assign(g,pos,ids,b,db);
      const double value=w(i)*(seed<0?1.:a(seed*n+i));
      for(int x=0;x<4;++x)for(int y=0;y<4;++y)for(int z=0;z<4;++z){auto j=(std::size_t(ids[0][x])*g.mesh[1]+ids[1][y])*g.mesh[2]+ids[2][z];
        Kokkos::atomic_add(&grid(j),value*b[0][x]*b[1][y]*b[2][z]);}
    });exec.fence();reduce_density(grid);
  };
  auto convolve=[&](View grid,Complex raw,View potential){exec.fence();fft(cufftExecD2Z(ws.forward(),grid.data(),raw.data()));exec.fence();
    Kokkos::parallel_for("dev19_filter",Kokkos::RangePolicy<Exec>(exec,0,freq),KOKKOS_LAMBDA(std::size_t j){double K,dK,k[3],s;thermal19::kernel(j,g,mode,sigma,K,dK,k,s);filtered(j).x=K*raw(j).x;filtered(j).y=K*raw(j).y;});
    exec.fence();fft(cufftExecZ2D(ws.backward(),filtered.data(),potential.data()));exec.fence();
  };
  assign(rho,-1);convolve(rho,spectrum,phi);
  View E=ws.real("19_E",n),G=ws.real("19_G",3*n),Gw=ws.real("19_Gw",n),gap=ws.real("19_gap",n);
  Result out;out.E.resize(n);out.L.resize(nseeds);out.G.resize(nseeds*3*n);out.Gw.resize(nseeds*n);out.H.resize(nseeds*n);out.W.resize(nseeds*9);out.GB.resize(nseeds*9);
  for(std::size_t seed=0;seed<nseeds;++seed){assign(arho,seed);convolve(arho,aspectrum,aphi);Kokkos::deep_copy(E,0.);Kokkos::deep_copy(G,0.);Kokkos::deep_copy(Gw,0.);Kokkos::deep_copy(gap,0.);
    Kokkos::parallel_for("dev19_two_sided_variational_gather",Kokkos::RangePolicy<Exec>(exec,0,n),KOKKOS_LAMBDA(std::size_t i){
      if(int(own(i))!=me)return;double pos[3]={r(3*i),r(3*i+1),r(3*i+2)},b[3][4],db[3][4],grad[3]={0.,0.,0.},agrad[3]={0.,0.,0.},pot=0.,apot=0.;int ids[3][4];thermal19::assign(g,pos,ids,b,db);
      for(int x=0;x<4;++x)for(int y=0;y<4;++y)for(int z=0;z<4;++z){auto j=(std::size_t(ids[0][x])*g.mesh[1]+ids[1][y])*g.mesh[2]+ids[2][z];
        const double bp=b[0][x]*b[1][y]*b[2][z];pot+=phi(j)*bp;apot+=aphi(j)*bp;
        const double d[3]={db[0][x]*b[1][y]*b[2][z],b[0][x]*db[1][y]*b[2][z],b[0][x]*b[1][y]*db[2][z]};
        for(int h=0;h<3;++h){grad[h]+=phi(j)*d[h];agrad[h]+=aphi(j)*d[h];}}
      const double ai=a(seed*n+i),s=.5*sign/g.volume;E(i)=s*w(i)*pot;Gw(i)=s*(ai*pot+apot);
      // The transpose/deposition term cannot be replaced by ai*ordinary force.
      gap(i)=s*(apot-ai*pot);
      for(int c=0;c<3;++c){double d=0.;for(int h=0;h<3;++h)d+=(ai*grad[h]+agrad[h])*g.mesh[h]*g.inverse[3*c+h];G(3*i+c)=s*w(i)*d/unit;}
    });exec.fence();auto energies=sum(host(E)),grads=sum(host(G)),fields=sum(host(Gw)),missing=sum(host(gap));
    out.E=energies;for(std::size_t i=0;i<n;++i){out.L[seed]+=weights[seed*n+i]*energies[i];out.Gw[seed*n+i]=fields[i];out.H[seed*n+i]=fields[i]*chain[i];out.adjoint_gap=std::max(out.adjoint_gap,std::abs(missing[i]));}
    std::copy(grads.begin(),grads.end(),out.G.begin()+seed*3*n);
    std::vector<double> local(9);
    for(int b=0;b<3;++b)for(int c=0;c<3;++c){double value=0.;
      Kokkos::parallel_reduce("dev19_weighted_spectral_strain",Kokkos::RangePolicy<Exec>(exec,0,freq),KOKKOS_LAMBDA(std::size_t j,double& total){
        if(int(j%nr)!=me)return;double K,dK,k[3],sym;thermal19::kernel(j,g,mode,sigma,K,dK,k,sym);
        const double cross=spectrum(j).x*aspectrum(j).x+spectrum(j).y*aspectrum(j).y;
        total+=.5*sign/g.volume*sym*cross*((b==c?K:0.)+2.*dK*k[b]*k[c]);
      },value);local[3*b+c]=value;}
    auto virial=sum(local);for(int k=0;k<9;++k)out.W[seed*9+k]=virial[k];
    // Recover fixed-Cartesian cell derivative from affine cell response and
    // the already computed assignment-position derivative, in Angstrom units.
    const auto physical=thermal19::geometry(B,{double(g.mesh[0]),double(g.mesh[1]),double(g.mesh[2])},1.);
    double T[9];for(int b=0;b<3;++b)for(int c=0;c<3;++c){T[3*b+c]=-virial[3*b+c];for(std::size_t i=0;i<n;++i)T[3*b+c]-=grads[3*i+b]*R[3*i+c];}
    for(int row=0;row<3;++row)for(int c=0;c<3;++c){double v=0.;for(int k=0;k<3;++k)v+=T[3*c+k]*physical.inverse[3*k+row];out.GB[seed*9+3*row+c]=v;}
  }
  return out;
}
}
