// Included after the unchanged, validated electrostatic backend in pme_bridge.cpp.
// Its mesh assignment, FFT normalization and reciprocal-vector convention are reused.
#include "so3lr/pme/dispersion_bridge.hpp"
#include "so3lr/pme/dispersion_math.hpp"
namespace so3lr_pme::dispersion {
struct Dev19DispersionMode {
  so3lr_pme::Geometry g;
  double smear,hartree;
  SO3LR_HD void operator()(std::size_t index,const cufftDoubleComplex &rhohat,
                          double *values,double &kernel) const {
    double k[3];int z;so3lr_pme::wavevector(index,g,k,z);
    const double k2=k[0]*k[0]+k[1]*k[1]+k[2]*k[2];
    double derivative;c6_kernel(smear,k2,kernel,derivative);
    const double symmetry=(z==0||z==g.mesh[2]/2)?1.:2.;
    const double magnitude=rhohat.x*rhohat.x+rhohat.y*rhohat.y;
    so3lr_pme::spectral::dispersion_values(k,kernel,derivative,symmetry,magnitude,g.volume,hartree,values);
  }
};

DispersionCorrection dispersion_correction(
    const std::vector<double>& positions,const std::vector<double>& a0,
    const std::vector<double>& c6,const std::vector<double>& alpha_ref,
    const std::vector<double>& c6_ref,const std::array<double,3>& lengths,
    const std::vector<std::pair<std::size_t,std::size_t>>& pairs,
    double bohr,double hartree,double scale,double on,double cutoff,so3lr_pme::workspace::Workspace &workspace) {
  using namespace so3lr_pme;
  const auto dev9_start=workspace.mark();
  const std::size_t n=a0.size(),np=workspace.active_count();
  workspace.require_frame(n);
  require(n && positions.size()==3*n && c6.size()==n && alpha_ref.size()==n && c6_ref.size()==n,"dev5 field sizes");
  require(bohr>0 && hartree>0 && scale>0 && cutoff>on,"dev5 dispersion parameters");
  Geometry g{}; g.volume=1.; const double smear_angstrom=workspace.settings.dispersion_smearing; const double smear=smear_angstrom/bohr;
  for(int a=0;a<3;++a) {
    require(lengths[a]>2.*cutoff,"dev5 minimum-image box contract");
    g.cell[3*a+a]=lengths[a]/bohr; g.inverse[3*a+a]=bohr/lengths[a];
    g.mesh[a]=workspace.settings.dispersion_grid()[a]; g.volume*=lengths[a]/bohr;
  }
  std::vector<double> r_au(positions.size()),pseudo(n);
  for(std::size_t k=0;k<positions.size();++k) { require(std::isfinite(positions[k]),"dev5 positions"); r_au[k]=positions[k]/bohr; }
  for(std::size_t i=0;i<n;++i) {
    require(std::isfinite(a0[i]) && std::isfinite(c6[i]) && std::isfinite(alpha_ref[i]) && std::isfinite(c6_ref[i]) &&
            a0[i]>0 && c6[i]>0 && alpha_ref[i]>0 && c6_ref[i]>0,"dev5 requires positive finite a0/C6 fields/reference values");
    pseudo[i]=std::sqrt(c6_ref[i]*c6[i]);
  }
  const View R=workspace.current_positions(),Rau=workspace.values("dev5_R_au",r_au);
  const View h=workspace.values("dev5_a0",a0),c=workspace.values("dev5_c6",c6);
  const View ar=workspace.values("dev5_alpha_ref",alpha_ref),cr=workspace.values("dev5_c6_ref",c6_ref),q=workspace.values("dev5_pseudocharges",pseudo);
  const Index sender=workspace.active_sender(),receiver=workspace.active_receiver();
  View atom_energy=workspace.real("dev5_atom_energy",n),force=workspace.real("dev5_force",3*n),dh=workspace.real("dev5_da0",n),dc=workspace.real("dev5_dc6",n),pv=workspace.real("dev5_pairvirial",6*np);
  Kokkos::deep_copy(atom_energy,0.); Kokkos::deep_copy(force,0.); Kokkos::deep_copy(dh,0.); Kokkos::deep_copy(dc,0.);
  Exec exec; const auto lx=lengths[0],ly=lengths[1],lz=lengths[2];
  const auto dev9_upload_done=workspace.mark();
  workspace.dispersion_timing.upload_ms+=workspace.elapsed(dev9_start,dev9_upload_done);
  Kokkos::parallel_for("dev5_dispersion_real_delta",Kokkos::RangePolicy<Exec>(exec,0,np),KOKKOS_LAMBDA(std::size_t p) {
    const auto i=sender(p),j=receiver(p); const double L[3]={lx,ly,lz}; double d[3],r2=0.;
    for(int k=0;k<3;++k) { d[k]=R(3*i+k)-R(3*j+k); d[k]-=::nearbyint(d[k]/L[k])*L[k]; r2+=d[k]*d[k]; }
    const double distance=::sqrt(r2);
    const auto e=real_delta(distance,h(i),h(j),c(i),c(j),ar(i),ar(j),cr(i),cr(j),bohr,hartree,scale,smear_angstrom,on,cutoff);
    Kokkos::atomic_add(&atom_energy(i),.5*e.v); Kokkos::atomic_add(&atom_energy(j),.5*e.v);
    Kokkos::atomic_add(&dh(i),e.d[1]); Kokkos::atomic_add(&dh(j),e.d[2]);
    Kokkos::atomic_add(&dc(i),e.d[3]); Kokkos::atomic_add(&dc(j),e.d[4]);
    double f[3];
    for(int k=0;k<3;++k) { f[k]=distance>0 ? -e.d[0]*d[k]/distance : 0.; Kokkos::atomic_add(&force(3*i+k),f[k]); Kokkos::atomic_add(&force(3*j+k),-f[k]); }
    pv(6*p)=d[0]*f[0]; pv(6*p+1)=d[1]*f[1]; pv(6*p+2)=d[2]*f[2];
    pv(6*p+3)=.5*(d[0]*f[1]+d[1]*f[0]); pv(6*p+4)=.5*(d[0]*f[2]+d[2]*f[0]); pv(6*p+5)=.5*(d[1]*f[2]+d[2]*f[1]);
  });
  DispersionCorrection out;
  Kokkos::parallel_reduce("dev5_real_sum",Kokkos::RangePolicy<Exec>(exec,0,n),KOKKOS_LAMBDA(std::size_t i,double&s) { s+=atom_energy(i); },out.real_energy);
  so3lr_pme::real_reduction::MomentPack<6> real_virial;
  Kokkos::parallel_reduce("dev10_dispersion_real_virial",Kokkos::RangePolicy<Exec>(exec,0,np),
      so3lr_pme::real_reduction::RealMoments<6,View>{atom_energy,pv},real_virial);
  ++workspace.dev10_dispersion_real_reductions;
  for(int a=0;a<6;++a) out.virial[a]=real_virial.v[a];
  const auto dev9_real_done=workspace.mark();
  workspace.dispersion_timing.real_ms+=workspace.elapsed(dev9_upload_done,dev9_real_done);
  const std::size_t points=std::size_t(g.mesh[0])*g.mesh[1]*g.mesh[2];
  const std::size_t frequencies=std::size_t(g.mesh[0])*g.mesh[1]*(g.mesh[2]/2+1);
  View rho=workspace.real("mesh_rho",points),phi=workspace.real("mesh_phi",points),meshE=workspace.real("dev5_mesh_energy",n);
  Complex spectrum=workspace.complex("mesh_spectrum",frequencies); Kokkos::deep_copy(rho,0.);
  Kokkos::parallel_for("dev5_assign_C6",Kokkos::RangePolicy<Exec>(exec,0,n),KOKKOS_LAMBDA(std::size_t i) {
    double pos[3]={Rau(3*i),Rau(3*i+1),Rau(3*i+2)},w[3][4],dw[3][4]; int indices[3][4]; assignment(g,pos,indices,w,dw);
    for(int x=0;x<4;++x) for(int y=0;y<4;++y) for(int z=0;z<4;++z) {
      const std::size_t idx=(std::size_t(indices[0][x])*g.mesh[1]+indices[1][y])*g.mesh[2]+indices[2][z];
      Kokkos::atomic_add(&rho(idx),q(i)*w[0][x]*w[1][y]*w[2][z]);
    }
  });
  workspace.prepare_fft(g.mesh,exec.cuda_stream());
  const auto forward=workspace.forward(),backward=workspace.backward();
  exec.fence(); fft_check(cufftExecD2Z(forward,rho.data(),spectrum.data()),"dev5 FFT forward"); exec.fence();
  const auto dev9_forward_done=workspace.mark();
  workspace.dispersion_timing.assignment_fft_ms+=workspace.elapsed(dev9_real_done,dev9_forward_done);
  double Q=0.; for(double v:pseudo) Q+=v;
  const double bg=c6_background(smear),self=c6_self(smear),bgE=hartree*bg*Q*Q/g.volume;
  const auto dev19_spectral_start=workspace.mark();
  ++workspace.dev19_dispersion_calls;
  if(workspace.dev19_fused_spectral()) {
    so3lr_pme::spectral::VirialPack moments;
    Kokkos::parallel_reduce("dev19_dispersion_spectral_moments_and_kernel",
        Kokkos::RangePolicy<Exec>(exec,0,frequencies),
        so3lr_pme::spectral::SpectralMoments<Complex,Dev19DispersionMode>{spectrum,Dev19DispersionMode{g,smear,hartree}},moments);
    for(int a=0;a<6;++a)out.virial[a]+=moments.v[a]+(a<3?bgE:0.);
    ++workspace.dev19_dispersion_reductions;++workspace.dev19_dispersion_mesh_passes;
  }else{
  for(int a=0;a<6;++a) {
    const int aa=a<3?a:(a==3?0:(a==4?0:1)),bb=a<3?a:(a==3?1:2); double contribution=0.;
    Kokkos::parallel_reduce("dev5_mesh_virial",Kokkos::RangePolicy<Exec>(exec,0,frequencies),KOKKOS_LAMBDA(std::size_t index,double&s) {
      double k[3]; int z; wavevector(index,g,k,z); double k2=k[0]*k[0]+k[1]*k[1]+k[2]*k[2],K,dK; c6_kernel(smear,k2,K,dK);
      const auto v=spectrum(index); const double symmetry=(z==0 || z==g.mesh[2]/2)?1.:2.;
      s+=-.5*hartree/g.volume*symmetry*(v.x*v.x+v.y*v.y)*((aa==bb?K:0.)+2.*k[aa]*k[bb]*dK);
    },contribution);
    out.virial[a]+=contribution+(a<3?bgE:0.);
  }
  Kokkos::parallel_for("dev5_C6_reciprocal_kernel",Kokkos::RangePolicy<Exec>(exec,0,frequencies),KOKKOS_LAMBDA(std::size_t index) {
    double k[3]; int z; wavevector(index,g,k,z); double K,dK; c6_kernel(smear,k[0]*k[0]+k[1]*k[1]+k[2]*k[2],K,dK);
    spectrum(index).x*=K; spectrum(index).y*=K;
  });
    workspace.dev19_dispersion_reductions+=6;workspace.dev19_dispersion_mesh_passes+=7;
  }
  workspace.dev19_dispersion_spectral_ms=workspace.elapsed(dev19_spectral_start,workspace.mark());
  exec.fence(); fft_check(cufftExecZ2D(backward,spectrum.data(),phi.data()),"dev5 FFT backward"); exec.fence();
  const auto dev9_spectral_done=workspace.mark();
  workspace.dispersion_timing.spectral_inverse_ms+=workspace.elapsed(dev9_forward_done,dev9_spectral_done);
  Kokkos::parallel_for("dev5_variational_C6_gather",Kokkos::RangePolicy<Exec>(exec,0,n),KOKKOS_LAMBDA(std::size_t i) {
    double pos[3]={Rau(3*i),Rau(3*i+1),Rau(3*i+2)},w[3][4],dw[3][4],grad[3]={0.,0.,0.}; int indices[3][4]; assignment(g,pos,indices,w,dw);
    double potential=0.;
    for(int x=0;x<4;++x) for(int y=0;y<4;++y) for(int z=0;z<4;++z) {
      const std::size_t idx=(std::size_t(indices[0][x])*g.mesh[1]+indices[1][y])*g.mesh[2]+indices[2][z];
      const double v=phi(idx); potential+=v*w[0][x]*w[1][y]*w[2][z];
      grad[0]+=v*dw[0][x]*w[1][y]*w[2][z]; grad[1]+=v*w[0][x]*dw[1][y]*w[2][z]; grad[2]+=v*w[0][x]*w[1][y]*dw[2][z];
    }
    const double corrected=potential/g.volume-self*q(i)-2.*bg*Q/g.volume;
    const double e=-.5*hartree*q(i)*corrected;
    meshE(i)=e; atom_energy(i)+=e;
    dc(i)+=-hartree*corrected*cr(i)/(2.*q(i));
    for(int component=0;component<3;++component) {
      double derivative=0.; for(int axis=0;axis<3;++axis) derivative+=grad[axis]*g.mesh[axis]*g.inverse[3*component+axis];
      force(3*i+component)+=hartree*q(i)*derivative/(g.volume*bohr);
    }
  });
  Kokkos::parallel_reduce("dev5_mesh_sum",Kokkos::RangePolicy<Exec>(exec,0,n),KOKKOS_LAMBDA(std::size_t i,double&s) { s+=meshE(i); },out.mesh_energy);
  out.energy=out.real_energy+out.mesh_energy;
  out.atomic_energy=host_values(atom_energy); out.forces=host_values(force); out.a0_gradient=host_values(dh); out.c6_gradient=host_values(dc);
  for(double v:out.virial) require(std::isfinite(v),"dev5 nonfinite virial");
  require(std::abs(std::accumulate(out.atomic_energy.begin(),out.atomic_energy.end(),0.)-out.energy)<1.e-8,"dev5 atomic energy partition");
  workspace.dispersion_timing.gather_download_ms+=workspace.elapsed(dev9_spectral_done,workspace.mark());
  return out;
}
}
