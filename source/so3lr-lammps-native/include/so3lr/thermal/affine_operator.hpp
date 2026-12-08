// Private fixed-field mesh tensor gate; no production Pair/compute replacement.
#pragma once
#include "tensor_math.hpp"

namespace mesh25 {
struct AffineResult {std::vector<double> E,C,W,WC,Jc,Jt,J,JP;};
AffineResult evaluate_affine(so3lr_pme::workspace::Workspace& ws,const thermal19::Geometry& g,int mode,
    const std::vector<double>& R,const std::vector<double>& field,const std::vector<double>& owners,
    const std::vector<double>& velocities,const std::vector<double>& probes,const std::vector<double>& weights){
  const std::size_t n=field.size(),points=std::size_t(g.mesh[0])*g.mesh[1]*g.mesh[2],freq=std::size_t(g.mesh[0])*g.mesh[1]*(g.mesh[2]/2+1);
  const double unit=mode?.5291772105638411:1.,sign=mode?-27.211386024367243:14.399645351950548,sigma=(mode?2.:4.)/unit;
  std::vector<double> positions(R);for(auto& x:positions)x/=unit;
  View r=ws.values("21_R",positions),w=ws.values("21_w",field),own=ws.values("21_owner",owners);
  View rho=ws.real("21_rho",points),phi=ws.real("21_phi",points),atom=ws.real("21_atom",n);
  Complex spectrum=ws.complex("21_spectrum",freq),filtered=ws.complex("21_filtered",freq);
  Exec exec;ws.prepare_fft(g.mesh,exec.cuda_stream());const int me=rank_id;
  Kokkos::deep_copy(rho,0.);
  Kokkos::parallel_for("dev21_owned_assignment",Kokkos::RangePolicy<Exec>(exec,0,n),KOKKOS_LAMBDA(std::size_t i){
    if(int(own(i))!=me)return;double pos[3]={r(3*i),r(3*i+1),r(3*i+2)},b[3][4],db[3][4];int ids[3][4];thermal19::assign(g,pos,ids,b,db);
    for(int x=0;x<4;++x)for(int y=0;y<4;++y)for(int z=0;z<4;++z){auto j=(std::size_t(ids[0][x])*g.mesh[1]+ids[1][y])*g.mesh[2]+ids[2][z];
      Kokkos::atomic_add(&rho(j),w(i)*b[0][x]*b[1][y]*b[2][z]);}
  });exec.fence();reduce_density(rho);fft(cufftExecD2Z(ws.forward(),rho.data(),spectrum.data()));exec.fence();
  AffineResult out;out.E.resize(n);out.C.resize(9*n);out.W.assign(9,0.);out.WC.assign(5*9,0.);out.Jc.assign(3,0.);out.Jt.assign(3,0.);out.J.assign(3,0.);
  for(int slot=-1;slot<9;++slot){const int a=slot/3,b=slot%3;
    Kokkos::parallel_for("dev21_atomic_strain_symbol",Kokkos::RangePolicy<Exec>(exec,0,freq),KOKKOS_LAMBDA(std::size_t j){
      double K,dK,k[3],sym;thermal19::kernel(j,g,mode,sigma,K,dK,k,sym);
      const double symbol=slot<0?K:thermal25::strain_symbol(K,dK,k,a,b);
      filtered(j).x=symbol*spectrum(j).x;filtered(j).y=symbol*spectrum(j).y;
    });exec.fence();fft(cufftExecZ2D(ws.backward(),filtered.data(),phi.data()));exec.fence();Kokkos::deep_copy(atom,0.);
    Kokkos::parallel_for("dev21_owned_atomic_tensor_gather",Kokkos::RangePolicy<Exec>(exec,0,n),KOKKOS_LAMBDA(std::size_t i){
      if(int(own(i))!=me)return;double pos[3]={r(3*i),r(3*i+1),r(3*i+2)},b[3][4],db[3][4],value=0.;int ids[3][4];thermal19::assign(g,pos,ids,b,db);
      for(int x=0;x<4;++x)for(int y=0;y<4;++y)for(int z=0;z<4;++z){auto j=(std::size_t(ids[0][x])*g.mesh[1]+ids[1][y])*g.mesh[2]+ids[2][z];
        value+=phi(j)*b[0][x]*b[1][y]*b[2][z];}
      atom(i)=.5*sign/g.volume*w(i)*value;
    });exec.fence();const auto rows=sum(host(atom));
    if(slot<0)out.E=rows;else for(std::size_t i=0;i<n;++i)out.C[9*i+slot]=rows[i];
  }
  // All arrays now contain one global row per physical owner. Contract once,
  // not once per replicated rank; no additional unnormalized MPI sum here.
  for(std::size_t i=0;i<n;++i)for(int a=0;a<3;++a){out.Jc[a]+=out.E[i]*velocities[3*i+a];
    for(int b=0;b<3;++b){const double v=out.C[9*i+3*a+b];out.W[3*a+b]+=v;out.Jt[a]+=v*velocities[3*i+b];
      for(int k=0;k<5;++k)out.WC[k*9+3*a+b]+=weights[k*n+i]*v;}}
  for(int a=0;a<3;++a)out.J[a]=out.Jc[a]+out.Jt[a];
  const auto nprobe=probes.size()/(3*n);out.JP.assign(nprobe*3,0.);
  for(std::size_t k=0;k<nprobe;++k)for(std::size_t i=0;i<n;++i)for(int a=0;a<3;++a){
    out.JP[3*k+a]+=out.E[i]*probes[k*3*n+3*i+a];
    for(int b=0;b<3;++b)out.JP[3*k+a]+=out.C[9*i+3*a+b]*probes[k*3*n+3*i+b];}
  return out;
}
}

