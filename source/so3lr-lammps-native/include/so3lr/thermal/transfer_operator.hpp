// Candidate finite-grid first-moment primitive. No production current/API.
#pragma once
// Include after mesh_operator.hpp; reuse its sole helper definitions.
#include "transfer_math.hpp"
namespace mesh25 {
SO3LR_MESH_HD void symbol(std::size_t j,const thermal19::Geometry& g,int mode,double sigma,
    double& K,double& dK,double* kd){
  double k[3],sym;thermal19::kernel(j,g,mode==1?1:0,sigma,K,dK,k,sym);
  if(mode==2){K=thermal25::gaussian_kernel(sigma,k[0]*k[0]+k[1]*k[1]+k[2]*k[2]);dK=-.5*sigma*sigma*K;}
  int z=j%(g.mesh[2]/2+1);j/=(g.mesh[2]/2+1);int y=j%g.mesh[1],x=j/g.mesh[1];
  if(x>=g.mesh[0]/2)x-=g.mesh[0];if(y>=g.mesh[1]/2)y-=g.mesh[1];
  if(thermal25::nyquist(x,g.mesh[0]))x=0;if(thermal25::nyquist(y,g.mesh[1]))y=0;if(thermal25::nyquist(z,g.mesh[2]))z=0;
  for(int a=0;a<3;++a)kd[a]=2.*so3lr_pme::pi*(x*g.inverse[3*a]+y*g.inverse[3*a+1]+z*g.inverse[3*a+2]);
}
SO3LR_MESH_HD void offsets(const thermal19::Geometry& g,const double* pos,int x,int y,int z,double* d){
  int q[3]={x,y,z};double raw[3];
  for(int a=0;a<3;++a){double f=0.;for(int c=0;c<3;++c)f+=pos[c]*g.inverse[3*c+a];raw[a]=(::floor(f*g.mesh[a])+q[a]-1.)/g.mesh[a];}
  for(int c=0;c<3;++c){d[c]=-pos[c];for(int a=0;a<3;++a)d[c]+=raw[a]*g.cell[3*a+c];}
}
struct TransferResult{std::vector<double>E,potential,spectral,offset,transfer,central,current,direct;};
TransferResult evaluate_transfer(so3lr_pme::workspace::Workspace& ws,const thermal19::Geometry& g,int mode,
    const std::vector<double>& R,const std::vector<double>& field,const std::vector<double>& owners,const std::vector<double>& rates,double smearing){
  const std::size_t n=field.size(),points=std::size_t(g.mesh[0])*g.mesh[1]*g.mesh[2],freq=std::size_t(g.mesh[0])*g.mesh[1]*(g.mesh[2]/2+1);
  const double unit=mode==1?.5291772105638411:1.,sign=mode==0?14.399645351950548:mode==1?-27.211386024367243:1.;
  const double sigma=smearing/unit;std::vector<double> positions=R;for(auto& v:positions)v/=unit;
  View r=ws.values("23_R",positions),w=ws.values("23_w",field),own=ws.values("23_owner",owners);
  View rho=ws.real("23_rho",points),source=ws.real("23_source",points),phi=ws.real("23_phi",points),moment=ws.real("23_moment",points),derivative=ws.real("23_derivative",points),central=ws.real("23_central",points);
  Complex spectrum=ws.complex("23_spectrum",freq),aux=ws.complex("23_aux",freq),filtered=ws.complex("23_filtered",freq);
  Exec exec;ws.prepare_fft(g.mesh,exec.cuda_stream());const int me=rank_id;
  auto assign=[&](View grid,int axis,bool center){Kokkos::deep_copy(grid,0.);
    Kokkos::parallel_for("dev23_owned_offset_assignment",Kokkos::RangePolicy<Exec>(exec,0,n),KOKKOS_LAMBDA(std::size_t i){
      if(int(own(i))!=me)return;double pos[3]={r(3*i),r(3*i+1),r(3*i+2)},b[3][4],db[3][4];int ids[3][4];thermal19::assign(g,pos,ids,b,db);
      for(int x=0;x<4;++x)for(int y=0;y<4;++y)for(int z=0;z<4;++z){auto j=(std::size_t(ids[0][x])*g.mesh[1]+ids[1][y])*g.mesh[2]+ids[2][z];
        double d[3];offsets(g,pos,x,y,z,d);const double value=axis<0?1.:center?pos[axis]:d[axis];
        Kokkos::atomic_add(&grid(j),w(i)*value*b[0][x]*b[1][y]*b[2][z]);}
    });exec.fence();reduce_density(grid);
  };
  auto filter=[&](Complex input,View output,int axis){
    Kokkos::parallel_for("dev23_Bloch_kernel_derivative",Kokkos::RangePolicy<Exec>(exec,0,freq),KOKKOS_LAMBDA(std::size_t j){
      double K,dK,kd[3];symbol(j,g,mode,sigma,K,dK,kd);
      if(axis<0){filtered(j).x=K*input(j).x;filtered(j).y=K*input(j).y;}
      else{double D=2.*dK*kd[axis];filtered(j).x=-D*input(j).y;filtered(j).y=D*input(j).x;}
    });exec.fence();fft(cufftExecZ2D(ws.backward(),filtered.data(),output.data()));exec.fence();
  };
  assign(rho,-1,false);fft(cufftExecD2Z(ws.forward(),rho.data(),spectrum.data()));exec.fence();filter(spectrum,phi,-1);
  TransferResult out;out.E.resize(n);out.potential.resize(n);out.spectral.resize(3*n);out.offset.resize(3*n);out.transfer.resize(3*n);out.central.resize(3*n);out.current.assign(3,0.);out.direct.resize(9*n);
  View atom=ws.real("23_atom",n),ss=ws.real("23_ss",n),oo=ws.real("23_oo",n),cc=ws.real("23_cc",n);
  View direct=ws.real("25_direct",3*n);
  for(int axis=0;axis<3;++axis){
    assign(source,axis,false);fft(cufftExecD2Z(ws.forward(),source.data(),aux.data()));exec.fence();filter(aux,moment,-1);filter(spectrum,derivative,axis);
    assign(source,axis,true);fft(cufftExecD2Z(ws.forward(),source.data(),aux.data()));exec.fence();filter(aux,central,-1);
    for(View v:{atom,ss,oo,cc})Kokkos::deep_copy(v,0.);
    Kokkos::deep_copy(direct,0.);
    Kokkos::parallel_for("dev23_owned_first_moment_gather",Kokkos::RangePolicy<Exec>(exec,0,n),KOKKOS_LAMBDA(std::size_t i){
      if(int(own(i))!=me)return;double pos[3]={r(3*i),r(3*i+1),r(3*i+2)},b[3][4],db[3][4],pot=0.,spectral=0.,off=0.,old=0.,dt[3]={0.,0.,0.};int ids[3][4];thermal19::assign(g,pos,ids,b,db);
      for(int x=0;x<4;++x)for(int y=0;y<4;++y)for(int z=0;z<4;++z){auto j=(std::size_t(ids[0][x])*g.mesh[1]+ids[1][y])*g.mesh[2]+ids[2][z];
        const double v=b[0][x]*b[1][y]*b[2][z];double d[3];offsets(g,pos,x,y,z,d);
        pot+=v*phi(j);spectral-=v*derivative(j);off+=v*thermal25::offset_term(d[axis],phi(j),moment(j));old+=v*(central(j)-pos[axis]*phi(j));
        const double df[3]={db[0][x]*b[1][y]*b[2][z],b[0][x]*db[1][y]*b[2][z],b[0][x]*b[1][y]*db[2][z]};
        const double inner=d[axis]*phi(j)-moment(j)-derivative(j);
        for(int bb=0;bb<3;++bb)for(int h=0;h<3;++h)dt[bb]+=df[h]*g.mesh[h]*g.inverse[3*bb+h]*inner;}
      atom(i)=sign/g.volume*pot;ss(i)=.5*sign/g.volume*spectral*unit;oo(i)=.5*sign/g.volume*off*unit;cc(i)=.5*sign/g.volume*old*unit;
      for(int bb=0;bb<3;++bb)direct(3*i+bb)=.5*sign/g.volume*w(i)*dt[bb];
    });exec.fence();auto p=sum(host(atom)),s=sum(host(ss)),o=sum(host(oo)),c=sum(host(cc));
    for(std::size_t i=0;i<n;++i){out.potential[i]=p[i];out.E[i]=.5*field[i]*p[i];out.spectral[3*i+axis]=s[i];out.offset[3*i+axis]=o[i];out.transfer[3*i+axis]=s[i]+o[i];out.central[3*i+axis]=c[i];out.current[axis]+=(s[i]+o[i])*rates[i];}
    auto D=sum(host(direct));for(std::size_t i=0;i<n;++i)for(int bb=0;bb<3;++bb)out.direct[9*i+3*axis+bb]=D[3*i+bb];
  }
  return out;
}
}
