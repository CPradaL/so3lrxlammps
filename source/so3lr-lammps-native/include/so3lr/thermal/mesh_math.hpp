#pragma once
#include <cmath>
#include <stdexcept>
#include <vector>
#include "so3lr/pme/electrostatic_math.hpp"
#include "so3lr/pme/dispersion_math.hpp"
#ifndef SO3LR_MESH_HD
#define SO3LR_MESH_HD inline
#endif
namespace thermal19 {
struct Geometry { double cell[9],inverse[9],volume;int mesh[3]; };
inline Geometry geometry(const std::vector<double>& B,const std::vector<double>& shape,double unit){
  if(B.size()!=9||shape.size()!=3||!(unit>0.))throw std::runtime_error("mesh geometry shape/unit");
  Geometry g{};for(int a=0;a<9;++a){if(!std::isfinite(B[a]))throw std::runtime_error("nonfinite cell");g.cell[a]=B[a]/unit;}
  auto& a=g.cell;auto& b=g.inverse;
  const double d=a[0]*(a[4]*a[8]-a[5]*a[7])-a[1]*(a[3]*a[8]-a[5]*a[6])+a[2]*(a[3]*a[7]-a[4]*a[6]);
  if(!(d>0.)||!std::isfinite(d))throw std::runtime_error("positive cell volume required");g.volume=d;
  b[0]=(a[4]*a[8]-a[5]*a[7])/d;b[1]=(a[2]*a[7]-a[1]*a[8])/d;b[2]=(a[1]*a[5]-a[2]*a[4])/d;
  b[3]=(a[5]*a[6]-a[3]*a[8])/d;b[4]=(a[0]*a[8]-a[2]*a[6])/d;b[5]=(a[2]*a[3]-a[0]*a[5])/d;
  b[6]=(a[3]*a[7]-a[4]*a[6])/d;b[7]=(a[1]*a[6]-a[0]*a[7])/d;b[8]=(a[0]*a[4]-a[1]*a[3])/d;
  for(int k=0;k<3;++k){if(shape[k]!=std::floor(shape[k])||shape[k]<4||shape[k]>128||int(shape[k])%2)throw std::runtime_error("mesh extent");g.mesh[k]=int(shape[k]);}
  return g;
}
SO3LR_MESH_HD void assign(const Geometry& g,const double* R,int ids[3][4],double w[3][4],double dw[3][4]){
  for(int a=0;a<3;++a){double f=0.;for(int c=0;c<3;++c)f+=R[c]*g.inverse[3*c+a];
    const double x=f*g.mesh[a],base=::floor(x);so3lr_pme::lagrange4(x-base-.5,w[a],dw[a]);
    for(int k=0;k<4;++k)ids[a][k]=so3lr_pme::periodic_index(int(base)+k-1,g.mesh[a]);}
}
SO3LR_MESH_HD void kernel(std::size_t index,const Geometry& g,int mode,double sigma,double& K,double& dK,double* k,double& symmetry){
  int z=index%(g.mesh[2]/2+1);index/=(g.mesh[2]/2+1);int y=index%g.mesh[1],x=index/g.mesh[1];
  if(x>=g.mesh[0]/2)x-=g.mesh[0];if(y>=g.mesh[1]/2)y-=g.mesh[1];
  for(int c=0;c<3;++c)k[c]=2.*so3lr_pme::pi*(x*g.inverse[3*c]+y*g.inverse[3*c+1]+z*g.inverse[3*c+2]);
  const double k2=k[0]*k[0]+k[1]*k[1]+k[2]*k[2];symmetry=z==0||z==g.mesh[2]/2?1.:2.;K=dK=0.;
  if(mode)so3lr_pme::dispersion::c6_kernel(sigma,k2,K,dK);
  else if(k2>0.){K=4.*so3lr_pme::pi*::exp(-.5*sigma*sigma*k2)/k2;dK=K*(-.5*sigma*sigma-1./k2);}
}
}
