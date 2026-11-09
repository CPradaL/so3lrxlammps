#pragma once
#include <cmath>
#ifndef SO3LR_DEV9_HD
#define SO3LR_DEV9_HD inline
#endif
namespace so3lr_pme::active {
SO3LR_DEV9_HD bool inside_cutoff(double dx,double dy,double dz,
                                double lx,double ly,double lz,double cutoff) {
  const double L[3]={lx,ly,lz}; double d[3]={dx,dy,dz},r2=0.;
  for(int k=0;k<3;++k) { d[k]-=::nearbyint(d[k]/L[k])*L[k]; r2+=d[k]*d[k]; }
  return ::sqrt(r2)<cutoff;
}
}
