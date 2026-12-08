#pragma once
#include "mesh_math.hpp"
#ifndef SO3LR_MESH_HD
#define SO3LR_MESH_HD inline
#endif
namespace thermal25 {
// Fourier symbol for -d(K/V)/dF_ab at fixed fractional coordinates.
// Returned numerator excludes common 1/V, outer sign and half factor.
SO3LR_MESH_HD double strain_symbol(double K,double dK,const double* k,int a,int b){
  return (a==b?K:0.)+2.*dK*(k[a]*k[b]);
}
}
