#pragma once
#include <cmath>
#ifndef SO3LR_MESH_HD
#define SO3LR_MESH_HD inline
#endif
namespace thermal25 {
SO3LR_MESH_HD double gaussian_kernel(double sigma,double k2){
  constexpr double pi=3.1415926535897932384626433832795;
  return ::pow(2.*pi,1.5)*sigma*sigma*sigma*::exp(-.5*sigma*sigma*k2);
}
// Real(-i dA/dkappa): kernel first moment + target/source offsets.
SO3LR_MESH_HD double offset_term(double target_offset,double potential,double source_moment){
  return target_offset*potential-source_moment;
}
SO3LR_MESH_HD bool nyquist(int index,int extent){return index==extent/2||index==-extent/2;}
}
