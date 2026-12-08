#pragma once
#include <cmath>
#include <stdexcept>
namespace thermal25 {
struct Coefficients{double self,beta;};
inline Coefficients coefficients(int mode,double volume,double smearing){
  if(!(volume>0.)||(mode!=0&&mode!=1))throw std::runtime_error("correction sector/volume");
  constexpr double pi=3.1415926535897932384626433832795,ke=14.399645351950548,bohr=.5291772105638411,hartree=27.211386024367243;
  if(!mode)return {-ke/(std::sqrt(2.*pi)*smearing),0.}; // supported neutral manifold
  const double sigma=smearing/bohr;
  return {hartree/(12.*std::pow(2.*sigma*sigma,3.)),-hartree*std::pow(pi,1.5)/(6.*std::pow(2.*sigma*sigma,1.5)*volume)};
}
}
