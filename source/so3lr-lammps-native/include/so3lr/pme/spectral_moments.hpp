#pragma once
#include <cmath>
#include <cstddef>
#ifndef SO3LR_DEV19_HD
#define SO3LR_DEV19_HD inline
#endif

namespace so3lr_pme::spectral {
struct VirialPack { double v[6]; };

// Preserve the six old component expressions, including zero-mode handling.
// Their common wavevector, magnitude and Green function are evaluated once.
SO3LR_DEV19_HD void electro_values(const double *k,double k2,double symmetry,
    double magnitude,double smearing,double volume,double ke,double *v,double &kernel) {
  kernel=k2>0.?4.*3.1415926535897932384626433832795*
      ::exp(-.5*smearing*smearing*k2)/k2:0.;
  for(int a=0;a<6;++a) {
    const int aa=a<3?a:(a==3?0:(a==4?0:1));
    const int bb=a<3?a:(a==3?1:2);
    v[a]=k2>0.?ke*.5/volume*symmetry*magnitude*kernel*
        ((aa==bb?1.:0.)-(smearing*smearing+2./k2)*k[aa]*k[bb]):0.;
  }
}

SO3LR_DEV19_HD void dispersion_values(const double *k,double kernel,double derivative,
    double symmetry,double magnitude,double volume,double hartree,double *v) {
  for(int a=0;a<6;++a) {
    const int aa=a<3?a:(a==3?0:(a==4?0:1));
    const int bb=a<3?a:(a==3?1:2);
    v[a]=-.5*hartree/volume*symmetry*magnitude*
        ((aa==bb?kernel:0.)+2.*k[aa]*k[bb]*derivative);
  }
}

// Each index is touched by exactly one reduction work item. Compute virial
// from the UNMODIFIED Fourier density, then apply its Green function in-place.
// No mesh-sized six-component temporary and no scalar atomic accumulation.
template<class ComplexView,class Mode> struct SpectralMoments {
  using value_type=VirialPack;
  ComplexView spectrum;
  Mode mode;
  SO3LR_DEV19_HD void init(value_type &s) const {
    for(int a=0;a<6;++a)s.v[a]=0.;
  }
  SO3LR_DEV19_HD void join(value_type &dst,const value_type &src) const {
    for(int a=0;a<6;++a)dst.v[a]+=src.v[a];
  }
  SO3LR_DEV19_HD void operator()(std::size_t i,value_type &sum) const {
    const auto original=spectrum(i);
    double values[6],kernel;
    mode(i,original,values,kernel);
    for(int a=0;a<6;++a)sum.v[a]+=values[a];
    spectrum(i).x*=kernel;
    spectrum(i).y*=kernel;
  }
};
}
