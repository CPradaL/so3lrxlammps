#pragma once
#include <cmath>

#ifndef SO3LR_HD
#define SO3LR_HD inline
#endif

// Formula reference: supplied SO3LR observable_sparse.py and jax-pme
// de9a3a9dfeb1f5b635a54a8f277c1ec3ecd2bf6d, mesh.lagrange(order=4).
// This is a new, isolated implementation of those mathematical expressions.
namespace so3lr_pme {
constexpr double pi = 3.1415926535897932384626433832795;

SO3LR_HD void lagrange4(double x, double *w, double *dw) {
  const double x2=x*x, x3=x*x2;
  w[0]=(-3+2*x+12*x2-8*x3)/48.;
  w[1]=(27-54*x-12*x2+24*x3)/48.;
  w[2]=(27+54*x-12*x2-24*x3)/48.;
  w[3]=(-3-2*x+12*x2+8*x3)/48.;
  dw[0]=(2+24*x-24*x2)/48.;
  dw[1]=(-54-24*x+72*x2)/48.;
  dw[2]=(54-24*x-72*x2)/48.;
  dw[3]=(-2+24*x+24*x2)/48.;
}

SO3LR_HD void smooth_switch(double r,double on,double off,double &f,double &df) {
  if(r<=on) { f=1.; df=0.; return; }
  if(r>=off) { f=0.; df=0.; return; }
  const double c=(r-on)/(off-on), l=1.-c;
  const double a=::exp(-1./l), b=::exp(-1./c), den=a+b;
  f=a/den;
  df=((-a/(l*l))*b-a*b/(c*c))/(den*den)/(off-on);
}

SO3LR_HD void erf_over_r(double r,double width,double &v,double &dv) {
  const double t=r/width, e=::erf(t);
  v=e/r;
  dv=(2.*r*::exp(-t*t)/(::sqrt(pi)*width)-e)/(r*r);
}

SO3LR_HD void real_kernel(double r,double sigma,double smearing,double on,
                         double cutoff,bool pme,double &v,double &dv) {
  v=0.; dv=0.;
  if(!(r>1.e-12) || r>=cutoff) return;
  double base, deriv, shift, force_shift;
  erf_over_r(r,sigma,base,deriv);
  erf_over_r(cutoff,sigma,shift,force_shift);
  if(pme) {
    double b,d,c,dc;
    erf_over_r(r,smearing*::sqrt(2.),b,d);
    erf_over_r(cutoff,smearing*::sqrt(2.),c,dc);
    base-=b; deriv-=d; shift-=c; force_shift-=dc;
  }
  double sw,dsw;
  smooth_switch(r,on,cutoff,sw,dsw);
  v=base-shift-(1.-sw)*force_shift*(r-cutoff);
  dv=deriv-(1.-sw)*force_shift+dsw*force_shift*(r-cutoff);
}

SO3LR_HD int periodic_index(int index,int length) {
  const int r=index%length;
  return r<0 ? r+length : r;
}
} // namespace so3lr_pme
