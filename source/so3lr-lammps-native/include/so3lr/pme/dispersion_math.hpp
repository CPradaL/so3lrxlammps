#pragma once
#include <cmath>
#ifndef SO3LR_HD
#define SO3LR_HD inline
#endif

// Exact supplied SO3LR C6 real residual and jax-pme custom C6 kernel.
// Five small forward analytic derivatives: distance/A, a0_i, a0_j, c6_i, c6_j.
// This is not an external autograd runtime or an approximation to those derivatives.
namespace so3lr_pme::dispersion {
constexpr double pi6=3.1415926535897932384626433832795;
struct Dual {
  double v,d[5];
  SO3LR_HD Dual(double x=0.):v(x),d{0.,0.,0.,0.,0.} {}
  SO3LR_HD static Dual variable(double x,int axis) { Dual r(x); r.d[axis]=1.; return r; }
};
SO3LR_HD Dual operator+(const Dual&a,const Dual&b) { Dual r(a.v+b.v); for(int k=0;k<5;++k) r.d[k]=a.d[k]+b.d[k]; return r; }
SO3LR_HD Dual operator-(const Dual&a,const Dual&b) { Dual r(a.v-b.v); for(int k=0;k<5;++k) r.d[k]=a.d[k]-b.d[k]; return r; }
SO3LR_HD Dual operator-(const Dual&a) { return Dual(0.)-a; }
SO3LR_HD Dual operator*(const Dual&a,const Dual&b) { Dual r(a.v*b.v); for(int k=0;k<5;++k) r.d[k]=a.d[k]*b.v+a.v*b.d[k]; return r; }
SO3LR_HD Dual operator/(const Dual&a,const Dual&b) { Dual r(a.v/b.v); for(int k=0;k<5;++k) r.d[k]=(a.d[k]-r.v*b.d[k])/b.v; return r; }
SO3LR_HD Dual power(const Dual&a,double p) { Dual r(::pow(a.v,p)); const double s=p*::pow(a.v,p-1.); for(int k=0;k<5;++k) r.d[k]=s*a.d[k]; return r; }
SO3LR_HD Dual exponential(const Dual&a) { Dual r(::exp(a.v)); for(int k=0;k<5;++k) r.d[k]=r.v*a.d[k]; return r; }

SO3LR_HD Dual real_delta(double distance,double hi,double hj,double ci,double cj,
                         double ai0,double aj0,double ci0,double cj0,
                         double bohr,double hartree,double scale,double smearing_A,
                         double on,double cutoff) {
  if(!(distance>0.) || distance>=cutoff) return Dual(0.);
  // The a0 (Hirshfeld-slot) ratios hi, hj no longer enter the difference; their
  // derivative slots stay for the caller's fixed five-component layout.
  (void)hi; (void)hj; (void)ai0; (void)aj0; (void)scale;
  const Dual r=Dual::variable(distance,0);
  const Dual c=ci0*Dual::variable(ci,3),d=cj0*Dual::variable(cj,4);
  const Dual R=r/bohr,R6=power(R,6.);
  Dual w(1.);
  if(distance>on) {
    const Dual t=(r-on)/(cutoff-on);
    const Dual left=exponential(-1./(1.-t)),right=exponential(-1./t);
    w=left/(left+right);
  }
  const double sigma=smearing_A/bohr;
  const Dual x=R*R/(2.*sigma*sigma);
  const Dual long_real=(1.-exponential(-x)*(1.+x+.5*x*x))/R6;
  // PME-minus-cutoff. The cutoff engine already holds w*(damped C6 + C8 + C10).
  // With dispersion PME the whole real-space residual,
  //   damped C6 (Casimir-Polder) + sqrt(C6_i C6_j) * long_real + C8 + C10,
  // is switched by w, so it and its radial derivative vanish at the LR cutoff
  // (so3lr JAX DispersionEnergySparse). The difference is the switched
  // geometric-mean long-range part alone. (The unswitched form,
  // damped_c6*(1-w) + sqrt(c d)*long_real, made the energy jump when a pair
  // crossed the cutoff.)
  return hartree*(power(c*d,.5)*long_real*w);
}

// The wrapper masks k=0; its finite limit is supplied by the background term.
// Closed form of Gamma(-3/2,x)*x^(3/2), with its analytic k² derivative.
SO3LR_HD void c6_kernel(double sigma,double k2,double &value,double &derivative) {
  value=0.; derivative=0.; if(!(k2>0.)) return;
  const double t=2.*sigma*sigma,x=.5*sigma*sigma*k2,s=::sqrt(x),e=::exp(-x);
  const double er=::erfc(s),factor=::pow(pi6,1.5)/2.*::pow(t,-1.5);
  value=factor*((4./3.)*::sqrt(pi6)*x*s*er+(2./3.-4.*x/3.)*e);
  derivative=factor*2.*(::sqrt(pi6)*s*er-e)*(.5*sigma*sigma);
}
SO3LR_HD double c6_self(double sigma) { return 1./(6.*::pow(2.*sigma*sigma,3.)); }
SO3LR_HD double c6_background(double sigma) { return -::pow(pi6,1.5)/6.*::pow(2.*sigma*sigma,-1.5); }
}
