#pragma once
#include "so3lr/pme/dispersion_math.hpp"
namespace real27 {
using so3lr_pme::dispersion::Dual;using so3lr_pme::dispersion::power;using so3lr_pme::dispersion::exponential;
SO3LR_HD Dual dispersion(double distance,double hi,double hj,double ci,double cj,double ai0,double aj0,double ci0,double cj0,
                        double smear,double cuton,double cutoff){
  if(!(distance>0.)||distance>=cutoff)return Dual(0.);
  const Dual r=Dual::variable(distance,0),ai=ai0*Dual::variable(hi,1),aj=aj0*Dual::variable(hj,2);
  const Dual c=ci0*Dual::variable(ci,3),d=cj0*Dual::variable(cj,4),alpha=.5*(ai+aj);
  const Dual mixed=2.*c*d*ai*aj/(ai*ai*d+aj*aj*c),vd=::pow(.007297352566206496,-4./21.)*power(alpha,1./7.);
  const Dual sigma=-.00078893*power(vd,3.)+.04125273*vd*vd+.24428889*vd-.00433008;
  const Dual gamma=.5/(sigma*sigma),p=2.*2.54*power(alpha,1./7.),R=r/.5291772105638411;
  const Dual qdo=-mixed/(power(R,6.)+power(p,6.))-(5.*mixed/gamma)/(power(R,8.)+power(p,8.))
    -(245.*mixed/(8.*gamma*gamma))/(power(R,10.)+power(p,10.));
  Dual sw(1.);if(distance>cuton){const Dual x=(r-cuton)/(cutoff-cuton),left=exponential(-1./(1.-x)),right=exponential(-1./x);sw=left/(left+right);}
  const auto delta=so3lr_pme::dispersion::real_delta(distance,hi,hj,ci,cj,ai0,aj0,ci0,cj0,
      .5291772105638411,27.211386024367243,1.,smear,cuton,cutoff);
  return .5*(27.211386024367243*qdo*sw+delta);
}
}
