#pragma once
#include "so3lr/pme/electrostatic_math.hpp"

namespace so3lr_pme::real_reduction {
// Exactly real_kernel(PME) - real_kernel(cutoff): the sigma-dependent
// erf(r/sigma)/r and its cutoff shift cancel. Keep the same smooth switch,
// force-shift convention and physical cutoff as the pinned reference.
SO3LR_HD void real_delta(double r,double smearing,double on,double cutoff,
                         double &v,double &dv) {
  v=0.; dv=0.;
  if (!(r>1.e-12) || r>=cutoff) return;
  double b,d,c,dc,sw,dsw;
  so3lr_pme::erf_over_r(r,smearing*::sqrt(2.),b,d);
  so3lr_pme::erf_over_r(cutoff,smearing*::sqrt(2.),c,dc);
  so3lr_pme::smooth_switch(r,on,cutoff,sw,dsw);
  v=-b+c+(1.-sw)*dc*(r-cutoff);
  dv=-d+(1.-sw)*dc-dsw*dc*(r-cutoff);
}
}
