#include "so3lr/pme/electrostatic_math.hpp"
#include <iostream>
#include <stdexcept>

int main() {
  using namespace so3lr_pme;
  for(double x: {-.49,-.2,0.,.2,.49}) {
    double w[4],dw[4],plus[4],dplus[4],minus[4],dminus[4];
    lagrange4(x,w,dw); lagrange4(x+1.e-6,plus,dplus); lagrange4(x-1.e-6,minus,dminus);
    double sum=0.,dsum=0.;
    for(int i=0;i<4;++i) {
      sum+=w[i]; dsum+=dw[i];
      if(std::abs(dw[i]-(plus[i]-minus[i])/2.e-6)>1.e-9)
        throw std::runtime_error("Lagrange derivative mismatch");
    }
    if(std::abs(sum-1.)>1.e-14 || std::abs(dsum)>1.e-14)
      throw std::runtime_error("Lagrange partition mismatch");
  }
  for(bool pme: {false,true}) for(double r: {.8,4.,5.3,5.4,6.,9.,11.9,12.1}) {
    double v,dv,vp,dp,vm,dm;
    real_kernel(r,4.,4.,5.4,12.,pme,v,dv);
    real_kernel(r+1.e-5,4.,4.,5.4,12.,pme,vp,dp);
    real_kernel(r-1.e-5,4.,4.,5.4,12.,pme,vm,dm);
    if(std::abs(dv-(vp-vm)/2.e-5)>1.e-9)
      throw std::runtime_error("Real kernel derivative mismatch");
  }
  if(periodic_index(-1,128)!=127 || periodic_index(129,128)!=1)
    throw std::runtime_error("Periodic index mismatch");
  std::cout << "SO3LR_STAGE5_DEV2_HOST_MATH=PASS\n";
}
