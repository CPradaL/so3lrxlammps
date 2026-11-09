#include "so3lr/pme/dispersion_math.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>
using namespace so3lr_pme::dispersion;
void near(double a,double b,double tol) { if(!std::isfinite(a) || std::abs(a-b)>tol) throw std::runtime_error("dev5 math mismatch"); }
int main() {
  int checks=0;
  for(double distance:{.95,4.,10.4,11.7}) {
    double v[5]={distance,1.1,.8,.9,1.2};
    const auto eval=[&]() { return real_delta(v[0],v[1],v[2],v[3],v[4],5.4,7.1,3.8,4.7,.5291772105638411,27.211386024367243,1.,2.,10.,12.); };
    const auto a=eval();
    for(int k=0;k<5;++k) {
      const double original=v[k],h=1.e-5; v[k]=original+h; const double plus=eval().v;
      v[k]=original-h; const double minus=eval().v; v[k]=original;
      near(a.d[k],(plus-minus)/(2*h),2.e-7); ++checks;
    }
  }
  for(double k2:{.001,.01,.1,1.,10.}) {
    double value,derivative,plus,minus,unused; const double h=k2*1.e-5;
    c6_kernel(3.779452,k2,value,derivative); c6_kernel(3.779452,k2+h,plus,unused); c6_kernel(3.779452,k2-h,minus,unused);
    near(derivative,(plus-minus)/(2*h),1.e-9); ++checks;
  }
  double k,d; c6_kernel(2.,0.,k,d); near(k,0.,0.); near(d,0.,0.); checks+=2;
  near(real_delta(12.1,1.,1.,1.,1.,5.,5.,3.,3.,.529,27.,1.,2.,10.,12.).v,0.,0.); ++checks;
  if(!(c6_self(2.)>0 && c6_background(2.)<0)) throw std::runtime_error("correction signs"); ++checks;
  std::cout<<"SO3LR_STAGE5_DEV5_HOST_MATH=PASS checks="<<checks<<'\n';
}
