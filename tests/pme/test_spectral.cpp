#include "so3lr/pme/spectral_moments.hpp"
#include "so3lr/pme/dispersion_math.hpp"
#include <algorithm>
#include <array>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace d=so3lr_pme::spectral;
struct Complex { double x,y; };
struct View {
  std::shared_ptr<std::vector<Complex>> values;
  Complex &operator()(std::size_t i)const{return values->at(i);}
};
struct Mode {
  bool dispersion;
  void operator()(std::size_t i,const Complex &rho,double *values,double &kernel)const {
    double k[3]={.17*double(i%17),-.11*double(i%19),.13*double(i%23)};
    const double k2=k[0]*k[0]+k[1]*k[1]+k[2]*k[2],symmetry=i%3?2.:1.;
    const double magnitude=rho.x*rho.x+rho.y*rho.y;
    if(dispersion) {
      double derivative;so3lr_pme::dispersion::c6_kernel(3.7,k2,kernel,derivative);
      d::dispersion_values(k,kernel,derivative,symmetry,magnitude,2.e5,27.211386245988,values);
    }else d::electro_values(k,k2,symmetry,magnitude,4.,3.e4,14.3996454784255,values,kernel);
  }
};
void require(bool ok,const char *message){if(!ok)throw std::runtime_error(message);}
void close(double a,double b){require(std::abs(a-b)<=2.e-12*std::max({1.,std::abs(a),std::abs(b)}),"spectral value mismatch");}

int main(){
 try{
  for(bool dispersion:{false,true})for(std::size_t n:{0u,1u,2u,101u,10000u}){
    View spectrum{std::make_shared<std::vector<Complex>>(n)};
    for(std::size_t i=0;i<n;++i)(*spectrum.values)[i]={.25+double(i%13)*.03,-.1+double(i%11)*.02};
    const auto original=*spectrum.values;
    std::array<double,6> reference{};
    std::vector<double> kernels(n);
    // Literal old six-pass component formula, not the fused helper.
    for(int a=0;a<6;++a){
      const int aa=a<3?a:(a==3?0:(a==4?0:1)),bb=a<3?a:(a==3?1:2);
      for(std::size_t i=0;i<n;++i){
        double k[3]={.17*double(i%17),-.11*double(i%19),.13*double(i%23)};
        const double k2=k[0]*k[0]+k[1]*k[1]+k[2]*k[2],symmetry=i%3?2.:1.;
        const auto rho=original[i];const double magnitude=rho.x*rho.x+rho.y*rho.y;
        if(dispersion){
          double K,dK;so3lr_pme::dispersion::c6_kernel(3.7,k2,K,dK);kernels[i]=K;
          reference[a]+=-.5*27.211386245988/2.e5*symmetry*magnitude*((aa==bb?K:0.)+2.*k[aa]*k[bb]*dK);
        }else{
          constexpr double pi=3.1415926535897932384626433832795;
          const double K=k2>0.?4.*pi*::exp(-.5*4.*4.*k2)/k2:0.;kernels[i]=K;
          if(k2>0.)reference[a]+=14.3996454784255*.5/3.e4*symmetry*magnitude*K*((aa==bb?1.:0.)-(4.*4.+2./k2)*k[aa]*k[bb]);
        }
      }
    }
    d::SpectralMoments<View,Mode> fused{spectrum,Mode{dispersion}};
    d::VirialPack left,right;fused.init(left);fused.init(right);
    for(std::size_t i=0;i<n;++i)fused(i,i<n/2?left:right);
    fused.join(left,right);
    for(int a=0;a<6;++a)close(left.v[a],reference[a]);
    for(std::size_t i=0;i<n;++i){close(spectrum(i).x,original[i].x*kernels[i]);close(spectrum(i).y,original[i].y*kernels[i]);}
  }
  // Zero mode and off-diagonal sign/axis checks, plus explicit identity/join.
  double k[3]={0.,0.,0.},v[6],K;
  d::electro_values(k,0.,1.,7.,4.,3.e4,14.4,v,K);
  require(K==0.&&std::all_of(v,v+6,[](double x){return x==0.;}),"zero mode");
  std::cout<<"SO3LR_STAGE5_DEV22_SPECTRAL_HOST=PASS\n";
  return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}
}
