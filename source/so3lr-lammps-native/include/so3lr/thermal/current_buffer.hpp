#pragma once
#include <vector>
#include <cmath>
#include <stdexcept>
namespace thermal27 {
// Extensive energy current, eV Angstrom/ps. Not a conductivity or mass-projected
// fluid heat flux. No pressure/stress tensor is accepted by this interface.
struct CurrentBuffer {
  std::vector<double> kinetic_energy,potential,kinetic,convective,work,total;
};
inline CurrentBuffer assemble(const std::vector<double>& U,const std::vector<double>& work_tensor,
    const std::vector<double>& velocity,const std::vector<double>& mass){
  const auto n=U.size();if(!n||mass.size()!=n||velocity.size()!=3*n||work_tensor.size()!=9*n)
    throw std::runtime_error("current-buffer shapes");
  CurrentBuffer b;b.kinetic_energy.resize(n);b.potential.assign(3,0.);b.kinetic.assign(3,0.);
  b.convective.assign(3,0.);b.work.assign(3,0.);b.total.assign(3,0.);
  for(std::size_t i=0;i<n;++i){if(!std::isfinite(U[i])||!(mass[i]>0.)||!std::isfinite(mass[i]))throw std::runtime_error("current-buffer energy/mass");
    double v2=0.;for(int a=0;a<3;++a){if(!std::isfinite(velocity[3*i+a]))throw std::runtime_error("current-buffer velocity");v2+=velocity[3*i+a]*velocity[3*i+a];}
    const double K=.5*1.0364269e-4*mass[i]*v2;b.kinetic_energy[i]=K;
    for(int a=0;a<3;++a){b.potential[a]+=U[i]*velocity[3*i+a];b.kinetic[a]+=K*velocity[3*i+a];
      for(int c=0;c<3;++c){double w=work_tensor[9*i+3*a+c];if(!std::isfinite(w))throw std::runtime_error("current-buffer tensor");b.work[a]+=w*velocity[3*i+c];}}
  }
  for(int a=0;a<3;++a){b.convective[a]=b.potential[a]+b.kinetic[a];b.potential[a]+=b.work[a];b.total[a]=b.potential[a]+b.kinetic[a];}
  return b;
}
}
