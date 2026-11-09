#pragma once
#include "so3lr/pme/pme_workspace.hpp"
#include <array>
#include <cstddef>
#include <utility>
#include <vector>
namespace so3lr_pme::dispersion {
struct DispersionCorrection {
  double energy=0.,real_energy=0.,mesh_energy=0.;
  std::array<double,6> virial{};
  std::vector<double> atomic_energy,forces,a0_gradient,c6_gradient;
};
DispersionCorrection dispersion_correction(
    const std::vector<double>& positions,const std::vector<double>& a0,
    const std::vector<double>& c6,const std::vector<double>& alpha_ref,
    const std::vector<double>& c6_ref,const std::array<double,3>& lengths,
    const std::vector<std::pair<std::size_t,std::size_t>>& pairs,
    double bohr,double hartree,double scale,double on,double cutoff,so3lr_pme::workspace::Workspace &workspace);
}
