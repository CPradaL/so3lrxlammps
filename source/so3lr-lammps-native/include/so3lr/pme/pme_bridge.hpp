#pragma once
#include "so3lr/pme/pme_workspace.hpp"
#include <array>
#include <cstddef>
#include <utility>
#include <vector>

namespace so3lr_pme::electrostatic {
struct ElectrostaticCorrection {
  double energy=0.,real_delta_energy=0.,mesh_energy=0.;
  std::array<double,6> virial{};
  std::vector<double> atomic_energy,charge_gradient,forces;
};
ElectrostaticCorrection electrostatic_correction(
    const std::vector<double> &positions,const std::vector<double> &charges,
    const std::array<double,3> &lengths,
    const std::vector<std::pair<std::size_t,std::size_t>> &pairs,
    double sigma,double cuton,double cutoff,double ke,so3lr_pme::workspace::Workspace &workspace);
}
