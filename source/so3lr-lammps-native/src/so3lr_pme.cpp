// Evaluated backend is generated from the frozen dev9 source, then changed
// only in the real-space delta/reduction and correction assembly below.
#include "so3lr/pme/backend_core.inc"
#include "so3lr/pme/pme_bridge.hpp"
#include <algorithm>
#include <numeric>

namespace so3lr_pme::electrostatic {
ElectrostaticCorrection electrostatic_correction(
    const std::vector<double> &positions,const std::vector<double> &charges,
    const std::array<double,3> &lengths,
    const std::vector<std::pair<std::size_t,std::size_t>> &pairs,
    double sigma,double cuton,double cutoff,double ke,so3lr_pme::workspace::Workspace &workspace) {
  using namespace so3lr_pme;
  Input in;
  in.n=charges.size(); in.np=workspace.active_count(); in.positions=positions; in.q=charges;
  workspace.require_frame(in.n);
  require(in.n>0 && positions.size()==3*in.n,"dev10 invalid owned arrays");
  for(double q:charges) require(std::isfinite(q),"dev10 nonfinite charge");
  require(std::abs(std::accumulate(charges.begin(),charges.end(),0.))<1.e-7,"dev10 nonneutral predicted charges");
  require(sigma>0 && cutoff>cuton && ke>0,"dev10 invalid electrostatic parameters");
  in.p={sigma,workspace.settings.electro_smearing,cuton,cutoff,ke}; in.g.volume=1.;
  for(int a=0;a<3;++a) {
    require(std::isfinite(lengths[a]) && lengths[a]>2.*cutoff,"dev10 minimum-image cell contract");
    in.g.cell[3*a+a]=lengths[a]; in.g.inverse[3*a+a]=1./lengths[a];
    in.g.mesh[a]=workspace.settings.mesh[a]; in.g.volume*=lengths[a];
  }
  // The existing native LR result still supplies the baseline cutoff potential.
  // Return only the directly evaluated real delta + unchanged reciprocal term.
  const auto correction=evaluate_electrostatic_delta(in,workspace);
  ElectrostaticCorrection delta;
  delta.real_delta_energy=correction.real_energy;
  delta.mesh_energy=correction.mesh_energy;
  delta.energy=delta.real_delta_energy+delta.mesh_energy;
  delta.atomic_energy.resize(in.n); delta.charge_gradient.resize(in.n); delta.forces.resize(3*in.n);
  for(std::size_t node=0;node<in.n;++node) {
    delta.charge_gradient[node]=correction.real_dq[node]+correction.mesh_dq[node];
    delta.atomic_energy[node]=.5*charges[node]*delta.charge_gradient[node];
  }
  for(std::size_t flat=0;flat<3*in.n;++flat)
    delta.forces[flat]=correction.real_force[flat]+correction.mesh_force[flat];
  for(std::size_t a=0;a<6;++a)
    delta.virial[a]=correction.real_virial[a]+correction.mesh_virial[a];
  require(std::abs(std::accumulate(delta.atomic_energy.begin(),delta.atomic_energy.end(),0.)-delta.energy)<1.e-8,
          "dev10 electrostatic energy partition failed");
  return delta;
}
}

#include "so3lr/pme/dispersion_backend.inc"
#include "so3lr/pme/distributed_backend.inc"
