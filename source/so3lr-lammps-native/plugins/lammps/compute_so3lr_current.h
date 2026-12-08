#ifdef COMPUTE_CLASS
ComputeStyle(so3lr/current,ComputeSO3LRCurrent);
#else
#ifndef LMP_COMPUTE_SO3LR_CURRENT_H
#define LMP_COMPUTE_SO3LR_CURRENT_H
#include "compute.h"
#include "so3lr/thermal/current_backend.hpp"
#include <memory>
namespace LAMMPS_NS {
class Pair;
class ComputeSO3LRCurrent : public Compute {
 public:
  ComputeSO3LRCurrent(class LAMMPS*,int,char**);
  ~ComputeSO3LRCurrent() override;
  void init() override;
  void compute_vector() override;
 private:
  Pair* pair_=nullptr;
  so3lr::thermal::PairSnapshot* snapshot_=nullptr;
  std::unique_ptr<so3lr::thermal::CurrentBackend> backend_;
  std::uint64_t generation_=0;
  so3lr::thermal::CurrentResult last_;
  std::size_t backend_calls_=0;
  bool com_frame_=false;
  // dev_23_thermal: precision of the pair that supplies the snapshot, and the
  // largest engine-vs-pair deviations of the last sample.
  bool fp32_pair_=false;
  double pair_energy_dev_=0.,pair_force_dev_=0.,pair_virial_dev_=0.;
};
}
#endif
#endif
