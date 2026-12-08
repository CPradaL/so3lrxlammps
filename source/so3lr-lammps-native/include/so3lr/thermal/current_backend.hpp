#pragma once
#include "so3lr/thermal/current_api.hpp"
#include <mpi.h>
#include <memory>
#include <string>
namespace so3lr::thermal {
struct CurrentInput {
  std::vector<double> positions,velocities,masses;
  std::vector<std::int64_t> atomic_numbers;
  std::vector<int> owner;
  std::array<double,3> lengths;
  CurrentParameters parameters;
};
struct CurrentResult {
  std::vector<double> energy,force,work_tensor,strain_virial;
  std::vector<double> raw_charge_roots,projected_charge_roots;
  std::vector<double> potential,kinetic,convective,work,total;
  std::size_t nodes=0,edges=0,lr_edges=0,charge_roots=0;
  double ghost=0.,repeat=0.;
  std::vector<std::string> gpu_uuids;
  bool reused_forward=false;
  bool reused_session=false;
  bool streamed_normalizer=false;
  bool factorized_normalizer=false;
  bool folded_response=false;
  bool partitioned_topology=false;
  bool owned_head_seeds=false;
  std::vector<std::size_t> head_seed_columns_per_rank,head_seed_elements_per_rank,head_seed_lookup_elements_per_rank;
  std::size_t head_seed_root_collective_calls=0,head_seed_root_collective_elements=0;
  bool owner_reduced_real_response=false;
  std::vector<int> real_response_counts;
  std::size_t real_response_accumulator_elements=0,real_response_collectives=0;
  std::vector<std::size_t> topology_sr_edges_per_rank,topology_lr_edges_per_rank;
  std::size_t response_global_gradient_elements=0,response_fold_elements=0,response_repeat_elements=0;
  std::size_t response_collective_calls=0,response_collective_elements=0;
  std::size_t normalizer_entries=0,normalizer_stored_entries=0,normalizer_seed_copy_elements=0,normalizer_lookup_nodes=0;
  double normalizer_forward_ms=0.,normalizer_transpose_ms=0.;
  std::size_t graph_builds=0,plan_builds=0,workspace_builds=0,communicator_builds=0;
  std::size_t forward_evaluations=0,reverse_evaluations=0,head_refresh_evaluations=0;
  double graph_ms=0.,gnn_forward_ms=0.,gnn_response_ms=0.,real_ms=0.,mesh_ms=0.,total_ms=0.;
  // Device-wide used bytes sampled at phase boundaries, NOT allocation high-water
  // or process/component-exclusive memory. Temporary peaks can be missed.
  double sampled_device_bytes=0.,device_entry_bytes=0.;
  std::size_t fft_plan_builds=0;
};
// Correctness-first, capped, all-head spatial-work backend. The ordinary
// pair remains the force provider. Fail explicitly before oversized work.
class CurrentBackend {
 public:
  CurrentBackend(const NativeModel &, MPI_Comm);
  ~CurrentBackend();
  CurrentResult evaluate(const CurrentInput &);
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}
