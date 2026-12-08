#pragma once

#include "so3lr/kokkos_turbo_replica_bridge.hpp"

#include <mpi.h>

#include <memory>

namespace so3lr {

// dev_32_turbo: accumulated wall time per broker phase (ms), this rank.
struct TurboBrokerProfile {
  long calls = 0;
  double validate_ms = 0.0, counts_ms = 0.0, gather_ms = 0.0, unpack_ms = 0.0,
         bridge_ms = 0.0, status_ms = 0.0, flatten_ms = 0.0, scatter_ms = 0.0;
};

// Cross-process replica broker. Every MPI rank owns one independent simulation
// image. Only the coordinator owns the CUDA evaluator; workers participate in
// gather/scatter collectives and never instantiate a model or Kokkos object.
class MpiTurboReplicaBroker {
 public:
  MpiTurboReplicaBroker(MPI_Comm communicator, int coordinator,
                        const NativeModel *coordinator_model,
                        bool fp32 = false);  // dev_34_turbo: FP32 engine

  TurboReplicaResult evaluate(const TurboReplicaGraph &local_graph);

  int rank() const { return rank_; }
  int size() const { return size_; }
  int coordinator() const { return coordinator_; }
  bool is_coordinator() const { return rank_ == coordinator_; }

  // Valid on the coordinator after evaluate(); empty on workers.
  const TurboReplicaBatchResult &coordinator_batch() const {
    return coordinator_batch_;
  }
  // dev_32_turbo: per-phase timing (profiling only).
  TurboBrokerProfile &profile() { return profile_; }

 private:
  MPI_Comm communicator_ = MPI_COMM_NULL;
  int coordinator_ = 0;
  int rank_ = -1;
  int size_ = 0;
  std::unique_ptr<KokkosTurboReplicaBridge> bridge_;
  TurboReplicaBatchResult coordinator_batch_;
  TurboReplicaResult evaluate_packed(const TurboReplicaGraph &local_graph);  // dev_33_turbo
  TurboBrokerProfile profile_;  // dev_32_turbo
};

}  // namespace so3lr
