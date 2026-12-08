#pragma once
// SO3LR_STAGE6_DEV12_DISTRIBUTED_PME
//
// PME correction computed on every rank, without the replicated global pair
// list of the dev14 bridge:
//
//  * real space: the PME-minus-cutoff delta is evaluated on the rank's own LR
//    half-pair graph (owned and ghost nodes, the pairs the native LR kernel
//    already uses) and accumulated into the same LR workspace fields. The
//    existing reverse exchanges deliver ghost rows and the pair force vectors
//    enter the existing LR virial;
//  * reciprocal space: every rank spreads all atoms on both meshes (owned rows
//    are allgathered), runs the FFTs and gathers potentials and forces for its
//    owned rows only. The mesh virial is shared evenly between ranks.
//
// The device math (real_delta, Lagrange assignment, spectral modes) is the
// validated dev14 code: the implementation is compiled inside so3lr_pme.cpp.
// No MPI here: the pair style does the allgather.
#include "so3lr/kokkos_physical_long_range.hpp"
#include "so3lr/pme/pme_workspace.hpp"

#include <Kokkos_Core.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace so3lr_pme::distributed {
using View = Kokkos::View<double *>;
using IndexView = Kokkos::View<std::size_t *>;
using Int64View = Kokkos::View<std::int64_t *>;

inline bool environment_switch(const char *name) {
  const char *value = std::getenv(name);
  if (value == nullptr || *value == '\0' || std::string(value) == "0") return false;
  if (std::string(value) == "1") return true;
  throw std::runtime_error(std::string(name) + " must be 0 or 1");
}
// dev_13: on by default. SO3LR_STAGE6_PME_DISTRIBUTED=0 selects the dev14 bridge.
inline bool enabled() {
  static const bool value = [] {
    const char *raw = std::getenv("SO3LR_STAGE6_PME_DISTRIBUTED");
    return raw == nullptr || *raw == '\0' || environment_switch("SO3LR_STAGE6_PME_DISTRIBUTED");
  }();
  return value;
}
// SO3LR_STAGE6_DEV13_FRAME: "host" (default) gathers the frame through pinned
// host memory with the positions posted early; "device" is the dev_12 gather.
inline bool host_frame() {
  static const bool value = [] {
    const char *raw = std::getenv("SO3LR_STAGE6_PME_FRAME");
    if (raw == nullptr || *raw == '\0' || std::string(raw) == "host") return true;
    if (std::string(raw) == "device") return false;
    throw std::runtime_error("SO3LR_STAGE6_PME_FRAME must be host or device");
  }();
  return value;
}
// Validation only: also run the dev14 bridge on the same inputs and compare.
inline bool check_enabled() {
  static const bool value = environment_switch("SO3LR_STAGE6_PME_DISTRIBUTED_CHECK");
  return value;
}

// Same layout as so3lr::PhysicalLongRangeWorkspace (forces are the LR
// workspace's atomic_forces, pair forces its pair_force_vectors).
struct EdgeTargets {
  View atomic_energy, charge_gradient, hirshfeld_gradient, c6_gradient,
      atomic_forces, pair_force_vectors;
};
// Owned rows of the pair style's energy, charge-seed, C6-seed and force arrays.
struct OwnedTargets {
  View energy, charge, c6, forces;
};

struct RealEnergy {
  double electro = 0.0, dispersion = 0.0;  // this rank's pairs
};
struct MeshResult {
  double electro_energy = 0.0, dispersion_energy = 0.0;  // owned rows
  std::array<double, 6> electro_virial{}, dispersion_virial{};  // global
  double electro_ms = 0.0, dispersion_ms = 0.0;  // fenced only when profiling
};

// Adds the real-space electrostatic and dispersion PME deltas of `pairs` LR
// edges. Inputs are the LR node fields after the forward halo exchange.
RealEnergy add_real_delta(const Int64View &atomic_numbers, const View &reference_c6,
                          const View &charges, const View &hirshfeld, const View &c6_ratios,
                          const View &vectors, const IndexView &senders,
                          const IndexView &receivers, std::size_t pairs,
                          const so3lr::PhysicalLongRangeParameters &parameters,
                          const Settings &settings, const EdgeTargets &target);

// Packs owned rows as [x, y, z, q, sqrt(C6_ref C6_ratio)]. Returns the number
// of rows with a nonfinite value or a nonpositive C6.
std::size_t pack_owned(const View &positions, const View &charges, const View &c6_ratios,
                       const Int64View &atomic_numbers, const View &reference_c6,
                       std::size_t nlocal, const View &packet);

// Reciprocal part for the gathered frame of `atoms` rows. This rank's owned
// rows are frame rows first .. first + nlocal - 1, in owned order.
MeshResult add_mesh(const View &frame, std::size_t atoms, std::size_t first,
                    std::size_t nlocal, const Int64View &atomic_numbers,
                    const View &reference_c6, const std::array<double, 3> &lengths,
                    const so3lr::PhysicalLongRangeParameters &parameters,
                    so3lr_pme::workspace::Workspace &workspace, const OwnedTargets &target);
}  // namespace so3lr_pme::distributed
