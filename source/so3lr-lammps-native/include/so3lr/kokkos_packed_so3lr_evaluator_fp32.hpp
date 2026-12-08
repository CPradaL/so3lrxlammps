#pragma once
// dev_34_turbo: the packed (turbo) evaluator on the stage-6 FP32 engine of
// so3lr/tauri. Same contract and interface as KokkosPackedSo3lrEvaluator:
// all nodes owned, per-image charge correction and its adjoint, ZBL and the
// physical long range (electrostatics + dispersion over the direct LR pairs)
// in FP64; the learned interaction blocks run on the FP32 engine (FP32
// distances / spherical harmonics, tiled attention, radial table, fused GEMMs,
// as configured for so3lr/tauri). Heads, charges and Hirshfeld ratios stay FP64.

#include "so3lr/kokkos_image_segments.hpp"
#include "so3lr/kokkos_physical_long_range.hpp"
#include "so3lr/kokkos_physical_long_range_model.hpp"
#include "so3lr/kokkos_physical_zbl.hpp"
#include "so3lr/so3lr_repulsion_setup.hpp"
#include "so3lr/stage6_fp32/kokkos_local_cartesian_forces.hpp"

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <cstdint>

namespace so3lr {

struct PackedSo3lrWorkspaceFP32 {
  using DoubleView = Kokkos::View<double *>;
  using IndexView = Kokkos::View<std::size_t *>;

  PackedSo3lrWorkspaceFP32(std::size_t nodes, std::size_t sr_edges, std::size_t lr_pairs,
                           std::size_t images, const So3lrArchitecture &arch);

  stage6_fp32::LocalCartesianForcesWorkspace forces;
  PhysicalZblWorkspace zbl;
  PhysicalLongRangeWorkspace long_range;
  ImageSegmentWorkspace segments;
  IndexView owned_mask;
  DoubleView energy_seeds;
  DoubleView atomic_energies, atomic_forces, image_energies;
};

class KokkosPackedSo3lrEvaluatorFP32 {
 public:
  using DoubleView = Kokkos::View<double *>;
  using Int64View = Kokkos::View<std::int64_t *>;
  using IndexView = Kokkos::View<std::size_t *>;
  using Workspace = PackedSo3lrWorkspaceFP32;

  explicit KokkosPackedSo3lrEvaluatorFP32(const NativeModel &model);

  void launch_device(const Int64View &atomic_numbers, const DoubleView &sr_edge_vectors,
                     const IndexView &sr_senders, const IndexView &sr_receivers,
                     const DoubleView &lr_pair_vectors, const IndexView &lr_senders,
                     const IndexView &lr_receivers, const Int64View &image_ids,
                     const DoubleView &total_charges, const PackedSo3lrWorkspaceFP32 &workspace) const;

  const So3lrArchitecture &arch() const { return arch_; }
  const DoubleView &atomic_energies(const PackedSo3lrWorkspaceFP32 &w) const { return w.atomic_energies; }
  const DoubleView &atomic_forces(const PackedSo3lrWorkspaceFP32 &w) const { return w.atomic_forces; }
  const DoubleView &partial_charges(const PackedSo3lrWorkspaceFP32 &w) const {
    return w.forces.reverse.heads.partial_charges;
  }
  const DoubleView &hirshfeld_ratios(const PackedSo3lrWorkspaceFP32 &w) const {
    return w.forces.reverse.heads.hirshfeld_ratios;
  }
  bool has_c6_head() const { return forces_.reverse().has_c6_head(); }
  const DoubleView &image_energies(const PackedSo3lrWorkspaceFP32 &w) const { return w.image_energies; }
  bool contract_verified() const { return contract_verified_; }

 private:
  So3lrArchitecture arch_;
  stage6_fp32::KokkosLocalCartesianForces forces_;
  KokkosPhysicalLongRangeModel long_range_;
  So3lrRepulsion repulsion_;
  bool contract_verified_ = false;
};

}  // namespace so3lr
