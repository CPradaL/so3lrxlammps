#pragma once

#include "so3lr/stage6_fp32/radial_table.hpp"
#include "so3lr/stage6_fp32/tiled_attention.hpp"

#include "so3lr/native_model.hpp"
#include "so3lr/stage6_fp32/descriptor_floor.hpp"

#include <Kokkos_Core.hpp>
#include <cublas_v2.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace so3lr::stage6_fp32 {

struct IntegratedBlock0Results {
  std::vector<float> embedding;
  std::vector<float> radial_basis;
  std::vector<float> cutoff;
  std::vector<float> invariant_update;
  std::vector<float> equivariant_update;
};

struct IntegratedBlock0Benchmark {
  std::size_t nodes = 0;
  std::size_t edges = 0;
  std::size_t repetitions = 0;
  std::size_t persistent_device_bytes = 0;
  std::size_t workspace_bytes = 0;
  std::size_t host_boundary_bytes_per_iteration = 0;
  float input_milliseconds = 0.0f;
  float filter_milliseconds = 0.0f;
  float qkv_milliseconds = 0.0f;
  float attention_milliseconds = 0.0f;
  float phase_sum_milliseconds = 0.0f;
  float pipeline_milliseconds = 0.0f;
  float edges_per_second = 0.0f;
  float checksum = 0.0f;
};

struct IntegratedFilterParameters {
  Kokkos::View<float *> rbf_weight_0, rbf_bias_0, rbf_weight_1, rbf_bias_1;
  Kokkos::View<float *> ev_weight_0, ev_bias_0, ev_weight_1, ev_bias_1;
};

struct IntegratedBlock0DeviceWorkspace {
  using FloatView = Kokkos::View<float *>;

  IntegratedBlock0DeviceWorkspace(std::size_t nodes, std::size_t edges,
                                  const ArchDims &dims = v1_arch_dims(),
                                  bool tabulated = false);
  // dev12: geometry is refreshed by block zero on every force callback.
  const bool tabulated_radial;
  mutable tiled::Scratch tiled_attention;
  bool zero_ev_input = false;
  mutable std::size_t zero_ev_forward_calls = 0;
  bool reuse_geometry = false;
  mutable std::size_t geometry_computes = 0, geometry_reuses = 0;
  FloatView embedding, cutoff, radial_basis, edge_ev_invariants;
  // Atomic species supplied by the owning stack; physical distances stay separate.
  mutable Kokkos::View<std::int64_t*> descriptor_atomic_numbers;
  mutable FloatView descriptor_distances, descriptor_derivatives;
  FloatView rbf_hidden, ev_hidden, filter_inv, filter_ev;
  std::array<FloatView, 5> qkv;
  FloatView invariant_update, equivariant_update;
  // 1/rms of each (node, head) row of q_inv, k_inv, q_ev, k_ev, kept for the
  // QK-normalisation adjoint. Written only when the model enables qk_norm.
  FloatView qk_inverse_rms;
};

class KokkosIntegratedBlock0 {
 public:
  explicit KokkosIntegratedBlock0(const NativeModel &model,
                                  std::size_t block_index = 0);
  ~KokkosIntegratedBlock0();
  KokkosIntegratedBlock0(const KokkosIntegratedBlock0 &) = delete;
  KokkosIntegratedBlock0 &operator=(const KokkosIntegratedBlock0 &) = delete;

  IntegratedBlock0Results evaluate(
      const std::vector<std::int64_t> &atomic_numbers,
      const std::vector<float> &distances,
      const std::vector<float> &ev_invariants,
      const std::vector<float> &sh_vectors,
      const std::vector<std::size_t> &senders,
      const std::vector<std::size_t> &receivers) const;
  IntegratedBlock0Benchmark benchmark(std::size_t nodes, std::size_t edges,
                                      std::size_t repetitions) const;
  void launch_device(
      const Kokkos::View<std::int64_t *> &atomic_numbers,
      const Kokkos::View<float *> &distances,
      const Kokkos::View<float *> &ev_invariants,
      const Kokkos::View<float *> &sh_vectors,
      const Kokkos::View<std::size_t *> &senders,
      const Kokkos::View<std::size_t *> &receivers,
      const IntegratedBlock0DeviceWorkspace &workspace) const;
  void launch_features_device(
      const Kokkos::View<float *> &inv_features,
      const Kokkos::View<float *> &ev_features,
      const Kokkos::View<float *> &distances,
      const Kokkos::View<float *> &sh_vectors,
      const Kokkos::View<std::size_t *> &senders,
      const Kokkos::View<std::size_t *> &receivers,
      const IntegratedBlock0DeviceWorkspace &workspace) const;

  std::size_t persistent_device_bytes() const {
    return persistent_device_bytes_;
  }
  bool shared_kokkos_stream() const { return shared_kokkos_stream_; }
  std::size_t block_index() const { return block_index_; }

  void launch_tabulated_radial_reverse(
      const radial::View &distances, const IntegratedBlock0DeviceWorkspace &workspace,
      const radial::View &grad_inv, const radial::View &grad_ev,
      const radial::View &grad_cutoff, const radial::View &grad_distance) const;

  bool qk_norm() const { return qk_norm_; }
  const ArchDims &dims() const { return dims_; }

 private:
  ArchDims dims_;
  bool qk_norm_ = false;
  bool tiled_forward_attention_ = false;
  bool tiled_reverse_only_ = false;
  mutable bool attention_mode_reported_ = false;
  mutable std::size_t tiled_forward_calls_ = 0;
  using FloatView = Kokkos::View<float *>;
  using Int64View = Kokkos::View<std::int64_t *>;
  using IndexView = Kokkos::View<std::size_t *>;

  FloatView embedding_weight_, bernstein_b_, attention_cg_rep_;
  Int64View bernstein_k_, bernstein_k_reverse_;
  IntegratedFilterParameters filter_inv_, filter_ev_;
  radial::Table radial_inv_, radial_ev_;
  FloatView zero_ev_response_inv_, zero_ev_response_ev_;
  std::array<FloatView, 5> qkv_weights_;
  IndexView degree_repeats_, degree_offsets_;
  cublasHandle_t handle_ = nullptr;
  float gamma_ = 0.0f;
  float cutoff_radius_ = 0.0f;
  float attention_norm_inv_ = 0.0f;
  float attention_norm_ev_ = 0.0f;
  std::size_t persistent_device_bytes_ = 0;
  std::size_t block_index_ = 0;
  bool shared_kokkos_stream_ = false;
  DescriptorFloorPolicy descriptor_floor_;
};

}  // namespace so3lr::stage6_fp32
