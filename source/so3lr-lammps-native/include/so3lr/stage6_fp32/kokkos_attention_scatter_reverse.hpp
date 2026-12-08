#pragma once

#include "so3lr/native_model.hpp"
#include "so3lr/stage6_fp32/tiled_attention.hpp"

#include <Kokkos_Core.hpp>

#include <array>
#include <cstddef>

namespace so3lr::stage6_fp32 {

struct AttentionScatterReverseDeviceWorkspace {
  using FloatView = Kokkos::View<float *>;

  AttentionScatterReverseDeviceWorkspace(
      std::size_t nodes, std::size_t edges,
      const ArchDims &dims = v1_arch_dims());
  AttentionScatterReverseDeviceWorkspace(std::size_t nodes, std::size_t edges,
                                         std::size_t feature_width,
                                         std::size_t equivariant_width,
                                         std::size_t heads);
  AttentionScatterReverseDeviceWorkspace(
      std::size_t nodes, std::size_t edges,
      const AttentionScatterReverseDeviceWorkspace &shared);
  FloatView invariant_update, equivariant_update;
  std::array<FloatView, 5> grad_qkv;
  FloatView grad_filter_inv, grad_filter_ev;
  FloatView grad_sh, grad_cutoff, grad_cutoff_heads;
};

struct AttentionScatterReverseBenchmark {
  std::size_t block_index = 0;
  std::size_t nodes = 0;
  std::size_t edges = 0;
  std::size_t repetitions = 0;
  std::size_t persistent_device_bytes = 0;
  std::size_t workspace_bytes = 0;
  std::size_t host_boundary_bytes_per_iteration = 0;
  float reverse_milliseconds = 0.0f;
  float forward_reverse_milliseconds = 0.0f;
  float edges_per_second = 0.0f;
  float checksum = 0.0f;
};

class KokkosAttentionScatterReverse {
 public:
  using FloatView = Kokkos::View<float *>;
  using IndexView = Kokkos::View<std::size_t *>;

  explicit KokkosAttentionScatterReverse(const NativeModel &model,
                                          std::size_t block_index = 2);

  void launch_forward_device(
      const std::array<FloatView, 5> &qkv,
      const FloatView &filter_inv, const FloatView &filter_ev,
      const FloatView &sh, const FloatView &cutoff,
      const IndexView &senders, const IndexView &receivers,
      const AttentionScatterReverseDeviceWorkspace &workspace) const;
  void launch_reverse_device(
      const std::array<FloatView, 5> &qkv,
      const FloatView &filter_inv, const FloatView &filter_ev,
      const FloatView &sh, const FloatView &cutoff,
      const IndexView &senders, const IndexView &receivers,
      const FloatView &grad_invariant_update,
      const FloatView &grad_equivariant_update,
      const AttentionScatterReverseDeviceWorkspace &workspace,
      tiled::Scratch *scratch = nullptr, bool profile_last = false) const;
  AttentionScatterReverseBenchmark benchmark(std::size_t nodes,
                                               std::size_t edges,
                                               std::size_t repetitions) const;

  std::size_t block_index() const { return block_index_; }
  float attention_norm_inv() const { return attention_norm_inv_; }
  float attention_norm_ev() const { return attention_norm_ev_; }
  bool checkpoint_contract_verified() const {
    return checkpoint_contract_verified_;
  }
  std::size_t persistent_device_bytes() const {
    return persistent_device_bytes_;
  }

 private:
  ArchDims dims_;
  IndexView degree_repeats_, degree_offsets_;
  float attention_norm_inv_ = 0.0f;
  float attention_norm_ev_ = 0.0f;
  std::size_t block_index_ = 0;
  std::size_t persistent_device_bytes_ = 0;
  bool checkpoint_contract_verified_ = false;
  mutable std::size_t tiled_reverse_calls_ = 0;
};

}  // namespace so3lr::stage6_fp32
