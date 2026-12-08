#pragma once

#include "so3lr/stage6_fp32/kokkos_block2_attention_input_reverse.hpp"
#include "so3lr/stage6_fp32/kokkos_post_attention_reverse.hpp"

#include <Kokkos_Core.hpp>

#include <cstddef>

namespace so3lr::stage6_fp32 {

// Forward checkpoints remain block-specific.  The overload taking `shared`
// aliases reverse-only scratch while retaining geometry-gradient outputs.
struct CompleteTransformerReverseWorkspace {
  CompleteTransformerReverseWorkspace(std::size_t nodes, std::size_t edges,
                                      const ArchDims &dims = v1_arch_dims(), bool tabulated = false);
  CompleteTransformerReverseWorkspace(
      std::size_t nodes, std::size_t edges,
      const CompleteTransformerReverseWorkspace &shared,
      const ArchDims &dims = v1_arch_dims());
  Block2AttentionInputReverseWorkspace attention;
  PostAttentionBlock0DeviceWorkspace post_forward;
  PostAttentionReverseDeviceWorkspace post_reverse;
};

struct CompleteTransformerReverseBenchmark {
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

class KokkosCompleteTransformerReverseBlock {
 public:
  using FloatView = Kokkos::View<float *>;
  using IndexView = Kokkos::View<std::size_t *>;

  explicit KokkosCompleteTransformerReverseBlock(
      const NativeModel &model, std::size_t block_index);

  void launch_forward_device(
      const FloatView &inv_features, const FloatView &ev_features,
      const FloatView &distances, const FloatView &sh_vectors,
      const IndexView &senders, const IndexView &receivers,
      const CompleteTransformerReverseWorkspace &workspace) const;
  void launch_reverse_device(
      const FloatView &inv_features, const FloatView &ev_features,
      const FloatView &distances, const FloatView &sh_vectors,
      const IndexView &senders, const IndexView &receivers,
      const FloatView &grad_final_inv, const FloatView &grad_final_ev,
      const CompleteTransformerReverseWorkspace &workspace) const;
  void launch_radial_reverse_device(
      const FloatView &distances, const FloatView &grad_basis,
      const FloatView &grad_cutoff,
      const CompleteTransformerReverseWorkspace &workspace,
      const FloatView &output) const {
    attention_.launch_radial_reverse_device(distances, grad_basis, grad_cutoff,
                                            workspace.attention, output);
  }
  CompleteTransformerReverseBenchmark benchmark(
      std::size_t nodes, std::size_t edges,
      std::size_t repetitions) const;

  const FloatView &final_inv(
      const CompleteTransformerReverseWorkspace &workspace) const {
    return workspace.post_forward.final_inv;
  }
  const FloatView &final_ev(
      const CompleteTransformerReverseWorkspace &workspace) const {
    return workspace.post_forward.final_ev;
  }
  const FloatView &grad_inv(
      const CompleteTransformerReverseWorkspace &workspace) const {
    return workspace.attention.grad_inv_features;
  }
  const FloatView &grad_ev(
      const CompleteTransformerReverseWorkspace &workspace) const {
    return workspace.attention.grad_ev_features;
  }
  const FloatView &grad_distances(
      const CompleteTransformerReverseWorkspace &workspace) const {
    return workspace.attention.grad_distances;
  }
  const FloatView &grad_sh(
      const CompleteTransformerReverseWorkspace &workspace) const {
    return workspace.attention.attention_reverse.grad_sh;
  }

  std::size_t block_index() const { return block_index_; }
  bool checkpoint_contract_verified() const {
    return checkpoint_contract_verified_;
  }
  bool shared_kokkos_stream() const { return shared_kokkos_stream_; }
  std::size_t persistent_device_bytes() const {
    return persistent_device_bytes_;
  }

 private:
  KokkosBlock2AttentionInputReverse attention_;
  KokkosPostAttentionReverseBlock post_;
  std::size_t block_index_ = 0;
  std::size_t persistent_device_bytes_ = 0;
  bool checkpoint_contract_verified_ = false;
  bool shared_kokkos_stream_ = false;
};

}  // namespace so3lr::stage6_fp32
