#pragma once

#include "so3lr/native_model.hpp"

#include <Kokkos_Core.hpp>
#include <cublas_v2.h>

#include <cstddef>
#include <vector>

namespace so3lr::stage6_fp32 {

struct PostAttentionBlock0Results {
  std::vector<float> attention_residual_inv;
  std::vector<float> attention_residual_ev;
  std::vector<float> layer_norm_1;
  std::vector<float> post_mlp_inv;
  std::vector<float> interaction_ev_invariants;
  std::vector<float> interaction_transformed;
  std::vector<float> pre_layer_norm_2_inv;
  std::vector<float> final_inv;
  std::vector<float> final_ev;
};

struct PostAttentionBlock0Benchmark {
  std::size_t nodes = 0;
  std::size_t repetitions = 0;
  std::size_t persistent_device_bytes = 0;
  std::size_t workspace_bytes = 0;
  std::size_t host_boundary_bytes_per_iteration = 0;
  float residual_norm1_milliseconds = 0.0f;
  float residual_mlp1_milliseconds = 0.0f;
  float interaction_milliseconds = 0.0f;
  float residual_norm2_milliseconds = 0.0f;
  float phase_sum_milliseconds = 0.0f;
  float pipeline_milliseconds = 0.0f;
  float nodes_per_second = 0.0f;
  float checksum = 0.0f;
};

struct PostAttentionBlock0DeviceWorkspace {
  using FloatView = Kokkos::View<float *>;

  explicit PostAttentionBlock0DeviceWorkspace(
      std::size_t nodes, const ArchDims &dims = v1_arch_dims());
  PostAttentionBlock0DeviceWorkspace(std::size_t nodes, std::size_t inv_width,
                                     std::size_t ev_width,
                                     std::size_t degree_count);
  FloatView attention_residual_inv, attention_residual_ev, layer_norm_1;
  FloatView mlp_activation, mlp_hidden, mlp_output, post_mlp_inv;
  FloatView interaction_ev_invariants, interaction_concatenated;
  FloatView interaction_transformed, pre_layer_norm_2_inv;
  FloatView final_inv, final_ev;
};

class KokkosPostAttentionBlock0 {
 public:
  explicit KokkosPostAttentionBlock0(const NativeModel &model,
                                     std::size_t block_index = 0);
  ~KokkosPostAttentionBlock0();
  KokkosPostAttentionBlock0(const KokkosPostAttentionBlock0 &) = delete;
  KokkosPostAttentionBlock0 &operator=(const KokkosPostAttentionBlock0 &) = delete;

  PostAttentionBlock0Results evaluate(
      const std::vector<float> &inv_features,
      const std::vector<float> &ev_features,
      const std::vector<float> &d_attention_inv,
      const std::vector<float> &d_attention_ev,
      std::size_t nodes) const;
  PostAttentionBlock0Benchmark benchmark(std::size_t nodes,
                                         std::size_t repetitions) const;
  void launch_device(
      const Kokkos::View<float *> &inv_features,
      const Kokkos::View<float *> &ev_features,
      const Kokkos::View<float *> &d_attention_inv,
      const Kokkos::View<float *> &d_attention_ev,
      const PostAttentionBlock0DeviceWorkspace &workspace) const;

  bool checkpoint_contract_verified() const {
    return checkpoint_contract_verified_;
  }
  bool shared_kokkos_stream() const { return shared_kokkos_stream_; }
  std::size_t block_index() const { return block_index_; }
  std::size_t persistent_device_bytes() const {
    return persistent_device_bytes_;
  }

  NormMode norm_1_mode() const { return norm_1_mode_; }
  NormMode norm_2_mode() const { return norm_2_mode_; }
  float layer_norm_epsilon() const { return layer_norm_epsilon_; }
  const ArchDims &dims() const { return dims_; }

 private:
  using FloatView = Kokkos::View<float *>;
  using IndexView = Kokkos::View<std::size_t *>;

  ArchDims dims_;
  FloatView layer_norm_1_weight_, layer_norm_1_bias_;
  FloatView mlp_1_weight_1_, mlp_1_bias_1_;
  FloatView mlp_1_weight_2_, mlp_1_bias_2_;
  FloatView interaction_weight_, interaction_bias_;
  FloatView interaction_cg_rep_;
  IndexView degree_repeats_, degree_offsets_;
  FloatView layer_norm_2_weight_, layer_norm_2_bias_;
  cublasHandle_t handle_ = nullptr;
  float layer_norm_epsilon_ = 1.0e-6f;
  NormMode norm_1_mode_ = NormMode::LayerAffine;
  NormMode norm_2_mode_ = NormMode::LayerAffine;
  std::size_t persistent_device_bytes_ = 0;
  std::size_t block_index_ = 0;
  bool checkpoint_contract_verified_ = false;
  bool shared_kokkos_stream_ = false;
};

}  // namespace so3lr::stage6_fp32
