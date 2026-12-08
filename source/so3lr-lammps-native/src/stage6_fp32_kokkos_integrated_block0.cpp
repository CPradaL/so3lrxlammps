#include "so3lr/stage6_fp32/kokkos_integrated_block0.hpp"
#include "so3lr/stage6_fp32/dev21_qk_norm.hpp"
#include "so3lr/stage6_fp32/dev22_gemm.hpp"

#include <Kokkos_Timer.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

namespace so3lr::stage6_fp32 {
namespace {

using FloatView = Kokkos::View<float *>;
using Int64View = Kokkos::View<std::int64_t *>;
using IndexView = Kokkos::View<std::size_t *>;

// Every released SO3LR model uses 32-channel attention heads (the capability
// table enforces it). Keeping it a compile-time constant lets the per-head
// channel loops unroll; the head count and every other width come from the
// architecture descriptor at run time.
constexpr std::size_t head_width = 32;

void check_cublas(cublasStatus_t status, const char *operation) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string("cuBLAS failure in ") + operation +
                             ": status=" +
                             std::to_string(static_cast<int>(status)));
}

int checked_int(std::size_t value, const char *name) {
  if (value > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::runtime_error(std::string("cuBLAS dimension exceeds int: ") +
                             name);
  return static_cast<int>(value);
}

template <class View, class Reader>
void fill_view(const View &device, std::size_t count, Reader reader) {
  auto host = Kokkos::create_mirror_view(device);
  for (std::size_t i = 0; i < count; ++i) host(i) = reader(i);
  Kokkos::deep_copy(device, host);
}

std::vector<float> copy_host(const FloatView &device) {
  const auto host =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), device);
  std::vector<float> result(device.extent(0));
  for (std::size_t i = 0; i < result.size(); ++i) result[i] = host(i);
  return result;
}

void require_tensor(const TensorRecord &tensor,
                    const std::vector<std::size_t> &shape,
                    const std::string &dtype = "float64") {
  if (tensor.dtype != dtype || tensor.shape != shape)
    throw std::runtime_error("SO3LR integrated tensor contract mismatch: " +
                             tensor.state_key);
}

FloatView load_double(const NativeModel &model, const std::string &key,
                       const std::vector<std::size_t> &shape) {
  const auto &tensor = model.tensor(key);
  require_tensor(tensor, shape);
  std::size_t count = 1;
  for (const auto extent : shape) count *= extent;
  FloatView result(key + "_integrated", count);
  fill_view(result, count,
            [&](std::size_t i) { return model.float64(tensor, i); });
  return result;
}

IntegratedFilterParameters load_filter(const NativeModel &model,
                                       const std::string &prefix,
                                       const ArchDims &dims) {
  const std::size_t f = dims.invariant_width;
  const std::size_t r = dims.rbf_width;
  const std::size_t h = dims.ev_filter_hidden;
  const std::size_t degrees = dims.ev_heads;
  IntegratedFilterParameters result;
  result.rbf_weight_0 =
      load_double(model, prefix + ".mlp_rbf.0.weight", {f, r});
  result.rbf_bias_0 =
      load_double(model, prefix + ".mlp_rbf.0.bias", {f});
  result.rbf_weight_1 = load_double(
      model, prefix + ".mlp_rbf.mlp_rbf_layer_1.0.weight", {f, f});
  result.rbf_bias_1 = load_double(
      model, prefix + ".mlp_rbf.mlp_rbf_layer_1.0.bias", {f});
  result.ev_weight_0 =
      load_double(model, prefix + ".mlp_ev.0.weight", {h, degrees});
  result.ev_bias_0 = load_double(model, prefix + ".mlp_ev.0.bias", {h});
  result.ev_weight_1 = load_double(
      model, prefix + ".mlp_ev.mlp_ev_layer_1.0.weight", {f, h});
  result.ev_bias_1 = load_double(
      model, prefix + ".mlp_ev.mlp_ev_layer_1.0.bias", {f});
  return result;
}

std::string transformer_prefix(const NativeModel &model,
                               std::size_t block_index) {
  const auto blocks = static_cast<std::size_t>(
      model.architecture_number("interaction_blocks"));
  if (block_index >= blocks)
    throw std::runtime_error("SO3LR transformer block index out of range");
  return "model.euclidean_transformers." + std::to_string(block_index);
}

float attention_normalization(const NativeModel &model,
                               std::size_t block_index) {
  // Resolved once by the architecture descriptor. Previously this walked the
  // manifest's PyTorch module tree, which a flax-exported model does not have.
  (void)block_index;
  return model.arch().attention_norm_value;
}

void launch_inputs(const Int64View &atomic_numbers,
                   const FloatView &distances, const FloatView &embedding,
                   const FloatView &cutoff, const FloatView &rbf,
                   const FloatView &weight, const FloatView &b,
                   const Int64View &k, const Int64View &k_reverse,
                   float gamma, float rmax, const ArchDims &dims,
                   const FloatView &descriptor_distances = FloatView()) {
  const std::size_t feature_width = dims.invariant_width;
  const std::size_t rbf_width = dims.rbf_width;
  const std::size_t atoms = atomic_numbers.extent(0);
  const std::size_t edges = distances.extent(0);
  const bool mapped = descriptor_distances.extent(0) != 0;
  if(mapped && descriptor_distances.extent(0)!=edges)
    throw std::runtime_error("descriptor/physical distance shape mismatch");
  Kokkos::parallel_for(
      "so3lr_integrated_embedding",
      Kokkos::RangePolicy<>(0, atoms * feature_width),
      KOKKOS_LAMBDA(const std::size_t flat) {
        const std::int64_t z = atomic_numbers(flat / feature_width);
        const std::size_t channel = flat % feature_width;
        embedding(flat) =
            (z > 0 && z <= 118)
                ? weight(channel * 118 + static_cast<std::size_t>(z - 1))
                : 0.0f;
      });
  Kokkos::parallel_for(
      "so3lr_integrated_cutoff_rbf",
      Kokkos::RangePolicy<>(0, edges * rbf_width),
      KOKKOS_LAMBDA(const std::size_t flat) {
        const std::size_t edge = flat / rbf_width;
        const std::size_t channel = flat % rbf_width;
        const float distance = distances(edge);
        if (channel == 0) cutoff(edge) = radial::physical_cutoff(distance, rmax);
        const float descriptor_r = mapped ? descriptor_distances(edge) : distance;
        float x = Kokkos::exp(-gamma * descriptor_r);
        if (x < 1.0e-6f) x = 1.0e-6f;
        if (x > 1.0f - 1.0e-6f) x = 1.0f - 1.0e-6f;
        const float log_poly =
            b(channel) + static_cast<float>(k(channel)) * Kokkos::log(x) +
            static_cast<float>(k_reverse(channel)) * Kokkos::log(1.0f - x);
        rbf(flat) = Kokkos::exp(log_poly);
      });
}

void launch_edge_ev_invariants(
    const FloatView &ev_features, const IndexView &senders,
    const IndexView &receivers, const FloatView &cg_rep,
    const IndexView &degree_repeats, const IndexView &degree_offsets,
    std::size_t edges, const FloatView &edge_ev_invariants,
    const ArchDims &dims) {
  const std::size_t heads = dims.ev_heads;
  const std::size_t equivariant_width = dims.equivariant_width;
  Kokkos::parallel_for(
      "so3lr_edge_l0_contraction",
      Kokkos::RangePolicy<>(0, edges * heads),
      KOKKOS_LAMBDA(const std::size_t flat) {
        const std::size_t edge = flat / heads;
        const std::size_t degree = flat % heads;
        const std::size_t sender = senders(edge);
        const std::size_t receiver = receivers(edge);
        float value = 0.0f;
        for (std::size_t local = 0; local < degree_repeats(degree); ++local) {
          const std::size_t channel = degree_offsets(degree) + local;
          const float difference =
              ev_features(sender * equivariant_width + channel) -
              ev_features(receiver * equivariant_width + channel);
          value += difference * difference * cg_rep(channel);
        }
        edge_ev_invariants(flat) = value;
      });
}

void linear(cublasHandle_t handle, const FloatView &input,
            std::size_t rows, std::size_t input_width,
            std::size_t output_width, const FloatView &weight,
            const FloatView &output, float beta) {
  const int m = checked_int(output_width, "output_width");
  const int n = checked_int(rows, "rows");
  const int k = checked_int(input_width, "input_width");
  constexpr float alpha = 1.0f;
  check_cublas(
      cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha,
                  weight.data(), k, input.data(), k, &beta, output.data(), m),
      "cublasSgemm(filter)");
}

FloatView prepare_zero_ev_response(cublasHandle_t handle,
    const IntegratedFilterParameters &parameters, const ArchDims &dims) {
  const auto hidden_width = dims.ev_filter_hidden;
  const auto width = dims.invariant_width;
  FloatView hidden("dev13_constant_ev_hidden", hidden_width);
  FloatView response("dev13_constant_ev_response", width);
  const auto first_bias = parameters.ev_bias_0;
  Kokkos::parallel_for("dev13_constant_ev_silu",
      Kokkos::RangePolicy<>(0, hidden_width),
      KOKKOS_LAMBDA(const std::size_t channel) {
        const float b = first_bias(channel);
        hidden(channel) = b / (1.0f + Kokkos::exp(-b));
      });
  linear(handle, hidden, 1, hidden_width, width,
         parameters.ev_weight_1, response, 0.0f);
  Kokkos::fence();  // hidden must outlive the asynchronous GEMM.
  return response;
}

void bias_silu(const FloatView &values, const FloatView &bias,
               std::size_t rows, std::size_t width, const char *label) {
  Kokkos::parallel_for(
      label, Kokkos::RangePolicy<>(0, rows * width),
      KOKKOS_LAMBDA(const std::size_t flat) {
        const float value = values(flat) + bias(flat % width);
        values(flat) = value / (1.0f + Kokkos::exp(-value));
      });
}

void bias_add(const FloatView &values, const FloatView &bias,
              std::size_t rows, std::size_t width, const char *label) {
  Kokkos::parallel_for(
      label, Kokkos::RangePolicy<>(0, rows * width),
      KOKKOS_LAMBDA(const std::size_t flat) {
        values(flat) += bias(flat % width);
      });
}

void launch_filter(cublasHandle_t handle,
                   const IntegratedFilterParameters &parameters,
                   const FloatView &rbf, const FloatView &ev,
                   std::size_t edges, const FloatView &rbf_hidden,
                   const FloatView &ev_hidden, const FloatView &output,
                   bool invariant, const ArchDims &dims,
                   const FloatView &zero_ev_response = FloatView(),
                   bool radial_ready = false, bool bias_folded = false,
                   bool fused_hidden = false) {
  const std::size_t f = dims.invariant_width;
  const std::size_t r = dims.rbf_width;
  const std::size_t h = dims.ev_filter_hidden;
  const std::size_t degrees = dims.ev_heads;
  if (!radial_ready) {
    linear(handle, rbf, edges, r, f, parameters.rbf_weight_0, rbf_hidden,
           0.0f);
    bias_silu(rbf_hidden, parameters.rbf_bias_0, edges, f,
              invariant ? "so3lr_pipe_inv_rbf_silu"
                        : "so3lr_pipe_ev_rbf_silu");
    linear(handle, rbf_hidden, edges, f, f, parameters.rbf_weight_1,
           output, 0.0f);
    bias_add(output, parameters.rbf_bias_1, edges, f,
             invariant ? "so3lr_pipe_inv_rbf_bias"
                       : "so3lr_pipe_ev_rbf_bias");
  }
  if (zero_ev_response.extent(0) != 0) {
    if (zero_ev_response.extent(0) != f)
      throw std::runtime_error("dev13 constant filter width mismatch");
    // dev_22: the radial table already added the response and the bias.
    if (bias_folded) return;
    const auto final_bias = parameters.ev_bias_1;
    Kokkos::parallel_for("dev13_add_zero_ev_filter_response",
        Kokkos::RangePolicy<>(0, edges * f),
        KOKKOS_LAMBDA(const std::size_t flat) {
          // Preserve both biases. Retain the original final addition order.
          const auto channel = flat % f;
          output(flat) += zero_ev_response(channel);
          output(flat) += final_bias(channel);
        });
    return;
  }
  if (fused_hidden) {
    // dev_22: hidden layer (k = degrees products, bias, SiLU) in one kernel.
    dev22::hidden_forward(ev, edges, degrees, h, parameters.ev_weight_0,
                          parameters.ev_bias_0, ev_hidden);
  } else {
    linear(handle, ev, edges, degrees, h, parameters.ev_weight_0, ev_hidden,
           0.0f);
    bias_silu(ev_hidden, parameters.ev_bias_0, edges, h,
              invariant ? "so3lr_pipe_inv_ev_silu" : "so3lr_pipe_ev_ev_silu");
  }
  linear(handle, ev_hidden, edges, h, f, parameters.ev_weight_1, output,
         1.0f);
  if (!bias_folded)
    bias_add(output, parameters.ev_bias_1, edges, f,
             invariant ? "so3lr_pipe_inv_ev_bias" : "so3lr_pipe_ev_ev_bias");
}

void project(cublasHandle_t handle, const FloatView &features,
             std::size_t nodes, const FloatView &weight,
             const FloatView &output, std::size_t heads,
             std::size_t feature_width, bool batched = false) {
  const int m = checked_int(head_width, "head_width");
  const int n = checked_int(nodes, "nodes");
  const int stride = checked_int(feature_width, "feature_width");
  constexpr float alpha = 1.0f;
  constexpr float beta = 0.0f;
  if (batched) {
    // dev_22: all heads of this projection in one strided-batched GEMM.
    dev22::batched_heads(handle, CUBLAS_OP_N, m, n, stride, weight.data(), features.data(),
                         output.data(), beta, checked_int(heads, "heads"),
                         "cublasSgemmStridedBatched(Q/K/V)");
    return;
  }
  for (std::size_t head = 0; head < heads; ++head) {
    check_cublas(
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, m, &alpha,
                    weight.data() + head * head_width * head_width, m,
                    features.data() + head * head_width, stride, &beta,
                    output.data() + head * head_width, stride),
        "cublasSgemm(Q/K/V)");
  }
}

void launch_qkv(cublasHandle_t handle, const FloatView &embedding,
                std::size_t nodes,
                const std::array<FloatView, 5> &weights,
                const std::array<FloatView, 5> &outputs,
                const ArchDims &dims, bool batched = false) {
  // {q_inv, k_inv, v_inv} split into H1 heads, {q_ev, k_ev} into H2 = one
  // head per degree slot.
  for (std::size_t i = 0; i < weights.size(); ++i)
    project(handle, embedding, nodes, weights[i], outputs[i],
            i < 3 ? dims.inv_heads : dims.ev_heads, dims.invariant_width, batched);
}

// Optional qk_norm: functional_rms_norm over the last axis of q1, k1, q2, k2,
// i.e. per (node, head) over the head channels. The reference applies it after
// gathering to edges; a per-row normalisation commutes with a gather, so doing
// it on the node-level projections is exact and leaves the fused attention
// kernel untouched. Normalises in place and records 1/rms for the adjoint.
// Normalise each (node, head) row of one projection in place and record 1/rms
// in column `slot` of inverse_rms (layout: row * 4 + slot).
void qk_rms_norm_one(const FloatView &target, std::size_t nodes,
                     std::size_t slot, const FloatView &inverse_rms,
                     std::size_t heads) {
  Kokkos::parallel_for(
      "so3lr_qk_rms_norm", Kokkos::RangePolicy<>(0, nodes * heads),
      KOKKOS_LAMBDA(const std::size_t row) {
        const std::size_t offset = row * head_width;
        float mean_square = 0.0f;
        for (std::size_t channel = 0; channel < head_width; ++channel) {
          const float value = target(offset + channel);
          mean_square += value * value;
        }
        mean_square /= static_cast<float>(head_width);
        const float r = 1.0f / Kokkos::sqrt(mean_square + 1.0e-6f);
        for (std::size_t channel = 0; channel < head_width; ++channel)
          target(offset + channel) *= r;
        inverse_rms(row * 4 + slot) = r;
      });
}

// Optional qk_norm: functional_rms_norm over the last axis of q1, k1, q2, k2,
// i.e. per (node, head) over the head channels. The reference applies it after
// gathering to edges; a per-row normalisation commutes with a gather, so doing
// it on the node-level projections is exact and leaves the fused attention
// kernel untouched. qkv = {q_inv, k_inv, v_inv, q_ev, k_ev}; v is not touched.
void launch_qk_rms_norm(const std::array<FloatView, 5> &qkv, std::size_t nodes,
                        const FloatView &inverse_rms, const ArchDims &dims) {
  // The attention kernels require H1 == H2, so one row stride serves all four.
  const std::size_t heads = dims.inv_heads;
  const std::array<FloatView, 4> targets{qkv[0], qkv[1], qkv[3], qkv[4]};
  const auto legacy = [&](const std::array<FloatView, 4> &views, const FloatView &rms) {
    qk_rms_norm_one(views[0], nodes, 0, rms, heads);
    qk_rms_norm_one(views[1], nodes, 1, rms, heads);
    qk_rms_norm_one(views[2], nodes, 2, rms, heads);
    qk_rms_norm_one(views[3], nodes, 3, rms, heads);
  };
  // SO3LR_STAGE6_DEV21: one fused warp-per-row launch for all four.
  const std::size_t rows = nodes * heads;
  const bool fused = dev21::fused_enabled() &&
                     dims.invariant_width == heads * dev21::row_width &&
                     dev21::usable(targets, rows, inverse_rms);
  dev21::report_mode(fused);
  if (!fused) {
    legacy(targets, inverse_rms);
    return;
  }
  if (dev21::check_enabled()) {
    const auto reference = dev21::copies(targets, rows);
    const FloatView reference_rms("so3lr_dev21_check_rms", inverse_rms.extent(0));
    legacy(reference, reference_rms);
    dev21::forward(targets, rows, inverse_rms);
    dev21::compare("forward", targets, reference, rows, inverse_rms, reference_rms);
    return;
  }
  dev21::forward(targets, rows, inverse_rms);
}

template <bool SaveScores = false>
void launch_attention(const std::array<FloatView, 5> &qkv,
                      const FloatView &filter_inv,
                      const FloatView &filter_ev, const FloatView &sh,
                      const FloatView &cutoff, const IndexView &senders,
                      const IndexView &receivers,
                      const IndexView &degree_repeats,
                      const IndexView &degree_offsets, std::size_t edges,
                      float norm_inv, float norm_ev,
                      const FloatView &d_inv, const FloatView &d_ev,
                      const ArchDims &dims, const FloatView &saved_scores = FloatView()) {
  const std::size_t heads = dims.inv_heads;
  const std::size_t feature_width = dims.invariant_width;
  const std::size_t equivariant_width = dims.equivariant_width;
  Kokkos::deep_copy(d_inv, 0.0f);
  Kokkos::deep_copy(d_ev, 0.0f);
  const auto q_inv = qkv[0];
  const auto k_inv = qkv[1];
  const auto v_inv = qkv[2];
  const auto q_ev = qkv[3];
  const auto k_ev = qkv[4];
  Kokkos::parallel_for(
      SaveScores ? "so3lr_attention_scatter_save_scores"
                 : "so3lr_integrated_attention_scatter",
      Kokkos::RangePolicy<>(0, edges * heads),
      KOKKOS_LAMBDA(const std::size_t flat) {
        const std::size_t edge = flat / heads;
        const std::size_t head = flat % heads;
        const std::size_t sender = senders(edge);
        const std::size_t receiver = receivers(edge);
        const std::size_t head_offset = head * head_width;
        const std::size_t edge_offset = edge * feature_width + head_offset;
        const std::size_t q_offset = receiver * feature_width + head_offset;
        const std::size_t kv_offset = sender * feature_width + head_offset;
        float alpha_inv = 0.0f;
        float alpha_ev = 0.0f;
        for (std::size_t channel = 0; channel < head_width; ++channel) {
          alpha_inv += q_inv(q_offset + channel) *
                       k_inv(kv_offset + channel) *
                       filter_inv(edge_offset + channel);
          alpha_ev += q_ev(q_offset + channel) * k_ev(kv_offset + channel) *
                      filter_ev(edge_offset + channel);
        }
        alpha_inv /= norm_inv;
        alpha_ev /= norm_ev;
        if (SaveScores) {
          // The tiled reverse applies the physical cutoff and uses the
          // unweighted scores to differentiate with respect to the cutoff.
          saved_scores(2 * flat) = alpha_inv;
          saved_scores(2 * flat + 1) = alpha_ev;
        }
        const float weight = cutoff(edge);
        for (std::size_t channel = 0; channel < head_width; ++channel)
          Kokkos::atomic_add(
              &d_inv(receiver * feature_width + head_offset + channel),
              weight * alpha_inv * v_inv(kv_offset + channel));
        for (std::size_t local = 0; local < degree_repeats(head); ++local) {
          const std::size_t channel = degree_offsets(head) + local;
          Kokkos::atomic_add(
              &d_ev(receiver * equivariant_width + channel),
              weight * alpha_ev * sh(edge * equivariant_width + channel));
        }
      });
}

void launch_pipeline(
    cublasHandle_t handle, const Int64View &z, const FloatView &distances,
    const FloatView &ev_invariants, const FloatView &sh,
    const IndexView &senders, const IndexView &receivers,
    const FloatView &embedding, const FloatView &cutoff,
    const FloatView &rbf, const FloatView &embedding_weight,
    const FloatView &bernstein_b, const Int64View &bernstein_k,
    const Int64View &bernstein_k_reverse, float gamma, float rmax,
    const IntegratedFilterParameters &filter_inv_params,
    const IntegratedFilterParameters &filter_ev_params,
    const FloatView &rbf_hidden, const FloatView &ev_hidden,
    const FloatView &filter_inv, const FloatView &filter_ev,
    const std::array<FloatView, 5> &qkv_weights,
    const std::array<FloatView, 5> &qkv, const IndexView &degree_repeats,
    const IndexView &degree_offsets, float norm_inv, float norm_ev,
    const FloatView &d_inv, const FloatView &d_ev, bool qk_norm,
    const FloatView &qk_inverse_rms, const ArchDims &dims,
    const FloatView &descriptor_distances = FloatView()) {
  const std::size_t nodes = z.extent(0);
  const std::size_t edges = distances.extent(0);
  launch_inputs(z, distances, embedding, cutoff, rbf, embedding_weight,
                bernstein_b, bernstein_k, bernstein_k_reverse, gamma, rmax,
                dims, descriptor_distances);
  launch_filter(handle, filter_inv_params, rbf, ev_invariants, edges,
                rbf_hidden, ev_hidden, filter_inv, true, dims);
  launch_filter(handle, filter_ev_params, rbf, ev_invariants, edges,
                rbf_hidden, ev_hidden, filter_ev, false, dims);
  launch_qkv(handle, embedding, nodes, qkv_weights, qkv, dims);
  if (qk_norm) launch_qk_rms_norm(qkv, nodes, qk_inverse_rms, dims);
  launch_attention(qkv, filter_inv, filter_ev, sh, cutoff, senders, receivers,
                   degree_repeats, degree_offsets, edges, norm_inv, norm_ev,
                   d_inv, d_ev, dims);
}

std::size_t dynamic_bytes(std::size_t nodes, std::size_t edges,
                          const ArchDims &dims) {
  const std::size_t feature_width = dims.invariant_width;
  const std::size_t equivariant_width = dims.equivariant_width;
  const std::size_t rbf_width = dims.rbf_width;
  const std::size_t heads = dims.ev_heads;
  const std::size_t node_bytes =
      nodes * (sizeof(std::int64_t) +
               (feature_width + 5 * feature_width + feature_width +
                equivariant_width) * sizeof(float));
  const std::size_t edge_doubles =
      edges * (1 + rbf_width + heads + equivariant_width + 1 +
               feature_width + dims.ev_filter_hidden + 2 * feature_width);
  const std::size_t edge_bytes =
      edge_doubles * sizeof(float) + edges * 2 * sizeof(std::size_t);
  return node_bytes + edge_bytes;
}

}  // namespace

IntegratedBlock0DeviceWorkspace::IntegratedBlock0DeviceWorkspace(
    std::size_t nodes, std::size_t edges, const ArchDims &dims, bool tabulated)
    : tabulated_radial(tabulated),
      embedding("so3lr_full0_embedding", nodes * dims.invariant_width),
      cutoff("so3lr_full0_cutoff", edges),
      radial_basis("so3lr_full0_rbf", tabulated ? 0 : edges * dims.rbf_width),
      edge_ev_invariants("so3lr_feature_edge_ev_invariants",
                         edges * dims.ev_heads),
      rbf_hidden("so3lr_full0_rbf_hidden", tabulated ? 0 : edges * dims.invariant_width),
      ev_hidden("so3lr_full0_ev_hidden", edges * dims.ev_filter_hidden),
      filter_inv("so3lr_full0_filter_inv", edges * dims.invariant_width),
      filter_ev("so3lr_full0_filter_ev", edges * dims.invariant_width),
      invariant_update("so3lr_full0_d_inv", nodes * dims.invariant_width),
      equivariant_update("so3lr_full0_d_ev",
                         nodes * dims.equivariant_width),
      qk_inverse_rms("so3lr_full0_qk_inverse_rms",
                     nodes * dims.inv_heads * 4) {
  if (nodes == 0 || edges == 0)
    throw std::runtime_error("SO3LR integrated device workspace is empty");
  for (std::size_t i = 0; i < qkv.size(); ++i)
    qkv[i] = FloatView("so3lr_full0_qkv_" + std::to_string(i),
                        nodes * dims.invariant_width);
}

KokkosIntegratedBlock0::KokkosIntegratedBlock0(
    const NativeModel &model, std::size_t block_index)
    : dims_(model.arch().dims()),
      embedding_weight_(load_double(
          model, "model.inv_feature_embedding.embedding.weight",
          {dims_.invariant_width, 118})),
      bernstein_b_(load_double(
          model, "model.radial_embedding.radial_basis_fn.b",
          {dims_.rbf_width})),
      attention_cg_rep_(load_double(
          model, transformer_prefix(model, block_index) +
                     ".euclidean_attention_block.so3_conv_invariants.cg_rep",
          {dims_.equivariant_width})),
      bernstein_k_("so3lr_integrated_bernstein_k", dims_.rbf_width),
      bernstein_k_reverse_("so3lr_integrated_bernstein_k_reverse",
                           dims_.rbf_width),
      filter_inv_(load_filter(
          model, transformer_prefix(model, block_index) + ".filter_net_inv",
          dims_)),
      filter_ev_(load_filter(
          model, transformer_prefix(model, block_index) + ".filter_net_ev",
          dims_)),
      gamma_(model.float64(
          model.tensor("model.radial_embedding.radial_basis_fn.gamma"), 0)),
      cutoff_radius_(
          model.architecture_number("short_range_cutoff_angstrom")),
      attention_norm_inv_(attention_normalization(model, block_index)),
      attention_norm_ev_(attention_normalization(model, block_index)),
      block_index_(block_index), descriptor_floor_(model) {
  qk_norm_ = model.arch().qk_norm;
  const bool selected_block = tiled::all_blocks_enabled() ||
      (block_index_ > 0 && block_index_ + 1 == model.arch().layers);
  tiled_forward_attention_ = selected_block && tiled::enabled();
  tiled_reverse_only_ = selected_block && tiled::reverse_only_enabled();
  if (tiled_forward_attention_ && tiled_reverse_only_)
    throw std::runtime_error("SO3LR select one tiled attention mode");
  if (radial::enabled()) {
    radial_inv_ = radial::Table::build(model, block_index, true);
    radial_ev_ = radial::Table::build(model, block_index, false);
  }
  const std::size_t heads = dims_.inv_heads;
  const std::size_t rbf_width = dims_.rbf_width;
  // The fused attention kernel walks one head index over both the invariant
  // and the per-degree heads, so it needs H1 == H2 and a 32-wide head.
  if (dims_.inv_heads != dims_.ev_heads ||
      dims_.inv_head_width != head_width ||
      dims_.ev_head_width != head_width ||
      model.architecture_number("attention_heads") != heads ||
      model.architecture_number("attention_head_width") != head_width)
    throw std::runtime_error("SO3LR integrated architecture mismatch");
  const auto &k = model.tensor("model.radial_embedding.radial_basis_fn.k");
  const auto &k_reverse =
      model.tensor("model.radial_embedding.radial_basis_fn.k_rev");
  require_tensor(k, {rbf_width}, "int64");
  require_tensor(k_reverse, {rbf_width}, "int64");
  fill_view(bernstein_k_, rbf_width,
            [&](std::size_t i) { return model.int64(k, i); });
  fill_view(bernstein_k_reverse_, rbf_width,
            [&](std::size_t i) { return model.int64(k_reverse, i); });

  const std::string prefix = transformer_prefix(model, block_index_) +
                             ".euclidean_attention_block.";
  constexpr std::array<const char *, 5> names = {
      "W_q_inv", "W_k_inv", "W_v_inv", "W_q_ev", "W_k_ev"};
  for (std::size_t i = 0; i < names.size(); ++i)
    qkv_weights_[i] =
        load_double(model, prefix + names[i], {heads, head_width, head_width});

  // Per-degree-slot multiplicities come from the descriptor, which already
  // validated them; the checkpoint copy must agree slot for slot.
  const auto &arch = model.arch();
  degree_repeats_ = IndexView("so3lr_integrated_degree_repeats", heads);
  degree_offsets_ = IndexView("so3lr_integrated_degree_offsets", heads);
  const auto &repeats = model.tensor(prefix + "degree_repeats");
  require_tensor(repeats, {heads}, "int64");
  for (std::size_t i = 0; i < heads; ++i)
    if (model.int64(repeats, i) !=
        static_cast<std::int64_t>(arch.degree_repeats[i]))
      throw std::runtime_error("SO3LR degree-repeat values changed");
  fill_view(degree_repeats_, heads,
            [&](std::size_t i) { return arch.degree_repeats[i]; });
  fill_view(degree_offsets_, heads,
            [&](std::size_t i) { return arch.degree_offsets[i]; });

  check_cublas(cublasCreate(&handle_), "cublasCreate");
  const auto stream = Kokkos::Cuda().cuda_stream();
  check_cublas(cublasSetStream(handle_, stream), "cublasSetStream");
  check_cublas(cublasSetMathMode(handle_, CUBLAS_PEDANTIC_MATH),
               "cublasSetMathMode(FP32)");
  cudaStream_t configured = nullptr;
  check_cublas(cublasGetStream(handle_, &configured), "cublasGetStream");
  shared_kokkos_stream_ = configured == stream;
  // Weights are immutable during inference. Only the first block is eligible.
  if (block_index_ == 0) {
    zero_ev_response_inv_ = prepare_zero_ev_response(handle_, filter_inv_, dims_);
    zero_ev_response_ev_ = prepare_zero_ev_response(handle_, filter_ev_, dims_);
  }
  const std::size_t f = dims_.invariant_width;
  const std::size_t h = dims_.ev_filter_hidden;
  const std::size_t filter_doubles = f * rbf_width + f + f * f + f +
                                     h * heads + h + f * h + f;
  persistent_device_bytes_ =
      (f * 118 + rbf_width + dims_.equivariant_width + 2 * filter_doubles +
       5 * heads * head_width * head_width) * sizeof(float) +
      2 * rbf_width * sizeof(std::int64_t) + 2 * heads * sizeof(std::size_t);
  persistent_device_bytes_ +=
      (zero_ev_response_inv_.extent(0) + zero_ev_response_ev_.extent(0)) * sizeof(float);
  Kokkos::fence();
}

KokkosIntegratedBlock0::~KokkosIntegratedBlock0() {
  if (handle_ != nullptr) {
    Kokkos::fence();
    static_cast<void>(cublasDestroy(handle_));
  }
}

void KokkosIntegratedBlock0::launch_device(
    const Kokkos::View<std::int64_t *> &atomic_numbers,
    const Kokkos::View<float *> &distances,
    const Kokkos::View<float *> &ev_invariants,
    const Kokkos::View<float *> &sh_vectors,
    const Kokkos::View<std::size_t *> &senders,
    const Kokkos::View<std::size_t *> &receivers,
    const IntegratedBlock0DeviceWorkspace &workspace) const {
  const std::size_t feature_width = dims_.invariant_width;
  const std::size_t equivariant_width = dims_.equivariant_width;
  const std::size_t rbf_width = dims_.rbf_width;
  const std::size_t heads = dims_.inv_heads;
  const std::size_t nodes = atomic_numbers.extent(0);
  const std::size_t edges = distances.extent(0);
  if (nodes == 0 || edges == 0 || ev_invariants.extent(0) != edges * heads ||
      sh_vectors.extent(0) != edges * equivariant_width ||
      senders.extent(0) != edges || receivers.extent(0) != edges ||
      workspace.embedding.extent(0) != nodes * feature_width ||
      workspace.radial_basis.extent(0) != edges * rbf_width ||
      workspace.invariant_update.extent(0) != nodes * feature_width ||
      workspace.equivariant_update.extent(0) != nodes * equivariant_width)
    throw std::runtime_error("SO3LR integrated device-view contract mismatch");
  descriptor_floor_.prepare(atomic_numbers, distances, senders, receivers,
                            workspace.descriptor_distances, workspace.descriptor_derivatives);
  launch_pipeline(
      handle_, atomic_numbers, distances, ev_invariants, sh_vectors, senders,
      receivers, workspace.embedding, workspace.cutoff,
      workspace.radial_basis, embedding_weight_, bernstein_b_, bernstein_k_,
      bernstein_k_reverse_, gamma_, cutoff_radius_, filter_inv_, filter_ev_,
      workspace.rbf_hidden, workspace.ev_hidden, workspace.filter_inv,
      workspace.filter_ev, qkv_weights_, workspace.qkv, degree_repeats_,
      degree_offsets_, attention_norm_inv_, attention_norm_ev_,
      workspace.invariant_update, workspace.equivariant_update, qk_norm_,
      workspace.qk_inverse_rms, dims_, workspace.descriptor_distances);
}

void KokkosIntegratedBlock0::launch_tabulated_radial_reverse(
    const radial::View &distances, const IntegratedBlock0DeviceWorkspace &workspace,
    const radial::View &grad_inv, const radial::View &grad_ev,
    const radial::View &grad_cutoff, const radial::View &grad_distance) const {
  radial::reverse(radial_inv_, radial_ev_, distances, workspace.descriptor_distances,
                  workspace.descriptor_derivatives, cutoff_radius_, grad_inv, grad_ev,
                  grad_cutoff, grad_distance);
}

void KokkosIntegratedBlock0::launch_features_device(
    const Kokkos::View<float *> &inv_features,
    const Kokkos::View<float *> &ev_features,
    const Kokkos::View<float *> &distances,
    const Kokkos::View<float *> &sh_vectors,
    const Kokkos::View<std::size_t *> &senders,
    const Kokkos::View<std::size_t *> &receivers,
    const IntegratedBlock0DeviceWorkspace &workspace) const {
  const std::size_t feature_width = dims_.invariant_width;
  const std::size_t equivariant_width = dims_.equivariant_width;
  const std::size_t rbf_width = dims_.rbf_width;
  const std::size_t heads = dims_.inv_heads;
  const std::size_t nodes = inv_features.extent(0) / feature_width;
  const std::size_t edges = distances.extent(0);
  if (nodes == 0 || edges == 0 ||
      inv_features.extent(0) != nodes * feature_width ||
      ev_features.extent(0) != nodes * equivariant_width ||
      sh_vectors.extent(0) != edges * equivariant_width ||
      senders.extent(0) != edges || receivers.extent(0) != edges ||
      workspace.edge_ev_invariants.extent(0) != edges * heads ||
      workspace.radial_basis.extent(0) != (workspace.tabulated_radial ? 0 : edges * rbf_width) ||
      workspace.invariant_update.extent(0) != nodes * feature_width ||
      workspace.equivariant_update.extent(0) != nodes * equivariant_width)
    throw std::runtime_error("SO3LR feature attention contract mismatch");
  Int64View no_atomic_numbers;
  FloatView no_embedding;
  if (!workspace.reuse_geometry) {
  descriptor_floor_.prepare(workspace.descriptor_atomic_numbers, distances, senders, receivers,
                            workspace.descriptor_distances, workspace.descriptor_derivatives);
    if (workspace.tabulated_radial) {
      radial::prepare_cutoff(distances, cutoff_radius_, workspace.cutoff);
    } else {
      launch_inputs(no_atomic_numbers, distances, no_embedding, workspace.cutoff,
                    workspace.radial_basis, embedding_weight_, bernstein_b_,
                    bernstein_k_, bernstein_k_reverse_, gamma_, cutoff_radius_,
                    dims_, workspace.descriptor_distances);
    }
    ++workspace.geometry_computes;
  } else {
    ++workspace.geometry_reuses;
  }
  if (workspace.zero_ev_input) {
    if (block_index_ != 0)
      throw std::runtime_error("dev13 zero-equivariant specialization is first-block only");
    ++workspace.zero_ev_forward_calls;
  } else {
  launch_edge_ev_invariants(
      ev_features, senders, receivers, attention_cg_rep_, degree_repeats_,
      degree_offsets_, edges, workspace.edge_ev_invariants, dims_);
  }
  // SO3LR_STAGE6_DEV22: filters with folded biases and the fused hidden layer,
  // projections batched over heads (check mode: the dev_21 path on copies).
  const bool dev22_on = dev22::enabled();
  dev22::report_mode();
  const auto run_filters = [&](const FloatView &inv_out, const FloatView &ev_out, bool fused) {
    const bool fold = fused && workspace.tabulated_radial;
    if (workspace.tabulated_radial) {
      if (fold) {
        // Block 0: zero-input response, then bias (the separate passes' order).
        const bool zero = workspace.zero_ev_input;
        radial::forward_with_additions(radial_inv_, distances, workspace.descriptor_distances,
            inv_out, zero ? zero_ev_response_inv_ : filter_inv_.ev_bias_1,
            zero ? filter_inv_.ev_bias_1 : FloatView());
        radial::forward_with_additions(radial_ev_, distances, workspace.descriptor_distances,
            ev_out, zero ? zero_ev_response_ev_ : filter_ev_.ev_bias_1,
            zero ? filter_ev_.ev_bias_1 : FloatView());
      } else {
        radial::forward(radial_inv_, distances, workspace.descriptor_distances, inv_out);
        radial::forward(radial_ev_, distances, workspace.descriptor_distances, ev_out);
      }
    }
    launch_filter(handle_, filter_inv_, workspace.radial_basis,
                  workspace.edge_ev_invariants, edges, workspace.rbf_hidden,
                  workspace.ev_hidden, inv_out, true, dims_,
                  workspace.zero_ev_input ? zero_ev_response_inv_ : FloatView(),
                  workspace.tabulated_radial, fold, fused);
    launch_filter(handle_, filter_ev_, workspace.radial_basis,
                  workspace.edge_ev_invariants, edges, workspace.rbf_hidden,
                  workspace.ev_hidden, ev_out, false, dims_,
                  workspace.zero_ev_input ? zero_ev_response_ev_ : FloatView(),
                  workspace.tabulated_radial, fold, fused);
  };
  if (dev22_on && dev22::check_enabled()) {
    const FloatView reference_inv("so3lr_dev22_check_filter_inv", workspace.filter_inv.extent(0));
    const FloatView reference_ev("so3lr_dev22_check_filter_ev", workspace.filter_ev.extent(0));
    run_filters(reference_inv, reference_ev, false);
    run_filters(workspace.filter_inv, workspace.filter_ev, true);
    dev22::compare("filter_inv", workspace.filter_inv, reference_inv);
    dev22::compare("filter_ev", workspace.filter_ev, reference_ev);
    std::array<FloatView, 5> reference_qkv;
    for (std::size_t i = 0; i < reference_qkv.size(); ++i)
      reference_qkv[i] = FloatView("so3lr_dev22_check_qkv", workspace.qkv[i].extent(0));
    launch_qkv(handle_, inv_features, nodes, qkv_weights_, reference_qkv, dims_, false);
    launch_qkv(handle_, inv_features, nodes, qkv_weights_, workspace.qkv, dims_, true);
    const char *names[5] = {"qkv0", "qkv1", "qkv2", "qkv3", "qkv4"};
    for (std::size_t i = 0; i < reference_qkv.size(); ++i)
      dev22::compare(names[i], workspace.qkv[i], reference_qkv[i]);
  } else {
    run_filters(workspace.filter_inv, workspace.filter_ev, dev22_on);
    launch_qkv(handle_, inv_features, nodes, qkv_weights_, workspace.qkv, dims_, dev22_on);
  }
  if (qk_norm_)
    launch_qk_rms_norm(workspace.qkv, nodes, workspace.qk_inverse_rms, dims_);
  const auto launch_reference = [&](const FloatView &inv, const FloatView &ev) {
    launch_attention(workspace.qkv, workspace.filter_inv, workspace.filter_ev, sh_vectors,
        workspace.cutoff, senders, receivers, degree_repeats_, degree_offsets_,
        edges, attention_norm_inv_, attention_norm_ev_, inv, ev, dims_);
  };
  const bool use_tiles = tiled_forward_attention_ && workspace.tabulated_radial;
  const bool save_scores = tiled_reverse_only_ && workspace.tabulated_radial;
  const tiled::Inputs input{workspace.qkv, workspace.filter_inv, workspace.filter_ev,
      sh_vectors, workspace.cutoff, senders, receivers, degree_repeats_, degree_offsets_,
      feature_width, equivariant_width, heads, attention_norm_inv_, attention_norm_ev_};
  auto &scratch = workspace.tiled_attention;
  // dev_18: segment kernels only where the head shape suits them.
  const bool segments_ok = save_scores && !use_tiles && tiled::segment_supported(input, scratch);
  const bool use_segment_forward = segments_ok && tiled::segment_enabled();
  if (workspace.tabulated_radial && !attention_mode_reported_) {
    const char *mode = use_tiles ? "tiled" : save_scores ?
        (use_segment_forward ? "segment" :
         segments_ok && tiled::segment_reverse_enabled() ? "segment-reverse" : "reverse-only")
        : "reference";
    tiled::report_mode(block_index_, mode);
    attention_mode_reported_ = true;
  }
  tiled::Profile profile("forward", use_tiles, tiled_forward_calls_, block_index_,
                         workspace.tabulated_radial);
  if (!use_tiles && !save_scores) {
    launch_reference(workspace.invariant_update, workspace.equivariant_update);
    profile.finish();
    return;
  }
  if (save_scores) {
    scratch.resize(edges * heads);
    if (use_segment_forward)
      tiled::segment_forward(input, scratch, workspace.invariant_update,
                             workspace.equivariant_update);
    else
      launch_attention<true>(workspace.qkv, workspace.filter_inv, workspace.filter_ev,
          sh_vectors, workspace.cutoff, senders, receivers, degree_repeats_, degree_offsets_,
          edges, attention_norm_inv_, attention_norm_ev_, workspace.invariant_update,
          workspace.equivariant_update, dims_, scratch.scores);
  } else {
    tiled::forward(input, scratch, workspace.invariant_update, workspace.equivariant_update);
  }
  profile.finish();
  if (tiled::audit_requested() && !scratch.forward_audited) {
    const FloatView inv("s6_audit_invariant", workspace.invariant_update.extent(0));
    const FloatView ev("s6_audit_equivariant", workspace.equivariant_update.extent(0));
    const FloatView inv_repeat("s6_audit_invariant_repeat", inv.extent(0));
    const FloatView ev_repeat("s6_audit_equivariant_repeat", ev.extent(0));
    launch_reference(inv, ev);
    launch_reference(inv_repeat, ev_repeat);
    tiled::report_scatter_repeat(inv, ev, inv_repeat, ev_repeat, block_index_);
    tiled::audit_scores(input, scratch, block_index_);
    tiled::audit_messages(input, scratch, workspace.invariant_update,
                          workspace.equivariant_update, block_index_);
    scratch.forward_audited = true;
  }
}

IntegratedBlock0Results KokkosIntegratedBlock0::evaluate(
    const std::vector<std::int64_t> &atomic_numbers,
    const std::vector<float> &distances,
    const std::vector<float> &ev_invariants,
    const std::vector<float> &sh_vectors,
    const std::vector<std::size_t> &senders,
    const std::vector<std::size_t> &receivers) const {
  const std::size_t feature_width = dims_.invariant_width;
  const std::size_t equivariant_width = dims_.equivariant_width;
  const std::size_t rbf_width = dims_.rbf_width;
  const std::size_t heads = dims_.inv_heads;
  const std::size_t nodes = atomic_numbers.size();
  const std::size_t edges = distances.size();
  if (nodes == 0 || edges == 0 || senders.size() != edges ||
      receivers.size() != edges || ev_invariants.size() != edges * heads ||
      sh_vectors.size() != edges * equivariant_width)
    throw std::runtime_error("SO3LR integrated input contract mismatch");
  if (std::any_of(senders.begin(), senders.end(),
                  [&](std::size_t i) { return i >= nodes; }) ||
      std::any_of(receivers.begin(), receivers.end(),
                  [&](std::size_t i) { return i >= nodes; }))
    throw std::runtime_error("SO3LR integrated edge index out of range");

  Int64View z("so3lr_pipe_z", nodes);
  FloatView distance("so3lr_pipe_distance", edges);
  FloatView ev("so3lr_pipe_ev_invariants", edges * heads);
  FloatView sh("so3lr_pipe_sh", edges * equivariant_width);
  IndexView sender("so3lr_pipe_sender", edges);
  IndexView receiver("so3lr_pipe_receiver", edges);
  fill_view(z, nodes, [&](std::size_t i) { return atomic_numbers[i]; });
  fill_view(distance, edges, [&](std::size_t i) { return distances[i]; });
  fill_view(ev, edges * heads,
            [&](std::size_t i) { return ev_invariants[i]; });
  fill_view(sh, edges * equivariant_width,
            [&](std::size_t i) { return sh_vectors[i]; });
  fill_view(sender, edges, [&](std::size_t i) { return senders[i]; });
  fill_view(receiver, edges, [&](std::size_t i) { return receivers[i]; });

  FloatView embedding("so3lr_pipe_embedding", nodes * feature_width);
  FloatView cutoff("so3lr_pipe_cutoff", edges);
  FloatView rbf("so3lr_pipe_rbf", edges * rbf_width);
  FloatView rbf_hidden("so3lr_pipe_rbf_hidden", edges * feature_width);
  FloatView ev_hidden("so3lr_pipe_ev_hidden", edges * dims_.ev_filter_hidden);
  FloatView filter_inv("so3lr_pipe_filter_inv", edges * feature_width);
  FloatView filter_ev("so3lr_pipe_filter_ev", edges * feature_width);
  std::array<FloatView, 5> qkv;
  for (std::size_t i = 0; i < qkv.size(); ++i)
    qkv[i] = FloatView("so3lr_pipe_qkv_" + std::to_string(i),
                        nodes * feature_width);
  FloatView d_inv("so3lr_pipe_d_inv", nodes * feature_width);
  FloatView d_ev("so3lr_pipe_d_ev", nodes * equivariant_width);
  FloatView qk_rms("so3lr_qk_inverse_rms_local", z.extent(0) * heads * 4);
  FloatView descriptor_r, descriptor_slope;
  descriptor_floor_.prepare(z, distance, sender, receiver, descriptor_r, descriptor_slope);
  launch_pipeline(
      handle_, z, distance, ev, sh, sender, receiver, embedding, cutoff, rbf,
      embedding_weight_, bernstein_b_, bernstein_k_, bernstein_k_reverse_,
      gamma_, cutoff_radius_, filter_inv_, filter_ev_, rbf_hidden, ev_hidden,
      filter_inv, filter_ev, qkv_weights_, qkv, degree_repeats_,
      degree_offsets_, attention_norm_inv_, attention_norm_ev_, d_inv, d_ev,
        qk_norm_, qk_rms, dims_, descriptor_r);
  Kokkos::fence();
  IntegratedBlock0Results result;
  result.embedding = copy_host(embedding);
  result.radial_basis = copy_host(rbf);
  result.cutoff = copy_host(cutoff);
  result.invariant_update = copy_host(d_inv);
  result.equivariant_update = copy_host(d_ev);
  return result;
}

IntegratedBlock0Benchmark KokkosIntegratedBlock0::benchmark(
    std::size_t nodes, std::size_t edges, std::size_t repetitions) const {
  const std::size_t feature_width = dims_.invariant_width;
  const std::size_t equivariant_width = dims_.equivariant_width;
  const std::size_t rbf_width = dims_.rbf_width;
  const std::size_t heads = dims_.inv_heads;
  if (nodes == 0 || edges == 0 || repetitions == 0)
    throw std::runtime_error("SO3LR integrated benchmark sizes invalid");
  Int64View z("so3lr_pipe_bench_z", nodes);
  FloatView distance("so3lr_pipe_bench_distance", edges);
  FloatView ev("so3lr_pipe_bench_ev", edges * heads);
  FloatView sh("so3lr_pipe_bench_sh", edges * equivariant_width);
  IndexView sender("so3lr_pipe_bench_sender", edges);
  IndexView receiver("so3lr_pipe_bench_receiver", edges);
  Kokkos::parallel_for(
      "so3lr_pipe_bench_nodes", Kokkos::RangePolicy<>(0, nodes),
      KOKKOS_LAMBDA(const std::size_t i) { z(i) = i % 3 == 0 ? 8 : 1; });
  Kokkos::parallel_for(
      "so3lr_pipe_bench_edges", Kokkos::RangePolicy<>(0, edges),
      KOKKOS_LAMBDA(const std::size_t edge) {
        distance(edge) =
            0.05f + 4.449f * static_cast<float>(edge % 8192) / 8191.0f;
        sender(edge) = (edge * 17 + 11) % nodes;
        receiver(edge) = edge % nodes;
      });
  Kokkos::deep_copy(ev, 0.0f);
  Kokkos::parallel_for(
      "so3lr_pipe_bench_sh",
      Kokkos::RangePolicy<>(0, edges * equivariant_width),
      KOKKOS_LAMBDA(const std::size_t i) {
        sh(i) = (static_cast<float>(i % 61) - 30.0f) / 37.0f;
      });

  FloatView embedding("so3lr_pipe_bench_embedding", nodes * feature_width);
  FloatView cutoff("so3lr_pipe_bench_cutoff", edges);
  FloatView rbf("so3lr_pipe_bench_rbf", edges * rbf_width);
  FloatView rbf_hidden("so3lr_pipe_bench_rbf_hidden", edges * feature_width);
  FloatView ev_hidden("so3lr_pipe_bench_ev_hidden", edges * dims_.ev_filter_hidden);
  FloatView filter_inv("so3lr_pipe_bench_filter_inv", edges * feature_width);
  FloatView filter_ev("so3lr_pipe_bench_filter_ev", edges * feature_width);
  std::array<FloatView, 5> qkv;
  for (std::size_t i = 0; i < qkv.size(); ++i)
    qkv[i] = FloatView("so3lr_pipe_bench_qkv_" + std::to_string(i),
                        nodes * feature_width);
  FloatView d_inv("so3lr_pipe_bench_d_inv", nodes * feature_width);
  FloatView d_ev("so3lr_pipe_bench_d_ev", nodes * equivariant_width);

  FloatView descriptor_r, descriptor_slope;
  descriptor_floor_.prepare(z, distance, sender, receiver, descriptor_r, descriptor_slope);
  auto run_input = [&]() {
    launch_inputs(z, distance, embedding, cutoff, rbf, embedding_weight_,
                  bernstein_b_, bernstein_k_, bernstein_k_reverse_, gamma_,
                  cutoff_radius_, dims_, descriptor_r);
  };
  auto run_filters = [&]() {
    launch_filter(handle_, filter_inv_, rbf, ev, edges, rbf_hidden, ev_hidden,
                  filter_inv, true, dims_);
    launch_filter(handle_, filter_ev_, rbf, ev, edges, rbf_hidden, ev_hidden,
                  filter_ev, false, dims_);
  };
  auto run_qkv = [&]() {
    launch_qkv(handle_, embedding, nodes, qkv_weights_, qkv, dims_);
  };
  auto run_attention = [&]() {
    launch_attention(qkv, filter_inv, filter_ev, sh, cutoff, sender, receiver,
                     degree_repeats_, degree_offsets_, edges,
                     attention_norm_inv_, attention_norm_ev_, d_inv, d_ev,
                     dims_);
  };
  auto time_phase = [&](auto launch) {
    launch();
    Kokkos::fence();
    Kokkos::Timer timer;
    for (std::size_t i = 0; i < repetitions; ++i) launch();
    Kokkos::fence();
    return timer.seconds() * 1000.0f / static_cast<float>(repetitions);
  };

  // Populate dependencies, then measure each phase with an explicit fence.
  run_input();
  run_filters();
  run_qkv();
  run_attention();
  Kokkos::fence();
  const float input_ms = time_phase(run_input);
  const float filter_ms = time_phase(run_filters);
  const float qkv_ms = time_phase(run_qkv);
  const float attention_ms = time_phase(run_attention);

  FloatView qk_rms("so3lr_qk_inverse_rms_local", z.extent(0) * heads * 4);
  for (int warmup = 0; warmup < 2; ++warmup)
    launch_pipeline(
        handle_, z, distance, ev, sh, sender, receiver, embedding, cutoff, rbf,
        embedding_weight_, bernstein_b_, bernstein_k_, bernstein_k_reverse_,
        gamma_, cutoff_radius_, filter_inv_, filter_ev_, rbf_hidden, ev_hidden,
        filter_inv, filter_ev, qkv_weights_, qkv, degree_repeats_,
        degree_offsets_, attention_norm_inv_, attention_norm_ev_, d_inv, d_ev,
        qk_norm_, qk_rms, dims_, descriptor_r);
  Kokkos::fence();
  Kokkos::Timer timer;
  for (std::size_t i = 0; i < repetitions; ++i)
    launch_pipeline(
        handle_, z, distance, ev, sh, sender, receiver, embedding, cutoff, rbf,
        embedding_weight_, bernstein_b_, bernstein_k_, bernstein_k_reverse_,
        gamma_, cutoff_radius_, filter_inv_, filter_ev_, rbf_hidden, ev_hidden,
        filter_inv, filter_ev, qkv_weights_, qkv, degree_repeats_,
        degree_offsets_, attention_norm_inv_, attention_norm_ev_, d_inv, d_ev,
        qk_norm_, qk_rms, dims_, descriptor_r);
  Kokkos::fence();
  const float pipeline_ms =
      timer.seconds() * 1000.0f / static_cast<float>(repetitions);

  float checksum = 0.0f;
  Kokkos::parallel_reduce(
      "so3lr_pipe_checksum", Kokkos::RangePolicy<>(0, 2),
      KOKKOS_LAMBDA(const int which, float &update) {
        if (which == 0)
          update += d_inv((nodes / 3) * feature_width + 17);
        else
          update += d_ev((nodes / 2) * equivariant_width + 9);
      },
      checksum);
  Kokkos::fence();
  IntegratedBlock0Benchmark result;
  result.nodes = nodes;
  result.edges = edges;
  result.repetitions = repetitions;
  result.persistent_device_bytes = persistent_device_bytes_;
  result.workspace_bytes = persistent_device_bytes_ + dynamic_bytes(nodes, edges, dims_);
  result.host_boundary_bytes_per_iteration = 0;
  result.input_milliseconds = input_ms;
  result.filter_milliseconds = filter_ms;
  result.qkv_milliseconds = qkv_ms;
  result.attention_milliseconds = attention_ms;
  result.phase_sum_milliseconds =
      input_ms + filter_ms + qkv_ms + attention_ms;
  result.pipeline_milliseconds = pipeline_ms;
  result.edges_per_second =
      static_cast<float>(edges) / (pipeline_ms / 1000.0f);
  result.checksum = checksum;
  return result;
}

}  // namespace so3lr::stage6_fp32
