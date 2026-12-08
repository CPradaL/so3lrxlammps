#pragma once

// SO3LR_STAGE6_DEV22: batched per-head projections and a fused spherical
// filter hidden layer. Internal linkage: each including TU has its own copy.

#include <Kokkos_Core.hpp>
#include <cublas_v2.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace so3lr::stage6_fp32::dev22 {
namespace {

using FloatView = Kokkos::View<float *>;
constexpr std::size_t max_degrees = 16;

inline bool env_switch(const char *name, bool fallback) {
  const char *raw = std::getenv(name);
  if (raw == nullptr || *raw == '\0') return fallback;
  if (std::string(raw) == "1") return true;
  if (std::string(raw) == "0") return false;
  throw std::runtime_error(std::string(name) + " must be 0 or 1");
}
inline bool enabled() {
  static const bool value = env_switch("SO3LR_STAGE6_GEMM_FUSION", true);
  return value;
}
inline bool check_enabled() {
  static const bool value = env_switch("SO3LR_STAGE6_DEV22_CHECK", false);
  return value;
}
inline void report_mode() {
  static bool reported = false;
  if (reported) return;
  reported = true;
  std::fprintf(stderr, "SO3LR_STAGE6_DEV22_GEMM mode=%s check=%d\n",
               enabled() ? "fused" : "legacy", check_enabled() ? 1 : 0);
  std::fflush(stderr);
}

// All heads of one projection: head h multiplies the 32 x 32 block
// weight[h] with feature columns [h*32, h*32+32) of every node row.
inline void batched_heads(cublasHandle_t handle, cublasOperation_t op_weight, int head_width,
                          int nodes, int stride, const float *weight, const float *features,
                          float *output, float beta, int heads, const char *where) {
  const float alpha = 1.0f;
  const cublasStatus_t status = cublasSgemmStridedBatched(
      handle, op_weight, CUBLAS_OP_N, head_width, nodes, head_width, &alpha,
      weight, head_width, static_cast<long long>(head_width) * head_width,
      features, stride, head_width, &beta, output, stride, head_width, heads);
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(where) + ": cuBLAS status " +
                             std::to_string(static_cast<int>(status)));
}

// hidden(e, j) = silu(sum_k w0(k + j*degrees) x(e*degrees + k) + b0(j)),
// the linear() layout (weight transposed, k = degrees) of the dev_21 path.
inline void hidden_forward(const FloatView &x, std::size_t edges, std::size_t degrees,
                           std::size_t width, const FloatView &w0, const FloatView &b0,
                           const FloatView &hidden) {
  Kokkos::parallel_for(
      "so3lr_dev22_filter_hidden", Kokkos::RangePolicy<>(0, edges * width),
      KOKKOS_LAMBDA(const std::size_t flat) {
        const std::size_t edge = flat / width;
        const std::size_t j = flat % width;
        float acc = 0.0f;
        for (std::size_t k = 0; k < degrees; ++k) acc += w0(k + j * degrees) * x(edge * degrees + k);
        const float value = acc + b0(j);
        hidden(flat) = value / (1.0f + Kokkos::exp(-value));
      });
}

// grad_x(e, k) (+)= sum_j w0(k + j*degrees) g(e, j) silu'(pre(e, j)), with the
// pre-activation recomputed as in hidden_forward.
inline void hidden_reverse(const FloatView &x, std::size_t edges, std::size_t degrees,
                           std::size_t width, const FloatView &w0, const FloatView &b0,
                           const FloatView &hidden_gradient, const FloatView &grad_x,
                           bool accumulate) {
  if (degrees > max_degrees)
    throw std::runtime_error("SO3LR dev22 filter reverse supports at most 16 degree channels");
  Kokkos::parallel_for(
      "so3lr_dev22_filter_hidden_reverse", Kokkos::RangePolicy<>(0, edges),
      KOKKOS_LAMBDA(const std::size_t edge) {
        float in[max_degrees];
        float out[max_degrees];
        for (std::size_t k = 0; k < degrees; ++k) {
          in[k] = x(edge * degrees + k);
          out[k] = 0.0f;
        }
        for (std::size_t j = 0; j < width; ++j) {
          float pre = 0.0f;
          for (std::size_t k = 0; k < degrees; ++k) pre += w0(k + j * degrees) * in[k];
          pre += b0(j);
          const float sigmoid = 1.0f / (1.0f + Kokkos::exp(-pre));
          const float g = hidden_gradient(edge * width + j) *
                          (sigmoid + pre * sigmoid * (1.0f - sigmoid));
          for (std::size_t k = 0; k < degrees; ++k) out[k] += w0(k + j * degrees) * g;
        }
        for (std::size_t k = 0; k < degrees; ++k) {
          const std::size_t i = edge * degrees + k;
          grad_x(i) = accumulate ? grad_x(i) + out[k] : out[k];
        }
      });
}

inline FloatView copy_of(const FloatView &view, const char *label) {
  FloatView copy(std::string(label), view.extent(0));
  Kokkos::deep_copy(copy, view);
  return copy;
}

// Check mode: largest |fused - legacy| relative to the largest |legacy|.
inline void compare(const char *op, const FloatView &fused, const FloatView &legacy) {
  const std::size_t n = fused.extent(0) < legacy.extent(0) ? fused.extent(0) : legacy.extent(0);
  float diff = 0.0f, scale = 0.0f;
  Kokkos::parallel_reduce("so3lr_dev22_check_diff", Kokkos::RangePolicy<>(0, n),
      KOKKOS_LAMBDA(const std::size_t i, float &m) {
        const float v = Kokkos::fabs(fused(i) - legacy(i));
        if (!(v <= m)) m = v;
      }, Kokkos::Max<float>(diff));
  Kokkos::parallel_reduce("so3lr_dev22_check_scale", Kokkos::RangePolicy<>(0, n),
      KOKKOS_LAMBDA(const std::size_t i, float &m) {
        const float v = Kokkos::fabs(legacy(i));
        if (v > m) m = v;
      }, Kokkos::Max<float>(scale));
  std::fprintf(stderr,
               "SO3LR_STAGE6_DEV22_CHECK op=%s values=%zu max_abs_diff=%.6e max_abs_ref=%.6e "
               "ratio=%.6e\n",
               op, n, diff, scale, scale > 0.0f ? diff / scale : diff);
  std::fflush(stderr);
}

}  // namespace
}  // namespace so3lr::stage6_fp32::dev22
