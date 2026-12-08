#pragma once

// SO3LR_STAGE6_DEV21: fused q/k RMS normalisation, one warp per (node, head)
// row of 32 channels, the four projections (q_inv, k_inv, q_ev, k_ev) in one
// launch. Included by the forward (integrated block) and reverse (attention
// input reverse) translation units; the kernels have internal linkage.

#include <Kokkos_Core.hpp>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

namespace so3lr::stage6_fp32::dev21 {
namespace {  // internal linkage: each including translation unit has its own copy

using FloatView = Kokkos::View<float *>;
constexpr std::size_t row_width = 32;  // head channels

inline bool env_switch(const char *name, bool fallback) {
  const char *raw = std::getenv(name);
  if (raw == nullptr || *raw == '\0') return fallback;
  if (std::string(raw) == "1") return true;
  if (std::string(raw) == "0") return false;
  throw std::runtime_error(std::string(name) + " must be 0 or 1");
}
inline bool fused_enabled() {
  static const bool value = env_switch("SO3LR_STAGE6_QK_NORM_FUSED", true);
  return value;
}
inline bool check_enabled() {
  static const bool value = env_switch("SO3LR_STAGE6_DEV21_CHECK", false);
  return value;
}
inline void report_mode(bool fused) {
  static bool reported = false;
  if (reported) return;
  reported = true;
  std::fprintf(stderr, "SO3LR_STAGE6_DEV21_QK_NORM mode=%s check=%d\n",
               fused ? "fused" : "legacy", check_enabled() ? 1 : 0);
  std::fflush(stderr);
}

// Usable for this layout: four views of rows * 32 floats, inverse_rms rows * 4.
inline bool usable(const std::array<FloatView, 4> &views, std::size_t rows,
                   const FloatView &inverse_rms) {
  for (const auto &view : views)
    if (view.extent(0) < rows * row_width) return false;
  return inverse_rms.extent(0) >= rows * 4;
}

struct Pointers {
  float *data[4];
  const float *other[4];
};

inline void check(cudaError_t status, const char *where) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(status));
}

__device__ __forceinline__ float row_sum(float value) {
  for (int offset = 16; offset > 0; offset >>= 1)
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  return value;
}

__global__ void forward_kernel(Pointers p, std::size_t rows, float *inverse_rms) {
  const std::size_t warp = (std::size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (warp >= 4 * rows) return;
  const unsigned lane = threadIdx.x % 32;
  const std::size_t slot = warp / rows;
  const std::size_t row = warp % rows;
  float *target = p.data[slot] + row * row_width;
  const float value = target[lane];
  const float mean_square = row_sum(value * value) / static_cast<float>(row_width);
  const float r = 1.0f / sqrtf(mean_square + 1.0e-6f);
  target[lane] = value * r;
  if (lane == 0) inverse_rms[row * 4 + slot] = r;
}

__global__ void reverse_kernel(Pointers p, std::size_t rows, const float *inverse_rms) {
  const std::size_t warp = (std::size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (warp >= 4 * rows) return;
  const unsigned lane = threadIdx.x % 32;
  const std::size_t slot = warp / rows;
  const std::size_t row = warp % rows;
  float *gradient = p.data[slot] + row * row_width;
  const float y = p.other[slot][row * row_width + lane];
  const float dy = gradient[lane];
  const float mean_y_dy = row_sum(y * dy) / static_cast<float>(row_width);
  const float r = inverse_rms[row * 4 + slot];
  gradient[lane] = r * (dy - y * mean_y_dy);
}

constexpr unsigned block_threads = 256;

inline unsigned blocks_for(std::size_t rows) {
  const std::size_t threads = 4 * rows * 32;
  return static_cast<unsigned>((threads + block_threads - 1) / block_threads);
}

// In place: targets become x r; inverse_rms(row * 4 + slot) = r.
inline void forward(const std::array<FloatView, 4> &targets, std::size_t rows,
                    const FloatView &inverse_rms) {
  if (rows == 0) return;
  Pointers p{};
  for (int slot = 0; slot < 4; ++slot) p.data[slot] = targets[slot].data();
  forward_kernel<<<blocks_for(rows), block_threads, 0, Kokkos::Cuda().cuda_stream()>>>(
      p, rows, inverse_rms.data());
  check(cudaGetLastError(), "SO3LR dev21 q/k norm forward");
}

// In place: gradients (d/d normalised) become d/d raw.
inline void reverse(const std::array<FloatView, 4> &gradients,
                    const std::array<FloatView, 4> &normalised, std::size_t rows,
                    const FloatView &inverse_rms) {
  if (rows == 0) return;
  Pointers p{};
  for (int slot = 0; slot < 4; ++slot) {
    p.data[slot] = gradients[slot].data();
    p.other[slot] = normalised[slot].data();
  }
  reverse_kernel<<<blocks_for(rows), block_threads, 0, Kokkos::Cuda().cuda_stream()>>>(
      p, rows, inverse_rms.data());
  check(cudaGetLastError(), "SO3LR dev21 q/k norm reverse");
}

inline std::array<FloatView, 4> copies(const std::array<FloatView, 4> &views,
                                       std::size_t rows) {
  std::array<FloatView, 4> result;
  for (int slot = 0; slot < 4; ++slot) {
    result[slot] = FloatView("so3lr_dev21_check_copy", rows * row_width);
    Kokkos::deep_copy(result[slot], Kokkos::subview(views[slot],
        std::pair<std::size_t, std::size_t>(0, rows * row_width)));
  }
  return result;
}

// Check mode: largest |fused - legacy| over the four views (and 1/rms),
// relative to the largest |legacy| value.
inline void compare(const char *phase, const std::array<FloatView, 4> &fused,
                    const std::array<FloatView, 4> &legacy, std::size_t rows,
                    const FloatView &rms_fused, const FloatView &rms_legacy) {
  float diff = 0.0f, scale = 0.0f;
  for (int slot = 0; slot < 4; ++slot) {
    const auto a = fused[slot];
    const auto b = legacy[slot];
    float d = 0.0f, s = 0.0f;
    Kokkos::parallel_reduce("so3lr_dev21_check_diff", Kokkos::RangePolicy<>(0, rows * row_width),
        KOKKOS_LAMBDA(const std::size_t i, float &m) {
          const float v = Kokkos::fabs(a(i) - b(i));
          if (!(v <= m)) m = v;  // NaN propagates
        }, Kokkos::Max<float>(d));
    Kokkos::parallel_reduce("so3lr_dev21_check_scale", Kokkos::RangePolicy<>(0, rows * row_width),
        KOKKOS_LAMBDA(const std::size_t i, float &m) {
          const float v = Kokkos::fabs(b(i));
          if (v > m) m = v;
        }, Kokkos::Max<float>(s));
    if (!(d <= diff)) diff = d;
    if (s > scale) scale = s;
  }
  float rms_rel = 0.0f;
  if (rms_fused.data() != nullptr) {
    const auto a = rms_fused;
    const auto b = rms_legacy;
    Kokkos::parallel_reduce("so3lr_dev21_check_rms", Kokkos::RangePolicy<>(0, rows * 4),
        KOKKOS_LAMBDA(const std::size_t i, float &m) {
          const float v = Kokkos::fabs(a(i) - b(i)) / Kokkos::fmax(Kokkos::fabs(b(i)), 1.0e-30f);
          if (!(v <= m)) m = v;
        }, Kokkos::Max<float>(rms_rel));
  }
  std::fprintf(stderr,
               "SO3LR_STAGE6_DEV21_QK_CHECK phase=%s values=%zu max_abs_diff=%.6e "
               "max_abs_ref=%.6e ratio=%.6e rms_max_rel_diff=%.6e\n",
               phase, 4 * rows * row_width, diff, scale,
               scale > 0.0f ? diff / scale : diff, rms_rel);
  std::fflush(stderr);
}

}  // namespace
}  // namespace so3lr::stage6_fp32::dev21
