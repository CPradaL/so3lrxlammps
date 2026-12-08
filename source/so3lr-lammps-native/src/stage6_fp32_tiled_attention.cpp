#include "so3lr/stage6_fp32/tiled_attention.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace so3lr::stage6_fp32::tiled {
namespace {

constexpr unsigned warp_size = 32;
constexpr unsigned tile_warps = 4;
constexpr unsigned tile_threads = tile_warps * warp_size;

// Inputs are read on the same stream as the Kokkos and cuBLAS stages.
struct EdgeData {
  const float *q_inv, *k_inv, *v_inv, *q_ev, *k_ev;
  const float *filter_inv, *filter_ev, *sh, *cutoff;
  const std::size_t *senders, *receivers, *repeats, *offsets;
  std::size_t edges, heads, feature_width, equivariant_width;
  float norm_inv, norm_ev;

  std::size_t slots() const { return edges * heads; }
};

struct ReverseData {
  const float *upstream_inv, *upstream_ev;
  float *q_inv, *k_inv, *v_inv, *q_ev, *k_ev;
  float *filter_inv, *filter_ev, *sh, *cutoff_heads;
};

EdgeData device_input(const Inputs &in) {
  return {in.qkv[0].data(), in.qkv[1].data(), in.qkv[2].data(),
          in.qkv[3].data(), in.qkv[4].data(), in.filter_inv.data(),
          in.filter_ev.data(), in.sh.data(), in.cutoff.data(),
          in.senders.data(), in.receivers.data(), in.repeats.data(),
          in.offsets.data(), in.senders.extent(0), in.heads, in.feature_width,
          in.equivariant_width, in.norm_inv, in.norm_ev};
}

__device__ inline float warp_sum(float value) {
  for (int delta = warp_size / 2; delta > 0; delta >>= 1)
    value += __shfl_xor_sync(0xffffffffu, value, delta);
  return value;
}

__global__ void score_tile(EdgeData in, float *scores) {
  const std::size_t slot = std::size_t(blockIdx.x) * tile_warps + threadIdx.x / warp_size;
  if (slot >= in.edges * in.heads) return;
  const unsigned lane = threadIdx.x % warp_size;
  const auto edge = slot / in.heads;
  const auto head = slot % in.heads;
  float alpha_inv = 0.0f;
  float alpha_ev = 0.0f;
  if (in.cutoff[edge] != 0.0f) {
    const auto channel = head * warp_size + lane;
    const auto q = in.receivers[edge] * in.feature_width + channel;
    const auto k = in.senders[edge] * in.feature_width + channel;
    const auto elt = edge * in.feature_width + channel;
    alpha_inv = warp_sum(in.q_inv[q] * in.k_inv[k] * in.filter_inv[elt]) / in.norm_inv;
    alpha_ev = warp_sum(in.q_ev[q] * in.k_ev[k] * in.filter_ev[elt]) / in.norm_ev;
  }
  if (lane == 0) {
    scores[2 * slot] = alpha_inv;
    scores[2 * slot + 1] = alpha_ev;
  }
}

__global__ void gather_messages(EdgeData in, const float *scores, float *inv, float *ev) {
  const std::size_t slot = std::size_t(blockIdx.x) * tile_warps + threadIdx.x / warp_size;
  if (slot >= in.edges * in.heads) return;
  const unsigned lane = threadIdx.x % warp_size;
  const auto first = slot / in.heads;
  const auto head = slot % in.heads;
  const auto receiver = in.receivers[first];
  if (first > 0 && in.receivers[first - 1] == receiver) return;
  const auto channel = head * warp_size + lane;
  const auto first_degree = in.offsets[head];
  const auto repeats = in.repeats[head];
  float sum = 0.0f;
  for (auto edge = first; edge < in.edges && in.receivers[edge] == receiver; ++edge) {
    const auto k = in.senders[edge] * in.feature_width + channel;
    sum += (in.cutoff[edge] * scores[2 * (edge * in.heads + head)]) * in.v_inv[k];
  }
  // One update per receiver group. Atomics also support a graph with split groups.
  atomicAdd(inv + receiver * in.feature_width + channel, sum);
  for (auto local = std::size_t(lane); local < repeats; local += warp_size) {
    const auto degree = first_degree + local;
    float degree_sum = 0.0f;
    for (auto edge = first; edge < in.edges && in.receivers[edge] == receiver; ++edge)
      degree_sum += (in.cutoff[edge] * scores[2 * (edge * in.heads + head) + 1]) *
                    in.sh[edge * in.equivariant_width + degree];
    atomicAdd(ev + receiver * in.equivariant_width + degree, degree_sum);
  }
}

__global__ void reverse_tile(EdgeData in, ReverseData g, const float *scores,
                             float *score_adjoints) {
  const std::size_t slot = std::size_t(blockIdx.x) * tile_warps + threadIdx.x / warp_size;
  if (slot >= in.edges * in.heads) return;
  const unsigned lane = threadIdx.x % warp_size;
  const auto edge = slot / in.heads;
  const auto head = slot % in.heads;
  const auto receiver = in.receivers[edge];
  const auto channel = head * warp_size + lane;
  const auto q = receiver * in.feature_width + channel;
  const auto k = in.senders[edge] * in.feature_width + channel;
  const auto elt = edge * in.feature_width + channel;
  const float weight = in.cutoff[edge];
  const auto first_degree = in.offsets[head];
  const auto repeats = in.repeats[head];
  const float alpha_inv = scores[2 * slot];
  const float alpha_ev = scores[2 * slot + 1];
  float scale_inv = 0.0f;
  float scale_ev = 0.0f;
  float cutoff_adjoint = 0.0f;

  if (weight != 0.0f) {
    const float inv_dot = warp_sum(g.upstream_inv[q] * in.v_inv[k]);
    float ev_dot = 0.0f;
    for (auto local = std::size_t(lane); local < repeats; local += warp_size) {
      const auto degree = first_degree + local;
      const auto sh_idx = edge * in.equivariant_width + degree;
      const float seed = g.upstream_ev[receiver * in.equivariant_width + degree];
      ev_dot += seed * in.sh[sh_idx];
      g.sh[sh_idx] = (seed * weight) * alpha_ev;
    }
    ev_dot = warp_sum(ev_dot);
    scale_inv = inv_dot * weight / in.norm_inv;
    scale_ev = ev_dot * weight / in.norm_ev;
    cutoff_adjoint = inv_dot * alpha_inv + ev_dot * alpha_ev;
    atomicAdd(g.v_inv + k, (g.upstream_inv[q] * weight) * alpha_inv);
    atomicAdd(g.k_inv + k, (scale_inv * in.q_inv[q]) * in.filter_inv[elt]);
    atomicAdd(g.k_ev + k, (scale_ev * in.q_ev[q]) * in.filter_ev[elt]);
    g.filter_inv[elt] = (scale_inv * in.q_inv[q]) * in.k_inv[k];
    g.filter_ev[elt] = (scale_ev * in.q_ev[q]) * in.k_ev[k];
  } else {
    g.filter_inv[elt] = 0.0f;
    g.filter_ev[elt] = 0.0f;
    for (auto local = std::size_t(lane); local < repeats; local += warp_size)
      g.sh[edge * in.equivariant_width + first_degree + local] = 0.0f;
  }
  if (lane == 0) {
    score_adjoints[2 * slot] = scale_inv;
    score_adjoints[2 * slot + 1] = scale_ev;
    g.cutoff_heads[slot] = cutoff_adjoint;
  }
}

__global__ void gather_q(EdgeData in, const float *score_adjoints, float *q_inv, float *q_ev) {
  const std::size_t slot = std::size_t(blockIdx.x) * tile_warps + threadIdx.x / warp_size;
  if (slot >= in.edges * in.heads) return;
  const unsigned lane = threadIdx.x % warp_size;
  const auto first = slot / in.heads;
  const auto head = slot % in.heads;
  const auto receiver = in.receivers[first];
  if (first > 0 && in.receivers[first - 1] == receiver) return;
  const auto channel = head * warp_size + lane;
  float inv = 0.0f;
  float ev = 0.0f;
  for (auto edge = first; edge < in.edges && in.receivers[edge] == receiver; ++edge) {
    const auto adj = 2 * (edge * in.heads + head);
    const auto k = in.senders[edge] * in.feature_width + channel;
    const auto elt = edge * in.feature_width + channel;
    inv += (score_adjoints[adj] * in.k_inv[k]) * in.filter_inv[elt];
    ev += (score_adjoints[adj + 1] * in.k_ev[k]) * in.filter_ev[elt];
  }
  const auto q = receiver * in.feature_width + channel;
  atomicAdd(q_inv + q, inv);
  atomicAdd(q_ev + q, ev);
}

// SO3LR_STAGE6_DEV14_SEGMENT_ATTENTION kernels. One warp per (receiver
// segment, head); lane = channel of the head. A receiver whose edges form
// several segments still gets the right sum through the final atomic add.
__global__ void segment_forward_kernel(EdgeData in, const std::size_t *starts,
                                       std::size_t segments, float *scores, float *inv,
                                       float *ev) {
  const std::size_t slot = std::size_t(blockIdx.x) * tile_warps + threadIdx.x / warp_size;
  if (slot >= segments * in.heads) return;
  const unsigned lane = threadIdx.x % warp_size;
  const auto segment = slot / in.heads;
  const auto head = slot % in.heads;
  const auto begin = starts[segment];
  const auto end = starts[segment + 1];
  const auto receiver = in.receivers[begin];
  const auto channel = head * warp_size + lane;
  const auto q = receiver * in.feature_width + channel;
  const float q_inv = in.q_inv[q];
  const float q_ev = in.q_ev[q];
  const auto repeats = in.repeats[head];
  const auto degree = in.offsets[head] + lane;
  float sum_inv = 0.0f;
  float sum_ev = 0.0f;
  for (auto edge = begin; edge < end; ++edge) {
    const auto k = in.senders[edge] * in.feature_width + channel;
    const auto elt = edge * in.feature_width + channel;
    const float alpha_inv = warp_sum(q_inv * in.k_inv[k] * in.filter_inv[elt]) / in.norm_inv;
    const float alpha_ev = warp_sum(q_ev * in.k_ev[k] * in.filter_ev[elt]) / in.norm_ev;
    if (lane == 0) {
      const auto saved = 2 * (edge * in.heads + head);
      scores[saved] = alpha_inv;
      scores[saved + 1] = alpha_ev;
    }
    const float weight = in.cutoff[edge];
    sum_inv += (weight * alpha_inv) * in.v_inv[k];
    if (lane < repeats)
      sum_ev += (weight * alpha_ev) * in.sh[edge * in.equivariant_width + degree];
  }
  atomicAdd(inv + q, sum_inv);
  if (lane < repeats) atomicAdd(ev + receiver * in.equivariant_width + degree, sum_ev);
}

__global__ void segment_reverse_kernel(EdgeData in, ReverseData g, const std::size_t *starts,
                                       std::size_t segments, const float *scores) {
  const std::size_t slot = std::size_t(blockIdx.x) * tile_warps + threadIdx.x / warp_size;
  if (slot >= segments * in.heads) return;
  const unsigned lane = threadIdx.x % warp_size;
  const auto segment = slot / in.heads;
  const auto head = slot % in.heads;
  const auto begin = starts[segment];
  const auto end = starts[segment + 1];
  const auto receiver = in.receivers[begin];
  const auto channel = head * warp_size + lane;
  const auto q = receiver * in.feature_width + channel;
  const float upstream_inv = g.upstream_inv[q];
  const float q_inv = in.q_inv[q];
  const float q_ev = in.q_ev[q];
  const auto repeats = in.repeats[head];
  const auto degree = in.offsets[head] + lane;
  const float upstream_ev =
      lane < repeats ? g.upstream_ev[receiver * in.equivariant_width + degree] : 0.0f;
  float grad_q_inv = 0.0f;
  float grad_q_ev = 0.0f;
  for (auto edge = begin; edge < end; ++edge) {
    const auto edge_slot = edge * in.heads + head;
    const auto k = in.senders[edge] * in.feature_width + channel;
    const auto elt = edge * in.feature_width + channel;
    const auto sh_idx = edge * in.equivariant_width + degree;
    const float weight = in.cutoff[edge];
    if (weight != 0.0f) {
      const float alpha_inv = scores[2 * edge_slot];
      const float alpha_ev = scores[2 * edge_slot + 1];
      const float inv_dot = warp_sum(upstream_inv * in.v_inv[k]);
      float ev_term = 0.0f;
      if (lane < repeats) {
        ev_term = upstream_ev * in.sh[sh_idx];
        g.sh[sh_idx] = (upstream_ev * weight) * alpha_ev;
      }
      const float ev_dot = warp_sum(ev_term);
      const float scale_inv = inv_dot * weight / in.norm_inv;
      const float scale_ev = ev_dot * weight / in.norm_ev;
      const float k_inv = in.k_inv[k];
      const float k_ev = in.k_ev[k];
      const float filter_inv = in.filter_inv[elt];
      const float filter_ev = in.filter_ev[elt];
      atomicAdd(g.v_inv + k, (upstream_inv * weight) * alpha_inv);
      atomicAdd(g.k_inv + k, (scale_inv * q_inv) * filter_inv);
      atomicAdd(g.k_ev + k, (scale_ev * q_ev) * filter_ev);
      g.filter_inv[elt] = (scale_inv * q_inv) * k_inv;
      g.filter_ev[elt] = (scale_ev * q_ev) * k_ev;
      grad_q_inv += (scale_inv * k_inv) * filter_inv;
      grad_q_ev += (scale_ev * k_ev) * filter_ev;
      if (lane == 0) g.cutoff_heads[edge_slot] = inv_dot * alpha_inv + ev_dot * alpha_ev;
    } else {
      g.filter_inv[elt] = 0.0f;
      g.filter_ev[elt] = 0.0f;
      if (lane < repeats) g.sh[sh_idx] = 0.0f;
      if (lane == 0) g.cutoff_heads[edge_slot] = 0.0f;
    }
  }
  atomicAdd(g.q_inv + q, grad_q_inv);
  atomicAdd(g.q_ev + q, grad_q_ev);
}

unsigned tiles(std::size_t slots) {
  return static_cast<unsigned>((slots + tile_warps - 1) / tile_warps);
}

void check_cuda(cudaError_t status, const char *where) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(status));
}

const char *rank() {
  const auto *value = std::getenv("SLURM_PROCID");
  return value ? value : "0";
}

bool env_flag(const char *name) {
  const auto *value = std::getenv(name);
  if (!value || std::string(value) == "0") return false;
  if (std::string(value) == "1") return true;
  throw std::runtime_error(std::string(name) + " must be 0 or 1");
}

}  // namespace

bool enabled() {
  static const bool value = env_flag("SO3LR_STAGE6_TILED_ATTENTION");
  return value;
}
bool reverse_only_enabled() {
  // 0.7.0-rc1: on by default; SO3LR_STAGE6_TILED_REVERSE_ONLY=0 turns it off.
  static const bool value = std::getenv("SO3LR_STAGE6_TILED_REVERSE_ONLY") == nullptr ||
                            env_flag("SO3LR_STAGE6_TILED_REVERSE_ONLY");
  return value;
}

bool segment_enabled() {
  // dev_18: on by default; SO3LR_STAGE6_SEGMENT_ATTENTION=0 restores the scatter forward.
  static const bool value = std::getenv("SO3LR_STAGE6_SEGMENT_ATTENTION") == nullptr ||
                            env_flag("SO3LR_STAGE6_SEGMENT_ATTENTION");
  return value;
}

// SO3LR_STAGE6_DEV15_SEGMENT_REVERSE: existing forward scatter, segment reverse.
bool segment_reverse_enabled() {
  // dev_17: the dev_15 baseline default; SO3LR_STAGE6_SEGMENT_REVERSE=0 turns it off.
  static const bool value = std::getenv("SO3LR_STAGE6_SEGMENT_REVERSE") == nullptr ||
                            env_flag("SO3LR_STAGE6_SEGMENT_REVERSE");
  return value;
}

bool all_blocks_enabled() {
  // 0.7.0-rc1: on by default; SO3LR_STAGE6_TILED_ALL_BLOCKS=0 turns it off.
  static const bool value = std::getenv("SO3LR_STAGE6_TILED_ALL_BLOCKS") == nullptr ||
                            env_flag("SO3LR_STAGE6_TILED_ALL_BLOCKS");
  return value;
}

void report_mode(std::size_t block, const char *mode) {
  std::fprintf(stderr, "SO3LR_STAGE6_DEV8_BLOCK_MODE rank=%s block=%zu mode=%s\n",
               rank(), block, mode);
}

bool audit_requested() {
  static const bool value = env_flag("SO3LR_STAGE6_TILED_AUDIT");
  return value;
}

void Scratch::resize(std::size_t slots) {
  const auto size = 2 * slots;
  if (scores.extent(0) != size)
    scores = FloatView(Kokkos::view_alloc(Kokkos::WithoutInitializing, "s6_tiled_scores"), size);
  // The stack may already have supplied its shared reverse-only buffer.
  if (score_adjoints.extent(0) != size)
    score_adjoints = FloatView(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "s6_tiled_score_adjoints"), size);
}

Profile::Profile(const char *phase, bool tiled, std::size_t &counter, std::size_t block,
                 bool enabled)
    : phase_(phase), tiled_(tiled), block_(block) {
  static const auto interval = []() {
    const char *env = std::getenv("SO3LR_STAGE6_TILED_PROFILE_EVERY");
    return env ? std::stoul(env) : 0ul;
  }();
  if (!enabled || interval == 0) return;
  call_ = ++counter;
  sample_ = (call_ - 1) % interval == 0;
  if (sample_) {
    Kokkos::fence();
    start_ = std::chrono::steady_clock::now();
  }
}

void Profile::finish() const {
  if (!sample_) return;
  Kokkos::fence();
  const auto elapsed =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_);
  std::fprintf(stderr, "SO3LR_STAGE6_DEV8_BLOCK_PROFILE rank=%s block=%zu call=%zu phase=%s tiled=%d ms=%.9g\n",
               rank(), block_, call_, phase_, int(tiled_), elapsed.count());
}

namespace {

float fp32_audit_ratio(const FloatView &reference, const FloatView &candidate) {
  if (reference.extent(0) != candidate.extent(0))
    throw std::runtime_error("SO3LR attention audit size mismatch");
  float worst = 0.0f;
  Kokkos::parallel_reduce("s6_audit_attention", Kokkos::RangePolicy<>(0, reference.extent(0)),
      KOKKOS_LAMBDA(const std::size_t i, float &maximum) {
        const float ref = reference(i);
        const float val = candidate(i);
        const float error = Kokkos::abs(val - ref) / (8.0e-6f + 1.0e-4f * Kokkos::abs(ref));
        if (error != error) maximum = 1.0e30f;
        else if (error > maximum) maximum = error;
      }, Kokkos::Max<float>(worst));
  return worst;
}

}  // namespace

void report_scatter_repeat(const FloatView &inv, const FloatView &ev,
                           const FloatView &inv_repeat, const FloatView &ev_repeat,
                           std::size_t block) {
  const auto inv_ratio = fp32_audit_ratio(inv, inv_repeat);
  const auto ev_ratio = fp32_audit_ratio(ev, ev_repeat);
  std::fprintf(stderr, "SO3LR_STAGE6_DEV8_SCATTER_REPEAT rank=%s block=%zu inv_ratio=%.9g ev_ratio=%.9g\n",
               rank(), block, inv_ratio, ev_ratio);
}

void audit_views(const char *label, const FloatView &reference, const FloatView &candidate,
                 std::size_t block) {
  const auto worst = fp32_audit_ratio(reference, candidate);
  std::fprintf(stderr, "SO3LR_STAGE6_DEV8_BLOCK_AUDIT rank=%s block=%zu tensor=%s tolerance_ratio=%.9g\n",
               rank(), block, label, worst);
  if (!(worst <= 1.0f))
    throw std::runtime_error(std::string("SO3LR attention audit failed: ") + label);
}

void audit_scores(const Inputs &input, const Scratch &scratch, std::size_t block) {
  const auto in = device_input(input);
  const FloatView reference("s6_audit_serial_scores", 2 * in.slots());
  const auto scores = scratch.scores;
  const FloatView weighted("s6_audit_tile_weighted_scores", scores.extent(0));
  Kokkos::parallel_for("s6_audit_serial_scores", Kokkos::RangePolicy<>(0, in.slots()),
      KOKKOS_LAMBDA(const std::size_t slot) {
        const auto edge = slot / in.heads;
        const auto base = (slot % in.heads) * warp_size;
        const auto q = in.receivers[edge] * in.feature_width + base;
        const auto k = in.senders[edge] * in.feature_width + base;
        const auto elt = edge * in.feature_width + base;
        float inv = 0.0f;
        float ev = 0.0f;
        for (unsigned lane = 0; lane < warp_size; ++lane) {
          inv += in.q_inv[q + lane] * in.k_inv[k + lane] * in.filter_inv[elt + lane];
          ev += in.q_ev[q + lane] * in.k_ev[k + lane] * in.filter_ev[elt + lane];
        }
        const float weight = in.cutoff[edge];
        reference(2 * slot) = inv / in.norm_inv * weight;
        reference(2 * slot + 1) = ev / in.norm_ev * weight;
        weighted(2 * slot) = scores(2 * slot) * weight;
        weighted(2 * slot + 1) = scores(2 * slot + 1) * weight;
      });
  audit_views("directed_scores", reference, weighted, block);
}

namespace {

using DoubleView = Kokkos::View<double *>;

void audit_message_sum(const char *label, const DoubleView &sum, const DoubleView &magnitude,
                       const IndexView &count, const FloatView &candidate,
                       std::size_t width, std::size_t block) {
  float worst = 0.0f;
  Kokkos::parallel_reduce("s6_message_audit_roundoff",
      Kokkos::RangePolicy<>(0, candidate.extent(0)),
      KOKKOS_LAMBDA(const std::size_t i, float &maximum) {
        const double expected = sum(i);
        const double actual = candidate(i);
        // Two FP32 multiplications per contribution and at most n sequential
        // additions. The magnitude sum keeps the bound meaningful when
        // large positive and negative messages cancel.
        constexpr double unit_roundoff = 0x1p-24;
        const double nu = (double(count(i / width)) + 2.0) * unit_roundoff;
        const double gamma = nu / (1.0 - nu);
        const double tolerance = 8.0e-6 + 1.0e-4 * Kokkos::abs(expected) + gamma * magnitude(i);
        const double error = Kokkos::abs(actual - expected) / tolerance;
        if (!(nu < 1.0) || !Kokkos::isfinite(error)) maximum = 1.0e30f;
        else if (error > maximum) maximum = static_cast<float>(error);
      }, Kokkos::Max<float>(worst));
  std::fprintf(stderr,
      "SO3LR_STAGE6_DEV8_BLOCK_AUDIT rank=%s block=%zu tensor=%s tolerance_ratio=%.9g\n",
      rank(), block, label, worst);
  if (!(worst <= 1.0f))
    throw std::runtime_error(std::string("SO3LR independent forward message audit failed: ") + label);
}

}  // namespace

void audit_messages(const Inputs &input, const Scratch &scratch,
                    const FloatView &invariant, const FloatView &equivariant,
                    std::size_t block) {
  const auto in = device_input(input);
  const auto scores = scratch.scores;
  const auto nodes = invariant.extent(0) / in.feature_width;
  const IndexView count("s6_message_audit_count", nodes);
  const DoubleView inv_sum("s6_message_audit_inv_sum", invariant.extent(0));
  const DoubleView ev_sum("s6_message_audit_ev_sum", equivariant.extent(0));
  const DoubleView inv_magnitude("s6_message_audit_inv_abs", invariant.extent(0));
  const DoubleView ev_magnitude("s6_message_audit_ev_abs", equivariant.extent(0));

  Kokkos::parallel_for("s6_message_audit_fp64", Kokkos::RangePolicy<>(0, in.slots()),
      KOKKOS_LAMBDA(const std::size_t slot) {
        const auto edge = slot / in.heads;
        const auto head = slot % in.heads;
        const auto receiver = in.receivers[edge];
        const auto sender = in.senders[edge];
        const double cutoff = in.cutoff[edge];
        if (cutoff == 0.0) return;
        if (head == 0) Kokkos::atomic_add(&count(receiver), std::size_t{1});
        const double inv_score = cutoff * double(scores(2 * slot));
        const double ev_score = cutoff * double(scores(2 * slot + 1));
        for (std::size_t channel = head * warp_size; channel < (head + 1) * warp_size; ++channel) {
          const auto index = receiver * in.feature_width + channel;
          const double value = inv_score * double(in.v_inv[sender * in.feature_width + channel]);
          Kokkos::atomic_add(&inv_sum(index), value);
          Kokkos::atomic_add(&inv_magnitude(index), Kokkos::abs(value));
        }
        for (std::size_t local = 0; local < in.repeats[head]; ++local) {
          const auto channel = in.offsets[head] + local;
          const auto index = receiver * in.equivariant_width + channel;
          const double value = ev_score * double(in.sh[edge * in.equivariant_width + channel]);
          Kokkos::atomic_add(&ev_sum(index), value);
          Kokkos::atomic_add(&ev_magnitude(index), Kokkos::abs(value));
        }
      });
  audit_message_sum("invariant_messages", inv_sum, inv_magnitude, count, invariant, in.feature_width, block);
  audit_message_sum("equivariant_messages", ev_sum, ev_magnitude, count, equivariant, in.equivariant_width, block);
}

void forward(const Inputs &input, Scratch &scratch, const FloatView &invariant,
             const FloatView &equivariant) {
  const auto in = device_input(input);
  scratch.resize(in.slots());
  const auto stream = Kokkos::Cuda().cuda_stream();
  check_cuda(cudaMemsetAsync(invariant.data(), 0, invariant.size() * sizeof(float), stream),
             "clear invariant messages");
  check_cuda(cudaMemsetAsync(equivariant.data(), 0, equivariant.size() * sizeof(float), stream),
             "clear equivariant messages");
  score_tile<<<tiles(in.slots()), tile_threads, 0, stream>>>(in, scratch.scores.data());
  gather_messages<<<tiles(in.slots()), tile_threads, 0, stream>>>(
      in, scratch.scores.data(), invariant.data(), equivariant.data());
  check_cuda(cudaGetLastError(), "launch tiled attention forward");
}

namespace {

// dev_18: longest segment one warp processes (SO3LR_STAGE6_SEGMENT_MAX_EDGES).
std::size_t segment_max_edges() {
  static const std::size_t value = [] {
    const char *raw = std::getenv("SO3LR_STAGE6_SEGMENT_MAX_EDGES");
    if (raw == nullptr || *raw == '\0') return std::size_t(64);
    char *end = nullptr;
    const long parsed = std::strtol(raw, &end, 10);
    if (end == raw || *end != '\0' || parsed < 1)
      throw std::runtime_error("SO3LR_STAGE6_SEGMENT_MAX_EDGES must be a positive integer");
    return static_cast<std::size_t>(parsed);
  }();
  return value;
}

// First edge of every segment, then the edge count. A segment is a run of
// equal receivers, split into pieces of at most segment_max_edges() edges
// (dev_18): the dummy tail of the padded edge buffer is a single long run.
std::size_t build_segments(const IndexView &receivers, std::size_t edges, const Scratch &scratch) {
  const auto ensure = [edges](IndexView &view, const char *label) {
    if (view.extent(0) < edges + 1)
      view = IndexView(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)),
                       edges + edges / 10 + 64);
  };
  ensure(scratch.segment_starts, "s6_segment_starts");
  ensure(scratch.segment_runs, "s6_segment_runs");
  const auto runs = scratch.segment_runs;
  std::size_t run_count = 0;
  if (edges != 0)
    Kokkos::parallel_scan("s6_segment_runs", Kokkos::RangePolicy<>(0, edges),
        KOKKOS_LAMBDA(const std::size_t edge, std::size_t &offset, const bool final) {
          if (edge == 0 || receivers(edge) != receivers(edge - 1)) {
            if (final) runs(offset) = edge;
            ++offset;
          }
        }, run_count);
  Kokkos::deep_copy(Kokkos::subview(runs, run_count), edges);
  const std::size_t limit = segment_max_edges();
  const auto starts = scratch.segment_starts;
  std::size_t count = 0;
  if (run_count != 0)
    Kokkos::parallel_scan("s6_segment_pieces", Kokkos::RangePolicy<>(0, run_count),
        KOKKOS_LAMBDA(const std::size_t run, std::size_t &offset, const bool final) {
          const std::size_t begin = runs(run);
          const std::size_t pieces = (runs(run + 1) - begin + limit - 1) / limit;
          if (final)
            for (std::size_t piece = 0; piece < pieces; ++piece)
              starts(offset + piece) = begin + piece * limit;
          offset += pieces;
        }, count);
  Kokkos::deep_copy(Kokkos::subview(starts, count), edges);
  static bool reported = false;
  if (!reported) {
    std::size_t longest = 0;
    if (run_count != 0)
      Kokkos::parallel_reduce("s6_segment_longest_run", Kokkos::RangePolicy<>(0, run_count),
          KOKKOS_LAMBDA(const std::size_t run, std::size_t &value) {
            const std::size_t length = runs(run + 1) - runs(run);
            if (length > value) value = length;
          }, Kokkos::Max<std::size_t>(longest));
    std::fprintf(stderr,
                 "SO3LR_STAGE6_DEV18_SEGMENTS edges=%zu runs=%zu segments=%zu longest_run=%zu "
                 "max_edges=%zu\n", edges, run_count, count, longest, limit);
    std::fflush(stderr);
    reported = true;
  }
  scratch.segments = count;
  scratch.segment_edges = edges;
  return count;
}

void check_repeats(const Inputs &input, const Scratch &scratch) {
  if (scratch.repeats_checked) return;
  const auto repeats = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), input.repeats);
  for (std::size_t head = 0; head < repeats.extent(0); ++head)
    if (repeats(head) > warp_size)
      throw std::runtime_error("SO3LR segment attention supports at most 32 degree channels per head");
  if (input.feature_width != input.heads * warp_size)
    throw std::runtime_error("SO3LR segment attention requires 32 channels per head");
  scratch.repeats_checked = true;
}

}  // namespace

bool segment_supported(const Inputs &input, const Scratch &scratch) {
  if (scratch.segment_support < 0) {
    bool ok = input.feature_width == input.heads * warp_size;
    const auto repeats = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), input.repeats);
    for (std::size_t head = 0; head < repeats.extent(0); ++head)
      if (repeats(head) > warp_size) ok = false;
    scratch.segment_support = ok ? 1 : 0;
    if (!ok)
      std::fprintf(stderr, "SO3LR_STAGE6_DEV18_SEGMENT_FALLBACK reason=head_shape\n");
  }
  return scratch.segment_support == 1;
}

void segment_forward(const Inputs &input, Scratch &scratch, const FloatView &invariant,
                     const FloatView &equivariant) {
  const auto in = device_input(input);
  check_repeats(input, scratch);
  scratch.resize(in.slots());
  const auto segments = build_segments(input.receivers, in.edges, scratch);
  scratch.segments_fresh = true;
  const auto stream = Kokkos::Cuda().cuda_stream();
  check_cuda(cudaMemsetAsync(invariant.data(), 0, invariant.size() * sizeof(float), stream),
             "clear invariant messages");
  check_cuda(cudaMemsetAsync(equivariant.data(), 0, equivariant.size() * sizeof(float), stream),
             "clear equivariant messages");
  if (segments != 0)
    segment_forward_kernel<<<tiles(segments * in.heads), tile_threads, 0, stream>>>(
        in, scratch.segment_starts.data(), segments, scratch.scores.data(), invariant.data(),
        equivariant.data());
  check_cuda(cudaGetLastError(), "launch segment attention forward");
}

void reverse(const Inputs &input, const Scratch &scratch,
             const FloatView &upstream_inv, const FloatView &upstream_ev,
             const std::array<FloatView, 5> &grad_qkv, const FloatView &grad_filter_inv,
             const FloatView &grad_filter_ev, const FloatView &grad_sh,
             const FloatView &grad_cutoff_heads, const FloatView &grad_cutoff) {
  const auto in = device_input(input);
  const auto stream = Kokkos::Cuda().cuda_stream();
  if (scratch.scores.extent(0) != 2 * in.slots())
    throw std::runtime_error("SO3LR tiled attention reverse requires its forward scores");

  for (const auto &grad : grad_qkv)
    check_cuda(cudaMemsetAsync(grad.data(), 0, grad.size() * sizeof(float), stream),
               "clear QKV adjoints");
  const ReverseData g{upstream_inv.data(), upstream_ev.data(), grad_qkv[0].data(),
                      grad_qkv[1].data(), grad_qkv[2].data(), grad_qkv[3].data(),
                      grad_qkv[4].data(), grad_filter_inv.data(), grad_filter_ev.data(),
                      grad_sh.data(), grad_cutoff_heads.data()};
  if ((segment_enabled() || segment_reverse_enabled()) && segment_supported(input, scratch)) {
    if (!scratch.segments_fresh) {
      // dev_18: this call's forward pass did not build the segments (scatter or
      // tiled forward); the padded edge count cannot tell stale segments apart.
      check_repeats(input, scratch);
      build_segments(input.receivers, in.edges, scratch);
    }
    scratch.segments_fresh = false;
    if (scratch.segment_edges != in.edges)
      throw std::runtime_error("SO3LR segment attention reverse requires its forward segments");
    if (scratch.segments != 0)
      segment_reverse_kernel<<<tiles(scratch.segments * in.heads), tile_threads, 0, stream>>>(
          in, g, scratch.segment_starts.data(), scratch.segments, scratch.scores.data());
  } else {
    reverse_tile<<<tiles(in.slots()), tile_threads, 0, stream>>>(
        in, g, scratch.scores.data(), scratch.score_adjoints.data());
    gather_q<<<tiles(in.slots()), tile_threads, 0, stream>>>(
        in, scratch.score_adjoints.data(), g.q_inv, g.q_ev);
  }
  check_cuda(cudaGetLastError(), "launch tiled attention reverse");
  Kokkos::parallel_for("s6_tiled_reduce_cutoff", Kokkos::RangePolicy<>(0, in.edges),
      KOKKOS_LAMBDA(const std::size_t edge) {
        float total = 0.0f;
        for (std::size_t head = 0; head < in.heads; ++head)
          total += g.cutoff_heads[edge * in.heads + head];
        grad_cutoff(edge) = total;
      });
}

}  // namespace so3lr::stage6_fp32::tiled
