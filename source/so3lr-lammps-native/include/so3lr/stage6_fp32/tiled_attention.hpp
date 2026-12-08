#pragma once

#include <Kokkos_Core.hpp>

#include <array>
#include <chrono>
#include <cstddef>

namespace so3lr::stage6_fp32::tiled {

using FloatView = Kokkos::View<float *>;
using IndexView = Kokkos::View<std::size_t *>;

struct Scratch {
  FloatView scores;
  FloatView score_adjoints;
  // SO3LR_STAGE6_DEV14_SEGMENT_ATTENTION: first edge of each receiver
  // segment, followed by the edge count; valid for segment_edges edges.
  // dev_15: also built by the reverse pass, which sees a const Scratch.
  mutable IndexView segment_starts;
  mutable std::size_t segments = 0;
  mutable std::size_t segment_edges = static_cast<std::size_t>(-1);
  mutable bool repeats_checked = false;
  // dev_18: receiver runs before splitting, whether this call's forward pass
  // built the segments, and whether the model shape suits the segment kernels.
  mutable IndexView segment_runs;
  mutable bool segments_fresh = false;
  mutable int segment_support = -1;
  bool forward_audited = false;
  bool reverse_audited = false;
  void resize(std::size_t slots);
};

struct Inputs {
  std::array<FloatView, 5> qkv;
  FloatView filter_inv, filter_ev, sh, cutoff;
  IndexView senders, receivers, repeats, offsets;
  std::size_t feature_width, equivariant_width, heads;
  float norm_inv, norm_ev;
};

bool enabled();
bool reverse_only_enabled();
bool all_blocks_enabled();
bool segment_enabled();
bool segment_reverse_enabled();
void report_mode(std::size_t block, const char *mode);
bool audit_requested();
void audit_views(const char *label, const FloatView &reference, const FloatView &candidate,
                 std::size_t block);
void audit_scores(const Inputs &input, const Scratch &scratch, std::size_t block);
void audit_messages(const Inputs &input, const Scratch &scratch, const FloatView &invariant,
                    const FloatView &equivariant, std::size_t block);
void report_scatter_repeat(const FloatView &inv, const FloatView &ev,
                           const FloatView &inv_repeat, const FloatView &ev_repeat,
                           std::size_t block);

class Profile {
 public:
  Profile(const char *phase, bool tiled, std::size_t &counter, std::size_t block,
          bool enabled = true);
  void finish() const;

 private:
  const char *phase_;
  bool tiled_;
  std::size_t block_;
  std::size_t call_ = 0;
  bool sample_ = false;
  std::chrono::steady_clock::time_point start_;
};

void forward(const Inputs &input, Scratch &scratch, const FloatView &invariant,
             const FloatView &equivariant);
// Fused receiver-segment forward: saves the unweighted scores in scratch.
void segment_forward(const Inputs &input, Scratch &scratch, const FloatView &invariant,
                     const FloatView &equivariant);
// dev_18: 32 channels and at most 32 degree channels per head (no throw).
bool segment_supported(const Inputs &input, const Scratch &scratch);
void reverse(const Inputs &input, const Scratch &scratch,
             const FloatView &upstream_inv, const FloatView &upstream_ev,
             const std::array<FloatView, 5> &grad_qkv, const FloatView &grad_filter_inv,
             const FloatView &grad_filter_ev, const FloatView &grad_sh,
             const FloatView &grad_cutoff_heads, const FloatView &grad_cutoff);

}  // namespace so3lr::stage6_fp32::tiled
