#pragma once

#include "so3lr/stage6_fp32/radial_polynomial.hpp"

#include <Kokkos_Core.hpp>
#include <cstdlib>
#include <cstring>

namespace so3lr::stage6_fp32::radial {

using View = Kokkos::View<float *>;

inline bool enabled() {
  static const bool active = [] {
    const char *value = std::getenv("SO3LR_STAGE6_RADIAL_TABLE");
    // 0.7.0-rc1: on by default; SO3LR_STAGE6_RADIAL_TABLE=0 turns it off.
    if (value == nullptr) return true;
    if (std::strcmp(value, "0") == 0) return false;
    if (std::strcmp(value, "1") == 0) return true;
    throw std::runtime_error("SO3LR_STAGE6_RADIAL_TABLE must be 0 or 1");
  }();
  return active;
}

struct Coordinate {
  std::size_t bin;
  float fraction;
  bool active_slope;
};

struct Table {
  View coefficients;
  std::size_t width = 0;
  float lower = 0.0f, inverse_spacing = 0.0f;

  static Table build(const NativeModel &model, std::size_t block, bool invariant) {
    const Filter filter(model, block, invariant);
    const auto data = filter.coefficients();
    const auto grid = filter.grid();
    Table table{View("so3lr_radial_hermite_coefficients", data.size()), filter.width(),
                static_cast<float>(grid.lower), static_cast<float>(1.0 / grid.spacing)};
    auto host = Kokkos::create_mirror_view(table.coefficients);
    std::copy(data.begin(), data.end(), host.data());
    Kokkos::deep_copy(table.coefficients, host);
    return table;
  }

  KOKKOS_INLINE_FUNCTION Coordinate coordinate(float distance) const {
    const float scaled = (distance - lower) * inverse_spacing;
    if (scaled <= 0.0f) return {0, 0.0f, false};
    if (scaled >= intervals) return {intervals - 1, 1.0f, false};
    const auto bin = static_cast<std::size_t>(scaled);
    return {bin, scaled - static_cast<float>(bin), true};
  }

  KOKKOS_INLINE_FUNCTION float value(Coordinate coord, std::size_t channel) const {
    const std::size_t i = coord.bin * 4 * width + channel;
    const float t = coord.fraction;
    return coefficients(i) + t * (coefficients(i + width) +
        t * (coefficients(i + 2 * width) + t * coefficients(i + 3 * width)));
  }

  KOKKOS_INLINE_FUNCTION float slope(Coordinate coord, std::size_t channel) const {
    if (!coord.active_slope) return 0.0f;
    const std::size_t i = coord.bin * 4 * width + channel;
    const float t = coord.fraction;
    return inverse_spacing * (coefficients(i + width) +
        t * (2.0f * coefficients(i + 2 * width) + t * 3.0f * coefficients(i + 3 * width)));
  }
};

// Factor the physical quintic to avoid cancellation near r = cutoff.
KOKKOS_INLINE_FUNCTION float physical_cutoff(float r, float cutoff_radius) {
  if (r >= cutoff_radius) return 0.0f;
  const float x = r / cutoff_radius;
  const float y = (cutoff_radius - r) / cutoff_radius;
  return y * y * y * (1.0f + x * (3.0f + 6.0f * x));
}

KOKKOS_INLINE_FUNCTION float physical_cutoff_slope(float r, float cutoff_radius) {
  if (r >= cutoff_radius) return 0.0f;
  const float x = r / cutoff_radius;
  const float y = (cutoff_radius - r) / cutoff_radius;
  return -30.0f * x * x * y * y / cutoff_radius;
}

inline void prepare_cutoff(const View &distances, float cutoff_radius, const View &cutoff) {
  Kokkos::parallel_for(
      "so3lr_table_physical_cutoff", Kokkos::RangePolicy<>(0, distances.extent(0)),
      KOKKOS_LAMBDA(const std::size_t edge) {
        cutoff(edge) = physical_cutoff(distances(edge), cutoff_radius);
      });
}

inline void forward(const Table &table, const View &distances, const View &descriptor,
                    const View &output) {
  const bool mapped = descriptor.extent(0) != 0;
  const View radial_distances = mapped ? descriptor : distances;
  Kokkos::parallel_for(
      "so3lr_table_radial_values", Kokkos::RangePolicy<>(0, output.extent(0)),
      KOKKOS_LAMBDA(const std::size_t i) {
        const auto coord = table.coordinate(radial_distances(i / table.width));
        output(i) = table.value(coord, i % table.width);
      });
}

// SO3LR_STAGE6_DEV22: the table write with the filter's per-channel additions
// folded in, in the order of the separate passes (first add_a, then add_b).
inline void forward_with_additions(const Table &table, const View &distances,
                                   const View &descriptor, const View &output,
                                   const View &add_a, const View &add_b) {
  const bool mapped = descriptor.extent(0) != 0;
  const View radial_distances = mapped ? descriptor : distances;
  const bool has_a = add_a.extent(0) != 0;
  const bool has_b = add_b.extent(0) != 0;
  if ((has_a && add_a.extent(0) != table.width) || (has_b && add_b.extent(0) != table.width))
    throw std::runtime_error("SO3LR dev22 filter addition width differs from the radial table");
  Kokkos::parallel_for(
      "so3lr_table_radial_values_folded", Kokkos::RangePolicy<>(0, output.extent(0)),
      KOKKOS_LAMBDA(const std::size_t i) {
        const auto coord = table.coordinate(radial_distances(i / table.width));
        const std::size_t channel = i % table.width;
        float value = table.value(coord, channel);
        if (has_a) value += add_a(channel);
        if (has_b) value += add_b(channel);
        output(i) = value;
      });
}

inline void reverse(const Table &inv, const Table &ev, const View &distances,
                    const View &descriptor, const View &descriptor_slope, float cutoff,
                    const View &grad_inv, const View &grad_ev, const View &grad_cutoff,
                    const View &grad_distance) {
  const bool mapped = descriptor.extent(0) != 0;
  using Policy = Kokkos::TeamPolicy<>;
  Kokkos::parallel_for(
      "so3lr_table_radial_vjp", Policy(distances.extent(0), 32),
      KOKKOS_LAMBDA(const Policy::member_type &team) {
        const std::size_t edge = team.league_rank();
        const float r = distances(edge);
        const auto coord = inv.coordinate(mapped ? descriptor(edge) : r);
        const auto offset = edge * inv.width;
        float sum = 0.0f;
        Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team, inv.width),
            [&](const std::size_t c, float &lane_sum) {
              lane_sum += grad_inv(offset + c) * inv.slope(coord, c) +
                          grad_ev(offset + c) * ev.slope(coord, c);
            }, sum);
        Kokkos::single(Kokkos::PerTeam(team), [&] {
          const float dcutoff = physical_cutoff_slope(r, cutoff);
          grad_distance(edge) = sum * (mapped ? descriptor_slope(edge) : 1.0f) +
                                grad_cutoff(edge) * dcutoff;
        });
      });
}

}  // namespace so3lr::stage6_fp32::radial
