#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace thermal28 {

using Shift = std::array<int, 3>;
using Key = std::pair<std::size_t, Shift>;

struct NeighborImage {
  Key sender;
  double distance_squared;
};

class PeriodicNeighbors {
public:
  PeriodicNeighbors(const std::vector<double>& positions, const std::array<double, 3>& lengths,
                    double bin_width, double cutoff)
      : positions_(positions), lengths_(lengths), cutoff_(cutoff) {
    if (positions.empty() || positions.size() % 3 != 0 || !std::isfinite(bin_width) ||
        !std::isfinite(cutoff) || bin_width <= 0. || cutoff <= 0.)
      throw std::runtime_error("invalid periodic neighbor parameters");
    for (int axis = 0; axis < 3; ++axis) {
      const double bins = std::max(1., std::ceil(lengths_[axis] / bin_width));
      if (!std::isfinite(lengths_[axis]) || lengths_[axis] <= cutoff ||
          bins > std::numeric_limits<int>::max() / 4)
        throw std::runtime_error("invalid periodic neighbor box");
      count_[axis] = static_cast<int>(bins);
      width_[axis] = lengths_[axis] / count_[axis];
    }
    // dev 43: flat cell array (was std::map<cell, atoms>).
    cells_.resize(static_cast<std::size_t>(count_[0]) * count_[1] * count_[2]);
    for (std::size_t atom = 0; atom < positions.size() / 3; ++atom) {
      Shift cell{};
      for (int axis = 0; axis < 3; ++axis) {
        const double coordinate = positions[3 * atom + axis];
        if (!std::isfinite(coordinate) || coordinate < 0. || coordinate >= lengths_[axis])
          throw std::runtime_error("periodic neighbor coordinates must be wrapped");
        cell[axis] = std::min(count_[axis] - 1, bin(coordinate, axis));
      }
      cells_[cell_index(cell)].push_back(atom);
    }
  }

  std::vector<NeighborImage> neighbors(std::size_t receiver, std::size_t& candidate_tests) const {
    if (receiver >= positions_.size() / 3)
      throw std::runtime_error("periodic neighbor receiver is out of range");
    Shift low{}, high{};
    for (int axis = 0; axis < 3; ++axis) {
      const double coordinate = positions_[3 * receiver + axis];
      low[axis] = bin(coordinate - cutoff_, axis);
      high[axis] = bin(coordinate + cutoff_, axis);
    }
    std::vector<NeighborImage> result;
    for (int x = low[0]; x <= high[0]; ++x)
      for (int y = low[1]; y <= high[1]; ++y)
        for (int z = low[2]; z <= high[2]; ++z) {
          const auto [ix, sx] = periodic_bin(x, count_[0]);
          const auto [iy, sy] = periodic_bin(y, count_[1]);
          const auto [iz, sz] = periodic_bin(z, count_[2]);
          const auto& members = cells_[cell_index({ix, iy, iz})];
          if (members.empty()) continue;
          const Shift image{sx, sy, sz};
          for (const auto sender : members) {
            if (receiver == sender && image == Shift{}) continue;
            ++candidate_tests;
            double r2 = 0.;
            for (int axis = 0; axis < 3; ++axis) {
              const double d = positions_[3 * receiver + axis] - positions_[3 * sender + axis]
                               - lengths_[axis] * image[axis];
              r2 += d * d;
            }
            if (r2 < 1e-10) throw std::runtime_error("coincident periodic atoms");
            if (r2 < cutoff_ * cutoff_) result.push_back({{sender, image}, r2});
          }
        }
    std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) {return a.sender < b.sender;});
    return result;
  }

private:
  int bin(double x, int axis) const {return static_cast<int>(std::floor(x / width_[axis]));}

  std::size_t cell_index(const Shift& cell) const {
    return (static_cast<std::size_t>(cell[0]) * count_[1] + cell[1]) * count_[2] + cell[2];
  }

  static std::pair<int, int> periodic_bin(int cell, int count) {
    const int remainder = cell % count;
    const int wrapped = remainder < 0 ? remainder + count : remainder;
    return {wrapped, (cell - wrapped) / count};
  }

  const std::vector<double>& positions_;
  std::array<double, 3> lengths_, width_{};
  Shift count_{};
  double cutoff_;
  std::vector<std::vector<std::size_t>> cells_;
};

} // namespace thermal28
