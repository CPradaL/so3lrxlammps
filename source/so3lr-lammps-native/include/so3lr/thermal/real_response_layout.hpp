#pragma once
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

namespace so3lr::thermal {

inline bool reduce_current_real_response()
{
  const char* value = std::getenv("SO3LR_CURRENT_REDUCE_REAL_RESPONSE");
  if (!value || (value[0] == '1' && value[1] == '\0')) return true;
  if (value[0] == '0' && value[1] == '\0') return false;
  throw std::runtime_error("SO3LR_CURRENT_REDUCE_REAL_RESPONSE must be 0 or 1");
}

// MPI_Reduce_scatter expects one contiguous segment per destination rank.
// Preserve global node order within each segment. Each node has four
// moment rows for each of the charge, Hirshfeld and C6 response heads.
struct RealResponseLayout {
  static constexpr int rows = 12;
  std::vector<std::size_t> slots;
  std::vector<std::size_t> local_nodes;
  std::vector<int> receive_counts;

  RealResponseLayout(const std::vector<int>& owners, int rank, int ranks)
  {
    if (rank < 0 || rank >= ranks || owners.empty() ||
        owners.size() > static_cast<std::size_t>(std::numeric_limits<int>::max() / rows))
      throw std::runtime_error("real-response layout shape");
    receive_counts.assign(ranks, 0);
    for (int owner : owners) {
      if (owner < 0 || owner >= ranks)
        throw std::runtime_error("real-response layout owner outside world");
      receive_counts[owner] += rows;
    }
    std::vector<std::size_t> next(ranks, 0);
    for (int peer = 1; peer < ranks; ++peer)
      next[peer] = next[peer - 1] + receive_counts[peer - 1] / rows;
    slots.resize(owners.size());
    local_nodes.reserve(receive_counts[rank] / rows);
    for (std::size_t node = 0; node < owners.size(); ++node) {
      const int owner = owners[node];
      slots[node] = next[owner]++;
      if (owner == rank) local_nodes.push_back(node);
    }
  }
};

} // namespace so3lr::thermal
