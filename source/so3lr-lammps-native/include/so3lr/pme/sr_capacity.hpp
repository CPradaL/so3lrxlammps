#pragma once
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace so3lr::workspace_policy {
// Reserve policy only. Initial capacity matches the baseline exactly. On growth,
// avoid a 25%-larger computational extent for a tiny increase in active SR rows.
// LR workspace policy, graph cutoffs, all physics and device kernels are unchanged.
inline std::size_t retained_sr_capacity(std::size_t current,std::size_t required,
                                       std::size_t minimum_slack) {
  if(current>=required) return current;
  const auto max=std::numeric_limits<std::size_t>::max();
  if(required>max-minimum_slack) throw std::runtime_error("dev11 SR workspace capacity overflow");
  if(current==0) {
    const auto slack=std::max(minimum_slack,required/100);
    if(required>max-slack) throw std::runtime_error("dev11 SR workspace capacity overflow");
    return required+slack;
  }
  auto capacity=current;
  while(capacity<required) {
    const auto increment=std::max(minimum_slack,std::max<std::size_t>(capacity/100,1));
    if(capacity>max-increment) throw std::runtime_error("dev11 SR workspace capacity overflow");
    capacity+=increment;
  }
  return capacity;
}
}
