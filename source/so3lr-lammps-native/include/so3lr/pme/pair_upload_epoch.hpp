#pragma once
#include <cstddef>
namespace so3lr_pme::active {
// The Pair's topology-build counter is the content version, not a pointer or
// pair-count heuristic. Epoch zero deliberately disables reuse for probes.
struct PairUploadEpoch {
  std::size_t generation=0,nodes=0,pairs=0;
  bool valid=false;
  bool matches(std::size_t n,std::size_t count,std::size_t version) const {
    return valid && version!=0 && version==generation && n==nodes && count==pairs;
  }
  void commit(std::size_t n,std::size_t count,std::size_t version) {
    nodes=n; pairs=count; generation=version; valid=true;
  }
};
}
