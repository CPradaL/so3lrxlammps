#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace so3lr_pme::candidates {
// Topology only. No coordinates, distances, fields, cell, or active cutoff mask.
// Owned by one Pair; callers must pass the skin-expanded LAMMPS candidate graph.
struct PairCandidateCache {
  std::vector<std::pair<std::size_t,std::size_t>> pairs;
  std::vector<std::int64_t> owned_tags;
  std::size_t builds=0,hits=0;
  bool valid=false;

  template<class Tags,class Indices>
  bool refresh(bool topology_hit,const Tags &atom_tags,std::size_t nlocal,
               const Tags &graph_tags,const Indices &senders,const Indices &receivers) {
    if (!nlocal || atom_tags.size()<nlocal || graph_tags.size()<nlocal || senders.size()!=receivers.size())
      throw std::runtime_error("dev8 invalid candidate graph sizes");
    // If the upstream graph ever misses an owned-order change, fail explicitly
    // rather than quietly attaching a correct PME calculation to stale SR data.
    if (!std::equal(atom_tags.begin(),atom_tags.begin()+nlocal,graph_tags.begin()))
      throw std::runtime_error("dev8 candidate graph owned prefix is stale");
    const bool same_owned=owned_tags.size()==nlocal &&
      std::equal(owned_tags.begin(),owned_tags.end(),atom_tags.begin());
    if (valid && topology_hit && same_owned) { ++hits; return true; }
    valid=false;
    std::unordered_map<std::int64_t,std::size_t> owned;
    owned.reserve(nlocal);
    for (std::size_t i=0;i<nlocal;++i)
      if (!owned.emplace(atom_tags[i],i).second) throw std::runtime_error("dev8 duplicate owned tag");
    pairs.clear(); pairs.reserve(senders.size());
    for (std::size_t p=0;p<senders.size();++p) {
      const auto i=senders[p],j=receivers[p];
      if (i>=graph_tags.size() || j>=graph_tags.size()) throw std::runtime_error("dev8 invalid candidate endpoint");
      const auto a=owned.at(graph_tags[i]),b=owned.at(graph_tags[j]);
      if (a!=b) pairs.emplace_back(std::min(a,b),std::max(a,b));
    }
    std::sort(pairs.begin(),pairs.end());
    pairs.erase(std::unique(pairs.begin(),pairs.end()),pairs.end());
    owned_tags.assign(atom_tags.begin(),atom_tags.begin()+nlocal);
    valid=true; ++builds; return false;
  }
};
}
