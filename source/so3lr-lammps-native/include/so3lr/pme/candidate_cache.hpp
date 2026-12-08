#pragma once
#include "so3lr/pme/replicated_frame.hpp"
#include <chrono>
#include <cstdlib>
#include <iterator>
#include <string>
#include <utility>

namespace so3lr_pme::candidate_keys {
using Clock=std::chrono::steady_clock;
inline double ms(Clock::time_point a,Clock::time_point b) {
  return std::chrono::duration<double,std::milli>(b-a).count();
}
struct PreparationTiming {
  double lookup_ms=0,encode_ms=0,sort_ms=0,mpi_ms=0,merge_ms=0,decode_ms=0,total_ms=0;
};

// Flattening a canonical (a,b) as a*N+b preserves lexicographic order exactly.
// Unsigned arithmetic and a checked N^2 bound avoid collisions/overflow.
inline void radix_sort(std::vector<unsigned long long> &values,
                       std::vector<unsigned long long> &scratch) {
  if(values.size()<2)return;
  const auto largest=*std::max_element(values.begin(),values.end());
  scratch.resize(values.size());
  for(unsigned shift=0;shift<64&&(largest>>shift);shift+=8) {
    std::array<std::size_t,256> count{};
    for(auto x:values)++count[(x>>shift)&255u];
    std::size_t offset=0;
    for(auto &c:count){const auto n=c;c=offset;offset+=n;}
    for(auto x:values)scratch[count[(x>>shift)&255u]++]=x;
    values.swap(scratch);
  }
}

struct CandidateCache:so3lr_pme::ownership::CandidateCache {
  PreparationTiming timing;
  bool dev22_encoded=false,dev22_configured=false,dev22_merged=false;
  std::size_t dev22_count=0;
  const std::vector<unsigned long long>&encoded_pairs() const {return dev22_merged?merged:keys;}
  std::vector<std::size_t> graph_rows;
  std::vector<unsigned long long> keys,scratch,gathered,merged,merge_right,merge_final;
  static bool enabled() {
    const char *p=std::getenv("SO3LR_PME_CANDIDATE_POLICY");
    if(!p||std::string(p)=="optimized")return true;
    if(std::string(p)=="baseline")return false;
    throw std::runtime_error("dev16 candidate policy must be baseline or optimized");
  }
  template<class Tags,class Indices>
  bool refresh(bool topology_hit,const so3lr_pme::ownership::Frame &frame,
               const Tags &graph_tags,const Indices &senders,const Indices &receivers,MPI_Comm world,bool encoded=false) {
    using namespace so3lr_pme::ownership;
    require(!dev22_configured||dev22_encoded==encoded,"dev22 live cache policy change");
    dev22_configured=true;dev22_encoded=encoded;
    require(!encoded||enabled(),"dev22 packed staging requires optimized candidate policy");
    timing={};const auto start=Clock::now();
    if(!enabled()) {
      const bool hit=so3lr_pme::ownership::CandidateCache::refresh(topology_hit,frame,graph_tags,senders,receivers,world);
      dev22_count=pairs.size();timing.total_ms=ms(start,Clock::now());return hit;
    }
    const int local_hit=valid&&topology_hit&&tags==frame.tags;int global_hit=0;
    // Keep the collective even when a rank locally sees a hit: migration or a
    // topology miss on ANY rank must invalidate every replicated candidate set.
    mpi(MPI_Allreduce(&local_hit,&global_hit,1,MPI_INT,MPI_MIN,world),"dev16 candidate epoch agreement");
    if(global_hit){++hits;timing.total_ms=ms(start,Clock::now());return true;}
    require(senders.size()==receivers.size(),"dev16 candidate endpoints mismatch");
    const auto n=static_cast<unsigned long long>(frame.tags.size());
    require(n>0&&n<=std::numeric_limits<unsigned long long>::max()/n,"dev16 pair key overflow");
    const auto lookup_start=Clock::now();
    // Look up each ghost/owned graph NODE once, not twice for every EDGE.
    graph_rows.resize(graph_tags.size());
    for(std::size_t i=0;i<graph_tags.size();++i) {
      const auto found=frame.index.find(graph_tags[i]);
      graph_rows[i]=found==frame.index.end()?std::numeric_limits<std::size_t>::max():found->second;
    }
    const auto encode_start=Clock::now();
    keys.clear();keys.reserve(senders.size());
    for(std::size_t e=0;e<senders.size();++e) {
      require(senders[e]<graph_rows.size()&&receivers[e]<graph_rows.size(),"dev16 candidate graph bounds");
      const auto a=graph_rows[senders[e]],b=graph_rows[receivers[e]];
      require(a<n&&b<n,"dev16 canonical row bounds");
      if(a!=b)keys.push_back(std::min(a,b)*n+std::max(a,b));
    }
    const auto sort_start=Clock::now();
    radix_sort(keys,scratch);keys.erase(std::unique(keys.begin(),keys.end()),keys.end());
    const auto mpi_start=Clock::now();
    const std::vector<unsigned long long> *global=&keys;
    Clock::time_point merge_start=mpi_start,decode_start=mpi_start;
    if(frame.ranks>1) {
      // Send ONE integer per pair, rather than two, then linearly merge the
      // already-sorted rank runs. No second global comparison sort is needed.
      const auto l=layout(keys.size(),world);gathered.resize(l.total);
      mpi(MPI_Allgatherv(keys.data(),checked_count(keys.size()),MPI_UNSIGNED_LONG_LONG,
          gathered.data(),l.counts.data(),l.offsets.data(),MPI_UNSIGNED_LONG_LONG,world),"dev16 gather sorted candidate keys");
      merge_start=Clock::now();
      merged.clear();merged.reserve(gathered.size());
      if(frame.ranks==2) {
        // Preserve the accepted two-rank path exactly.
        const auto middle=gathered.begin()+l.offsets[1];
        std::set_union(gathered.begin(),middle,middle,gathered.end(),std::back_inserter(merged));
      }else if(frame.ranks==4){
        // Balanced sorted unions: (0 U 1) U (2 U 3). Empty and overlapping
        // rank runs remain valid; exact lexicographic pair ordering is kept.
        const auto begin=[&](int r){return gathered.begin()+l.offsets[r];};
        const auto end=[&](int r){return begin(r)+l.counts[r];};
        std::set_union(begin(0),end(0),begin(1),end(1),std::back_inserter(merged));
        merge_right.clear();merge_right.reserve(l.counts[2]+l.counts[3]);
        std::set_union(begin(2),end(2),begin(3),end(3),std::back_inserter(merge_right));
        merge_final.clear();merge_final.reserve(merged.size()+merge_right.size());
        std::set_union(merged.begin(),merged.end(),merge_right.begin(),merge_right.end(),std::back_inserter(merge_final));
        merged.swap(merge_final);
      }else{
        // Tree of exact sorted unions. Carry an unpaired run forward so the
        // same merge covers all ranks, including odd communicator sizes.
        std::vector<std::vector<unsigned long long>> level;
        level.reserve((l.counts.size()+1)/2);
        std::size_t rank=0;
        for(;rank+1<l.counts.size();rank+=2) {
          auto &v=level.emplace_back();
          v.reserve(static_cast<std::size_t>(l.counts[rank])+l.counts[rank+1]);
          const auto a=gathered.begin()+l.offsets[rank],b=gathered.begin()+l.offsets[rank+1];
          std::set_union(a,a+l.counts[rank],b,b+l.counts[rank+1],std::back_inserter(v));
        }
        if(rank<l.counts.size()) {
          const auto begin=gathered.begin()+l.offsets[rank];
          level.emplace_back(begin,begin+l.counts[rank]);
        }
        while(level.size()>1) {
          std::vector<std::vector<unsigned long long>> next;
          next.reserve((level.size()+1)/2);
          std::size_t r=0;
          for(;r+1<level.size();r+=2) {
            auto &v=next.emplace_back();
            v.reserve(level[r].size()+level[r+1].size());
            std::set_union(level[r].begin(),level[r].end(),level[r+1].begin(),level[r+1].end(),std::back_inserter(v));
          }
          if(r<level.size()) next.push_back(std::move(level[r]));
          level.swap(next);
        }
        merged.swap(level.front());
      }
      global=&merged;decode_start=Clock::now();
    }else{
      // A serial frame is already complete and sorted: no gather, extra copy,
      // decode/re-encode or second sort. Decoding to the unchanged API remains.
      decode_start=Clock::now();merge_start=decode_start;
    }
    dev22_count=global->size();dev22_merged=frame.ranks>1;
    if(encoded) {
      // The complete, sorted canonical keys ALREADY exist in keys/merged.
      // Keep that storage; do not decode/copy pairs on the critical host path.
      pairs.clear();
    }else {
    pairs.resize(global->size());
    for(std::size_t i=0;i<global->size();++i) {
      const auto a=(*global)[i]/n,b=(*global)[i]%n;
      require(a<b&&b<n,"dev16 decoded global pair bounds");
      pairs[i]={static_cast<std::size_t>(a),static_cast<std::size_t>(b)};
    }
    }
    tags=frame.tags;valid=true;++builds;const auto done=Clock::now();
    timing.lookup_ms=ms(lookup_start,encode_start);timing.encode_ms=ms(encode_start,sort_start);
    timing.sort_ms=ms(sort_start,mpi_start);timing.mpi_ms=frame.ranks>1?ms(mpi_start,merge_start):0;
    timing.merge_ms=frame.ranks>1?ms(merge_start,decode_start):0;timing.decode_ms=ms(decode_start,done);
    timing.total_ms=ms(start,done);return false;
  }
};
}
