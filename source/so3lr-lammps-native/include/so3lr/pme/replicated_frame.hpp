#pragma once
#include <mpi.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace so3lr_pme::ownership {
inline void require(bool ok,const char *message) {
  if(!ok)throw std::runtime_error(message);
}
inline void mpi(int code,const char *what) {require(code==MPI_SUCCESS,what);}
inline int checked_count(std::size_t n) {
  require(n<=std::size_t(std::numeric_limits<int>::max()),"dev14 MPI count overflow");
  return int(n);
}
struct Layout {
  std::vector<int> counts,offsets;
  std::size_t total=0;
};
inline Layout layout(std::size_t local,MPI_Comm world) {
  int ranks=0;mpi(MPI_Comm_size(world,&ranks),"dev14 communicator size");
  Layout l;l.counts.resize(ranks);l.offsets.resize(ranks);
  const int n=checked_count(local);
  mpi(MPI_Allgather(&n,1,MPI_INT,l.counts.data(),1,MPI_INT,world),"dev14 gather counts");
  for(int r=0;r<ranks;++r) {
    require(l.counts[r]>=0,"dev14 negative MPI count");l.offsets[r]=checked_count(l.total);
    l.total+=std::size_t(l.counts[r]);checked_count(l.total);
  }
  return l;
}

// Eight doubles per owned atom: x,y,z,q,a0,C6,alpha_reference,C6_reference.
// No ghost rows are included. Sorting by immutable tag makes every rank agree
// on one canonical global frame even when ownership and local order change.
struct Frame {
  std::vector<long long> tags;
  std::unordered_map<long long,std::size_t> index;
  std::vector<std::size_t> owned_rows;
  std::vector<double> positions,charges,a0,c6,alpha_ref,c6_ref;
  int ranks=1,rank=0;
};
inline Frame gather_frame(const std::vector<long long> &local_tags,
                          const std::vector<double> &local_fields,
                          const std::array<double,3> &lengths,MPI_Comm world) {
  require(!local_tags.empty()&&local_fields.size()==8*local_tags.size(),"dev14 owned frame size mismatch/empty rank");
  Frame f;mpi(MPI_Comm_rank(world,&f.rank),"dev14 rank");mpi(MPI_Comm_size(world,&f.ranks),"dev14 size");
  double lo[3],hi[3];
  mpi(MPI_Allreduce(lengths.data(),lo,3,MPI_DOUBLE,MPI_MIN,world),"dev14 cell minimum");
  mpi(MPI_Allreduce(lengths.data(),hi,3,MPI_DOUBLE,MPI_MAX,world),"dev14 cell maximum");
  for(int a=0;a<3;++a)require(std::isfinite(lo[a])&&lo[a]>24&&hi[a]-lo[a]<1e-12,"dev14 inconsistent orthorhombic cells");
  const auto atoms=layout(local_tags.size(),world),fields=layout(local_fields.size(),world);
  std::vector<long long> tags(atoms.total);std::vector<double> values(fields.total);
  mpi(MPI_Allgatherv(local_tags.data(),checked_count(local_tags.size()),MPI_LONG_LONG,
      tags.data(),atoms.counts.data(),atoms.offsets.data(),MPI_LONG_LONG,world),"dev14 gather owned tags");
  mpi(MPI_Allgatherv(local_fields.data(),checked_count(local_fields.size()),MPI_DOUBLE,
      values.data(),fields.counts.data(),fields.offsets.data(),MPI_DOUBLE,world),"dev14 gather owned fields");
  require(fields.total==8*atoms.total,"dev14 global field size mismatch");
  std::vector<std::size_t> order(atoms.total);std::iota(order.begin(),order.end(),0);
  std::sort(order.begin(),order.end(),[&](auto a,auto b){return tags[a]<tags[b];});
  f.tags.resize(atoms.total);f.positions.resize(3*atoms.total);
  f.charges.resize(atoms.total);f.a0.resize(atoms.total);f.c6.resize(atoms.total);
  f.alpha_ref.resize(atoms.total);f.c6_ref.resize(atoms.total);
  for(std::size_t row=0;row<order.size();++row) {
    const auto old=order[row];const auto tag=tags[old];
    require(tag>0&&f.index.emplace(tag,row).second,"dev14 duplicate/invalid globally owned tag");
    f.tags[row]=tag;
    for(int k=0;k<8;++k)require(std::isfinite(values[8*old+k]),"dev14 nonfinite global input field");
    for(int c=0;c<3;++c)f.positions[3*row+c]=values[8*old+c];
    f.charges[row]=values[8*old+3];f.a0[row]=values[8*old+4];f.c6[row]=values[8*old+5];
    f.alpha_ref[row]=values[8*old+6];f.c6_ref[row]=values[8*old+7];
    require(f.a0[row]>0&&f.c6[row]>0&&f.alpha_ref[row]>0&&f.c6_ref[row]>0,"dev14 nonpositive dispersion field");
  }
  for(auto tag:local_tags)f.owned_rows.push_back(f.index.at(tag));
  require(std::abs(std::accumulate(f.charges.begin(),f.charges.end(),0.))<1e-7,"dev14 globally nonneutral charge");
  return f;
}

struct CandidateCache {
  std::vector<std::pair<std::size_t,std::size_t>> pairs;
  std::vector<long long> tags;
  std::size_t builds=0,hits=0;
  bool valid=false;
  template<class Tags,class Indices>
  bool refresh(bool topology_hit,const Frame &frame,const Tags &graph_tags,
               const Indices &senders,const Indices &receivers,MPI_Comm world) {
    const int local_hit=valid&&topology_hit&&tags==frame.tags;int global_hit=0;
    mpi(MPI_Allreduce(&local_hit,&global_hit,1,MPI_INT,MPI_MIN,world),"dev14 candidate epoch agreement");
    if(global_hit){++hits;return true;}
    require(senders.size()==receivers.size(),"dev14 candidate endpoints mismatch");
    std::vector<std::pair<std::size_t,std::size_t>> local;
    local.reserve(senders.size());
    for(std::size_t e=0;e<senders.size();++e) {
      require(senders[e]<graph_tags.size()&&receivers[e]<graph_tags.size(),"dev14 candidate graph bounds");
      const auto a=frame.index.at(graph_tags[senders[e]]),b=frame.index.at(graph_tags[receivers[e]]);
      if(a!=b)local.emplace_back(std::min(a,b),std::max(a,b));
    }
    std::sort(local.begin(),local.end());local.erase(std::unique(local.begin(),local.end()),local.end());
    std::vector<unsigned long long> packed;packed.reserve(2*local.size());
    for(const auto &p:local){packed.push_back(p.first);packed.push_back(p.second);}
    const auto l=layout(packed.size(),world);std::vector<unsigned long long> all(l.total);
    mpi(MPI_Allgatherv(packed.data(),checked_count(packed.size()),MPI_UNSIGNED_LONG_LONG,
        all.data(),l.counts.data(),l.offsets.data(),MPI_UNSIGNED_LONG_LONG,world),"dev14 gather candidate pairs");
    require(all.size()%2==0,"dev14 packed pair size");pairs.clear();pairs.reserve(all.size()/2);
    for(std::size_t i=0;i<all.size();i+=2) {
      require(all[i]<all[i+1]&&all[i+1]<frame.tags.size(),"dev14 global pair bounds");
      pairs.emplace_back(all[i],all[i+1]);
    }
    std::sort(pairs.begin(),pairs.end());pairs.erase(std::unique(pairs.begin(),pairs.end()),pairs.end());
    tags=frame.tags;valid=true;++builds;return false;
  }
};
inline std::vector<double> select_owned(const std::vector<double> &global,
                                       const Frame &f,std::size_t width=1) {
  require(global.size()==width*f.tags.size(),"dev14 correction field size mismatch");
  std::vector<double> local(width*f.owned_rows.size());
  for(std::size_t i=0;i<f.owned_rows.size();++i)
    for(std::size_t c=0;c<width;++c)local[width*i+c]=global[width*f.owned_rows[i]+c];
  return local;
}
inline std::array<double,6> share_virial(const std::array<double,6> &global,const Frame &f) {
  auto local=global;for(auto &v:local)v/=f.ranks;return local;
}
}
