#pragma once
#include "periodic_neighbors.hpp"
#include "current_api.hpp"
#include <array>
#include <map>
#include <vector>
#include <cmath>
#include <stdexcept>
#include <cstdint>
#include <unordered_map>
namespace thermal28 {
// dev 43: hash of an (atom, periodic image) key for the lifted-node index.
struct KeyHash {
  std::size_t operator()(const Key& key) const noexcept {
    std::uint64_t h = static_cast<std::uint64_t>(key.first);
    for (int a = 0; a < 3; ++a)
      h = h * 0x9E3779B97F4A7C15ULL +
          static_cast<std::uint64_t>(static_cast<std::int64_t>(key.second[a]) + 0x8000);
    h ^= h >> 31;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    return static_cast<std::size_t>(h);
  }
};
struct Graph {
  std::vector<double>P,mw;
  std::vector<std::int64_t>Z;
  std::vector<std::size_t>pid,S,T,LS,LT,mr,mn;
  std::vector<int>images,depth;
  std::size_t nr=0,roots=0;
  std::size_t sr_edges=0,lr_edges=0;
};
inline Graph build_graph(const std::vector<double>& R,const std::vector<std::int64_t>& species,const std::array<double,3>& L,bool materialize_normalizer=true,
    const std::vector<int>& owner={},int rank=-1,int ranks=0,bool binned_neighbors=true,bool centroid_lift=true,
    double sr_cutoff=4.5,double lr_cutoff=12.){
  const auto n=species.size();
  if(!n||n>(centroid_lift?64:so3lr::thermal::current_atom_limit)||R.size()!=3*n)
    throw std::runtime_error("current graph physical atom capacity");
  if(!std::isfinite(sr_cutoff)||!std::isfinite(lr_cutoff)||sr_cutoff<=0.||lr_cutoff<sr_cutoff)
    throw std::runtime_error("current graph cutoff");
  const double sr2=sr_cutoff*sr_cutoff,lr2=lr_cutoff*lr_cutoff;
  const std::size_t node_limit=centroid_lift?4096:100000,edge_limit=centroid_lift?65536:2000000;
  for(int a=0;a<3;++a)if(!std::isfinite(L[a])||L[a]<16.)throw std::runtime_error("current backend needs box lengths >=16A");
  for(std::size_t i=0;i<R.size();++i)if(!std::isfinite(R[i])||R[i]<0.||R[i]>=L[i%3])throw std::runtime_error("graph needs wrapped coordinates");
  const bool partitioned=rank!=-1||ranks!=0||!owner.empty();
  if(partitioned){
    if(owner.size()!=n||rank<0||rank>=ranks)throw std::runtime_error("topology owner/rank shape");
    for(auto r:owner)if(r<0||r>=ranks)throw std::runtime_error("topology owner outside world");
  }
  // dev 43: hash index (was std::map); insertion order and graph unchanged.
  Graph g;std::vector<Key> keys;std::unordered_map<Key,std::size_t,KeyHash> index;
  index.reserve(node_limit);keys.reserve(node_limit);
  auto insert=[&](Key key,int depth){auto it=index.find(key);if(it!=index.end())return it->second;
    if(keys.size()>=node_limit)throw std::runtime_error("current lifted node capacity");
    const auto k=keys.size();index[key]=k;keys.push_back(key);g.depth.push_back(depth);return k;};
  for(std::size_t i=0;i<n;++i)insert({i,{0,0,0}},0);
  std::vector<std::vector<Key>> adj(n);
  const auto add_neighbor=[&](std::size_t i, const Key& key, double r2) {
    const auto sender=insert(key,0);++g.lr_edges;
    if(g.lr_edges>3000000)throw std::runtime_error("current real-space LR edge capacity");
    if(!partitioned||owner[i]==rank){g.LS.push_back(sender);g.LT.push_back(i);}
    if(r2<sr2)adj[i].push_back(key);
  };
  if(binned_neighbors){
    const PeriodicNeighbors neighbors(R,L,sr_cutoff,lr_cutoff);
    std::size_t candidate_tests=0;
    for(std::size_t i=0;i<n;++i)
      for(const auto& neighbor:neighbors.neighbors(i,candidate_tests))
        add_neighbor(i,neighbor.sender,neighbor.distance_squared);
  }else{
    // Frozen explicit-image reference used by the topology regression.
    for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<n;++j){Shift center;
      for(int a=0;a<3;++a)center[a]=int(std::nearbyint((R[3*i+a]-R[3*j+a])/L[a]));
      for(int x=-2;x<=2;++x)for(int y=-2;y<=2;++y)for(int z=-2;z<=2;++z){
        Shift image{center[0]+x,center[1]+y,center[2]+z};if(i==j&&image==Shift{0,0,0})continue;
        double r2=0.;for(int a=0;a<3;++a){double d=R[3*i+a]-R[3*j+a]-L[a]*image[a];r2+=d*d;}
        if(r2<1e-10)throw std::runtime_error("coincident periodic atoms");
        if(r2<lr2)add_neighbor(i,{j,image},r2);
      }
    }
  }
  g.nr=keys.size();
  // Positive all-output charge-normalizer lift, with exact per-atom centroid.
  if(centroid_lift)for(std::size_t root=0;root<g.nr;++root){const auto [i,image]=keys[root];
    for(std::size_t j=0;j<n;++j){Shift lo;std::array<double,3> frac;
      for(int a=0;a<3;++a){double delta=(R[3*i+a]+L[a]*image[a]-R[3*j+a])/L[a];
        lo[a]=int(std::floor(delta));frac[a]=delta-lo[a];
        if(std::abs(frac[a])<1e-12)frac[a]=0.;else if(std::abs(frac[a]-1)<1e-12){++lo[a];frac[a]=0.;}}
      for(int x=0;x<2;++x)for(int y=0;y<2;++y)for(int z=0;z<2;++z){Shift corner{x,y,z},shift;double weight=1./n;
        for(int a=0;a<3;++a){shift[a]=lo[a]+corner[a];weight*=corner[a]?frac[a]:1-frac[a];}
        if(weight>0.){const auto node=insert({j,shift},0);
          if(materialize_normalizer){g.mr.push_back(root);g.mn.push_back(node);g.mw.push_back(weight);}}
      }
    }
  }
  g.roots=keys.size();
  for(std::size_t cursor=0;cursor<keys.size();++cursor){const auto [i,image]=keys[cursor];const auto depth=g.depth[cursor];
    if(depth<3)for(const auto& [j,shift]:adj[i]){Shift next;for(int a=0;a<3;++a)next[a]=image[a]+shift[a];
      const auto sender=insert({j,next},depth+1);++g.sr_edges;
      if(g.sr_edges>edge_limit)throw std::runtime_error("current lifted SR edge capacity");
      if(!partitioned||owner[i]==rank){g.S.push_back(sender);g.T.push_back(cursor);}}
  }
  for(const auto& [i,image]:keys){g.pid.push_back(i);g.Z.push_back(species[i]);
    for(int a=0;a<3;++a){g.P.push_back(R[3*i+a]+L[a]*image[a]);g.images.push_back(image[a]);}}
  return g;
}
} // namespace thermal28
