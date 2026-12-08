#pragma once
#include "live_graph.hpp"
namespace thermal32 {
// Regenerate the exact existing trilinear centroid weights in their original
// root/physical-atom/corner order. Do not store O(roots * physical atoms)
// triplets. Lookup metadata is O(lifted nodes), still globally replicated.
class StreamNormalizer {
  const thermal28::Graph& g_;
  const std::vector<double>& R_;
  const std::array<double,3>& L_;
  std::map<thermal28::Key,std::size_t> index_;
 public:
  StreamNormalizer(const thermal28::Graph& g,const std::vector<double>& R,const std::array<double,3>& L):g_(g),R_(R),L_(L){
    const auto m=g_.pid.size();
    if(!m||R_.empty()||R_.size()%3||g_.P.size()!=3*m||g_.images.size()!=3*m||g_.nr>m||
        !g_.mr.empty()||!g_.mn.empty()||!g_.mw.empty())throw std::runtime_error("stream normalizer graph shape/materialized input");
    for(std::size_t j=0;j<m;++j){thermal28::Shift image{g_.images[3*j],g_.images[3*j+1],g_.images[3*j+2]};
      if(!index_.emplace(thermal28::Key{g_.pid[j],image},j).second)throw std::runtime_error("duplicate streamed node key");}
  }
  std::size_t lookup_nodes() const{return index_.size();}
  template<class F>std::size_t visit(F f) const{
    const auto n=R_.size()/3;std::size_t count=0;
    for(std::size_t root=0;root<g_.nr;++root)for(std::size_t j=0;j<n;++j){
      thermal28::Shift lo;std::array<double,3> frac;
      for(int a=0;a<3;++a){const double delta=(R_[3*g_.pid[root]+a]+L_[a]*g_.images[3*root+a]-R_[3*j+a])/L_[a];
        lo[a]=int(std::floor(delta));frac[a]=delta-lo[a];
        if(std::abs(frac[a])<1e-12)frac[a]=0.;else if(std::abs(frac[a]-1)<1e-12){++lo[a];frac[a]=0.;}}
      for(int x=0;x<2;++x)for(int y=0;y<2;++y)for(int z=0;z<2;++z){
        thermal28::Shift corner{x,y,z},shift;double weight=1./n;
        for(int a=0;a<3;++a){shift[a]=lo[a]+corner[a];weight*=corner[a]?frac[a]:1-frac[a];}
        if(weight>0.){const auto it=index_.find({j,shift});
          if(it==index_.end())throw std::runtime_error("missing streamed centroid node");
          f(root,it->second,weight);++count;}
      }
    }
    return count;
  }
  std::size_t project(const std::vector<double>& raw,std::vector<double>& q) const{
    if(raw.size()!=g_.pid.size()||q.size()!=raw.size()||&raw==&q)throw std::runtime_error("stream projection input shape/alias");
    return visit([&](std::size_t root,std::size_t node,double w){q[root]-=w*raw[node];});
  }
  // Only charge-head source rows0..nr-1 participate. Snapshot them before
  // in-place accumulation because roots and targets can overlap. Other
  // three heads and non-root charge seeds need no snapshot.
  std::size_t transpose(std::vector<double>& seed) const{
    const auto m=g_.pid.size(),nr=g_.nr;
    if(seed.size()!=4*7*m)throw std::runtime_error("stream transpose seed shape");
    std::vector<double> source(7*nr);
    for(std::size_t k=0;k<7;++k)for(std::size_t r=0;r<nr;++r)source[k*nr+r]=seed[(7+k)*m+r];
    visit([&](std::size_t root,std::size_t node,double w){
      for(std::size_t k=0;k<7;++k)seed[(7+k)*m+node]-=source[k*nr+root]*w;});
    return source.size();
  }
};
}
