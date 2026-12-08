#pragma once
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>
namespace so3lr::thermal {
inline bool own_current_head_seeds(){
  const char* p=std::getenv("SO3LR_CURRENT_OWN_HEAD_SEEDS");
  if(!p||(p[0]=='1'&&p[1]=='\0'))return true;
  if(p[0]=='0'&&p[1]=='\0')return false;
  throw std::runtime_error("SO3LR_CURRENT_OWN_HEAD_SEEDS must be 0 or 1");
}
// Four heads x seven rows in the SAME head/row order as the dense oracle.
// Partial ownership needs an O(m) index map; fully owned/idle ranks do not.
// No borrowed geometry lifetime or MPI state is stored here.
class HeadSeeds {
  static constexpr std::size_t absent=std::numeric_limits<std::size_t>::max();
  std::size_t m_,columns_;
  bool owned_;
  std::vector<std::size_t> slots_;
  std::vector<double> values_;
  std::size_t column(std::size_t node) const {
    if(node>=m_)throw std::runtime_error("head seed global index");
    if(columns_==m_)return node;
    return columns_==0?absent:slots_[node];
  }
  std::size_t offset(int head,int row,std::size_t node) const {
    if(head<0||head>=4||row<0||row>=7)throw std::runtime_error("head seed head/row index");
    const auto j=column(node);return j==absent?absent:(head*7+row)*columns_+j;
  }
 public:
  HeadSeeds(const std::vector<int>& owner,int rank,int ranks,bool owned=true):m_(owner.size()),columns_(0),owned_(owned){
    if(!m_||rank<0||rank>=ranks)throw std::runtime_error("head seed owner/rank shape");
    for(auto r:owner){if(r<0||r>=ranks)throw std::runtime_error("head seed owner outside world");if(!owned_||r==rank)++columns_;}
    if(columns_&&columns_!=m_){slots_.assign(m_,absent);std::size_t next=0;
      for(std::size_t j=0;j<m_;++j)if(owner[j]==rank)slots_[j]=next++;}
    values_.assign(28*columns_,0.);
  }
  std::size_t global_nodes() const{return m_;}
  std::size_t columns() const{return columns_;}
  std::size_t elements() const{return values_.size();}
  std::size_t lookup_elements() const{return slots_.size();}
  bool owned() const{return owned_;}
  void set(int h,int k,std::size_t node,double value){const auto p=offset(h,k,node);if(p!=absent)values_[p]=value;}
  void add(int h,int k,std::size_t node,double value){const auto p=offset(h,k,node);if(p!=absent)values_[p]+=value;}
  // Preserve the legacy transpose's multiply/subtract expression (including
  // compiler FMA contraction), rather than adding a pre-negated product.
  void subtract_product(int h,int k,std::size_t node,double source,double weight){
    const auto p=offset(h,k,node);if(p!=absent)values_[p]-=source*weight;}
  double value(int h,int k,std::size_t node) const {
    const auto p=offset(h,k,node);if(p==absent)throw std::runtime_error("head seed read of unowned node");return values_[p];
  }
  std::vector<double>& dense_values(){if(owned_)throw std::runtime_error("owned seeds are not dense");return values_;}
  // Owner contribution to the UNPROJECTED charge-root snapshot. All ranks
  // sum it before the transpose modifies targets (roots/targets can overlap).
  std::vector<double> charge_sources(std::size_t roots) const {
    if(!owned_||!roots||roots>m_)throw std::runtime_error("head seed charge-root shape/policy");
    std::vector<double> source(7*roots,0.);
    for(std::size_t r=0;r<roots;++r)if(column(r)!=absent)
      for(int k=0;k<7;++k)source[k*roots+r]=value(1,k,r);
    return source;
  }
};
}
