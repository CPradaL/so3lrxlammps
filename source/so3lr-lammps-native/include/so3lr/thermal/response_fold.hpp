#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <vector>
namespace so3lr::thermal {
inline bool fold_current_response(){
  const char* p=std::getenv("SO3LR_CURRENT_FOLD_RESPONSE");
  if(!p||(p[0]=='1'&&p[1]=='\0'))return true;
  if(p[0]=='0'&&p[1]=='\0')return false;
  throw std::runtime_error("SO3LR_CURRENT_FOLD_RESPONSE must be 0 or 1");
}
// dev 43: the eighth (repeat) VJP of the shared session is an audit of
// scratch/ghost clearing and adds nothing to the current. Off by default.
// dev_28_thermo: merge the reverse passes k and k+3 (same fold slot) into one.
inline bool current_merge_passes(){
  const char* p=std::getenv("SO3LR_CURRENT_MERGE_PASSES");
  if(!p||(p[0]=='1'&&p[1]=='\0'))return true;
  if(p[0]=='0'&&p[1]=='\0')return false;
  throw std::runtime_error("SO3LR_CURRENT_MERGE_PASSES must be 0 or 1");
}
inline bool current_repeat_check(){
  const char* p=std::getenv("SO3LR_CURRENT_REPEAT_CHECK");
  if(!p||(p[0]=='0'&&p[1]=='\0'))return false;
  if(p[0]=='1'&&p[1]=='\0')return true;
  throw std::runtime_error("SO3LR_CURRENT_REPEAT_CHECK must be 0 or 1");
}
// Non-owning geometry, alive for one evaluate28 call. All gradients below
// are d(seed-weighted energy)/dP, i.e. the NEGATIVE of native force output.
struct FoldGeometry {
  const std::vector<std::size_t>& pid;
  const std::vector<double>& positions;
  std::size_t physical_atoms;
};
// Fold ONLY owned, post-ghost-reverse gradients. No global lifted row is
// formed. Sum these physical contributions across active ranks once at end.
// Packed order: F[3n], C[9n], W[9]. Keep a local force-row snapshot solely
// for the eighth/repeated VJP; the seven physics VJPs remain unchanged.
class OwnedResponseFold {
  const FoldGeometry& geometry_;
  const std::vector<std::size_t>& local_to_global_;
  const std::vector<std::size_t>& owned_;
  std::vector<double> values_,first_;
  std::size_t next_=0;
  double repeat_=0.;
  std::size_t passes_=8;   // dev 43: 7 without the repeat VJP
 public:
  OwnedResponseFold(const FoldGeometry& g,const std::vector<std::size_t>& map,
      const std::vector<std::size_t>& owned,std::size_t passes=8):geometry_(g),local_to_global_(map),owned_(owned),
      values_(12*g.physical_atoms+9,0.),first_(3*owned.size(),0.),passes_(passes){
    if(passes!=7&&passes!=8)throw std::runtime_error("fold pass count");
    if(!g.physical_atoms||g.positions.size()!=3*g.pid.size())throw std::runtime_error("fold geometry shape");
    std::vector<bool> seen(g.pid.size(),false);
    for(auto p:g.pid)if(p>=g.physical_atoms)throw std::runtime_error("fold physical index");
    for(auto j:owned){
      if(j>=map.size()||map[j]>=g.pid.size()||seen[map[j]])throw std::runtime_error("fold owned index");
      seen[map[j]]=true;
    }
    for(double x:g.positions)if(!std::isfinite(x))throw std::runtime_error("fold nonfinite geometry");
  }
  void add(std::size_t pass,const std::vector<double>& gradient){
    if(pass!=next_||pass>=passes_||gradient.size()!=3*local_to_global_.size())throw std::runtime_error("fold pass/gradient shape");
    for(double x:gradient)if(!std::isfinite(x))throw std::runtime_error("fold nonfinite gradient");
    const auto n=geometry_.physical_atoms;
    for(std::size_t t=0;t<owned_.size();++t){const auto j=owned_[t],v=local_to_global_[j],p=geometry_.pid[v];
      for(int b=0;b<3;++b){const double x=gradient[3*j+b];
        if(pass==7){repeat_=std::max(repeat_,std::abs(x-first_[3*t+b]));continue;}
        if(pass==0){first_[3*t+b]=x;values_[3*p+b]-=x;
          for(int a=0;a<3;++a){values_[3*n+9*p+3*a+b]-=geometry_.positions[3*v+a]*x;
            values_[12*n+3*b+a]-=x*geometry_.positions[3*v+a];}}
        else{const auto a=(pass-1)%3;values_[3*n+9*p+3*a+b]+=x;}
      }
    }
    ++next_;
  }
  const std::vector<double>& values() const {
    if(next_!=passes_)throw std::runtime_error("fold response not complete");return values_;
  }
  double repeat_error() const {
    if(next_!=passes_)throw std::runtime_error("fold repeat not complete");return repeat_;
  }
  std::size_t repeat_elements() const{return first_.size();}
};
}
