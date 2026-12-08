#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
namespace thermal25 {
inline std::vector<double> split_current_seeds(const std::vector<double>& R,const std::vector<double>& H,
    const std::vector<double>& moment,const std::vector<double>& chain,std::size_t n){
  if(!n||R.size()!=3*n||H.size()!=n||moment.size()!=3*n||chain.size()!=n)
    throw std::runtime_error("unweighted mesh head split shape");
  std::vector<double> result(7*n);
  std::copy(H.begin(),H.end(),result.begin());
  for(int a=0;a<3;++a)for(std::size_t i=0;i<n;++i){
    result[(1+a)*n+i]=R[3*i+a]*H[i];
    result[(4+a)*n+i]=moment[3*i+a]*chain[i];
  }
  return result;
}
inline std::vector<double> split_seeds(const std::vector<double>& R,const std::vector<double>& H,
    const std::vector<double>& moment,const std::vector<double>& chain,std::size_t n){
  if(H.size()!=5*n)throw std::runtime_error("weighted mesh head split shape");
  auto result=split_current_seeds(R,std::vector<double>(H.begin(),H.begin()+n),moment,chain,n);
  result.insert(result.end(),H.begin()+4*n,H.end());
  return result;
}
struct Allocation {std::vector<double> force,head,transfer,central,strain,Jhead,Jtransfer,Jcentral;};
inline Allocation allocate(const std::vector<double>& P,const std::vector<double>& G,
    const std::vector<std::size_t>& ids,const std::vector<double>& V,std::size_t n){
  const auto m=ids.size();if(!n||P.size()!=3*m||G.size()!=8*3*m||V.size()!=3*n)throw std::runtime_error("head allocation shape");
  Allocation out;out.force.assign(3*n,0.);out.head.assign(9*n,0.);out.transfer.assign(9*n,0.);out.central.assign(9*n,0.);
  out.strain.assign(9,0.);out.Jhead.assign(3,0.);out.Jtransfer.assign(3,0.);out.Jcentral.assign(3,0.);
  for(std::size_t j=0;j<m;++j){if(ids[j]>=n)throw std::runtime_error("head allocation physical ID");
    for(int b=0;b<3;++b){out.force[3*ids[j]+b]-=G[3*j+b];
      for(int a=0;a<3;++a){out.head[9*ids[j]+3*a+b]+=G[(a+1)*3*m+3*j+b]-P[3*j+a]*G[3*j+b];
        out.transfer[9*ids[j]+3*a+b]+=G[(a+4)*3*m+3*j+b];out.strain[3*b+a]-=G[3*j+b]*P[3*j+a];}}}
  for(std::size_t i=0;i<n;++i)for(int a=0;a<3;++a)for(int b=0;b<3;++b){const auto j=9*i+3*a+b;
    out.central[j]=out.head[j]+out.transfer[j];out.Jhead[a]+=out.head[j]*V[3*i+b];out.Jtransfer[a]+=out.transfer[j]*V[3*i+b];}
  for(int a=0;a<3;++a)out.Jcentral[a]=out.Jhead[a]+out.Jtransfer[a];return out;
}
}
