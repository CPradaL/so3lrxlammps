#pragma once
// Private distributed learned-SR periodic current correctness prototype.
// Global graph/Jacobian metadata and global gathers are capped oracle-only.
// GNN work is receiver-owned; features and adjoints cross real MPI ranks.
#include "so3lr/kokkos_local_cartesian_forces.hpp"
#include "so3lr/kokkos_node_feature_exchange.hpp"
#include "so3lr/rank_local_graph.hpp"
#include <Kokkos_Core.hpp>
#include <cuda_runtime_api.h>
#include <mpi.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include <map>
#include <tuple>
#include <utility>

namespace {
using Values=Kokkos::View<double*>;
using Indices=Kokkos::View<std::size_t*>;
using Integers=Kokkos::View<std::int64_t*>;
constexpr const char* revision="thermal-dev29-r1-native-compute";
constexpr const char* driver_revision="dev29-r1-ordinary-pair-current";
int rank_id=0,rank_count=1;
// Dev_8 idle-rank adapter; restored to WORLD outside each GNN phase.
MPI_Comm exchange_comm=so3lr_thermal_world;
int exchange_count=1;
void mpi(int rc,const char* label){if(rc!=MPI_SUCCESS)throw std::runtime_error(label);}
void cuda_check(cudaError_t rc,const char* label){if(rc!=cudaSuccess)throw std::runtime_error(std::string(label)+": "+cudaGetErrorString(rc));}
std::string text(const std::string& path){std::ifstream in(path);if(!in)throw std::runtime_error("cannot read "+path);return {std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>()};}
void flatten(const so3lr::Json& v,std::vector<double>& r){double x=0;try{x=v.number();}catch(const std::runtime_error&){for(const auto& q:v.array())flatten(q,r);return;}if(!std::isfinite(x))throw std::runtime_error("nonfinite fixture");r.push_back(x);}
std::vector<double> numbers(const so3lr::Json& v){std::vector<double> r;flatten(v,r);return r;}
template<class V,class T>void upload(const V& dst,const std::vector<T>& src){if(dst.extent(0)!=src.size())throw std::runtime_error("upload shape");auto h=Kokkos::create_mirror_view(dst);for(std::size_t i=0;i<src.size();++i)h(i)=src[i];Kokkos::deep_copy(dst,h);}
std::vector<double> download(const Values& v){auto h=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),v);std::vector<double> r(v.extent(0));for(std::size_t i=0;i<r.size();++i)r[i]=h(i);return r;}
std::vector<double> sum(const std::vector<double>& v){std::vector<double> r(v.size());mpi(MPI_Allreduce(v.data(),r.data(),static_cast<int>(v.size()),MPI_DOUBLE,MPI_SUM,exchange_comm),"reduce rows");return r;}
double maximum(double v){double r=0;mpi(MPI_Allreduce(&v,&r,1,MPI_DOUBLE,MPI_MAX,exchange_comm),"reduce maximum");return r;}
double compare(const std::vector<double>& a,const std::vector<double>& b,const char* label,double atol=1e-8,double rtol=1e-9){
  if(a.size()!=b.size())throw std::runtime_error(std::string(label)+" shape");double worst=0;
  for(std::size_t i=0;i<a.size();++i){const double d=std::abs(a[i]-b[i]);worst=std::max(worst,d);if(!std::isfinite(a[i])||!std::isfinite(b[i])||d>atol+rtol*std::abs(b[i]))throw std::runtime_error(std::string(label)+" mismatch index="+std::to_string(i)+" error="+std::to_string(d));}return worst;
}
void array(std::ostream& o,const char* key,const std::vector<double>& v){o<<",\""<<key<<"\":[";for(std::size_t i=0;i<v.size();++i)o<<(i?",":"")<<v[i];o<<"]";}
std::vector<int> partition(std::size_t n,const std::string& layout){
  if(n!=6)throw std::runtime_error("fixture requires six physical atoms");std::vector<int> p(n);
  if(layout=="cyclic")for(std::size_t j=0;j<n;++j)p[j]=j%rank_count;
  else if(layout=="blocked")for(std::size_t j=0;j<n;++j)p[j]=j*rank_count/n;
  else if(layout=="reassigned"){const std::array<std::size_t,6> order{3,0,5,1,4,2};for(std::size_t k=0;k<n;++k)p[order[k]]=k%rank_count;}
  else throw std::runtime_error("unknown layout");return p;
}
std::vector<int> displacements(const std::vector<int>& counts){std::vector<int> r(counts.size());for(std::size_t i=1;i<r.size();++i)r[i]=r[i-1]+counts[i-1];return r;}
int total(const std::vector<int>& c){return std::accumulate(c.begin(),c.end(),0);}
struct Plan {
  std::vector<int> ghost_count,publish_count,ghost_disp,publish_disp;
  std::vector<std::size_t> host_ghosts,host_publish;
  Indices ghosts,publish;
};
Plan plan_for(const so3lr::RankLocalGraph& g,const std::vector<int>& node_owner){
  Plan p;p.ghost_count.assign(exchange_count,0);p.publish_count.resize(exchange_count);
  for(int peer=0;peer<exchange_count;++peer)for(auto local:g.ghost_local)
    if(node_owner[g.local_to_global[local]]==peer){p.host_ghosts.push_back(local);++p.ghost_count[peer];}
  p.ghost_disp=displacements(p.ghost_count);
  mpi(MPI_Alltoall(p.ghost_count.data(),1,MPI_INT,p.publish_count.data(),1,MPI_INT,exchange_comm),"ghost request counts");
  p.publish_disp=displacements(p.publish_count);
  std::vector<unsigned long long> send(std::max(1,total(p.ghost_count))),recv(std::max(1,total(p.publish_count)));
  for(std::size_t i=0;i<p.host_ghosts.size();++i)send[i]=g.local_to_global[p.host_ghosts[i]];
  mpi(MPI_Alltoallv(send.data(),p.ghost_count.data(),p.ghost_disp.data(),MPI_UNSIGNED_LONG_LONG,
      recv.data(),p.publish_count.data(),p.publish_disp.data(),MPI_UNSIGNED_LONG_LONG,exchange_comm),"ghost request IDs");
  std::vector<std::size_t> requested(recv.begin(),recv.begin()+total(p.publish_count));
  p.host_publish=so3lr::rank_local_indices_for_global_ids(g,requested,true);
  p.ghosts=Indices("dev4_ghosts",p.host_ghosts.size());p.publish=Indices("dev4_publish",p.host_publish.size());
  upload(p.ghosts,p.host_ghosts);upload(p.publish,p.host_publish);return p;
}
// dev_30_thermo: persistent exchange buffers (device and pinned host), kept in
// the SessionPool across samples; grow-only.
#if defined(KOKKOS_ENABLE_CUDA)
using PinnedValues=Kokkos::View<double*,Kokkos::CudaHostPinnedSpace>;
#else
using PinnedValues=Kokkos::View<double*,Kokkos::HostSpace>;
#endif
struct ExchangeBuffers {
  Values send,receive;PinnedValues host_send,host_receive;std::size_t grows=0;
  template<class V>void ensure(V& v,std::size_t n,const char* label){
    if(v.extent(0)>=std::max<std::size_t>(n,1))return;
    v=V();v=V(Kokkos::view_alloc(Kokkos::WithoutInitializing,std::string(label)),std::max<std::size_t>(n+n/4,1));++grows;}
};
inline bool exchange_buffers_enabled(){
  const char* p=std::getenv("SO3LR_CURRENT_EXCHANGE_BUFFERS");
  if(!p||(p[0]=='1'&&p[1]=='\0'))return true;
  if(p[0]=='0'&&p[1]=='\0')return false;
  throw std::runtime_error("SO3LR_CURRENT_EXCHANGE_BUFFERS must be 0 or 1");
}
struct Audit {unsigned long long staged_bytes=0;double adjoint_before=0,adjoint_after=0,force_before=0,force_after=0;int forward_calls=0,reverse_calls=0,force_calls=0;
  double exchange_ms=0;  // dev_27_thermo: wall time inside the exchange helpers
  // dev_30_thermo: buffers (null: dev_29 helpers) and stage times in ms:
  // pack, device->host, wait, MPI, host->device, unpack, ghost check.
  ExchangeBuffers* buffers=nullptr;double stage_ms[7]={0,0,0,0,0,0,0};};
// dev_30_thermo: staging buffer for packed rows (persistent when buffered).
Values staging(Audit& audit,std::size_t n,const char* label){
  if(!audit.buffers)return Values(std::string(label),n);
  audit.buffers->ensure(audit.buffers->send,n,"dev30_send");return Values(audit.buffers->send.data(),n);}
// dev_30_thermo: max |v| on the device (exact; order-independent).
double device_max_abs(const Values& v){
  double m=0.;if(!v.extent(0))return m;const Values w=v;
  Kokkos::parallel_reduce("dev30_max_abs",Kokkos::RangePolicy<>(0,w.extent(0)),
    KOKKOS_LAMBDA(std::size_t i,double& r){const double a=Kokkos::fabs(w(i));if(a>r)r=a;},Kokkos::Max<double>(m));
  return m;}
// dev_27_thermo: SO3LR_CURRENT_EXCHANGE_FULL_AUDIT=1 restores the full-array ghost audit.
inline bool exchange_full_audit(){
  static const bool value=[]{const char* p=std::getenv("SO3LR_CURRENT_EXCHANGE_FULL_AUDIT");
    if(!p||(p[0]=='0'&&p[1]=='\0'))return false;if(p[0]=='1'&&p[1]=='\0')return true;
    throw std::runtime_error("SO3LR_CURRENT_EXCHANGE_FULL_AUDIT must be 0 or 1");}();
  return value;
}
// Stable host-staged transport, as used in our known-good cluster runtime.
// Never pass CUDA pointers into MPI. This is not an optimized transport claim.
Values transport(const Values& send,const Plan& p,bool forward,std::size_t width,Audit& audit,
                 double* send_max=nullptr){  // dev_27_thermo: optional max |send|
  auto sc=forward?p.publish_count:p.ghost_count,rc=forward?p.ghost_count:p.publish_count;
  auto sd=forward?p.publish_disp:p.ghost_disp,rd=forward?p.ghost_disp:p.publish_disp;
  for(int k=0;k<exchange_count;++k){sc[k]*=width;rc[k]*=width;sd[k]*=width;rd[k]*=width;}
  if(send.extent(0)!=static_cast<std::size_t>(total(sc)))throw std::runtime_error("transport shape");
  if(audit.buffers){  // dev_30_thermo: persistent pinned staging, same Alltoallv
    auto& B=*audit.buffers;const auto ns=static_cast<std::size_t>(total(sc)),nr=static_cast<std::size_t>(total(rc));
    B.ensure(B.host_send,ns,"dev30_host_send");B.ensure(B.host_receive,nr,"dev30_host_receive");B.ensure(B.receive,nr,"dev30_receive");
    Kokkos::fence();Kokkos::Timer stage;
    if(send_max)*send_max=std::max(*send_max,device_max_abs(send));
    Kokkos::deep_copy(PinnedValues(B.host_send.data(),ns),send);Kokkos::fence();
    audit.stage_ms[1]+=1000.*stage.seconds();stage.reset();
    mpi(MPI_Barrier(exchange_comm),"dev30 exchange barrier");audit.stage_ms[2]+=1000.*stage.seconds();stage.reset();
    mpi(MPI_Alltoallv(B.host_send.data(),sc.data(),sd.data(),MPI_DOUBLE,B.host_receive.data(),rc.data(),rd.data(),MPI_DOUBLE,exchange_comm),"host-staged payload");
    audit.stage_ms[3]+=1000.*stage.seconds();stage.reset();
    audit.staged_bytes+=(static_cast<unsigned long long>(total(sc))+total(rc))*sizeof(double);
    Values receive(B.receive.data(),nr);Kokkos::deep_copy(receive,PinnedValues(B.host_receive.data(),nr));Kokkos::fence();
    audit.stage_ms[4]+=1000.*stage.seconds();return receive;
  }
  Kokkos::fence();auto data=download(send);
  if(send_max)for(const double x:data)*send_max=std::max(*send_max,std::abs(x));
  std::vector<double> host_send(std::max(1,total(sc)),0.),host_recv(std::max(1,total(rc)),0.);
  std::copy(data.begin(),data.end(),host_send.begin());
  mpi(MPI_Alltoallv(host_send.data(),sc.data(),sd.data(),MPI_DOUBLE,host_recv.data(),rc.data(),rd.data(),MPI_DOUBLE,exchange_comm),"host-staged payload");
  audit.staged_bytes+=(static_cast<unsigned long long>(total(sc))+total(rc))*sizeof(double);
  host_recv.resize(total(rc));Values receive("dev4_receive",host_recv.size());upload(receive,host_recv);return receive;
}
double ghost_magnitude(const Values& inv,const Values& ev,const Plan& p,std::size_t f,std::size_t e){
  auto a=download(inv),b=download(ev);double max=0;
  for(auto j:p.host_ghosts){for(std::size_t k=0;k<f;++k)max=std::max(max,std::abs(a[j*f+k]));for(std::size_t k=0;k<e;++k)max=std::max(max,std::abs(b[j*e+k]));}return max;
}
void forward(const Plan& p,const so3lr::KokkosNodeFeatureExchange& ex,const Values& inv,const Values& ev,Audit& audit){
  if(exchange_count==1)return;Kokkos::fence();Kokkos::Timer timer;  // dev_27_thermo: timed
  const auto width=ex.row_width();Values send=staging(audit,p.host_publish.size()*width,"dev4_forward");  // dev_30_thermo
  Kokkos::Timer stage;ex.pack_device(inv,ev,p.publish,send);Kokkos::fence();audit.stage_ms[0]+=1000.*stage.seconds();
  auto recv=transport(send,p,true,width,audit);
  stage.reset();ex.unpack_overwrite_device(recv,p.ghosts,inv,ev);Kokkos::fence();audit.stage_ms[5]+=1000.*stage.seconds();
  ++audit.forward_calls;audit.exchange_ms+=1000.*timer.seconds();
}
void reverse(const Plan& p,const so3lr::KokkosNodeFeatureExchange& ex,const so3lr::KokkosLocalEnergyReverse& r,
             const Values& inv,const Values& ev,Audit& audit){
  if(exchange_count==1)return;Kokkos::fence();Kokkos::Timer timer;  // dev_27_thermo: timed
  const auto width=ex.row_width();const bool full=exchange_full_audit();
  if(full)audit.adjoint_before=std::max(audit.adjoint_before,ghost_magnitude(inv,ev,p,r.dims().invariant_width,r.dims().equivariant_width));
  const auto rows=p.host_ghosts.size()*width;Values send=staging(audit,rows,"dev4_reverse");  // dev_30_thermo
  Kokkos::Timer stage;ex.pack_device(inv,ev,p.ghosts,send);Kokkos::fence();audit.stage_ms[0]+=1000.*stage.seconds();
  double before=0.;auto recv=transport(send,p,false,width,audit,full?nullptr:&before);
  if(!full)audit.adjoint_before=std::max(audit.adjoint_before,before);
  stage.reset();r.zero_selected_adjoint_device(p.ghosts,inv,ev);
  ex.unpack_accumulate_device(recv,p.publish,inv,ev);Kokkos::fence();audit.stage_ms[5]+=1000.*stage.seconds();
  if(full)audit.adjoint_after=std::max(audit.adjoint_after,ghost_magnitude(inv,ev,p,r.dims().invariant_width,r.dims().equivariant_width));
  else if(!p.host_ghosts.empty()){  // dev_27_thermo: ghost rows only
    stage.reset();Values check=staging(audit,rows,"dev27_ghost_check");ex.pack_device(inv,ev,p.ghosts,check);Kokkos::fence();
    if(audit.buffers)audit.adjoint_after=std::max(audit.adjoint_after,device_max_abs(check));  // dev_30_thermo
    else for(const double x:download(check))audit.adjoint_after=std::max(audit.adjoint_after,std::abs(x));
    audit.stage_ms[6]+=1000.*stage.seconds();
  }
  ++audit.reverse_calls;audit.exchange_ms+=1000.*timer.seconds();
}
void force_reverse(const Plan& p,const so3lr::KokkosLocalCartesianForces& fm,const so3lr::LocalCartesianForcesWorkspace& ws,Audit& audit){
  if(exchange_count==1)return;Kokkos::fence();Kokkos::Timer timer;  // dev_27_thermo: timed
  const bool full=exchange_full_audit();
  if(full){auto before=download(fm.atomic_forces(ws));
    for(auto j:p.host_ghosts)for(int b=0;b<3;++b)audit.force_before=std::max(audit.force_before,std::abs(before[3*j+b]));}
  const auto rows=p.host_ghosts.size()*3;Values send=staging(audit,rows,"dev4_force_send");  // dev_30_thermo
  Kokkos::Timer stage;fm.pack_selected_forces_device(p.ghosts,send,ws);Kokkos::fence();audit.stage_ms[0]+=1000.*stage.seconds();
  double before=0.;auto recv=transport(send,p,false,3,audit,full?nullptr:&before);
  if(!full)audit.force_before=std::max(audit.force_before,before);
  stage.reset();fm.zero_selected_forces_device(p.ghosts,ws);fm.accumulate_packed_forces_device(recv,p.publish,ws);Kokkos::fence();
  audit.stage_ms[5]+=1000.*stage.seconds();
  if(full){auto after=download(fm.atomic_forces(ws));for(auto j:p.host_ghosts)for(int b=0;b<3;++b)audit.force_after=std::max(audit.force_after,std::abs(after[3*j+b]));}
  else if(!p.host_ghosts.empty()){  // dev_27_thermo: ghost rows only
    stage.reset();Values check=staging(audit,rows,"dev27_force_check");fm.pack_selected_forces_device(p.ghosts,check,ws);Kokkos::fence();
    if(audit.buffers)audit.force_after=std::max(audit.force_after,device_max_abs(check));  // dev_30_thermo
    else for(const double x:download(check))audit.force_after=std::max(audit.force_after,std::abs(x));
    audit.stage_ms[6]+=1000.*stage.seconds();
  }
  ++audit.force_calls;audit.exchange_ms+=1000.*timer.seconds();
}
std::vector<double> owned_rows(const std::vector<double>& local,const so3lr::RankLocalGraph& g,std::size_t width){
  std::vector<double> contribution(g.global_nodes*width,0.);
  for(auto j:g.owned_local)for(std::size_t b=0;b<width;++b)contribution[g.local_to_global[j]*width+b]=local[j*width+b];return sum(contribution);
}
std::string hex(const char* bytes){const char* d="0123456789abcdef";std::string out;for(int k=0;k<16;++k){auto c=static_cast<unsigned char>(bytes[k]);out+=d[c>>4];out+=d[c&15];}return out;}
