#pragma once
#include "reuse_policy.hpp"
// Private adapter for the frozen GNN builder's nonempty-rank contract.
// Physical ownership is never changed: only communicator rank labels remap.
// Idle world ranks skip GNN work, but join all subsequent world reductions.
struct ActiveGnnScope {
  MPI_Comm comm=MPI_COMM_NULL,previous_comm=exchange_comm;
  int previous_count=exchange_count,local_rank=-1,local_count=0;
  bool bound=false;
  std::vector<int> compact_owner;
  explicit ActiveGnnScope(const std::vector<int>& world_owner) {
    if(exchange_comm!=so3lr_thermal_world)throw std::runtime_error("nested GNN communicator scope");
    std::vector<int> map(rank_count,-1);int next=0;
    for(int r=0;r<rank_count;++r)if(std::find(world_owner.begin(),world_owner.end(),r)!=world_owner.end())map[r]=next++;
    if(next==0)throw std::runtime_error("GNN graph has no active rank");
    compact_owner.reserve(world_owner.size());for(int r:world_owner){
      if(r<0||r>=rank_count||map[r]<0)throw std::runtime_error("invalid world GNN owner");compact_owner.push_back(map[r]);}
    mpi(MPI_Comm_split(so3lr_thermal_world,map[rank_id]>=0?0:MPI_UNDEFINED,rank_id,&comm),"active GNN split");
    if(comm!=MPI_COMM_NULL){
      mpi(MPI_Comm_set_errhandler(comm,MPI_ERRORS_RETURN),"active GNN error handler");
      mpi(MPI_Comm_rank(comm,&local_rank),"active GNN rank");mpi(MPI_Comm_size(comm,&local_count),"active GNN size");
      if(local_rank!=map[rank_id]||local_count!=next)throw std::runtime_error("active GNN mapping mismatch");
      exchange_comm=comm;exchange_count=local_count;bound=true;
    }
  }
  ActiveGnnScope(const ActiveGnnScope&)=delete;
  ActiveGnnScope& operator=(const ActiveGnnScope&)=delete;
  void suspend(){
    if(bound){exchange_comm=previous_comm;exchange_count=previous_count;bound=false;}
  }
  void resume(){
    if(bound||exchange_comm!=previous_comm||exchange_count!=previous_count)
      throw std::runtime_error("invalid current active-communicator binding");
    if(comm!=MPI_COMM_NULL){exchange_comm=comm;exchange_count=local_count;bound=true;}
  }
  ~ActiveGnnScope(){
    suspend();
    if(comm!=MPI_COMM_NULL&&MPI_Comm_free(&comm)!=MPI_SUCCESS)MPI_Abort(so3lr_thermal_world,5);
  }
};

struct GnnPhase {
  // Exactly one active world rank publishes each replicated active result.
  std::vector<double> E,raw,h,c,G,folded;
  std::size_t response_global_gradient_elements=0,response_fold_elements=0,response_repeat_elements=0;
  std::size_t response_collective_calls=0,response_collective_elements=0;
  double ghost_after=0.,repeat_error=0.;
  std::size_t forward_evaluations=0,reverse_evaluations=0,head_refresh_evaluations=0;
  std::size_t graph_builds=0,plan_builds=0,workspace_builds=0,communicator_builds=0;
  double sampled_device_bytes=0.;
};
GnnPhase gnn_phase(const so3lr::NativeModel& model,const so3lr::KokkosLocalCartesianForces& fm,
    const std::vector<double>& P,const std::vector<std::int64_t>& Zglobal,
    const std::vector<std::size_t>& S,const std::vector<std::size_t>& T,
    const std::vector<int>& node_owner,const so3lr::thermal::HeadSeeds* seeds,bool reuse_forward=true,
    const so3lr::thermal::FoldGeometry* fold=nullptr,std::size_t global_edges=0) {
  const std::size_t m=Zglobal.size();GnnPhase out;out.E.assign(m,0.);out.raw.assign(m,0.);out.h.assign(m,0.);out.c.assign(m,0.);
  if(fold)out.folded.assign(12*fold->physical_atoms+9,0.);else out.G.assign(7*3*m,0.);
  ActiveGnnScope active(node_owner);
  if(active.comm==MPI_COMM_NULL)return out; // no GNN allocations or collectives on idle ranks
  out.graph_builds=out.plan_builds=out.workspace_builds=out.communicator_builds=1;
  std::vector<double> vectors;for(std::size_t e=0;e<S.size();++e)for(int b=0;b<3;++b)vectors.push_back(P[3*T[e]+b]-P[3*S[e]+b]);
  const auto& rev=fm.reverse();const so3lr::KokkosNodeFeatureExchange ex(rev.dims().invariant_width,rev.dims().equivariant_width);
  auto graph=so3lr::build_receiver_owned_rank_local_graph(active.local_rank,active.compact_owner,Zglobal,vectors,S,T);
  graph.global_edges=global_edges?global_edges:S.size();
  const auto plan=plan_for(graph,active.compact_owner);const auto ln=graph.local_nodes();
  Integers Z("response_Z",ln);Indices s("response_s",graph.local_edges()),t("response_t",graph.local_edges()),mask("response_owned",ln);
  Values vec("response_vectors",graph.edge_vectors.size()),seed("response_field_seed",ln),zero("response_zero",ln);
  std::array<Values,4> multiseed{Values("27_Eseed",ln),Values("27_Qseed",ln),Values("27_Aseed",ln),Values("27_Cseed",ln)};
  upload(Z,graph.atomic_numbers);upload(s,graph.senders);upload(t,graph.receivers);upload(vec,graph.edge_vectors);Kokkos::deep_copy(zero,0.);
  std::vector<std::size_t> owned(ln,0);for(auto j:graph.owned_local)owned[j]=1;upload(mask,owned);
  int counts[2]={static_cast<int>(graph.owned_local.size()),static_cast<int>(graph.local_edges())},all[2]{};
  mpi(MPI_Allreduce(counts,all,2,MPI_INT,MPI_SUM,active.comm),"active response graph coverage");
  if(all[0]!=static_cast<int>(m)||all[1]!=static_cast<int>(graph.global_edges))throw std::runtime_error("active response graph coverage");
  so3lr::LocalCartesianForcesWorkspace ws(ln,graph.local_edges(),model.arch());Audit audit;
  auto sample_memory=[&](){std::size_t free=0,total=0;cuda_check(cudaMemGetInfo(&free,&total),"current phase memory sample");
    out.sampled_device_bytes=std::max(out.sampled_device_bytes,double(total-free));};
  sample_memory();
  auto forward_all=[&](){++out.forward_evaluations;fm.launch_geometry_forward_device(vec,ws);
    for(std::size_t b=0;b<rev.layers();++b){rev.launch_block_forward_device(b,Z,fm.distances(ws),fm.sh_vectors(ws),s,t,ws.reverse);
      if(b+1<rev.layers())forward(plan,ex,rev.block_final_inv(ws.reverse,b),rev.block_final_ev(ws.reverse,b),audit);}
    rev.launch_output_heads_device(Z,ws.reverse);Kokkos::fence();sample_memory();};
  if(!seeds){
    forward_all();if(!rev.has_c6_head())throw std::runtime_error("dev27 requires the explicit v2 C6-ratio head");
    auto E=owned_rows(download(rev.atomic_energies(ws.reverse)),graph,1);
    auto h=owned_rows(download(rev.raw_charges(ws.reverse)),graph,1);
    auto a=owned_rows(download(rev.hirshfeld_ratios(ws.reverse)),graph,1);
    auto c=owned_rows(download(rev.c6_ratios(ws.reverse)),graph,1);
    if(active.local_rank==0){out.E=std::move(E);out.raw=std::move(h);out.h=std::move(a);out.c=std::move(c);}
    return out;
  }
  if(seeds->global_nodes()!=m)throw std::runtime_error("four-head seven-seed shape");
  std::vector<double> gradients(fold?0:7*3*m);
  std::unique_ptr<so3lr::thermal::OwnedResponseFold> accumulator;
  if(fold)accumulator=std::make_unique<so3lr::thermal::OwnedResponseFold>(*fold,graph.local_to_global,graph.owned_local);
  // Charge seeds already include the caller's exact centroid-lift projector.
  // No second mean correction; C6 is local and receives no such projector.
  // Fuse E/q/a0/C6 responses in four local moment rows and three periodic
  // transfer rows. Repeat total-force seed to audit scratch/ghost clearing.
  // Block activations/geometry are reused between VJP seeds. Readout heads
  // are NOT immutable: ratio_head_reverse uses hidden_1/hidden_2 as adjoint
  // scratch after reading the effective-output sign. Restore those small
  // heads from the unchanged last-block features before the next VJP.
  // Per-pass adjoint initialization and ghost cleanup remain unchanged.
  // Retain the exact old recompute policy for numerical A/B validation.
  const so3lr::thermal::ForwardSchedule schedule{reuse_forward};
  for(std::size_t pass=0;pass<8;++pass){const auto k=pass%7;
    if(schedule.before_reverse_pass(pass))forward_all();
    else if(schedule.refresh_heads_before_reverse_pass(pass)){
      rev.launch_output_heads_device(Z,ws.reverse);Kokkos::fence();
      ++out.head_refresh_evaluations;sample_memory();
    }
    ++out.reverse_evaluations;
    for(int head=0;head<4;++head){std::vector<double> weights(ln,0.);
      for(auto j:graph.owned_local)weights[j]=seeds->value(head,k,graph.local_to_global[j]);upload(multiseed[head],weights);}
    rev.launch_owned_multihead_reverse_device(Z,mask,multiseed[0],multiseed[1],multiseed[2],0.,ws.reverse,multiseed[3]);
    for(std::size_t b=rev.layers();b-->0;){rev.launch_block_reverse_device(b,fm.distances(ws),fm.sh_vectors(ws),s,t,ws.reverse,true);
      if(b>0)reverse(plan,ex,rev,rev.block_grad_inv(ws.reverse,b),rev.block_grad_ev(ws.reverse,b),audit);}
    fm.launch_geometry_reverse_device(vec,s,t,ws);Kokkos::fence();force_reverse(plan,fm,ws,audit);
    auto grad=download(fm.atomic_forces(ws));sample_memory();for(auto& x:grad)x=-x;
    if(accumulator)accumulator->add(pass,grad);
    else{auto global=owned_rows(grad,graph,3);
      if(pass<7)std::copy(global.begin(),global.end(),gradients.begin()+k*3*m);
      else out.repeat_error=compare(global,std::vector<double>(gradients.begin(),gradients.begin()+3*m),"repeat full force VJP",1e-10,1e-10);}
  }
  out.ghost_after=maximum(std::max(audit.adjoint_after,audit.force_after));
  if(accumulator){
    auto physical=sum(accumulator->values());out.repeat_error=maximum(accumulator->repeat_error());
    out.response_fold_elements=physical.size();out.response_repeat_elements=accumulator->repeat_elements();
    out.response_collective_calls=1;out.response_collective_elements=physical.size();
    if(active.local_rank==0)out.folded=std::move(physical);
  }else{out.response_global_gradient_elements=gradients.size();out.response_repeat_elements=3*m;
    out.response_collective_calls=8;out.response_collective_elements=8*3*m;
    if(active.local_rank==0)out.G=std::move(gradients);}
  return out;
}
