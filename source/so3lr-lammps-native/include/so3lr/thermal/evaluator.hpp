#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include "reuse_policy.hpp" // Before exchange.hpp opens its private namespace.
#include "session_lifecycle.hpp"
#include "normalizer_policy.hpp"
#include "centroid_projection.hpp"
#include "current_api.hpp"
#include "response_fold.hpp"
#include "topology_policy.hpp"
#include "graph_policy.hpp"  // dev_29_thermo: before exchange.hpp opens its namespace
#include "head_seeds.hpp"
#include "real_response_reduce.hpp"
#include <memory>
#include "mesh_operator.hpp"
#include "transfer_operator.hpp"
#include "correction_math.hpp"
#include "head_work_math.hpp"
#include "so3lr/so3lr_repulsion_setup.hpp"
#include "real_pair.hpp"
#include "current_buffer.hpp"
#include "exchange.hpp"
#include "active_gnn.hpp"
#include "shared_session.hpp"
#include "real_component.hpp"
#include "live_graph.hpp"
#include "dense_graph.hpp"  // dev_29_thermo
#include "stream_normalizer.hpp"
#include <Kokkos_Timer.hpp>
// The private namespace opened by exchange.hpp continues here.
struct Evaluation28 {
  std::vector<double> R,U,F,C,W;
  std::vector<double> raw_roots,projected_roots;
  thermal28::Graph graph;
  double ghost=0.,repeat=0.;
  std::size_t forward_evaluations=0,reverse_evaluations=0,head_refresh_evaluations=0;
  std::size_t graph_builds=0,plan_builds=0,workspace_builds=0,communicator_builds=0;
  std::size_t normalizer_entries=0,normalizer_stored_entries=0,normalizer_seed_copy_elements=0,normalizer_lookup_nodes=0;
  std::size_t response_global_gradient_elements=0,response_fold_elements=0,response_repeat_elements=0;
  std::size_t response_collective_calls=0,response_collective_elements=0;
  std::size_t head_seed_columns=0,head_seed_elements=0,head_seed_lookup_elements=0;
  std::size_t head_seed_root_collective_calls=0,head_seed_root_collective_elements=0;
  std::vector<int> real_response_counts;
  std::size_t real_response_collectives=0,real_response_accumulator_elements=0;
  double normalizer_forward_ms=0.,normalizer_transpose_ms=0.;
  double graph_ms=0.,gnn_forward_ms=0.,gnn_response_ms=0.,real_ms=0.,mesh_ms=0.,sampled_device_bytes=0.;
};
Evaluation28 evaluate28(const so3lr::NativeModel& model,const so3lr::KokkosLocalCartesianForces& fm,
    const so3lr::So3lrRepulsion& rep,std::array<so3lr_pme::workspace::Workspace,2>& workspaces,
    const std::vector<double>& R,const std::vector<int>& owner,const std::vector<std::int64_t>& species,
    const std::array<double,3>& lengths,const so3lr::thermal::CurrentParameters& p,bool reuse_forward=true,bool reuse_session=true,bool stream_normalizer=true,bool fold_response=true,bool partition_topology=true,bool own_head_seeds=true,bool owner_reduced_real=true,bool factorized_normalizer=true,SessionPool* session_pool=nullptr){
  Kokkos::Timer clock;
  Evaluation28 out;out.R=R;
  const bool materialize=!factorized_normalizer&&!stream_normalizer;
  // dev_29_thermo: dense build (same graph) on the factorized bulk path.
  const bool dense_graph=factorized_normalizer&&so3lr::thermal::current_fast_graph();
  const int graph_threads=dense_graph?so3lr::thermal::current_graph_threads():1;
  {static bool reported=false;
   if(!reported&&rank_id==0){std::printf("SO3LR_CURRENT_DEV29_GRAPH dense=%d threads=%d\n",dense_graph?1:0,graph_threads);
     std::fflush(stdout);reported=true;}}
  if(dense_graph)out.graph=partition_topology?thermal28::build_graph_dense(R,species,lengths,owner,rank_id,rank_count,p.short_cutoff,p.long_cutoff,graph_threads):
      thermal28::build_graph_dense(R,species,lengths,{},-1,0,p.short_cutoff,p.long_cutoff,graph_threads);
  else out.graph=partition_topology?thermal28::build_graph(R,species,lengths,materialize,owner,rank_id,rank_count,true,!factorized_normalizer,p.short_cutoff,p.long_cutoff):
      thermal28::build_graph(R,species,lengths,materialize,{},-1,0,true,!factorized_normalizer,p.short_cutoff,p.long_cutoff);
  const auto& g=out.graph;
  std::unique_ptr<thermal32::StreamNormalizer> normalizer;
  if(stream_normalizer&&!factorized_normalizer)normalizer=std::make_unique<thermal32::StreamNormalizer>(g,R,lengths);
  out.normalizer_stored_entries=g.mw.size();out.normalizer_lookup_nodes=normalizer?normalizer->lookup_nodes():0;
  out.graph_ms=clock.seconds()*1000.;clock.reset();
  const auto &P=g.P;const auto& Z=g.Z;const auto m=Z.size(),n=species.size();
  const so3lr::thermal::FoldGeometry fold_geometry{g.pid,P,n};
  const auto* fold=fold_response?&fold_geometry:nullptr;
  const std::vector<double>B{lengths[0],0,0,0,lengths[1],0,0,0,lengths[2]},zero(n);
  std::vector<int> node_owner(m);std::vector<double> mesh_owner(owner.begin(),owner.end()),weights(n,1.);
  for(std::size_t j=0;j<m;++j)node_owner[j]=owner[g.pid[j]];
  std::unique_ptr<SharedGnnSession> session;
  if(reuse_session)session=std::make_unique<SharedGnnSession>(model,fm,P,Z,g.S,g.T,node_owner,fold,g.sr_edges,&g.depth,session_pool);
  auto fw=session?session->fields():gnn_phase(model,fm,P,Z,g.S,g.T,node_owner,nullptr,reuse_forward,fold,g.sr_edges);
  if(exchange_comm!=so3lr_thermal_world||exchange_count!=rank_count)throw std::runtime_error("field communicator not restored");
  out.gnn_forward_ms=clock.seconds()*1000.;clock.reset();
  const auto E=sum(fw.E),raw=sum(fw.raw),alpha=sum(fw.h),c6=sum(fw.c);auto q=raw;
  Kokkos::Timer normalizer_clock;
  if(factorized_normalizer){
    so3lr::thermal::project_charge_roots(raw,q,n,g.nr);
    out.normalizer_entries=n+g.nr;
  }else if(normalizer)out.normalizer_entries=normalizer->project(raw,q);
  else{out.normalizer_entries=g.mw.size();for(std::size_t e=0;e<g.mw.size();++e)q[g.mr[e]]-=g.mw[e]*raw[g.mn[e]];}
  out.normalizer_forward_ms=normalizer_clock.seconds()*1000.;
  if(std::getenv("SO3LR_CURRENT_AUDIT")){
    out.raw_roots.assign(raw.begin(),raw.begin()+g.nr);
    out.projected_roots.assign(q.begin(),q.begin()+g.nr);
  }
  auto real=real_component(model,rep,R,P,Z,g.pid,g.S,g.T,g.LS,g.LT,owner,q,alpha,c6,node_owner,owner_reduced_real,p);
  out.real_ms=clock.seconds()*1000.;clock.reset();
  so3lr::thermal::HeadSeeds seed(node_owner,rank_id,rank_count,own_head_seeds);
  out.head_seed_columns=seed.columns();out.head_seed_elements=seed.elements();out.head_seed_lookup_elements=seed.lookup_elements();
  out.U.resize(n);out.F=real.F;out.C=real.C;out.W.assign(9,0.);
  for(std::size_t i=0;i<n;++i){out.U[i]=E[i]+real.U[i]+real.U[n+i]+real.U[2*n+i];for(int k=0;k<4;++k)seed.set(0,k,i,k?R[3*i+k-1]:1.);}
  out.real_response_counts=std::move(real.response_counts);
  out.real_response_collectives=real.response_collectives;
  out.real_response_accumulator_elements=real.response_accumulator_elements;
  const auto columns=owner_reduced_real?real.local_nodes.size():m;
  for(std::size_t column=0;column<columns;++column){
    const auto node=owner_reduced_real?real.local_nodes[column]:column;
    for(int head=0;head<3;++head)for(int row=0;row<4;++row)
      seed.set(head+1,row,node,real.head_response[real_response_index(owner_reduced_real,column,m,head,row)]);
  }
  std::vector<double>().swap(real.head_response);
  std::vector<std::size_t>().swap(real.local_nodes);
  const auto& cr=model.tensor("physical.reference_c6");
  // dev_31_thermo: replicated mesh phase; restores the mesh25 rank state on exit.
  struct ReplicatedMesh {bool on;ReplicatedMesh(bool r):on(r){if(on){mesh25::replicated=true;mesh25::rank_id=0;mesh25::ranks=1;}}
    ~ReplicatedMesh(){if(on){mesh25::replicated=false;mesh25::rank_id=rank_id;mesh25::ranks=rank_count;}}};
  const bool replicated_mesh=rank_count>1&&mesh25::replicated_mesh_enabled();
  {static bool reported=false;
   if(!reported&&rank_id==0){std::printf("SO3LR_CURRENT_DEV31_MESH replicated=%d\n",replicated_mesh?1:0);std::fflush(stdout);reported=true;}}
  const std::vector<double> mesh_everyone(replicated_mesh?n:0,0.);
  const auto& mesh_owners=replicated_mesh?mesh_everyone:mesh_owner;
  {ReplicatedMesh replicated_scope(replicated_mesh);
  for(int mode=0;mode<2;++mode){std::vector<double>w(n),chain(n,1.);
    const auto& grid=mode?p.dispersion_mesh:p.mesh;
    const std::vector<double> shape(grid.begin(),grid.end());
    const double smear=mode?p.dispersion_smear:p.electro_smear;
    auto& ws=workspaces[mode];
    for(std::size_t i=0;i<n;++i){w[i]=q[i];if(mode){double cf=model.float64(cr,Z[i]-1);w[i]=std::sqrt(cf*c6[i]);chain[i]=cf/(2*w[i]);}}
    const auto geom=thermal19::geometry(B,shape,mode?.5291772105638411:1.);
    const auto mesh=mesh25::evaluate(ws,geom,mode,R,B,w,chain,weights,mesh_owners,smear);
    const auto transfer=mesh25::evaluate_transfer(ws,geom,mode,R,w,mesh_owners,zero,smear);
    const auto coeff=thermal25::coefficients(mode,geom.volume,smear);const double pool=std::accumulate(w.begin(),w.end(),0.);const int head=mode?3:1;
    // The unweighted strain reduction uses the same symbol as the sum
    // of the old per-atom affine mesh tensors.
    for(int k=0;k<9;++k)out.W[k]+=mesh.W[k];
    auto H=mesh.H;for(std::size_t i=0;i<n;++i)H[i]+=(2*coeff.self*w[i]+2*coeff.beta*pool)*chain[i];
    const auto split=thermal25::split_current_seeds(R,H,transfer.transfer,chain,n);
    for(std::size_t i=0;i<n;++i){const double bg=coeff.beta*w[i]*pool;out.U[i]+=mesh.E[i]+coeff.self*w[i]*w[i]+bg;
      for(int k=0;k<7;++k)seed.add(head,k,i,split[k*n+i]);
      for(int a=0;a<3;++a){out.F[3*i+a]-=mesh.G[3*i+a];for(int b=0;b<3;++b){
        out.C[9*i+3*a+b]+=transfer.direct[9*i+3*a+b]+(a==b?bg:0.);
        if(a==b)out.W[3*a+b]+=bg;}}
    }
  }
  }  // dev_31_thermo: end of the replicated mesh scope
  out.mesh_ms=clock.seconds()*1000.;clock.reset();
  normalizer_clock.reset();
  if(factorized_normalizer){
    so3lr::thermal::ChargeMoments moments{};
    for(std::size_t root=0;root<g.nr;++root){
      if(own_head_seeds&&node_owner[root]!=rank_id)continue;
      std::array<double,7> values{};
      for(int k=0;k<7;++k)values[k]=seed.value(1,k,root);
      so3lr::thermal::accumulate_charge_moments(moments,values,P.data()+3*root);
    }
    if(own_head_seeds&&rank_count>1){
      mpi(MPI_Allreduce(MPI_IN_PLACE,moments.data(),static_cast<int>(moments.size()),MPI_DOUBLE,MPI_SUM,so3lr_thermal_world),"centroid charge moments");
      out.head_seed_root_collective_calls=1;out.head_seed_root_collective_elements=moments.size();
    }
    for(std::size_t i=0;i<n;++i){
      if(own_head_seeds&&owner[i]!=rank_id)continue;
      const auto delta=so3lr::thermal::centroid_charge_delta(moments,R.data()+3*i,n);
      for(int k=0;k<7;++k)seed.add(1,k,i,delta[k]);
    }
  }else if(own_head_seeds){
    auto source=seed.charge_sources(g.nr);out.normalizer_seed_copy_elements=source.size();
    if(rank_count>1){
      mpi(MPI_Allreduce(MPI_IN_PLACE,source.data(),static_cast<int>(source.size()),MPI_DOUBLE,MPI_SUM,so3lr_thermal_world),"owned charge-root seed snapshot");
      out.head_seed_root_collective_calls=1;out.head_seed_root_collective_elements=source.size();
    }
    const auto scatter=[&](std::size_t root,std::size_t node,double weight){
      for(int k=0;k<7;++k)seed.subtract_product(1,k,node,source[k*g.nr+root],weight);};
    if(normalizer)normalizer->visit(scatter);
    else for(std::size_t e=0;e<g.mw.size();++e)scatter(g.mr[e],g.mn[e],g.mw[e]);
  }else if(normalizer)out.normalizer_seed_copy_elements=normalizer->transpose(seed.dense_values());
  else{auto& dense=seed.dense_values();const auto unprojected=dense;out.normalizer_seed_copy_elements=unprojected.size();
    for(std::size_t e=0;e<g.mw.size();++e)for(int k=0;k<7;++k)dense[(7+k)*m+g.mn[e]]-=unprojected[(7+k)*m+g.mr[e]]*g.mw[e];}
  normalizer.reset(); // Lookup metadata need not survive the projection.
  out.normalizer_transpose_ms=normalizer_clock.seconds()*1000.;
  auto bw=session?session->response(seed):gnn_phase(model,fm,P,Z,g.S,g.T,node_owner,&seed,reuse_forward,fold,g.sr_edges);
  const auto G=sum(fold_response?bw.folded:bw.G);
  out.gnn_response_ms=clock.seconds()*1000.;
  out.forward_evaluations=static_cast<std::size_t>(maximum(double(fw.forward_evaluations)))+
      static_cast<std::size_t>(maximum(double(bw.forward_evaluations)));
  out.reverse_evaluations=static_cast<std::size_t>(maximum(double(bw.reverse_evaluations)));
  out.head_refresh_evaluations=static_cast<std::size_t>(maximum(double(bw.head_refresh_evaluations)));
  out.graph_builds=static_cast<std::size_t>(maximum(double(fw.graph_builds+bw.graph_builds)));
  out.plan_builds=static_cast<std::size_t>(maximum(double(fw.plan_builds+bw.plan_builds)));
  out.workspace_builds=static_cast<std::size_t>(maximum(double(fw.workspace_builds+bw.workspace_builds)));
  out.communicator_builds=static_cast<std::size_t>(maximum(double(fw.communicator_builds+bw.communicator_builds)));
  out.sampled_device_bytes=maximum(std::max(fw.sampled_device_bytes,bw.sampled_device_bytes));
  out.response_global_gradient_elements=static_cast<std::size_t>(maximum(double(bw.response_global_gradient_elements)));
  out.response_fold_elements=static_cast<std::size_t>(maximum(double(bw.response_fold_elements)));
  out.response_repeat_elements=static_cast<std::size_t>(maximum(double(bw.response_repeat_elements)));
  out.response_collective_calls=static_cast<std::size_t>(maximum(double(bw.response_collective_calls)));
  out.response_collective_elements=static_cast<std::size_t>(maximum(double(bw.response_collective_elements)));
  if(exchange_comm!=so3lr_thermal_world||exchange_count!=rank_count)throw std::runtime_error("GNN communicator not restored");
  out.ghost=maximum(bw.ghost_after);out.repeat=maximum(bw.repeat_error);if(out.ghost>1e-14)throw std::runtime_error("ghost adjoints");
  if(fold_response){
    for(std::size_t i=0;i<3*n;++i)out.F[i]+=G[i];
    for(std::size_t i=0;i<9*n;++i)out.C[i]+=G[3*n+i];
    for(std::size_t i=0;i<9;++i)out.W[i]+=G[12*n+i];
  }else for(std::size_t j=0;j<m;++j)for(int b=0;b<3;++b){out.F[3*g.pid[j]+b]-=G[3*j+b];for(int a=0;a<3;++a){
      out.C[9*g.pid[j]+3*a+b]+=G[(a+1)*3*m+3*j+b]-P[3*j+a]*G[3*j+b]+G[(a+4)*3*m+3*j+b];
      out.W[3*a+b]-=G[3*j+a]*P[3*j+b];}}
  for(std::size_t i=0;i<n;++i)for(int a=0;a<3;++a)for(int b=0;b<3;++b)out.W[3*a+b]+=real.C[9*i+3*b+a];
  return out;
}
} // private namespace
