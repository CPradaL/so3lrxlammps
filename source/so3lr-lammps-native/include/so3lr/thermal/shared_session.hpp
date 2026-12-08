#pragma once
// Included after active_gnn.hpp in the same private namespace. Unlike the
// split-phase baseline, retain one rank graph, exchange plan, uploaded graph
// and forward workspace between fields and response, for ONE evaluation.
struct ActiveGnnBinding {
  ActiveGnnScope& active;
  explicit ActiveGnnBinding(ActiveGnnScope& a):active(a){active.resume();}
  ~ActiveGnnBinding(){active.suspend();}
  ActiveGnnBinding(const ActiveGnnBinding&)=delete;
  ActiveGnnBinding& operator=(const ActiveGnnBinding&)=delete;
};
// dev_26_thermo: device buffers of the shared GNN session, kept across
// samples by the current backend (capacity-sized, dummy-padded).
struct SessionPool {
  std::size_t node_capacity=0,builds=0;
  std::array<std::size_t,3> segment_capacity{};
  bool pruned=false;
  double sr_cutoff=0.;
  Integers Z;Indices s,t,mask;Values vec;std::array<Values,4> seeds;
  std::unique_ptr<so3lr::LocalCartesianForcesWorkspace> ws;
  std::unique_ptr<so3lr::LocalEnergyReverseWorkspace> comp;
  std::vector<std::size_t> block_edges;
  std::vector<Indices> bs,bt;
  std::vector<Values> bd,bsh;
  ExchangeBuffers exchange;  // dev_30_thermo: MPI staging buffers
  SessionPool()=default;
  SessionPool(const SessionPool&)=delete;
  SessionPool& operator=(const SessionPool&)=delete;
  ~SessionPool(){if(ws)Kokkos::fence();}
};
inline bool current_session_pool_enabled(){
  const char* p=std::getenv("SO3LR_CURRENT_SESSION_POOL");
  if(!p||(p[0]=='1'&&p[1]=='\0'))return true;
  if(p[0]=='0'&&p[1]=='\0')return false;
  throw std::runtime_error("SO3LR_CURRENT_SESSION_POOL must be 0 or 1");
}
// 0.7.1: exchange-timing lines on every sample only with SO3LR_CURRENT_EXCHANGE_PROFILE=1.
inline bool current_exchange_profile(){
  const char* p=std::getenv("SO3LR_CURRENT_EXCHANGE_PROFILE");
  if(!p||(p[0]=='0'&&p[1]=='\0'))return false;
  if(p[0]=='1'&&p[1]=='\0')return true;
  throw std::runtime_error("SO3LR_CURRENT_EXCHANGE_PROFILE must be 0 or 1");
}
// dev_31_thermo: size and rebuild the session pools together across the active ranks.
inline bool current_collective_pool(){
  const char* p=std::getenv("SO3LR_CURRENT_COLLECTIVE_POOL");
  if(!p||(p[0]=='1'&&p[1]=='\0'))return true;
  if(p[0]=='0'&&p[1]=='\0')return false;
  throw std::runtime_error("SO3LR_CURRENT_COLLECTIVE_POOL must be 0 or 1");
}
class SharedGnnSession {
  // Declared first => communicator destroyed after all device buffers.
  ActiveGnnScope active_;
  const so3lr::KokkosLocalCartesianForces& fm_;
  std::size_t m_;
  const so3lr::thermal::FoldGeometry* fold_;
  so3lr::thermal::SessionLifecycle lifecycle_;
  so3lr::RankLocalGraph graph_;
  Plan plan_;
  Integers Z_;
  Indices s_,t_,mask_;
  Values vec_;
  std::array<Values,4> seeds_;
  std::unique_ptr<so3lr::KokkosNodeFeatureExchange> exchange_;
  so3lr::LocalCartesianForcesWorkspace* ws_=nullptr;  // dev_26_thermo: owned by the pool
  SessionPool* pool_=nullptr;
  std::unique_ptr<SessionPool> own_pool_;
  std::size_t node_capacity_=0;bool pool_rebuilt_=false;
  Audit audit_;
  // dev_25_thermo: depth-pruned blocks. Block b runs on the first
  // block_edges_[b] edges of the depth-sorted local edge list, in comp_.
  bool prune_=false;
  std::array<std::size_t,3> depth_edges_{};
  std::vector<int> depth_local_;
  std::vector<std::size_t> block_edges_;
  std::vector<Indices> bs_,bt_;
  std::vector<Values> bd_,bsh_;
  so3lr::LocalEnergyReverseWorkspace* comp_=nullptr;  // dev_26_thermo: owned by the pool
  static bool depth_prune_enabled(){
    const char* p=std::getenv("SO3LR_CURRENT_DEPTH_PRUNE");
    if(!p||(p[0]=='1'&&p[1]=='\0'))return true;
    if(p[0]=='0'&&p[1]=='\0')return false;
    throw std::runtime_error("SO3LR_CURRENT_DEPTH_PRUNE must be 0 or 1");
  }
  void sort_edges_by_depth(const std::vector<int>& depth){
    if(!depth_prune_enabled())return;
    const auto edges=graph_.local_edges();
    std::vector<int> d(edges);
    for(std::size_t e=0;e<edges;++e){
      const auto global=graph_.local_to_global.at(graph_.receivers[e]);
      if(global>=depth.size())throw std::runtime_error("dev25 depth shape");
      d[e]=depth[global];
      if(d[e]<0||d[e]>2)throw std::runtime_error("dev25 edge receiver depth outside 0..2");
    }
    std::vector<std::size_t> order(edges);for(std::size_t e=0;e<edges;++e)order[e]=e;
    std::stable_sort(order.begin(),order.end(),[&](std::size_t a,std::size_t b){return d[a]<d[b];});
    const auto permute=[&](auto& v,std::size_t width){
      if(v.size()!=width*edges)return;
      const auto old=v;
      for(std::size_t e=0;e<edges;++e)for(std::size_t c=0;c<width;++c)v[width*e+c]=old[width*order[e]+c];
    };
    permute(graph_.senders,1);permute(graph_.receivers,1);permute(graph_.edge_vectors,3);permute(graph_.original_edges,1);
    depth_edges_={0,0,0};for(const int x:d)++depth_edges_[static_cast<std::size_t>(x)];
    depth_local_.resize(graph_.local_nodes());
    for(std::size_t j=0;j<graph_.local_nodes();++j)depth_local_[j]=depth.at(graph_.local_to_global[j]);
    prune_=true;
  }
  static std::size_t grow(std::size_t current,std::size_t required,std::size_t slack){
    if(required<=current)return current;
    if(current==0)return required+std::max(slack,required/50);
    return std::max(required+required/20,current+current/10);
  }
  // dev_26_thermo: (re)build the pool for this sample's sizes if needed.
  void prepare_pool(const so3lr::NativeModel& model){
    auto& p=*pool_;const auto& rev=fm_.reverse();const auto L=rev.layers();
    const auto ln=graph_.local_nodes();const auto E=graph_.local_edges();
    const std::array<std::size_t,3> need=prune_?depth_edges_:std::array<std::size_t,3>{E,0,0};
    const bool fits=p.ws&&p.pruned==prune_&&ln<p.node_capacity&&
        need[0]<=p.segment_capacity[0]&&need[1]<=p.segment_capacity[1]&&need[2]<=p.segment_capacity[2];
    // dev_31_thermo: count rebuilds on every rank; with the collective pool,
    // agree on the largest need and rebuild together.
    // One active rank holds the whole lifted graph and has nobody to keep
    // waiting: it keeps the dev_26 sizing (15% headroom there does not fit 40 GB).
    const bool collective=current_collective_pool()&&active_.local_count>1;
    int wanted=fits?0:1,ranks_rebuilding=0;
    mpi(MPI_Allreduce(&wanted,&ranks_rebuilding,1,MPI_INT,MPI_SUM,active_.comm),"dev31 pool rebuild count");
    unsigned long long mine[4]={ln+1,need[0],need[1],need[2]},most[4]={0,0,0,0};
    if(collective)mpi(MPI_Allreduce(mine,most,4,MPI_UNSIGNED_LONG_LONG,MPI_MAX,active_.comm),"dev31 pool maximum need");
    const bool rebuild=collective?ranks_rebuilding>0:!fits;
    if(ranks_rebuilding>0&&active_.local_rank==0){
      std::printf("SO3LR_CURRENT_DEV31_POOL ranks_rebuilding=%d collective=%d\n",ranks_rebuilding,collective?1:0);std::fflush(stdout);}
    const auto shared=[](std::size_t current,unsigned long long required){
      const auto r=static_cast<std::size_t>(required);if(r<=current)return current;return std::max(r+r*15/100,current+current/10);};
    pool_rebuilt_=rebuild;
    if(rebuild){
      Kokkos::fence();
      p.bs.clear();p.bt.clear();p.bd.clear();p.bsh.clear();p.comp.reset();p.ws.reset();
      if(collective){p.node_capacity=shared(p.node_capacity,most[0]);  // dev_31_thermo
        for(std::size_t s=0;s<3;++s)
          p.segment_capacity[s]=(s==0||prune_)?shared(p.segment_capacity[s],std::max<unsigned long long>(most[s+1],1)):0;
      }else{
      p.node_capacity=grow(p.node_capacity,ln+1,64);
      for(std::size_t s=0;s<3;++s)
        p.segment_capacity[s]=(s==0||prune_)?grow(p.segment_capacity[s],std::max<std::size_t>(need[s],1),512):0;
      }
      p.pruned=prune_;p.sr_cutoff=model.architecture_number("short_range_cutoff_angstrom");
      const auto nc=p.node_capacity,C0=p.segment_capacity[0],C1=p.segment_capacity[1],C2=p.segment_capacity[2],Ec=C0+C1+C2;
      p.Z=Integers("dev26_session_Z",nc);p.s=Indices("dev26_session_s",Ec);p.t=Indices("dev26_session_t",Ec);
      p.mask=Indices("dev26_session_owned",nc);p.vec=Values("dev26_session_vectors",3*Ec);
      for(int head=0;head<4;++head)p.seeds[head]=Values("dev26_session_seed"+std::to_string(head),nc);
      p.ws=std::make_unique<so3lr::LocalCartesianForcesWorkspace>(nc,Ec,model.arch());
      p.block_edges.assign(L,Ec);
      if(prune_&&L==3){p.block_edges[1]=C0+C1;p.block_edges[2]=C0;}
      auto& ws=*p.ws;
      p.comp=std::make_unique<so3lr::LocalEnergyReverseWorkspace>(ws.reverse);
      std::vector<so3lr::CompleteTransformerReverseWorkspace> blocks;blocks.reserve(L);
      const auto& first=ws.reverse.blocks[0].attention.forward;
      for(std::size_t b=0;b<L;++b){
        const auto eb=p.block_edges[b];
        if(eb==Ec){blocks.push_back(ws.reverse.blocks[b]);continue;}
        blocks.emplace_back(nc,eb,model.arch().dims());
        auto& attention=blocks.back().attention;
        attention.defer_radial_geometry=ws.reverse.blocks[b].attention.defer_radial_geometry;
        if(ws.reverse.shared_radial_geometry){
          const auto rbf=first.radial_basis.extent(0)/Ec;
          if(first.cutoff.extent(0)!=Ec||rbf*Ec!=first.radial_basis.extent(0))
            throw std::runtime_error("dev26 shared radial geometry shape");
          attention.forward.cutoff=Values(first.cutoff.data(),eb);
          attention.forward.radial_basis=Values(first.radial_basis.data(),eb*rbf);
          attention.forward.reuse_geometry=true;
        }
      }
      p.comp->blocks=std::move(blocks);
      const auto& dist=fm_.distances(ws);const auto& sh=fm_.sh_vectors(ws);
      if(dist.extent(0)!=Ec||sh.extent(0)%Ec)throw std::runtime_error("dev26 geometry shape");
      const auto shw=sh.extent(0)/Ec;
      for(std::size_t b=0;b<L;++b){
        const auto eb=p.block_edges[b];
        p.bs.push_back(eb==Ec?p.s:Indices(p.s.data(),eb));p.bt.push_back(eb==Ec?p.t:Indices(p.t.data(),eb));
        p.bd.push_back(eb==Ec?dist:Values(dist.data(),eb));p.bsh.push_back(eb==Ec?sh:Values(sh.data(),eb*shw));
      }
      ++p.builds;
      if(active_.local_rank==0){
        std::printf("SO3LR_CURRENT_DEV26_POOL builds=%zu prune=%s node_capacity=%zu segments=%zu,%zu,%zu "
                    "local_nodes=%zu local_edges=%zu (local rank 0)\n",p.builds,prune_?"on":"off",nc,C0,C1,C2,ln,E);
        std::fflush(stdout);
      }
    }
    Z_=p.Z;s_=p.s;t_=p.t;mask_=p.mask;vec_=p.vec;seeds_=p.seeds;ws_=p.ws.get();comp_=p.comp.get();
    block_edges_=p.block_edges;bs_=p.bs;bt_=p.bt;bd_=p.bd;bsh_=p.bsh;node_capacity_=p.node_capacity;
    upload_padded();
  }
  // Real rows/edges first in each depth segment, then the dummy tail.
  void upload_padded(){
    const auto& p=*pool_;const auto ln=graph_.local_nodes();const auto nc=p.node_capacity;
    const auto C=p.segment_capacity;const std::size_t Ec=C[0]+C[1]+C[2];
    std::vector<std::int64_t> z(nc,1);std::copy(graph_.atomic_numbers.begin(),graph_.atomic_numbers.end(),z.begin());
    std::vector<std::size_t> owned(nc,0);for(auto j:graph_.owned_local)owned[j]=1;
    std::vector<std::size_t> s(Ec),t(Ec);std::vector<double> v(3*Ec,0.);
    const std::size_t dummies=nc-ln;
    for(std::size_t e=0;e<Ec;++e){const auto d=ln+e%dummies;s[e]=d;t[e]=d;v[3*e]=p.sr_cutoff+1.;}
    const std::array<std::size_t,3> real=prune_?depth_edges_:std::array<std::size_t,3>{graph_.local_edges(),0,0};
    std::size_t source=0,target=0;
    for(std::size_t seg=0;seg<3;++seg){
      if(real[seg]>C[seg])throw std::runtime_error("dev26 segment capacity");
      for(std::size_t k=0;k<real[seg];++k,++source){
        s[target+k]=graph_.senders[source];t[target+k]=graph_.receivers[source];
        for(int a=0;a<3;++a)v[3*(target+k)+a]=graph_.edge_vectors[3*source+a];
      }
      target+=C[seg];
    }
    if(source!=graph_.local_edges())throw std::runtime_error("dev26 edge count");
    upload(Z_,z);upload(mask_,owned);upload(s_,s);upload(t_,t);upload(vec_,v);
  }
  // Block descriptors shared from block 0 must be prefix views in pruned blocks.
  void retarget_descriptors(){
    auto& cw=*comp_;const auto E=vec_.extent(0)/3;  // dev_26_thermo: padded edge count
    if(!cw.shared_radial_geometry)return;
    const auto& first=cw.blocks[0].attention.forward;
    for(std::size_t b=1;b<cw.blocks.size();++b){
      const auto eb=block_edges_[b];if(eb==E)continue;
      auto& forward=cw.blocks[b].attention.forward;
      if(first.descriptor_distances.extent(0))forward.descriptor_distances=Values(first.descriptor_distances.data(),eb);
      if(first.descriptor_derivatives.extent(0))forward.descriptor_derivatives=Values(first.descriptor_derivatives.data(),eb);
    }
  }
  // The geometry reverse reads every block's per-edge gradients at full
  // length: copy the pruned prefixes; the tails stay zero (never written).
  void copy_pruned_gradients(){
    auto& ws=*ws_;auto& cw=*comp_;const auto& rev=fm_.reverse();const auto E=vec_.extent(0)/3;  // dev_26_thermo
    const auto copy=[](const Values& source,const Values& target){
      if(!source.extent(0))return;
      if(source.extent(0)>target.extent(0))throw std::runtime_error("dev25 gradient copy shape");
      Kokkos::deep_copy(Values(target.data(),source.extent(0)),source);
    };
    for(std::size_t b=0;b<cw.blocks.size();++b){
      if(block_edges_[b]==E)continue;
      copy(rev.block_grad_distances(cw,b),rev.block_grad_distances(ws.reverse,b));
      copy(rev.block_grad_sh(cw,b),rev.block_grad_sh(ws.reverse,b));
      copy(cw.blocks[b].attention.grad_radial_basis,ws.reverse.blocks[b].attention.grad_radial_basis);
      copy(cw.blocks[b].attention.attention_reverse.grad_cutoff,ws.reverse.blocks[b].attention.attention_reverse.grad_cutoff);
    }
  }
  GnnPhase empty() const {
    GnnPhase out;out.E.assign(m_,0.);out.raw.assign(m_,0.);out.h.assign(m_,0.);out.c.assign(m_,0.);
    if(fold_)out.folded.assign(12*fold_->physical_atoms+9,0.);else out.G.assign(7*3*m_,0.);return out;
  }
  void sample_memory(GnnPhase& out) const {
    std::size_t free=0,total=0;cuda_check(cudaMemGetInfo(&free,&total),"shared current memory sample");
    out.sampled_device_bytes=std::max(out.sampled_device_bytes,double(total-free));
  }
 public:
  SharedGnnSession(const so3lr::NativeModel& model,const so3lr::KokkosLocalCartesianForces& fm,
      const std::vector<double>& P,const std::vector<std::int64_t>& Z,
      const std::vector<std::size_t>& S,const std::vector<std::size_t>& T,const std::vector<int>& owner,
      const so3lr::thermal::FoldGeometry* fold=nullptr,std::size_t global_edges=0,
      const std::vector<int>* depth=nullptr,SessionPool* pool=nullptr)
      :active_(owner),fm_(fm),m_(Z.size()),fold_(fold){
    pool_=current_session_pool_enabled()?pool:nullptr;  // dev_26_thermo
    if(!pool_){own_pool_=std::make_unique<SessionPool>();pool_=own_pool_.get();}
    if(exchange_buffers_enabled())audit_.buffers=&pool_->exchange;  // dev_30_thermo
    if(active_.comm!=MPI_COMM_NULL){
      std::vector<double> vectors;vectors.reserve(3*S.size());
      for(std::size_t e=0;e<S.size();++e)for(int b=0;b<3;++b)vectors.push_back(P[3*T[e]+b]-P[3*S[e]+b]);
      const auto& rev=fm_.reverse();
      exchange_=std::make_unique<so3lr::KokkosNodeFeatureExchange>(rev.dims().invariant_width,rev.dims().equivariant_width);
      graph_=so3lr::build_receiver_owned_rank_local_graph(active_.local_rank,active_.compact_owner,Z,vectors,S,T);
      graph_.global_edges=global_edges?global_edges:S.size();
      depth_edges_={graph_.local_edges(),0,0};  // dev_26_thermo: unpruned layout by default
      if(depth)sort_edges_by_depth(*depth);  // dev_25_thermo
      plan_=plan_for(graph_,active_.compact_owner);
      int counts[2]={static_cast<int>(graph_.owned_local.size()),static_cast<int>(graph_.local_edges())},all[2]{};
      mpi(MPI_Allreduce(counts,all,2,MPI_INT,MPI_SUM,active_.comm),"shared graph coverage");
      if(all[0]!=static_cast<int>(m_)||all[1]!=static_cast<int>(graph_.global_edges))throw std::runtime_error("shared graph coverage");
      prepare_pool(model);  // dev_26_thermo
    }
    // Real/mesh routines between phases use the active LAMMPS WORLD, not
    // the compact active-GNN communicator (particularly with idle ranks).
    active_.suspend();
  }
  SharedGnnSession(const SharedGnnSession&)=delete;
  SharedGnnSession& operator=(const SharedGnnSession&)=delete;
  GnnPhase fields(){
    lifecycle_.begin_fields();GnnPhase out=empty();ActiveGnnBinding binding(active_);
    if(active_.comm==MPI_COMM_NULL)return out;
    out.graph_builds=out.plan_builds=out.communicator_builds=1;
    out.workspace_builds=pool_rebuilt_?1:0;  // dev_26_thermo
    sample_memory(out);const auto& rev=fm_.reverse();auto& ws=*ws_;
    ++out.forward_evaluations;fm_.launch_geometry_forward_device(vec_,ws);
    auto& cw=*comp_;  // dev_25_thermo: per-block edge prefixes
    for(std::size_t b=0;b<rev.layers();++b){rev.launch_block_forward_device(b,Z_,bd_[b],bsh_[b],bs_[b],bt_[b],cw);
      if(b==0)retarget_descriptors();
      if(b+1<rev.layers())forward(plan_,*exchange_,rev.block_final_inv(cw,b),rev.block_final_ev(cw,b),audit_);}
    rev.launch_output_heads_device(Z_,cw);Kokkos::fence();sample_memory(out);
    if(!rev.has_c6_head())throw std::runtime_error("shared current requires explicit C6 head");
    auto E=owned_rows(download(rev.atomic_energies(cw)),graph_,1);
    auto q=owned_rows(download(rev.raw_charges(cw)),graph_,1);
    auto a=owned_rows(download(rev.hirshfeld_ratios(cw)),graph_,1);
    auto c=owned_rows(download(rev.c6_ratios(cw)),graph_,1);
    if(active_.local_rank==0){out.E=std::move(E);out.raw=std::move(q);out.h=std::move(a);out.c=std::move(c);}
    return out;
  }
  GnnPhase response(const so3lr::thermal::HeadSeeds& seeds){
    if(seeds.global_nodes()!=m_)throw std::runtime_error("shared current four-head seven-seed shape");
    lifecycle_.begin_response();GnnPhase out=empty();ActiveGnnBinding binding(active_);
    if(active_.comm==MPI_COMM_NULL)return out;
    const auto& rev=fm_.reverse();auto& ws=*ws_;auto& cw=*comp_;const auto ln=graph_.local_nodes();
    sample_memory(out);std::vector<double> gradients(fold_?0:7*3*m_);
    // dev 43: seven seed columns; the eighth (repeat) VJP only on request.
    const std::size_t passes=so3lr::thermal::current_repeat_check()?8:7;
    std::unique_ptr<so3lr::thermal::OwnedResponseFold> accumulator;
    if(fold_)accumulator=std::make_unique<so3lr::thermal::OwnedResponseFold>(*fold_,graph_.local_to_global,graph_.owned_local,passes);
    // dev_28_thermo: with the folded response, passes 4-6 are merged into 1-3.
    const bool merge=accumulator&&so3lr::thermal::current_merge_passes();
    {static bool reported=false;
     if(!reported&&active_.local_rank==0){std::printf("SO3LR_CURRENT_DEV28_PASSES merged=%d vjps=%zu\n",merge?1:0,
         merge?passes-3:passes);std::fflush(stdout);reported=true;}}
    std::size_t evaluated=0;
    for(std::size_t pass=0;pass<passes;++pass){const auto k=pass%7;
      if(merge&&k>=4){accumulator->add(pass,std::vector<double>(3*ln,0.));continue;}
      const bool paired=merge&&k>=1&&k<=3;
      // The field phase has not consumed the heads at the first VJP. Later
      // VJPs must restore their destructively used hidden scratch (dev30 R2).
      if(evaluated>0){rev.launch_output_heads_device(Z_,cw);Kokkos::fence();++out.head_refresh_evaluations;}
      ++out.reverse_evaluations;++evaluated;
      for(int head=0;head<4;++head){std::vector<double> weights(node_capacity_,0.);  // dev_26_thermo
        for(auto j:graph_.owned_local){const auto g=graph_.local_to_global[j];
          const double v=seeds.value(head,k,g)+(paired?seeds.value(head,k+3,g):0.);weights[j]=v;
          if(prune_&&v!=0.&&depth_local_[j]>0)
            throw std::runtime_error("dev25: nonzero head seed on a non-root node; depth pruning would be inexact");}
        upload(seeds_[head],weights);}
      rev.launch_owned_multihead_reverse_device(Z_,mask_,seeds_[0],seeds_[1],seeds_[2],0.,cw,seeds_[3]);
      for(std::size_t b=rev.layers();b-->0;){rev.launch_block_reverse_device(b,bd_[b],bsh_[b],bs_[b],bt_[b],cw,true);
        if(b>0)reverse(plan_,*exchange_,rev,rev.block_grad_inv(cw,b),rev.block_grad_ev(cw,b),audit_);}
      copy_pruned_gradients();  // dev_25_thermo
      fm_.launch_geometry_reverse_device(vec_,s_,t_,ws);Kokkos::fence();force_reverse(plan_,fm_,ws,audit_);
      auto grad=download(fm_.atomic_forces(ws));sample_memory(out);
      grad.resize(3*ln);for(auto& x:grad)x=-x;  // dev_26_thermo: real rows only
      if(accumulator)accumulator->add(pass,grad);
      else{auto global=owned_rows(grad,graph_,3);
        if(pass<7)std::copy(global.begin(),global.end(),gradients.begin()+k*3*m_);
        else out.repeat_error=compare(global,std::vector<double>(gradients.begin(),gradients.begin()+3*m_),"shared repeat force VJP",1e-10,1e-10);}
    }
    // 0.7.1: exchange timing for the first 10 samples, then every 100th.
    static std::size_t exchange_reports=0;++exchange_reports;
    const bool report_exchange=current_exchange_profile()||exchange_reports<=10||exchange_reports%100==0;
    {const double exchange=maximum(audit_.exchange_ms);  // dev_27_thermo
     if(active_.local_rank==0&&exchange_count>1&&report_exchange){
       std::printf("SO3LR_CURRENT_DEV27_EXCHANGE exchange_ms_max=%.2f forward_calls=%d reverse_calls=%d force_calls=%d full_audit=%d\n",
                   exchange,audit_.forward_calls,audit_.reverse_calls,audit_.force_calls,exchange_full_audit()?1:0);
       std::fflush(stdout);}}
    {double local[8],stages[8]={};  // dev_30_thermo: per-stage exchange maxima over ranks
     for(int k=0;k<7;++k)local[k]=audit_.stage_ms[k];local[7]=audit_.buffers?double(audit_.buffers->grows):0.;
     mpi(MPI_Allreduce(local,stages,8,MPI_DOUBLE,MPI_MAX,exchange_comm),"dev30 exchange stages");
     if(active_.local_rank==0&&exchange_count>1&&report_exchange){
       std::printf("SO3LR_CURRENT_DEV30_EXCHANGE buffered=%d grows=%.0f pack_ms=%.2f d2h_ms=%.2f wait_ms=%.2f mpi_ms=%.2f "
                   "h2d_ms=%.2f unpack_ms=%.2f check_ms=%.2f\n",audit_.buffers?1:0,stages[7],stages[0],stages[1],stages[2],
                   stages[3],stages[4],stages[5],stages[6]);
       std::fflush(stdout);}}
    out.ghost_after=maximum(std::max(audit_.adjoint_after,audit_.force_after));
    if(accumulator){
      auto physical=sum(accumulator->values());out.repeat_error=maximum(accumulator->repeat_error());
      out.response_fold_elements=physical.size();out.response_repeat_elements=accumulator->repeat_elements();
      out.response_collective_calls=1;out.response_collective_elements=physical.size();
      if(active_.local_rank==0)out.folded=std::move(physical);
    }else{out.response_global_gradient_elements=gradients.size();out.response_repeat_elements=3*m_;
      out.response_collective_calls=8;out.response_collective_elements=8*3*m_;
      if(active_.local_rank==0)out.G=std::move(gradients);}
    return out;
  }
};
