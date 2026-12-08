#include <mpi.h>
// Each call binds the active LAMMPS world; no MPI_COMM_WORLD collectives
// are hidden in an ordinary simulation or in a partition communicator.
static MPI_Comm so3lr_thermal_world=MPI_COMM_NULL;
#include "so3lr/thermal/evaluator.hpp"
#include "so3lr/thermal/current_backend.hpp"
namespace so3lr::thermal {
struct CurrentBackend::Impl {
  const NativeModel model;
  KokkosLocalCartesianForces fm;
  So3lrRepulsion rep;
  std::array<so3lr_pme::workspace::Workspace,2> workspaces;
  SessionPool session_pool;  // dev_26_thermo: GNN session buffers kept across samples
  MPI_Comm world;
  const bool reuse_forward=so3lr::thermal::reuse_current_forward();
  const bool reuse_session=so3lr::thermal::reuse_current_session();
  const bool stream_normalizer=so3lr::thermal::stream_current_normalizer();
  const bool factorized_normalizer=so3lr::thermal::factorize_current_normalizer();
  const bool fold_response=so3lr::thermal::fold_current_response();
  const bool partition_topology=so3lr::thermal::partition_current_topology();
  const bool own_head_seeds=so3lr::thermal::own_current_head_seeds();
  const bool owner_reduced_real=so3lr::thermal::reduce_current_real_response() && own_head_seeds;
  Impl(const NativeModel& m,MPI_Comm w):model(m),fm(model),rep(load_so3lr_repulsion(model)),world(w){
    if(m.arch().layers!=3||rep.parameters.kind!=1||!fm.reverse().has_c6_head())
      throw std::runtime_error("current backend requires tested three-layer NLH/explicit-C6 Tauri model");
    for(const auto& p:std::vector<std::pair<std::string,double>>{{"lr_bohr_angstrom",.5291772105638411},{"lr_hartree_ev",27.211386024367243},
        {"lr_electrostatic_ke",14.399645351950548},
        {"lr_dispersion_scale",1.},{"lr_fine_structure",.007297352566206496}})
      if(m.architecture_number(p.first)!=p.second)throw std::runtime_error("unsupported current model constant "+p.first);
  }
};
CurrentBackend::CurrentBackend(const NativeModel& m,MPI_Comm w):impl_(std::make_unique<Impl>(m,w)){}
CurrentBackend::~CurrentBackend()=default;
CurrentResult CurrentBackend::evaluate(const CurrentInput& in){
  auto& p=*impl_;so3lr_thermal_world=p.world;
  Kokkos::Timer clock;std::size_t free_entry=0,total_entry=0;
  cuda_check(cudaMemGetInfo(&free_entry,&total_entry),"current entry memory sample");
  MPI_Comm_rank(p.world,&rank_id);MPI_Comm_size(p.world,&rank_count);
  int policy=p.reuse_forward?1:0,minimum_policy=0,maximum_policy=0;
  MPI_Allreduce(&policy,&minimum_policy,1,MPI_INT,MPI_MIN,p.world);
  MPI_Allreduce(&policy,&maximum_policy,1,MPI_INT,MPI_MAX,p.world);
  if(minimum_policy!=maximum_policy)throw std::runtime_error("current forward-reuse policy differs across ranks");
  policy=p.reuse_session?1:0;
  MPI_Allreduce(&policy,&minimum_policy,1,MPI_INT,MPI_MIN,p.world);
  MPI_Allreduce(&policy,&maximum_policy,1,MPI_INT,MPI_MAX,p.world);
  if(minimum_policy!=maximum_policy)throw std::runtime_error("current session-reuse policy differs across ranks");
  if(p.reuse_session&&!p.reuse_forward)throw std::runtime_error("session reuse requires forward reuse");
  policy=p.stream_normalizer?1:0;
  MPI_Allreduce(&policy,&minimum_policy,1,MPI_INT,MPI_MIN,p.world);
  MPI_Allreduce(&policy,&maximum_policy,1,MPI_INT,MPI_MAX,p.world);
  if(minimum_policy!=maximum_policy)throw std::runtime_error("current normalizer policy differs across ranks");
  policy=p.factorized_normalizer?1:0;
  mpi(MPI_Allreduce(&policy,&minimum_policy,1,MPI_INT,MPI_MIN,p.world),"charge moment policy minimum");
  mpi(MPI_Allreduce(&policy,&maximum_policy,1,MPI_INT,MPI_MAX,p.world),"charge moment policy maximum");
  if(minimum_policy!=maximum_policy)throw std::runtime_error("current charge moment policy differs across ranks");
  policy=p.fold_response?1:0;
  MPI_Allreduce(&policy,&minimum_policy,1,MPI_INT,MPI_MIN,p.world);
  MPI_Allreduce(&policy,&maximum_policy,1,MPI_INT,MPI_MAX,p.world);
  if(minimum_policy!=maximum_policy)throw std::runtime_error("current response-fold policy differs across ranks");
  policy=p.partition_topology?1:0;
  MPI_Allreduce(&policy,&minimum_policy,1,MPI_INT,MPI_MIN,p.world);
  MPI_Allreduce(&policy,&maximum_policy,1,MPI_INT,MPI_MAX,p.world);
  if(minimum_policy!=maximum_policy)throw std::runtime_error("current topology policy differs across ranks");
  policy=p.own_head_seeds?1:0;
  MPI_Allreduce(&policy,&minimum_policy,1,MPI_INT,MPI_MIN,p.world);
  MPI_Allreduce(&policy,&maximum_policy,1,MPI_INT,MPI_MAX,p.world);
  if(minimum_policy!=maximum_policy)throw std::runtime_error("current head-seed policy differs across ranks");
  policy=p.owner_reduced_real?1:0;
  mpi(MPI_Allreduce(&policy,&minimum_policy,1,MPI_INT,MPI_MIN,p.world),"real-response policy minimum");
  mpi(MPI_Allreduce(&policy,&maximum_policy,1,MPI_INT,MPI_MAX,p.world),"real-response policy maximum");
  if(minimum_policy!=maximum_policy)throw std::runtime_error("current real-response policy differs across ranks");
  exchange_comm=p.world;exchange_count=rank_count;mesh25::rank_id=rank_id;mesh25::ranks=rank_count;
  const auto n=in.atomic_numbers.size();
  if(!n||n>current_atom_limit||in.owner.size()!=n||in.masses.size()!=n||in.positions.size()!=3*n||in.velocities.size()!=3*n)
    throw std::runtime_error("current input size or bulk atom capacity");
  if(n>64&&!(p.factorized_normalizer&&p.fold_response&&p.partition_topology&&p.own_head_seeds&&p.owner_reduced_real&&p.reuse_session))
    throw std::runtime_error("bulk current requires the factorized owner-local session");
  const auto& prm=in.parameters;
  for(const auto& mesh:{prm.mesh,prm.dispersion_mesh})
    for(auto s:mesh)if(s<4||s>128||s%2)throw std::runtime_error("current backend supports even meshes 4..128");
  for(double value:{prm.electro_smear,prm.dispersion_smear,prm.charge_width})
    if(!std::isfinite(value)||value<=0.)throw std::runtime_error("invalid thermal PME smearing");
  for(double cuton:{prm.electro_cuton,prm.dispersion_cuton})
    if(!std::isfinite(cuton)||cuton<0.||cuton>=prm.long_cutoff)throw std::runtime_error("invalid thermal LR switch");
  auto e=evaluate28(p.model,p.fm,p.rep,p.workspaces,in.positions,in.owner,in.atomic_numbers,in.lengths,prm,p.reuse_forward,p.reuse_session,p.stream_normalizer,p.fold_response,p.partition_topology,p.own_head_seeds,p.owner_reduced_real,p.factorized_normalizer,&p.session_pool);
  const auto b=thermal27::assemble(e.U,e.C,in.velocities,in.masses);CurrentResult out;
  out.energy=e.U;out.force=e.F;out.work_tensor=e.C;out.strain_virial=e.W;
  out.fft_plan_builds=p.workspaces[0].fft_pair_builds+p.workspaces[1].fft_pair_builds;
  out.potential=b.potential;out.kinetic=b.kinetic;out.convective=b.convective;out.work=b.work;out.total=b.total;
  out.nodes=e.graph.Z.size();out.edges=e.graph.sr_edges;out.lr_edges=e.graph.lr_edges;out.charge_roots=e.graph.nr;
  out.partitioned_topology=p.partition_topology;
  out.owned_head_seeds=p.own_head_seeds;
  out.owner_reduced_real_response=p.owner_reduced_real;
  out.real_response_counts=std::move(e.real_response_counts);
  out.real_response_accumulator_elements=e.real_response_accumulator_elements;
  out.real_response_collectives=e.real_response_collectives;
  const unsigned long long local_seeds[3]={static_cast<unsigned long long>(e.head_seed_columns),
      static_cast<unsigned long long>(e.head_seed_elements),static_cast<unsigned long long>(e.head_seed_lookup_elements)};
  std::vector<unsigned long long> seed_counts(3*rank_count);
  MPI_Allgather(local_seeds,3,MPI_UNSIGNED_LONG_LONG,seed_counts.data(),3,MPI_UNSIGNED_LONG_LONG,p.world);
  for(int r=0;r<rank_count;++r){
    out.head_seed_columns_per_rank.push_back(seed_counts[3*r]);out.head_seed_elements_per_rank.push_back(seed_counts[3*r+1]);
    out.head_seed_lookup_elements_per_rank.push_back(seed_counts[3*r+2]);
    if(seed_counts[3*r+1]!=28*seed_counts[3*r])throw std::runtime_error("current head-seed row coverage");
  }
  if(std::accumulate(out.head_seed_columns_per_rank.begin(),out.head_seed_columns_per_rank.end(),std::size_t(0))!=
      (p.own_head_seeds?1:rank_count)*out.nodes)throw std::runtime_error("current head-seed column coverage");
  out.head_seed_root_collective_calls=e.head_seed_root_collective_calls;out.head_seed_root_collective_elements=e.head_seed_root_collective_elements;
  const unsigned long long local_edges[2]={static_cast<unsigned long long>(e.graph.S.size()),static_cast<unsigned long long>(e.graph.LS.size())};
  std::vector<unsigned long long> edge_counts(2*rank_count);
  MPI_Allgather(local_edges,2,MPI_UNSIGNED_LONG_LONG,edge_counts.data(),2,MPI_UNSIGNED_LONG_LONG,p.world);
  for(int r=0;r<rank_count;++r){out.topology_sr_edges_per_rank.push_back(edge_counts[2*r]);out.topology_lr_edges_per_rank.push_back(edge_counts[2*r+1]);}
  const auto copies=p.partition_topology?1:rank_count;
  if(std::accumulate(out.topology_sr_edges_per_rank.begin(),out.topology_sr_edges_per_rank.end(),std::size_t(0))!=copies*out.edges||
     std::accumulate(out.topology_lr_edges_per_rank.begin(),out.topology_lr_edges_per_rank.end(),std::size_t(0))!=copies*out.lr_edges)
    throw std::runtime_error("current topology edge coverage");
  out.reused_forward=p.reuse_forward;out.forward_evaluations=e.forward_evaluations;out.reverse_evaluations=e.reverse_evaluations;
  out.head_refresh_evaluations=e.head_refresh_evaluations;
  out.reused_session=p.reuse_session;
  out.streamed_normalizer=p.stream_normalizer&&!p.factorized_normalizer;
  out.factorized_normalizer=p.factorized_normalizer;
  out.raw_charge_roots=std::move(e.raw_roots);out.projected_charge_roots=std::move(e.projected_roots);
  out.folded_response=p.fold_response;
  out.response_global_gradient_elements=e.response_global_gradient_elements;out.response_fold_elements=e.response_fold_elements;
  out.response_repeat_elements=e.response_repeat_elements;out.response_collective_calls=e.response_collective_calls;
  out.response_collective_elements=e.response_collective_elements;
  out.normalizer_entries=e.normalizer_entries;out.normalizer_stored_entries=e.normalizer_stored_entries;
  out.normalizer_seed_copy_elements=e.normalizer_seed_copy_elements;out.normalizer_lookup_nodes=e.normalizer_lookup_nodes;
  out.graph_builds=e.graph_builds;out.plan_builds=e.plan_builds;out.workspace_builds=e.workspace_builds;out.communicator_builds=e.communicator_builds;
  double timings[9]={e.graph_ms,e.gnn_forward_ms,e.gnn_response_ms,e.real_ms,e.mesh_ms,clock.seconds()*1000.,double(total_entry-free_entry),e.normalizer_forward_ms,e.normalizer_transpose_ms},maximums[9]{};
  MPI_Allreduce(timings,maximums,9,MPI_DOUBLE,MPI_MAX,p.world);
  out.graph_ms=maximums[0];out.gnn_forward_ms=maximums[1];out.gnn_response_ms=maximums[2];out.real_ms=maximums[3];out.mesh_ms=maximums[4];out.total_ms=maximums[5];
  out.device_entry_bytes=maximums[6];out.sampled_device_bytes=std::max(e.sampled_device_bytes,out.device_entry_bytes);
  out.normalizer_forward_ms=maximums[7];out.normalizer_transpose_ms=maximums[8];
  int device;cuda_check(cudaGetDevice(&device),"current GPU");cudaDeviceProp props{};cuda_check(cudaGetDeviceProperties(&props,device),"current GPU properties");
  std::vector<char> ids(16*rank_count);MPI_Allgather(props.uuid.bytes,16,MPI_CHAR,ids.data(),16,MPI_CHAR,p.world);
  for(int r=0;r<rank_count;++r)out.gpu_uuids.push_back(hex(ids.data()+16*r));
  if(std::set<std::string>(out.gpu_uuids.begin(),out.gpu_uuids.end()).size()!=static_cast<std::size_t>(rank_count))throw std::runtime_error("current ranks share a GPU unexpectedly");
  out.ghost=e.ghost;out.repeat=e.repeat;return out;
}
}
