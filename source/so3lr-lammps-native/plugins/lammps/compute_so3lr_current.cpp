#include "compute_so3lr_current.h"
#include "so3lr/thermal/current_buffer.hpp"
#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "lammps.h"
#include "pair.h"
#include "update.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <stdexcept>
#include <string>
using namespace LAMMPS_NS;
namespace {
template<class T>void array29(std::ostream& o,const char* key,const std::vector<T>& v){o<<",\""<<key<<"\":[";for(std::size_t i=0;i<v.size();++i)o<<(i?",":"")<<v[i];o<<"]";}
// dev_23_thermal: tolerances are arguments (FP64 pair: the original 1e-7 +
// 1e-9 relative) and the largest deviation is returned for the audit.
double check29(const std::vector<double>& a,const std::vector<double>& b,const char* what,
               double atol=1e-7,double rtol=1e-9){
  if(a.size()!=b.size())throw std::runtime_error(std::string(what)+" shape");
  double worst=0.;
  for(std::size_t i=0;i<a.size();++i){
    if(!std::isfinite(a[i])||!std::isfinite(b[i])||std::abs(a[i]-b[i])>atol+rtol*std::abs(b[i]))
      throw std::runtime_error(std::string(what)+" differs from ordinary pair at index "+std::to_string(i)+
                               " by "+std::to_string(std::abs(a[i]-b[i])));
    worst=std::max(worst,std::abs(a[i]-b[i]));
  }
  return worst;
}
}
ComputeSO3LRCurrent::ComputeSO3LRCurrent(LAMMPS* lmp,int narg,char** arg):Compute(lmp,narg,arg){
  if(narg<3||narg>4||std::strcmp(arg[1],"all")||(narg==4&&std::strcmp(arg[3],"com")))
    error->all(FLERR,"Use compute ID all so3lr/current [com] (extensive current)");
  com_frame_=narg==4;
  vector_flag=1;size_vector=6;extvector=1;vector=new double[6]{};
}
ComputeSO3LRCurrent::~ComputeSO3LRCurrent(){backend_.reset();delete[] vector;}
void ComputeSO3LRCurrent::init(){
  if(lmp->kokkos==nullptr)error->all(FLERR,"so3lr/current requires lmp -k on for shared Kokkos lifetime and GPU binding");
  if(std::strcmp(update->unit_style,"metal"))error->all(FLERR,"so3lr/current requires units metal");
  // dev_23_thermal: the FP32 pair supplies the same snapshot; the current is
  // still the FP64 engine's.
  const bool fp64_pair=force->pair&&!std::strcmp(force->pair_style,"so3lr/native/pme");
  const bool fp32_pair=force->pair&&(!std::strcmp(force->pair_style,"so3lr/tauri")||
                                     !std::strcmp(force->pair_style,"so3lr/native/pme/fp32"));
  if(!fp64_pair&&!fp32_pair)
    error->all(FLERR,"so3lr/current requires pair_style so3lr/tauri or so3lr/native/pme (no hybrid or turbo)");
  fp32_pair_=fp32_pair;
  if(comm->me==0){std::printf("SO3LR_CURRENT_PAIR precision=%s style=%s\n",fp32_pair?"fp32":"fp64",force->pair_style);std::fflush(stdout);}
  if(domain->triclinic||!domain->xperiodic||!domain->yperiodic||!domain->zperiodic)
    error->all(FLERR,"so3lr/current requires a fully periodic orthorhombic cell");
  pair_=force->pair;int dim=-1;snapshot_=static_cast<so3lr::thermal::PairSnapshot*>(pair_->extract("so3lr/thermal/v1",dim));
  if(!snapshot_||!snapshot_->model||dim!=0)error->all(FLERR,"SO3LR pair does not expose thermal API v1; rebuild the pair and compute together");
  if(snapshot_->projected)error->all(FLERR,"so3lr/current requires remove_net_force no (conservative forces)");
  if(atom->natoms<1||atom->natoms>static_cast<bigint>(so3lr::thermal::current_atom_limit))
    error->all(FLERR,"so3lr/current bulk validation covers at most 3000 atoms");
  try{backend_=std::make_unique<so3lr::thermal::CurrentBackend>(*snapshot_->model,world);generation_=0;}
  catch(const std::exception& e){error->all(FLERR,"Cannot initialize SO3LR current: {}",e.what());}
}
void ComputeSO3LRCurrent::compute_vector(){try{
  invoked_vector=update->ntimestep;
  auto& s=*snapshot_;const int local=atom->nlocal,ranks=comm->nprocs;const auto n=static_cast<std::size_t>(atom->natoms);
  int valid=(pair_==force->pair&&s.generation&&s.timestep==update->ntimestep&&s.tags.size()==static_cast<std::size_t>(local))?1:0,allvalid=0;
  MPI_Allreduce(&valid,&allvalid,1,MPI_INT,MPI_MIN,world);
  if(!allvalid)throw std::runtime_error("stale or missing ordinary-pair current snapshot; evaluate forces before current");
  if(domain->triclinic||std::abs(domain->boxlo[0])+std::abs(domain->boxlo[1])+std::abs(domain->boxlo[2])>1e-12)
    throw std::runtime_error("current needs origin-zero orthorhombic box");
  const std::array<double,3> lengths{domain->xprd,domain->yprd,domain->zprd};
  if(lengths!=s.lengths)throw std::runtime_error("cell changed after force snapshot");
  std::vector<int> counts(ranks),disp(ranks);MPI_Allgather(&local,1,MPI_INT,counts.data(),1,MPI_INT,world);
  std::partial_sum(counts.begin(),counts.end()-1,disp.begin()+1);
  if(static_cast<std::size_t>(std::accumulate(counts.begin(),counts.end(),0))!=n||n>so3lr::thermal::current_atom_limit)
    throw std::runtime_error("current atom count/cap changed");
  std::vector<std::int64_t> tags(n),Z(n);std::vector<double> localdata(11*local),data(11*n);
  for(int i=0;i<local;++i){if(s.tags[i]!=atom->tag[i])valid=0;
    for(int a=0;a<3;++a){if(std::abs(atom->x[i][a]-s.positions[3*i+a])>1e-12)valid=0;
      localdata[11*i+a]=atom->x[i][a];localdata[11*i+3+a]=atom->v[i][a];localdata[11*i+8+a]=s.forces[3*i+a];}
    localdata[11*i+6]=atom->rmass?atom->rmass[i]:atom->mass[atom->type[i]];localdata[11*i+7]=s.energy[i];}
  MPI_Allreduce(&valid,&allvalid,1,MPI_INT,MPI_MIN,world);
  if(!allvalid)throw std::runtime_error("atom order or positions changed after force snapshot");
  MPI_Allgatherv(s.tags.data(),local,MPI_INT64_T,tags.data(),counts.data(),disp.data(),MPI_INT64_T,world);
  MPI_Allgatherv(s.atomic_numbers.data(),local,MPI_INT64_T,Z.data(),counts.data(),disp.data(),MPI_INT64_T,world);
  std::vector<int> packed_counts=counts,packed_disp=disp;
  for(auto& v:packed_counts)v*=11;for(auto& v:packed_disp)v*=11;
  MPI_Allgatherv(localdata.data(),11*local,MPI_DOUBLE,data.data(),packed_counts.data(),packed_disp.data(),MPI_DOUBLE,world);
  std::vector<std::size_t> order(n);std::iota(order.begin(),order.end(),0);std::sort(order.begin(),order.end(),[&](auto a,auto b){return tags[a]<tags[b];});
  so3lr::thermal::CurrentInput in;in.positions.resize(3*n);in.velocities.resize(3*n);in.masses.resize(n);in.atomic_numbers.resize(n);in.owner.resize(n);in.lengths=lengths;in.parameters=s.parameters;
  std::vector<double> ordinaryU(n),ordinaryF(3*n);std::vector<std::int64_t> sortedtags(n);
  for(std::size_t i=0;i<n;++i){const auto j=order[i];if(i&&tags[j]==sortedtags[i-1])throw std::runtime_error("duplicate atom tags");
    sortedtags[i]=tags[j];in.atomic_numbers[i]=Z[j];in.masses[i]=data[11*j+6];ordinaryU[i]=data[11*j+7];
    in.owner[i]=int(std::upper_bound(disp.begin(),disp.end(),int(j))-disp.begin())-1;
    for(int a=0;a<3;++a){double x=data[11*j+a];in.positions[3*i+a]=x-lengths[a]*std::floor(x/lengths[a]);
      in.velocities[3*i+a]=data[11*j+3+a];ordinaryF[3*i+a]=data[11*j+8+a];}}
  if(generation_!=s.generation){last_=backend_->evaluate(in);generation_=s.generation;++backend_calls_;}
  // dev_23_thermal: FP32 pair -> stage-6 FP32 snapshot limits (dev_1).
  const double rtol=fp32_pair_?1e-6:1e-9;
  const double energy_tol=fp32_pair_?1e-4:1e-7,force_tol=fp32_pair_?3e-3:1e-7,
               virial_tol=fp32_pair_?3e-5*static_cast<double>(n):1e-7;
  pair_energy_dev_=check29(last_.energy,ordinaryU,"atomic energy",energy_tol,rtol);
  pair_force_dev_=check29(last_.force,ordinaryF,"model force",force_tol,rtol);
  std::vector<double> globalW(6);MPI_Allreduce(s.strain_virial.data(),globalW.data(),6,MPI_DOUBLE,MPI_SUM,world);
  const auto& w=last_.strain_virial;
  pair_virial_dev_=check29({w[0],w[4],w[8],w[1],w[2],w[5]},globalW,"ordinary strain virial",virial_tol,rtol);
  // Recontract velocities every invocation, even when the position tensor is
  // cached by force-generation. Never cache a half-step/thermostat velocity.
  auto current_velocities=in.velocities;
  std::vector<double> momentum(3,0.);
  for(std::size_t i=0;i<n;++i)for(int a=0;a<3;++a)momentum[a]+=in.masses[i]*in.velocities[3*i+a];
  if(com_frame_){
    const double total_mass=std::accumulate(in.masses.begin(),in.masses.end(),0.);
    for(std::size_t i=0;i<n;++i)for(int a=0;a<3;++a)current_velocities[3*i+a]-=momentum[a]/total_mass;
  }
  const auto cur=thermal27::assemble(last_.energy,last_.work_tensor,current_velocities,in.masses);
  for(int a=0;a<3;++a){vector[a]=cur.total[a];vector[3+a]=cur.convective[a];}
  if(comm->me==0)if(const char* path=std::getenv("SO3LR_CURRENT_AUDIT")){
    std::ofstream out(path,std::ios::app);out<<std::setprecision(17)<<"{\"step\":"<<update->ntimestep<<",\"generation\":"<<generation_
      <<",\"backend_calls\":"<<backend_calls_<<",\"nodes\":"<<last_.nodes<<",\"edges\":"<<last_.edges<<",\"lr_edges\":"<<last_.lr_edges
      <<",\"charge_roots\":"<<last_.charge_roots<<",\"ghost_after\":"<<last_.ghost<<",\"repeat_error\":"<<last_.repeat;
    out<<",\"pair_precision\":\""<<(fp32_pair_?"fp32":"fp64")<<"\",\"pair_energy_max_abs\":"<<pair_energy_dev_
      <<",\"pair_force_max_abs\":"<<pair_force_dev_<<",\"pair_virial_max_abs\":"<<pair_virial_dev_;
    out<<",\"reused_forward\":"<<(last_.reused_forward?"true":"false")
      <<",\"reused_session\":"<<(last_.reused_session?"true":"false")
      <<",\"streamed_normalizer\":"<<(last_.streamed_normalizer?"true":"false")
      <<",\"factorized_normalizer\":"<<(last_.factorized_normalizer?"true":"false")
      <<",\"folded_response\":"<<(last_.folded_response?"true":"false")
      <<",\"partitioned_topology\":"<<(last_.partitioned_topology?"true":"false")
      <<",\"owned_head_seeds\":"<<(last_.owned_head_seeds?"true":"false")
      <<",\"owner_reduced_real_response\":"<<(last_.owner_reduced_real_response?"true":"false")
      <<",\"real_response_accumulator_elements\":"<<last_.real_response_accumulator_elements
      <<",\"real_response_collectives\":"<<last_.real_response_collectives
      <<",\"head_seed_root_collective_calls\":"<<last_.head_seed_root_collective_calls
      <<",\"head_seed_root_collective_elements\":"<<last_.head_seed_root_collective_elements
      <<",\"response_global_gradient_elements\":"<<last_.response_global_gradient_elements
      <<",\"response_fold_elements\":"<<last_.response_fold_elements<<",\"response_repeat_elements\":"<<last_.response_repeat_elements
      <<",\"response_collective_calls\":"<<last_.response_collective_calls<<",\"response_collective_elements\":"<<last_.response_collective_elements
      <<",\"normalizer_entries\":"<<last_.normalizer_entries<<",\"normalizer_stored_entries\":"<<last_.normalizer_stored_entries
      <<",\"normalizer_seed_copy_elements\":"<<last_.normalizer_seed_copy_elements<<",\"normalizer_lookup_nodes\":"<<last_.normalizer_lookup_nodes
      <<",\"normalizer_forward_ms\":"<<last_.normalizer_forward_ms<<",\"normalizer_transpose_ms\":"<<last_.normalizer_transpose_ms
      <<",\"graph_builds\":"<<last_.graph_builds<<",\"plan_builds\":"<<last_.plan_builds
      <<",\"workspace_builds\":"<<last_.workspace_builds<<",\"communicator_builds\":"<<last_.communicator_builds
      <<",\"forward_evaluations\":"<<last_.forward_evaluations<<",\"reverse_evaluations\":"<<last_.reverse_evaluations
      <<",\"head_refresh_evaluations\":"<<last_.head_refresh_evaluations
      <<",\"graph_ms\":"<<last_.graph_ms<<",\"gnn_forward_ms\":"<<last_.gnn_forward_ms<<",\"gnn_response_ms\":"<<last_.gnn_response_ms
      <<",\"real_ms\":"<<last_.real_ms<<",\"mesh_ms\":"<<last_.mesh_ms<<",\"backend_ms\":"<<last_.total_ms
      <<",\"device_entry_bytes\":"<<last_.device_entry_bytes<<",\"sampled_device_bytes\":"<<last_.sampled_device_bytes;
    out<<",\"thermal_fft_plan_builds\":"<<last_.fft_plan_builds<<",\"com_frame\":"<<(com_frame_?"true":"false");
    array29(out,"lab_momentum",momentum);
    out<<",\"gpu_uuids\":[";for(std::size_t i=0;i<last_.gpu_uuids.size();++i)out<<(i?",":"")<<'"'<<last_.gpu_uuids[i]<<'"';out<<"]";
    array29(out,"topology_sr_edges_per_rank",last_.topology_sr_edges_per_rank);array29(out,"topology_lr_edges_per_rank",last_.topology_lr_edges_per_rank);
    array29(out,"head_seed_columns_per_rank",last_.head_seed_columns_per_rank);array29(out,"head_seed_elements_per_rank",last_.head_seed_elements_per_rank);
    array29(out,"head_seed_lookup_elements_per_rank",last_.head_seed_lookup_elements_per_rank);
    array29(out,"real_response_elements_per_rank",last_.real_response_counts);
    array29(out,"tags",sortedtags);array29(out,"positions",in.positions);array29(out,"velocities",in.velocities);array29(out,"owner",in.owner);array29(out,"atomic_numbers",in.atomic_numbers);
    array29(out,"atomic_energies",last_.energy);array29(out,"forces",last_.force);array29(out,"work_tensor",last_.work_tensor);array29(out,"strain_virial",last_.strain_virial);
    array29(out,"raw_charge_roots",last_.raw_charge_roots);array29(out,"projected_charge_roots",last_.projected_charge_roots);
    array29(out,"ordinary_energies",ordinaryU);array29(out,"ordinary_forces",ordinaryF);array29(out,"ordinary_strain",globalW);
    array29(out,"potential_current",cur.potential);array29(out,"kinetic_current",cur.kinetic);array29(out,"convective_current",cur.convective);array29(out,"work_current",cur.work);array29(out,"energy_current",cur.total);
    out<<"}\n";if(!out)throw std::runtime_error("cannot write current audit");}
}catch(const std::exception& e){error->all(FLERR,"SO3LR current failed: {}",e.what());}}
