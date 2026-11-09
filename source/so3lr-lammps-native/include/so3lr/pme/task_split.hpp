#pragma once
#include "so3lr/pme/replicated_frame.hpp"
#include <cstdlib>
#include <string>

namespace so3lr_pme::tasks {
using so3lr_pme::ownership::require;
using so3lr_pme::ownership::mpi;
using so3lr_pme::ownership::checked_count;

// All ranks must choose the same protocol before branching into collectives.
// One GPU always keeps the accepted sequential electrostatic+dispersion path.
inline bool split_enabled(MPI_Comm world) {
  const char *p=std::getenv("SO3LR_PME_TASK_SPLIT");
  const int local=!p||std::string(p)=="1"?1:std::string(p)=="0"?0:2;
  int range[2]={local,-local},ranks=0;
  mpi(MPI_Allreduce(MPI_IN_PLACE,range,2,MPI_INT,MPI_MIN,world),"dev20 task policy agreement");
  require(range[0]>=0&&range[0]<=1&&range[0]==-range[1],"dev20 task policy must be identical0/1 on all ranks");
  mpi(MPI_Comm_size(world,&ranks),"dev20 task ranks");
  require(ranks==1||ranks==2||ranks==4||ranks==8,"PME supports 1/2/4/8 ranks");
  return range[0]==1&&ranks>1;
}

inline std::size_t packet_size(std::size_t n,std::size_t width) {
  require(width==5||width==6,"dev20 unsupported correction packet width");
  require(n>0&&n<=(std::size_t(std::numeric_limits<int>::max())-9)/width,"dev20 correction packet size overflow/empty");
  return 9+width*n;
}
inline void append(std::vector<double>&out,const std::vector<double>&v,std::size_t n) {
  require(v.size()==n,"dev20 correction vector size mismatch");
  out.insert(out.end(),v.begin(),v.end());
}
inline void take(const std::vector<double>&in,std::size_t &offset,std::vector<double>&v,std::size_t n) {
  require(offset<=in.size()&&n<=in.size()-offset,"dev20 correction packet underflow");
  v.assign(in.begin()+offset,in.begin()+offset+n);offset+=n;
}
inline void finite(const std::vector<double>&packet) {
  require(std::all_of(packet.begin(),packet.end(),[](double v){return std::isfinite(v);}),"dev20 nonfinite correction packet");
}

// Canonical global atom order is inherited from gather_frame. Preserve all
// atomic energies, forces and head adjoints, not just a global energy scalar.
template<class Electro> std::vector<double> pack_electro(const Electro&v,std::size_t n) {
  std::vector<double> out;out.reserve(packet_size(n,5));
  out.insert(out.end(),{v.energy,v.real_delta_energy,v.mesh_energy});
  out.insert(out.end(),v.virial.begin(),v.virial.end());
  append(out,v.atomic_energy,n);append(out,v.charge_gradient,n);append(out,v.forces,3*n);
  finite(out);return out;
}
template<class Electro> void unpack_electro(const std::vector<double>&in,Electro&v,std::size_t n) {
  require(in.size()==packet_size(n,5),"dev20 electro packet size mismatch");finite(in);
  v.energy=in[0];v.real_delta_energy=in[1];v.mesh_energy=in[2];
  std::copy_n(in.begin()+3,6,v.virial.begin());std::size_t offset=9;
  take(in,offset,v.atomic_energy,n);take(in,offset,v.charge_gradient,n);take(in,offset,v.forces,3*n);
  require(offset==in.size(),"dev20 unused electro packet values");
}
template<class Dispersion> std::vector<double> pack_dispersion(const Dispersion&v,std::size_t n) {
  std::vector<double> out;out.reserve(packet_size(n,6));
  out.insert(out.end(),{v.energy,v.real_energy,v.mesh_energy});
  out.insert(out.end(),v.virial.begin(),v.virial.end());
  append(out,v.atomic_energy,n);append(out,v.a0_gradient,n);append(out,v.c6_gradient,n);append(out,v.forces,3*n);
  finite(out);return out;
}
template<class Dispersion> void unpack_dispersion(const std::vector<double>&in,Dispersion&v,std::size_t n) {
  require(in.size()==packet_size(n,6),"dev20 dispersion packet size mismatch");finite(in);
  v.energy=in[0];v.real_energy=in[1];v.mesh_energy=in[2];
  std::copy_n(in.begin()+3,6,v.virial.begin());std::size_t offset=9;
  take(in,offset,v.atomic_energy,n);take(in,offset,v.a0_gradient,n);take(in,offset,v.c6_gradient,n);take(in,offset,v.forces,3*n);
  require(offset==in.size(),"dev20 unused dispersion packet values");
}
template<class Electro> void broadcast_electro(Electro&v,std::size_t n,int root,MPI_Comm world) {
  int rank=0;mpi(MPI_Comm_rank(world,&rank),"dev20 electro rank");
  auto packet=rank==root?pack_electro(v,n):std::vector<double>(packet_size(n,5));
  mpi(MPI_Bcast(packet.data(),checked_count(packet.size()),MPI_DOUBLE,root,world),"dev20 broadcast electro correction");
  unpack_electro(packet,v,n);
}
template<class Dispersion> void broadcast_dispersion(Dispersion&v,std::size_t n,int root,MPI_Comm world) {
  int rank=0;mpi(MPI_Comm_rank(world,&rank),"dev20 dispersion rank");
  auto packet=rank==root?pack_dispersion(v,n):std::vector<double>(packet_size(n,6));
  mpi(MPI_Bcast(packet.data(),checked_count(packet.size()),MPI_DOUBLE,root,world),"dev20 broadcast dispersion correction");
  unpack_dispersion(packet,v,n);
}
}
