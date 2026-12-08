#include "so3lr/pme/task_split.hpp"
#include <iostream>
#include <limits>

namespace d=so3lr_pme::tasks;
namespace f=so3lr_pme::ownership;
struct Electro {
  double energy=0.,real_delta_energy=0.,mesh_energy=0.;
  std::array<double,6> virial{};
  std::vector<double> atomic_energy,charge_gradient,forces;
};
struct Dispersion {
  double energy=0.,real_energy=0.,mesh_energy=0.;
  std::array<double,6> virial{};
  std::vector<double> atomic_energy,a0_gradient,c6_gradient,forces;
};
Electro electro(std::size_t n){
  Electro v;v.mesh_energy=.75;
  for(std::size_t i=0;i<n;++i){v.atomic_energy.push_back(i+.25);v.charge_gradient.push_back(.5*double(i)-1.);}
  for(std::size_t i=0;i<3*n;++i)v.forces.push_back(.125*double(i)-.25);
  v.energy=std::accumulate(v.atomic_energy.begin(),v.atomic_energy.end(),0.);v.real_delta_energy=v.energy-v.mesh_energy;
  for(int a=0;a<6;++a)v.virial[a]=.4*a-.2;
  return v;
}
Dispersion dispersion(std::size_t n){
  Dispersion v;v.mesh_energy=-.375;
  for(std::size_t i=0;i<n;++i){v.atomic_energy.push_back(2.*i+.75);v.a0_gradient.push_back(.1*i);v.c6_gradient.push_back(-.2*i);}
  for(std::size_t i=0;i<3*n;++i)v.forces.push_back(-.0625*double(i)+.5);
  v.energy=std::accumulate(v.atomic_energy.begin(),v.atomic_energy.end(),0.);v.real_energy=v.energy-v.mesh_energy;
  for(int a=0;a<6;++a)v.virial[a]=.2*a+.3;
  return v;
}
template<class F>void rejects(F action){bool caught=false;try{action();}catch(const std::exception&){caught=true;}f::require(caught,"expected explicit rejection");}

int main(int argc,char**argv){
  MPI_Init(&argc,&argv);int rank=0,ranks=0;MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&ranks);
  try{
    const int atoms=std::max(11,2*ranks+1);
    for(const char*policy:{"0","1"})for(int epoch=0;epoch<3;++epoch){
      setenv("SO3LR_PME_TASK_SPLIT",policy,1);
      std::vector<long long> tags;std::vector<double> fields;
      for(int i=0;i<atoms;++i)if((i+epoch)%ranks==rank)tags.push_back(10*(i+1));
      if(epoch%2==0)std::reverse(tags.begin(),tags.end());
      for(auto tag:tags){
        const double i=double(tag/10-1),charge=(i-(atoms-1)/2)/64.;
        fields.insert(fields.end(),{i,2.,3.,charge,1.+.01*i,1.,2.,3.});
      }
      const auto frame=f::gather_frame(tags,fields,{31.+epoch,32.+epoch,33.+epoch},MPI_COMM_WORLD);
      const bool split=d::split_enabled(MPI_COMM_WORLD);f::require(split==(policy[0]=='1'&&ranks>1),"policy result");
      const auto expected_e=electro(frame.tags.size());const auto expected_d=dispersion(frame.tags.size());
      Electro e;Dispersion c;int count[2]={0,0},sum[2]={0,0};
      if(!split||rank==0){e=electro(frame.tags.size());count[0]=1;}
      if(!split||rank==1){c=dispersion(frame.tags.size());count[1]=1;}
      if(split){d::broadcast_electro(e,frame.tags.size(),0,MPI_COMM_WORLD);d::broadcast_dispersion(c,frame.tags.size(),1,MPI_COMM_WORLD);}
      MPI_Allreduce(count,sum,2,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
      f::require(sum[0]==(split?1:ranks)&&sum[1]==(split?1:ranks),"duplicate/missing worker computation");
      f::require(d::pack_electro(e,atoms)==d::pack_electro(expected_e,atoms),"electro broadcast changed data");
      f::require(d::pack_dispersion(c,atoms)==d::pack_dispersion(expected_d,atoms),"dispersion broadcast changed data");
      for(const auto*data:{&e.atomic_energy,&e.charge_gradient,&c.atomic_energy,&c.a0_gradient,&c.c6_gradient}){
        const auto owned=f::select_owned(*data,frame);
        for(std::size_t i=0;i<tags.size();++i)f::require(owned[i]==(*data)[tags[i]/10-1],"owned correction row mapping");
      }
      const auto forces=f::select_owned(c.forces,frame,3);
      for(std::size_t i=0;i<tags.size();++i)for(int a=0;a<3;++a)f::require(forces[3*i+a]==c.forces[3*(tags[i]/10-1)+a],"owned vector mapping");
      const auto owned=f::select_owned(e.atomic_energy,frame);double local=std::accumulate(owned.begin(),owned.end(),0.),global=0.;
      MPI_Allreduce(&local,&global,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);f::require(global==expected_e.energy,"energy counted more than once");
      const auto W=f::share_virial(c.virial,frame);double total[6];MPI_Allreduce(W.data(),total,6,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
      for(int a=0;a<6;++a)f::require(std::abs(total[a]-expected_d.virial[a])<1e-13,"virial counted more than once");
    }
    auto e=electro(11);auto packet=d::pack_electro(e,11);packet.pop_back();rejects([&]{d::unpack_electro(packet,e,11);});
    e.forces.pop_back();rejects([&]{d::pack_electro(e,11);});
    auto c=dispersion(11);c.c6_gradient[0]=std::numeric_limits<double>::quiet_NaN();rejects([&]{d::pack_dispersion(c,11);});
    rejects([&]{d::packet_size(0,5);});rejects([&]{d::packet_size(std::numeric_limits<std::size_t>::max(),6);});
    setenv("SO3LR_PME_TASK_SPLIT","invalid",1);rejects([&]{d::split_enabled(MPI_COMM_WORLD);});
    if(ranks>1){setenv("SO3LR_PME_TASK_SPLIT",rank==0?"0":"1",1);rejects([&]{d::split_enabled(MPI_COMM_WORLD);});}
    setenv("SO3LR_PME_TASK_SPLIT","1",1);
    if(rank==0)std::cout<<"SO3LR_STAGE5_DEV22_HOST_TASKS=PASS ranks="<<ranks<<"\n";
    MPI_Finalize();return 0;
  }catch(const std::exception&e){std::cerr<<"rank="<<rank<<" "<<e.what()<<"\n";MPI_Abort(MPI_COMM_WORLD,1);return 1;}
}
