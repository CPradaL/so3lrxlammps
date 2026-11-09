#include "so3lr/pme/replicated_frame.hpp"
#include <iostream>
namespace d=so3lr_pme::ownership;
std::vector<double> values(const std::vector<long long> &tags) {
  std::vector<double> data(8*tags.size());
  for(std::size_t i=0;i<tags.size();++i) {
    const auto tag=tags[i];data[8*i]=tag*.01;data[8*i+1]=2.;data[8*i+2]=3.;
    data[8*i+3]=tag==10?.1:tag==20?-.1:0.;
    for(int c=4;c<8;++c)data[8*i+c]=c+tag*.01;
  }
  return data;
}
int main(int argc,char **argv) {
  MPI_Init(&argc,&argv);int rank=0,size=0;MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&size);
  try {
    d::require(size==1||size==2||size==4||size==8,"frame test supports 1/2/4 ranks");
    for(int epoch=0;epoch<3;++epoch) {
      std::vector<long long> owned;
      // Uneven globally unique tags; rotate ownership every epoch. Every
      // rank stays nonempty while local orders and owner ranks change.
      for(int i=0;i<11;++i)if((i+epoch)%size==rank)owned.push_back(10*(i+1));
      if(epoch%2==0)std::reverse(owned.begin(),owned.end());
      const auto frame=d::gather_frame(owned,values(owned),{31.+epoch,32.+epoch,33.+epoch},MPI_COMM_WORLD);
      d::require(frame.tags.size()==11,"global field count");
      std::vector<double> global_energy(11);
      for(std::size_t i=0;i<11;++i){d::require(frame.tags[i]==10*(i+1),"global tag order");global_energy[i]=i+1;}
      const auto local=d::select_owned(global_energy,frame);
      for(std::size_t i=0;i<owned.size();++i)d::require(local[i]==owned[i]/10,"owned mapping after migration");
      double sum=std::accumulate(local.begin(),local.end(),0.),total=0.;
      MPI_Allreduce(&sum,&total,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
      d::require(total==66.,"once-only global energy");
      const auto w=d::share_virial({1.,2.,3.,4.,5.,6.},frame);std::array<double,6> all{};
      MPI_Allreduce(w.data(),all.data(),6,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
      for(int c=0;c<6;++c)d::require(all[c]==c+1,"once-only global virial");
    }
    if(rank==0)std::cout<<"SO3LR_STAGE5_DEV22_HOST_FRAME=PASS ranks="<<size<<"\n";
    MPI_Finalize();return 0;
  }catch(const std::exception &e){std::cerr<<"frame rank="<<rank<<" "<<e.what()<<"\n";MPI_Abort(MPI_COMM_WORLD,1);return 1;}
}
