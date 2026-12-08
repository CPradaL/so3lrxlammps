// Angle include + GENERATED_SOURCE first in CMake: exercise the PATCHED cache,
// not native/candidate_cache.hpp retained for the older baseline host test.
#include "so3lr/pme/candidate_cache.hpp"
#include "so3lr/pme/encoded_policy.hpp"
#include "so3lr/pme/encoded_pair_math.hpp"
#include <iostream>
#include <random>
namespace d=so3lr_pme::encoded;
using so3lr_pme::ownership::require;
int main(int argc,char **argv) {
  MPI_Init(&argc,&argv);int rank=0,size=0;MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&size);
  try {
    setenv("SO3LR_PME_CANDIDATE_POLICY","optimized",1);
    so3lr_pme::candidate_keys::CandidateCache old,encoded;
    so3lr_pme::ownership::Frame f;f.rank=rank;f.ranks=size;
    for(std::size_t i=0;i<127;++i){f.tags.push_back(1000+37*i);f.index[f.tags.back()]=i;}
    std::mt19937_64 rng(20261022+rank);auto tags=f.tags;
    std::shuffle(tags.begin(),tags.end(),rng);tags.insert(tags.end(),f.tags.begin(),f.tags.end());tags.push_back(999999999);
    std::vector<std::size_t>a,b;
    for(std::size_t i=0;i<200000;++i) {
      const auto x=rng()%(tags.size()-1),y=rng()%(tags.size()-1);a.push_back(x);b.push_back(y);
      if(i%3==0){a.push_back(y);b.push_back(x);}
    }
    const auto exact=[&](bool topology) {
      const auto r=old.refresh(topology,f,tags,a,b,MPI_COMM_WORLD,false);
      const auto c=encoded.refresh(topology,f,tags,a,b,MPI_COMM_WORLD,true);
      require(r==c&&old.builds==encoded.builds&&old.hits==encoded.hits,"encoded epoch counters differ");
      require(old.pairs.size()==encoded.dev22_count&&encoded.pairs.empty(),"encoded physical count/host pair storage");
      const auto &keys=encoded.encoded_pairs();require(keys.size()==old.pairs.size(),"encoded key count");
      for(std::size_t i=0;i<keys.size();++i) {
        const auto p=d::decode(keys[i],f.tags.size());
        require(p.valid&&p.first==old.pairs[i].first&&p.second==old.pairs[i].second,"encoded exact pair order");
      }
    };
    exact(false);exact(true);exact(rank!=0);if(size>=4)exact(rank!=2);
    // A distinct pair on every rank catches omitted rank lists, even when
    // the random data above happen to cover the same pairs on all ranks.
    require(size<127,"unique candidate fixture supports up to 126 ranks");
    const auto saved_a=a,saved_b=b;
    a={0};b={static_cast<std::size_t>(rank+1)};
    exact(false);
    require(encoded.dev22_count==static_cast<std::size_t>(size),"lost a rank's candidate pair");
    setenv("SO3LR_PME_CANDIDATE_POLICY","baseline",1);
    so3lr_pme::candidate_keys::CandidateCache reference;
    reference.refresh(false,f,tags,a,b,MPI_COMM_WORLD);
    unsetenv("SO3LR_PME_CANDIDATE_POLICY");
    const auto &keys=encoded.encoded_pairs();
    require(keys.size()==reference.pairs.size(),"candidate count differs from reference");
    for(std::size_t i=0;i<keys.size();++i) {
      const auto p=d::decode(keys[i],f.tags.size());
      require(p.valid&&p.first==reference.pairs[i].first&&p.second==reference.pairs[i].second,
              "candidate merge differs from reference");
    }
    a=saved_a;b=saved_b;
    std::reverse(a.begin(),a.end());std::reverse(b.begin(),b.end());a.resize(rank==0?0:37);b.resize(a.size());exact(false);
    f.tags.push_back(999999999);f.index[f.tags.back()]=f.tags.size()-1;exact(true);
    a.clear();b.clear();exact(false);exact(true);
    // Exact 64-bit division: keys above 2^32 and close to the legal n^2 bound.
    for(std::uint64_t n:{70000ull,4294967295ull}) {
      const auto i=n-2,j=n-1,key=i*n+j;const auto p=d::decode(key,n);
      require(p.valid&&p.first==i&&p.second==j,"wide integer key decoding");
    }
    require(!d::decode(0,0).valid&&!d::decode(0,17).valid&&!d::decode(17*17,17).valid&&
            !d::decode(17,17).valid&&!d::decode(1,4294967296ull).valid,"invalid key bounds");
    bool rejected=false;
    try{encoded.refresh(true,f,tags,a,b,MPI_COMM_WORLD,false);}catch(const std::exception&){rejected=true;}
    require(rejected,"live encoded policy change not rejected");
    unsetenv("SO3LR_PME_PACKED_KEYS");require(d::encoded_enabled(MPI_COMM_WORLD),"default encoded policy");
    setenv("SO3LR_PME_PACKED_KEYS","0",1);require(!d::encoded_enabled(MPI_COMM_WORLD),"fallback policy");
    for(int which=0;which<2;++which) {
      setenv("SO3LR_PME_PACKED_KEYS",which==0?"invalid":rank==0?"1":"0",1);rejected=false;
      try{d::encoded_enabled(MPI_COMM_WORLD);}catch(const std::exception&){rejected=true;}
      require(rejected==(which==0||size>1),"invalid/inconsistent encoded policy agreement");
    }
    if(rank==0)std::cout<<"SO3LR_STAGE5_DEV22_HOST_ENCODED=PASS ranks="<<size<<"\n";
    MPI_Finalize();return 0;
  }catch(const std::exception&e){std::cerr<<"encoded rank="<<rank<<" "<<e.what()<<"\n";MPI_Abort(MPI_COMM_WORLD,1);return 1;}
}
