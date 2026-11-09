#pragma once
// Follow the target's include search order: the encoded-candidate test uses
// GENERATED_SOURCE first. A quoted include here would select native's second
// physical copy, which #pragma once cannot deduplicate against generated's.
#include "so3lr/pme/replicated_frame.hpp"
#include <cstdlib>
#include <string>
namespace so3lr_pme::encoded {
inline bool encoded_enabled(MPI_Comm world) {
  const char *p=std::getenv("SO3LR_PME_PACKED_KEYS");
  const int local=!p||std::string(p)=="1"?1:std::string(p)=="0"?0:2;
  int range[2]={local,-local};
  so3lr_pme::ownership::mpi(MPI_Allreduce(MPI_IN_PLACE,range,2,MPI_INT,MPI_MIN,world),"dev22 encoded policy agreement");
  so3lr_pme::ownership::require(range[0]>=0&&range[0]<=1&&range[0]==-range[1],"dev22 encoded policy must be identical0/1 on all ranks");
  return range[0]==1;
}
}
