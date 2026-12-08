#pragma once
// dev_29_thermo: switches of the dense lifted-graph build (dense_graph.hpp).
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif
namespace so3lr::thermal {
inline bool current_fast_graph(){
  const char* p=std::getenv("SO3LR_CURRENT_FAST_GRAPH");
  if(!p||(p[0]=='1'&&p[1]=='\0'))return true;
  if(p[0]=='0'&&p[1]=='\0')return false;
  throw std::runtime_error("SO3LR_CURRENT_FAST_GRAPH must be 0 or 1");
}
inline int current_graph_threads(){
  static const int value=[]{
    if(const char* p=std::getenv("SO3LR_CURRENT_GRAPH_THREADS")){
      char* end=nullptr;const long v=std::strtol(p,&end,10);
      if(!*p||*end||v<1||v>64)throw std::runtime_error("SO3LR_CURRENT_GRAPH_THREADS must be 1..64");
      return int(v);}
    int cpus=1;
#if defined(__linux__)
    cpu_set_t set;CPU_ZERO(&set);if(sched_getaffinity(0,sizeof(set),&set)==0)cpus=CPU_COUNT(&set);
#else
    cpus=int(std::max(1u,std::thread::hardware_concurrency()));
#endif
    return std::max(1,std::min(cpus,8));}();
  return value;
}
}  // namespace so3lr::thermal
