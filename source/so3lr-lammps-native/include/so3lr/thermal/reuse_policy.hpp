#pragma once
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
namespace so3lr::thermal {
inline bool reuse_current_forward() {
  const char* p=std::getenv("SO3LR_CURRENT_REUSE_FORWARD");
  if(!p || (p[0]=='1' && p[1]=='\0'))return true;
  if(p[0]=='0' && p[1]=='\0')return false;
  throw std::runtime_error("SO3LR_CURRENT_REUSE_FORWARD must be 0 or 1");
}
struct ForwardSchedule {
  bool reuse;
  bool before_reverse_pass(std::size_t pass) const {
    if(pass>=8)throw std::runtime_error("current VJP pass out of range");
    return !reuse || pass==0;
  }
  bool refresh_heads_before_reverse_pass(std::size_t pass) const {
    if(pass>=8)throw std::runtime_error("current VJP pass out of range");
    return reuse && pass>0;
  }
};
}
