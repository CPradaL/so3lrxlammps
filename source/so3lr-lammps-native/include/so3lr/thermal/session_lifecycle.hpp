#pragma once
#include <cstdlib>
#include <stdexcept>
namespace so3lr::thermal {
inline bool reuse_current_session() {
  const char* p=std::getenv("SO3LR_CURRENT_REUSE_SESSION");
  if(!p || (p[0]=='1' && p[1]=='\0'))return true;
  if(p[0]=='0' && p[1]=='\0')return false;
  throw std::runtime_error("SO3LR_CURRENT_REUSE_SESSION must be 0 or 1");
}
// One immutable geometry/ownership snapshot per instance, never cached across
// force generations. Backward consumes the forward state exactly once.
class SessionLifecycle {
  enum class State {Created,Fields,Consumed};
  State state_=State::Created;
 public:
  void begin_fields(){
    if(state_!=State::Created)throw std::runtime_error("current session fields already evaluated");
    state_=State::Fields;
  }
  void begin_response(){
    if(state_!=State::Fields)throw std::runtime_error("current response needs an unconsumed field checkpoint");
    state_=State::Consumed;
  }
};
}
