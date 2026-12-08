#pragma once
#include <cstdlib>
#include <stdexcept>
namespace so3lr::thermal {
inline bool stream_current_normalizer(){
  const char* p=std::getenv("SO3LR_CURRENT_STREAM_NORMALIZER");
  if(!p||(p[0]=='1'&&p[1]=='\0'))return true;
  if(p[0]=='0'&&p[1]=='\0')return false;
  throw std::runtime_error("SO3LR_CURRENT_STREAM_NORMALIZER must be 0 or 1");
}
}
