#pragma once
#include <cstdint>
#ifndef SO3LR_DEV22_HD
#define SO3LR_DEV22_HD inline
#endif
namespace so3lr_pme::encoded {
struct DecodedPair {std::uint64_t first=0,second=0;bool valid=false;};
// Exact INTEGER arithmetic; never convert canonical keys to floating point.
SO3LR_DEV22_HD DecodedPair decode(std::uint64_t key,std::uint64_t n) {
  if(n==0||n>(~std::uint64_t(0))/n)return {};
  const auto a=key/n,b=key%n;
  return {a,b,a<b&&b<n};
}
}
