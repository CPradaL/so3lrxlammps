#pragma once
#include <cstddef>

#ifndef SO3LR_DEV10_HD
#define SO3LR_DEV10_HD inline
#endif

namespace so3lr_pme::real_reduction {
template<int N> struct MomentPack { double v[N]; };

// Custom reduction with explicit identity and join. One read through the pair
// buffers replaces six/seven separate reductions; no global atomics for scalars.
// For N=7 the first component is pair energy, followed by six virial components.
// N=6 is virial only (dispersion energy remains the unchanged atom-energy sum).
template<int N,class RealView> struct RealMoments {
  static_assert(N==6 || N==7);
  using value_type=MomentPack<N>;
  RealView energy,virial;
  SO3LR_DEV10_HD void init(value_type &s) const {
    for(int a=0;a<N;++a) s.v[a]=0.;
  }
  SO3LR_DEV10_HD void join(value_type &dst,const value_type &src) const {
    for(int a=0;a<N;++a) dst.v[a]+=src.v[a];
  }
  SO3LR_DEV10_HD void operator()(std::size_t i,value_type &s) const {
    if constexpr(N==7) s.v[0]+=energy(i);
    for(int a=0;a<6;++a) s.v[a+(N==7 ? 1 : 0)]+=virial(6*i+a);
  }
};
}
