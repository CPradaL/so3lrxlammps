#pragma once

// Mechanical force-decomposition gauge only. This is NOT an atomic-energy
// derivative decomposition and is not certified for heat-current contraction.
#ifdef KOKKOS_INLINE_FUNCTION
#define SO3LR_VIRIAL_INLINE KOKKOS_INLINE_FUNCTION
#else
#define SO3LR_VIRIAL_INLINE inline
#endif

namespace so3lr::atomic_virial {

// Same sign and order as the native global virial reduction: xx yy zz xy xz yz.
// Bare virial units are eV; LAMMPS stress/atom would be -nktv2p times this.
SO3LR_VIRIAL_INLINE void edge_symmetric_virial(
    const double *r, const double *g, double *w) {
  w[0] = -r[0] * g[0];
  w[1] = -r[1] * g[1];
  w[2] = -r[2] * g[2];
  w[3] = -0.5 * (r[0] * g[1] + r[1] * g[0]);
  w[4] = -0.5 * (r[0] * g[2] + r[2] * g[0]);
  w[5] = -0.5 * (r[1] * g[2] + r[2] * g[1]);
}

}  // namespace so3lr::atomic_virial
#undef SO3LR_VIRIAL_INLINE
