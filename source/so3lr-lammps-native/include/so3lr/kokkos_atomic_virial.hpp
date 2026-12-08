#pragma once

#include <Kokkos_Core.hpp>
#include "so3lr/atomic_virial_math.hpp"

#include <cstddef>
#include <cmath>
#include <stdexcept>

namespace so3lr::atomic_virial {

using Values = Kokkos::View<double *>;
using Indices = Kokkos::View<std::size_t *>;

struct Workspace {
  Values atoms;
  std::size_t capacity = 0;
  bool self_tested = false;
};

// Shared by the cutoff and PME translation units. Use named device functors
// rather than CUDA extended lambdas inside externally linked inline functions:
// the latter have TU-local host callback state in the NVHPC/nvcc toolchain.
// A linked definition selected from another TU must not depend on that state.
struct CountInvalidEndpoints {
  using value_type = std::size_t;
  Indices senders, receivers;
  std::size_t nodes;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t edge, value_type &count) const {
    if (senders(edge) >= nodes || receivers(edge) >= nodes) ++count;
  }
};

struct TallyEndpoints {
  Values vectors, gradients, atoms;
  Indices senders, receivers;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t edge) const {
    double r[3], g[3], w[6];
    for (int c = 0; c < 3; ++c) {
      r[c] = vectors(3 * edge + c);
      g[c] = gradients(3 * edge + c);
    }
    edge_symmetric_virial(r, g, w);
    for (int c = 0; c < 6; ++c) {
      Kokkos::atomic_add(&atoms(6 * senders(edge) + c), 0.5 * w[c]);
      Kokkos::atomic_add(&atoms(6 * receivers(edge) + c), 0.5 * w[c]);
    }
  }
};

struct PackGhosts {
  Values atoms, packed;
  Indices selected;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t field) const {
    packed(field) = atoms(selected(field / 6) * 6 + field % 6);
  }
};

struct ZeroGhosts {
  Values atoms;
  Indices selected;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t field) const {
    atoms(selected(field / 6) * 6 + field % 6) = 0.0;
  }
};

struct AccumulateOwners {
  Values packed, atoms;
  Indices selected;
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t field) const {
    Kokkos::atomic_add(&atoms(selected(field / 6) * 6 + field % 6), packed(field));
  }
};

// Every directed edge occurs once in the receiver-owned graph. Its virial
// is shared equally by endpoints; no additional full/half-list factor applies.
inline void tally(const Values &vectors, const Values &gradients,
                  const Indices &senders, const Indices &receivers,
                  std::size_t active_edges, std::size_t nodes,
                  Workspace &workspace) {
  if (nodes == 0 || vectors.extent(0) != gradients.extent(0) ||
      vectors.extent(0) != senders.extent(0) * 3 ||
      senders.extent(0) != receivers.extent(0) ||
      active_edges > senders.extent(0))
    throw std::runtime_error("SO3LR atomic virial shape mismatch");
  if (nodes > workspace.capacity) {
    Kokkos::fence();
    workspace.atoms = Values("so3lr_dev1_sr_atomic_virial", nodes * 6);
    workspace.capacity = nodes;
  }
  Kokkos::deep_copy(workspace.atoms, 0.0);
  std::size_t invalid = 0;
  Kokkos::parallel_reduce("so3lr_dev1_check_endpoints",
      Kokkos::RangePolicy<>(0, active_edges),
      CountInvalidEndpoints{senders, receivers, nodes}, invalid);
  if (invalid) throw std::runtime_error("SO3LR atomic virial invalid endpoint");
  Kokkos::parallel_for("so3lr_dev1_tally_sr_atomic_virial",
      Kokkos::RangePolicy<>(0, active_edges),
      TallyEndpoints{vectors, gradients, workspace.atoms, senders, receivers});
}

inline void pack(const Values &atoms, const Indices &selected, const Values &packed) {
  if (packed.extent(0) != selected.extent(0) * 6)
    throw std::runtime_error("SO3LR atomic virial pack shape mismatch");
  Kokkos::parallel_for("so3lr_dev1_pack_ghost_virial",
      Kokkos::RangePolicy<>(0, packed.extent(0)),
      PackGhosts{atoms, packed, selected});
}

inline void zero(const Values &atoms, const Indices &selected) {
  Kokkos::parallel_for("so3lr_dev1_zero_ghost_virial",
      Kokkos::RangePolicy<>(0, selected.extent(0) * 6),
      ZeroGhosts{atoms, selected});
}

inline void unpack(const Values &packed, const Indices &selected, const Values &atoms) {
  if (packed.extent(0) != selected.extent(0) * 6)
    throw std::runtime_error("SO3LR atomic virial unpack shape mismatch");
  Kokkos::parallel_for("so3lr_dev1_accumulate_owner_virial",
      Kokkos::RangePolicy<>(0, packed.extent(0)),
      AccumulateOwners{packed, atoms, selected});
}

// Small device test: noncentral gradients, repeated endpoints, a self edge,
// ignored poisoned capacity tail, reuse clearing, and the empty active graph.
inline void self_test() {
  constexpr std::size_t nodes = 4, capacity = 5, active = 4;
  Values r("dev1_test_r", capacity * 3), g("dev1_test_g", capacity * 3);
  Indices s("dev1_test_s", capacity), t("dev1_test_t", capacity);
  auto hr = Kokkos::create_mirror_view(r), hg = Kokkos::create_mirror_view(g);
  auto hs = Kokkos::create_mirror_view(s), ht = Kokkos::create_mirror_view(t);
  const std::size_t send[5] = {0, 1, 2, 2, 999};
  const std::size_t recv[5] = {1, 0, 3, 2, 999};
  double expected[nodes * 6]{};
  for (std::size_t e = 0; e < capacity; ++e) {
    hs(e) = send[e]; ht(e) = recv[e];
    double rv[3], gv[3];
    for (int c = 0; c < 3; ++c) {
      rv[c] = hr(e * 3 + c) = 0.25 + e + 0.5 * c;
      gv[c] = hg(e * 3 + c) = -0.7 + 0.2 * e - 0.4 * c;
    }
    if (e < active) {
      double w[6]; edge_symmetric_virial(rv, gv, w);
      for (int c = 0; c < 6; ++c) {
        expected[6 * send[e] + c] += 0.5 * w[c];
        expected[6 * recv[e] + c] += 0.5 * w[c];
      }
    }
  }
  Kokkos::deep_copy(r, hr); Kokkos::deep_copy(g, hg);
  Kokkos::deep_copy(s, hs); Kokkos::deep_copy(t, ht);
  Workspace ws;
  for (int repeat = 0; repeat < 2; ++repeat) {
    tally(r, g, s, t, active, nodes, ws);
    const auto got = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ws.atoms);
    for (std::size_t f = 0; f < nodes * 6; ++f)
      if (std::abs(got(f) - expected[f]) > 1.e-12)
        throw std::runtime_error("SO3LR dev1 GPU atomic virial self-test failed");
  }
  tally(r, g, s, t, 0, nodes, ws);
  const auto empty = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ws.atoms);
  for (std::size_t f = 0; f < nodes * 6; ++f)
    if (empty(f) != 0.0) throw std::runtime_error("SO3LR dev1 virial zeroing failed");
  bool rejected = false;
  try { tally(r, g, s, t, capacity, nodes, ws); }
  catch (const std::runtime_error &) { rejected = true; }
  if (!rejected) throw std::runtime_error("SO3LR dev1 invalid endpoint was not rejected");
}

}  // namespace so3lr::atomic_virial
