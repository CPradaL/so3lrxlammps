#pragma once

#include "so3lr/kokkos_atomic_virial.hpp"
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace so3lr::thermal_dev1 {

inline void trace_phase(const char *prefix, int rank, std::size_t call,
                        const char *phase) {
  const char *enabled = std::getenv("SO3LR_DEV1_TRACE");
  if (!enabled || std::string(enabled) != "1") return;
  // This is an opt-in crash-localization aid, not production logging. A fence
  // ensures the preceding GPU operation really completed before its marker.
  Kokkos::fence();
  std::fprintf(stderr, "DEV1_TRACE prefix=%s rank=%d call=%zu phase=%s\n",
               prefix, rank, call, phase);
  std::fflush(stderr);
}

// Private opt-in diagnostic, deliberately NOT Pair::vatom/cvatom. It includes
// the entire SR computational path (including repulsion and LR field response),
// but excludes direct LR/PME virials. Never feed it to compute heat/flux.
// All ranks must set the same audit mode, as with the other SO3LR debug flags.
template<class Plan, class Acquire, class Exchange>
void audit_sr_path(const char *prefix, int rank, int ranks, long long step,
                   std::size_t call, const std::vector<std::int64_t> &tags,
                   std::size_t nlocal, std::size_t active_edges,
                   const atomic_virial::Values &vectors,
                   const atomic_virial::Values &gradients,
                   const atomic_virial::Indices &senders,
                   const atomic_virial::Indices &receivers,
                   const std::array<double, 6> &local_edge_sum,
                   const Plan &plan, MPI_Comm world,
                   atomic_virial::Workspace &workspace,
                   Acquire acquire, Exchange exchange) {
  if (prefix == nullptr || prefix[0] == '\0') return;
  if (nlocal > tags.size()) throw std::runtime_error("dev1 owned row count exceeds SR nodes");
  trace_phase(prefix, rank, call, "enter");
  if (!workspace.self_tested) {
    atomic_virial::self_test();
    workspace.self_tested = true;
  }
  trace_phase(prefix, rank, call, "self_test_done");
  atomic_virial::tally(vectors, gradients, senders, receivers,
                        active_edges, tags.size(), workspace);
  trace_phase(prefix, rank, call, "tally_done");
  auto [send, receive] = acquire(plan.ghosts.extent(0) * 6,
                                 plan.publish.extent(0) * 6);
  atomic_virial::pack(workspace.atoms, plan.ghosts, send);
  trace_phase(prefix, rank, call, "pack_done");
  exchange(send, receive);
  trace_phase(prefix, rank, call, "exchange_done");
  // Periodic images owned by this same rank also travel through the plan.
  atomic_virial::zero(workspace.atoms, plan.ghosts);
  atomic_virial::unpack(receive, plan.publish, workspace.atoms);
  trace_phase(prefix, rank, call, "owner_accumulate_done");
  const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), workspace.atoms);
  double local_atoms[6]{}, global_atoms[6]{}, global_edges[6]{};
  for (std::size_t i = 0; i < nlocal; ++i)
    for (int c = 0; c < 6; ++c) local_atoms[c] += host(6 * i + c);
  if (MPI_Allreduce(local_atoms, global_atoms, 6, MPI_DOUBLE, MPI_SUM, world) != MPI_SUCCESS ||
      MPI_Allreduce(local_edge_sum.data(), global_edges, 6, MPI_DOUBLE, MPI_SUM, world) != MPI_SUCCESS)
    throw std::runtime_error("dev1 virial diagnostic MPI reduction failed");
  double max_error = 0.0;
  for (int c = 0; c < 6; ++c) {
    if (!std::isfinite(global_atoms[c]) || !std::isfinite(global_edges[c]))
      throw std::runtime_error("dev1 nonfinite atomic virial");
    max_error = std::max(max_error, std::abs(global_atoms[c] - global_edges[c]));
    if (std::abs(global_atoms[c] - global_edges[c]) > 1.e-8 + 1.e-10 * std::abs(global_edges[c]))
      throw std::runtime_error("dev1 atomic/global SR-path virial sum mismatch");
  }
  const std::string path = std::string(prefix) + ".rank" + std::to_string(rank) +
                           ".call" + std::to_string(call) + ".json";
  std::ofstream out(path);
  if (!out) throw std::runtime_error("dev1 cannot open atomic virial audit output");
  out << std::setprecision(17)
      << "{\"schema\":\"so3lr-thermal-dev1-sr-path-v1\",\"rank\":" << rank
      << ",\"ranks\":" << ranks << ",\"step\":" << step << ",\"call\":" << call
      << ",\"nodes\":" << tags.size() << ",\"owned\":" << nlocal
      << ",\"active_edges\":" << active_edges
      << ",\"ghost_rows\":" << plan.ghosts.extent(0)
      << ",\"tensor_bytes\":" << workspace.capacity * 6 * sizeof(double)
      << ",\"units\":\"eV\",\"order\":\"xx yy zz xy xz yz\""
      << ",\"kernel_dispatch\":\"named_functors_v2\""
      << ",\"partition\":\"half per directed-edge endpoint\""
      << ",\"scope\":\"SR computational path including repulsion and LR-induced adjoints; excludes explicit LR/PME\""
      << ",\"heat_current_certified\":false,\"gpu_self_test\":\"PASS\",\"sum_max_error_eV\":" << max_error;
  const auto array = [&](const char *name, const double *data) {
    out << ",\"" << name << "\":[";
    for (int c = 0; c < 6; ++c) out << (c ? "," : "") << data[c];
    out << "]";
  };
  array("local_edge_virial", local_edge_sum.data());
  array("global_edge_virial", global_edges);
  array("global_atomic_virial", global_atoms);
  out << ",\"rows\":[";
  for (std::size_t i = 0; i < nlocal; ++i) {
    out << (i ? ",[" : "[") << tags[i];
    for (int c = 0; c < 6; ++c) out << "," << host(6 * i + c);
    out << "]";
  }
  out << "]";
  const char *edge_flag = std::getenv("SO3LR_DEV1_DUMP_EDGES");
  if (edge_flag && std::string(edge_flag) == "1") {
    // Only the active prefix is copied. Capacity padding must never contribute.
    const auto hv = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
        Kokkos::subview(vectors, std::pair<std::size_t,std::size_t>{0, 3 * active_edges}));
    const auto hg = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
        Kokkos::subview(gradients, std::pair<std::size_t,std::size_t>{0, 3 * active_edges}));
    const auto hs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
        Kokkos::subview(senders, std::pair<std::size_t,std::size_t>{0, active_edges}));
    const auto ht = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
        Kokkos::subview(receivers, std::pair<std::size_t,std::size_t>{0, active_edges}));
    out << ",\"edge_order\":\"sender_tag receiver_tag rx ry rz gx gy gz\",\"edges\":[";
    for (std::size_t e = 0; e < active_edges; ++e) {
      out << (e ? ",[" : "[") << tags[hs(e)] << "," << tags[ht(e)];
      for (int c = 0; c < 3; ++c) out << "," << hv(3 * e + c);
      for (int c = 0; c < 3; ++c) out << "," << hg(3 * e + c);
      out << "]";
    }
    out << "]";
  }
  out << "}\n";
  if (!out) throw std::runtime_error("dev1 atomic virial audit write failed");
  trace_phase(prefix, rank, call, "audit_written");
}

}  // namespace so3lr::thermal_dev1
