#include "pair_so3lr_native_pme_fp32.h"
#include "so3lr/pme/pme_bridge.hpp"
#include "so3lr/pme/replicated_frame.hpp"
#include "so3lr/pme/task_split.hpp"
#include "so3lr/pme/encoded_policy.hpp"
#include "so3lr/pme/candidate_cache.hpp"
#include <fstream>
#include <iomanip>
#include "so3lr/pme/sr_capacity.hpp"
#include "so3lr/pme/pair_candidate_cache.hpp"
#include "so3lr/pme/dispersion_bridge.hpp"
#include "so3lr/pme/force_policy.hpp"
#include "so3lr/pme/distributed_pme.hpp"
#include "so3lr_element_map.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "neigh_list.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "lammps.h"
#include "neigh_list_kokkos.h"
#include "update.h"
#include "utils.h"

#include "so3lr/stage6_fp32/kokkos_node_feature_exchange.hpp"
#include "so3lr/thermal_dev1_audit.hpp"
#include "so3lr/kokkos_physical_long_range_exchange.hpp"
#include "so3lr/so3lr_repulsion_setup.hpp"
#include "so3lr/lammps_neighbor_adapter.hpp"

#include <Kokkos_Core.hpp>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace LAMMPS_NS;

namespace {

using DoubleView = Kokkos::View<double *>;
using FloatView = Kokkos::View<float *>;
using Int64View = Kokkos::View<std::int64_t *>;
using IndexView = Kokkos::View<std::size_t *>;
using HostDoubleView = Kokkos::View<double *, Kokkos::HostSpace>;
using Dev13Pinned = Kokkos::View<double *, Kokkos::CudaHostPinnedSpace>;

// SO3LR_STAGE6_DEV17 switches: FP32 SR halo payloads and device-side charge
// packing are on by default; the check mode runs the dev_15 path alongside.
bool dev17_switch(const char *name, bool fallback) {
  const char *raw = std::getenv(name);
  if (raw == nullptr || *raw == '\0') return fallback;
  if (std::string(raw) == "1") return true;
  if (std::string(raw) == "0") return false;
  throw std::runtime_error(std::string(name) + " must be 0 or 1");
}
bool dev17_halo_fp32() {
  static const bool value = dev17_switch("SO3LR_STAGE6_HALO_FP32", true);
  return value;
}
bool dev17_device_pack() {
  static const bool value = dev17_switch("SO3LR_STAGE6_CHARGE_PACK_DEVICE", true);
  return value;
}
bool dev17_check() {
  static const bool value = dev17_switch("SO3LR_STAGE6_DEV17_CHECK", false);
  return value;
}
bool dev19_device_neighbor_enabled() {
  static const bool value = dev17_switch("SO3LR_STAGE6_DEVICE_NEIGHBOR", true);
  return value;
}
bool dev19_neighbor_check() {
  static const bool value = dev17_switch("SO3LR_STAGE6_DEVICE_NEIGHBOR_CHECK", false);
  return value;
}
using HostInt64View =
    Kokkos::View<std::int64_t *, Kokkos::HostSpace>;
using HostIndexView =
    Kokkos::View<std::size_t *, Kokkos::HostSpace>;

bool environment_enabled(const char *name) {
  const char *value = std::getenv(name);
  return value != nullptr && value[0] != '\0' &&
         std::strcmp(value, "0") != 0;
}

std::size_t environment_interval(const char *name) {
  const char *value = std::getenv(name);
  if (value == nullptr || value[0] == '\0') return 1;
  const auto parsed =
      static_cast<std::size_t>(std::strtoull(value, nullptr, 10));
  return parsed == 0 ? 1 : parsed;
}

void mpi_require(int status, const char *operation) {
  if (status == MPI_SUCCESS) return;
  char message[MPI_MAX_ERROR_STRING]{};
  int length = 0;
  MPI_Error_string(status, message, &length);
  throw std::runtime_error(std::string(operation) + ": " +
                           std::string(message, static_cast<std::size_t>(length)));
}

so3lr::LammpsNeighborSnapshot snapshot_neighbor_list(NeighList *list) {
  if (list == nullptr) throw std::runtime_error("missing LAMMPS neighbor list");
  so3lr::LammpsNeighborSnapshot result;
  const std::size_t receivers = static_cast<std::size_t>(list->inum);
  std::size_t entries = 0;
  for (int ii = 0; ii < list->inum; ++ii) {
    const int count = list->numneigh[list->ilist[ii]];
    if (count < 0 || entries > std::numeric_limits<std::size_t>::max() -
                                   static_cast<std::size_t>(count))
      throw std::runtime_error("SO3LR neighbor-list size overflow");
    entries += static_cast<std::size_t>(count);
  }
  // dev_5: size the CSR snapshot once.  The previous push-back growth copied
  // millions of LR entries during every LAMMPS reneighbor event.
  result.ilist.reserve(receivers);
  result.offsets.reserve(receivers + 1);
  result.neighbors.reserve(entries);
  result.offsets.push_back(0);
  for (int ii = 0; ii < list->inum; ++ii) {
    const int i = list->ilist[ii];
    result.ilist.push_back(static_cast<std::size_t>(i));
    const int count = list->numneigh[i];
    int *neighbors = list->firstneigh[i];
    for (int jj = 0; jj < count; ++jj)
      result.neighbors.push_back(
          static_cast<std::size_t>(neighbors[jj] & NEIGHMASK));
    result.offsets.push_back(result.neighbors.size());
  }
  return result;
}

template <class View, class Values>
void copy_to_device(const View &device, const Values &values) {
  if (device.extent(0) != values.size())
    throw std::runtime_error("SO3LR host/device size mismatch");
  auto host = Kokkos::create_mirror_view(device);
  for (std::size_t i = 0; i < values.size(); ++i) host(i) = values[i];
  Kokkos::deep_copy(device, host);
}


std::size_t retained_capacity(std::size_t current, std::size_t required,
                              std::size_t minimum_slack) {
  if (current >= required) return current;
  if (required > std::numeric_limits<std::size_t>::max() - minimum_slack)
    throw std::runtime_error("SO3LR workspace capacity overflow");
  if (current == 0) {
    const std::size_t proportional = required / 100;
    const std::size_t slack = std::max(minimum_slack, proportional);
    if (required > std::numeric_limits<std::size_t>::max() - slack)
      throw std::runtime_error("SO3LR workspace capacity overflow");
    return required + slack;
  }
  std::size_t capacity = current;
  while (capacity < required) {
    const std::size_t increment =
        std::max(minimum_slack, std::max<std::size_t>(capacity / 4, 1));
    if (capacity > std::numeric_limits<std::size_t>::max() - increment)
      throw std::runtime_error("SO3LR workspace capacity overflow");
    capacity += increment;
  }
  return capacity;
}

void upload_padded_graph(
    const Int64View &device_z, const DoubleView &device_vectors,
    const IndexView &device_senders, const IndexView &device_receivers,
    const HostInt64View &host_z, const HostDoubleView &host_vectors,
    const HostIndexView &host_senders, const HostIndexView &host_receivers,
    const std::vector<std::int64_t> &atomic_numbers,
    const std::vector<double> &vectors,
    const std::vector<std::size_t> &senders,
    const std::vector<std::size_t> &receivers, double cutoff) {
  const std::size_t node_capacity = device_z.extent(0);
  const std::size_t edge_capacity = device_senders.extent(0);
  const std::size_t nodes = atomic_numbers.size();
  const std::size_t edges = senders.size();
  if (nodes == 0 || nodes >= node_capacity || edges > edge_capacity ||
      vectors.size() != edges * 3 || receivers.size() != edges ||
      device_vectors.extent(0) != edge_capacity * 3 ||
      device_receivers.extent(0) != edge_capacity ||
      host_z.extent(0) != node_capacity ||
      host_vectors.extent(0) != edge_capacity * 3 ||
      host_senders.extent(0) != edge_capacity ||
      host_receivers.extent(0) != edge_capacity || !(cutoff > 0.0))
    throw std::runtime_error("SO3LR padded graph capacity mismatch");

  // Capacity-only rows form a disconnected H-only dummy tail.  Their
  // zero-contribution self topology is represented by vectors beyond the
  // model cutoff, so every cutoff-weighted SR/LR contribution is zero.
  for (std::size_t node = 0; node < node_capacity; ++node) host_z(node) = 1;
  for (std::size_t node = 0; node < nodes; ++node)
    host_z(node) = atomic_numbers[node];
  const std::size_t dummy_nodes = node_capacity - nodes;
  for (std::size_t edge = 0; edge < edge_capacity; ++edge) {
    const std::size_t dummy = nodes + ((edge - std::min(edge, edges)) % dummy_nodes);
    host_senders(edge) = dummy;
    host_receivers(edge) = dummy;
    host_vectors(edge * 3) = cutoff + 1.0;
    host_vectors(edge * 3 + 1) = 0.0;
    host_vectors(edge * 3 + 2) = 0.0;
  }
  for (std::size_t edge = 0; edge < edges; ++edge) {
    if (senders[edge] >= nodes || receivers[edge] >= nodes)
      throw std::runtime_error("SO3LR logical graph index exceeds node count");
    host_senders(edge) = senders[edge];
    host_receivers(edge) = receivers[edge];
    host_vectors(edge * 3) = vectors[edge * 3];
    host_vectors(edge * 3 + 1) = vectors[edge * 3 + 1];
    host_vectors(edge * 3 + 2) = vectors[edge * 3 + 2];
  }
  Kokkos::deep_copy(device_z, host_z);
  Kokkos::deep_copy(device_vectors, host_vectors);
  Kokkos::deep_copy(device_senders, host_senders);
  Kokkos::deep_copy(device_receivers, host_receivers);
}

// SO3LR_STAGE3_OPTIM_DEV8_PERSISTENT_DIRECT_CANDIDATE_UPLOAD
// Candidate topology changes only on LAMMPS neighbor rebuilds.  Retain
// capacity-managed device arrays across rebuilds and deep-copy directly from
// the contiguous std::vector storage, avoiding six fresh device allocations,
// six temporary host mirrors, and their element-wise staging loops.
struct DeviceCandidateGraph {
  IndexView source_atom_rows;
  IndexView senders;
  IndexView receivers;
  std::size_t source_rows = 0;
  std::size_t edges = 0;
};

void upload_device_candidate_graph(
    DeviceCandidateGraph &result,
    const so3lr::LammpsCompactGraph &candidate, const char *prefix) {
  if (candidate.nodes() == 0 ||
      candidate.source_atom_rows.size() != candidate.nodes() ||
      candidate.senders.size() != candidate.receivers.size())
    throw std::runtime_error("SO3LR invalid persistent candidate graph");
  for (std::size_t edge = 0; edge < candidate.interactions(); ++edge)
    if (candidate.senders[edge] >= candidate.nodes() ||
        candidate.receivers[edge] >= candidate.nodes())
      throw std::runtime_error("SO3LR persistent candidate endpoint invalid");

  const auto ensure_capacity = [prefix](IndexView &view,
                                        std::size_t required,
                                        const char *suffix) {
    if (view.extent(0) >= required) return;
    const std::size_t capacity =
        retained_capacity(view.extent(0), required, 1024);
    view = IndexView(std::string(prefix) + suffix, capacity);
  };
  ensure_capacity(result.source_atom_rows, candidate.nodes(), "_source_rows");
  ensure_capacity(result.senders, candidate.interactions(), "_senders");
  ensure_capacity(result.receivers, candidate.interactions(), "_receivers");

  using UnmanagedHostIndices = Kokkos::View<
      const std::size_t *, Kokkos::HostSpace,
      Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  const UnmanagedHostIndices host_source_rows(
      candidate.source_atom_rows.data(), candidate.nodes());
  const UnmanagedHostIndices host_senders(
      candidate.senders.data(), candidate.interactions());
  const UnmanagedHostIndices host_receivers(
      candidate.receivers.data(), candidate.interactions());
  Kokkos::deep_copy(
      Kokkos::subview(result.source_atom_rows,
                      std::pair<std::size_t, std::size_t>(0,
                                                         candidate.nodes())),
      host_source_rows);
  Kokkos::deep_copy(
      Kokkos::subview(result.senders,
                      std::pair<std::size_t, std::size_t>(
                          0, candidate.interactions())),
      host_senders);
  Kokkos::deep_copy(
      Kokkos::subview(result.receivers,
                      std::pair<std::size_t, std::size_t>(
                          0, candidate.interactions())),
      host_receivers);
  result.source_rows = candidate.nodes();
  result.edges = candidate.interactions();
}

// ---------------------------------------------------------------- dev_19
// Candidate topology straight from a LAMMPS Kokkos device neighbour list. Owned
// rows keep their row index, every ghost row that appears gets the next node
// index in row order, and edges keep the list order (receiver by receiver,
// self entries skipped), as compact_candidate_topology does on the host.
struct Dev19Scratch {
  IndexView marks;
  IndexView compact;
  IndexView offsets;
  Kokkos::View<int> error;
};

std::size_t dev19_device_candidate(
    LAMMPS_NS::NeighList *base, std::size_t nlocal, std::size_t rows,
    const so3lr::LammpsAtomSnapshot &atoms,
    const std::vector<std::int64_t> &type_to_z, bool allow_empty,
    bool download_edges, DeviceCandidateGraph &result,
    so3lr::LammpsCompactGraph &graph, Dev19Scratch &scratch,
    const char *prefix) {
  const std::string name(prefix);
  if (base == nullptr || !base->kokkos || base->execution_space != LAMMPS_NS::Device)
    throw std::runtime_error(name + ": expected a LAMMPS Kokkos device neighbour list");
  auto *list = static_cast<LAMMPS_NS::NeighListKokkos<LMPDeviceType> *>(base);
  const std::size_t inum = static_cast<std::size_t>(list->inum);
  if (nlocal == 0 || rows < nlocal || inum > nlocal ||
      atoms.tags.size() != rows || atoms.types.size() != rows)
    throw std::runtime_error(name + ": neighbour list and atom rows disagree");
  const auto ensure = [&name](IndexView &view, std::size_t required,
                              const char *suffix) {
    if (view.extent(0) >= required && view.extent(0) != 0) return;
    view = IndexView(name + suffix,
                     retained_capacity(view.extent(0), required, 1024));
  };
  ensure(scratch.marks, rows, "_marks");
  ensure(scratch.compact, rows, "_compact");
  ensure(scratch.offsets, inum + 1, "_offsets");
  if (scratch.error.data() == nullptr)
    scratch.error = Kokkos::View<int>("so3lr_dev19_error");
  const auto marks = scratch.marks;
  const auto compact = scratch.compact;
  const auto offsets = scratch.offsets;
  const auto error = scratch.error;
  const auto ilist = list->d_ilist;
  const auto numneigh = list->d_numneigh;
  const auto neighbors = list->d_neighbors;
  Kokkos::deep_copy(error, 0);
  Kokkos::deep_copy(
      Kokkos::subview(marks, std::pair<std::size_t, std::size_t>(0, rows)),
      std::size_t(0));
  Kokkos::parallel_for(
      name + "_mark_owned", Kokkos::RangePolicy<>(0, nlocal),
      KOKKOS_LAMBDA(const std::size_t row) { marks(row) = 1; });
  std::size_t entries = 0;
  Kokkos::parallel_reduce(
      name + "_mark", Kokkos::RangePolicy<>(0, inum),
      KOKKOS_LAMBDA(const std::size_t ii, std::size_t &total) {
        const int i = ilist(ii);
        if (i < 0 || static_cast<std::size_t>(i) >= nlocal) {
          Kokkos::atomic_max(&error(), 1);
          offsets(ii) = 0;
          return;
        }
        const int n = numneigh(i);
        std::size_t count = 0;
        for (int jj = 0; jj < n; ++jj) {
          const int j = neighbors(i, jj) & NEIGHMASK;
          if (j < 0 || static_cast<std::size_t>(j) >= rows) {
            Kokkos::atomic_max(&error(), 2);
            continue;
          }
          if (j == i) continue;
          marks(j) = 1;
          ++count;
        }
        offsets(ii) = count;
        total += static_cast<std::size_t>(n);
      },
      entries);
  int host_error = 0;
  Kokkos::deep_copy(host_error, error);
  if (host_error != 0)
    throw std::runtime_error(name + ": neighbour list row out of range (" +
                             std::to_string(host_error) + ")");
  ensure(result.source_atom_rows, rows, "_source_rows");
  const auto source_rows = result.source_atom_rows;
  std::size_t nodes = 0;
  Kokkos::parallel_scan(
      name + "_nodes", Kokkos::RangePolicy<>(0, rows),
      KOKKOS_LAMBDA(const std::size_t row, std::size_t &offset, const bool final) {
        if (marks(row) != 0) {
          if (final) {
            compact(row) = offset;
            source_rows(offset) = row;
          }
          ++offset;
        }
      },
      nodes);
  std::size_t edges = 0;
  Kokkos::parallel_scan(
      name + "_offsets", Kokkos::RangePolicy<>(0, inum),
      KOKKOS_LAMBDA(const std::size_t ii, std::size_t &offset, const bool final) {
        const std::size_t count = offsets(ii);
        if (final) offsets(ii) = offset;
        offset += count;
      },
      edges);
  if (edges == 0 && !allow_empty)
    throw std::runtime_error("SO3LR candidate topology is empty");
  ensure(result.senders, edges, "_senders");
  ensure(result.receivers, edges, "_receivers");
  const auto senders = result.senders;
  const auto receivers = result.receivers;
  Kokkos::parallel_for(
      name + "_fill", Kokkos::RangePolicy<>(0, inum),
      KOKKOS_LAMBDA(const std::size_t ii) {
        const int i = ilist(ii);
        const int n = numneigh(i);
        std::size_t edge = offsets(ii);
        for (int jj = 0; jj < n; ++jj) {
          const int j = neighbors(i, jj) & NEIGHMASK;
          if (j == i) continue;
          senders(edge) = compact(j);
          receivers(edge) = compact(i);
          ++edge;
        }
      });
  result.source_rows = nodes;
  result.edges = edges;

  using UnmanagedHostIndices = Kokkos::View<
      std::size_t *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  graph = so3lr::LammpsCompactGraph{};
  graph.source_atom_rows.resize(nodes);
  Kokkos::deep_copy(
      UnmanagedHostIndices(graph.source_atom_rows.data(), nodes),
      Kokkos::subview(source_rows, std::pair<std::size_t, std::size_t>(0, nodes)));
  if (nodes < nlocal)
    throw std::runtime_error(name + ": owned rows missing from the node map");
  graph.tags.reserve(nodes);
  graph.atomic_numbers.reserve(nodes);
  for (std::size_t node = 0; node < nodes; ++node) {
    const std::size_t row = graph.source_atom_rows[node];
    if ((node < nlocal && row != node) || row >= rows)
      throw std::runtime_error(name + ": node map is not owned-first");
    const int type = atoms.types[row];
    if (type <= 0 || static_cast<std::size_t>(type) >= type_to_z.size() ||
        type_to_z[static_cast<std::size_t>(type)] <= 0)
      throw std::runtime_error("SO3LR LAMMPS type-to-element map is invalid");
    graph.tags.push_back(atoms.tags[row]);
    graph.atomic_numbers.push_back(type_to_z[static_cast<std::size_t>(type)]);
  }
  graph.owned_local.resize(nlocal);
  for (std::size_t node = 0; node < nlocal; ++node) graph.owned_local[node] = node;
  for (std::size_t node = nlocal; node < nodes; ++node) graph.ghost_local.push_back(node);
  if (download_edges) {
    graph.senders.resize(edges);
    graph.receivers.resize(edges);
    Kokkos::deep_copy(UnmanagedHostIndices(graph.senders.data(), edges),
                      Kokkos::subview(senders, std::pair<std::size_t, std::size_t>(0, edges)));
    Kokkos::deep_copy(UnmanagedHostIndices(graph.receivers.data(), edges),
                      Kokkos::subview(receivers, std::pair<std::size_t, std::size_t>(0, edges)));
  }
  return entries;
}

// Check mode: the device topology against the dev_18 host topology, as sets
// of (receiver row, sender row) pairs; LR pairs unordered, since a half list
// may keep a pair on either end.
std::vector<std::pair<std::size_t, std::size_t>> dev19_row_pairs(
    const so3lr::LammpsCompactGraph &graph, bool unordered) {
  std::vector<std::pair<std::size_t, std::size_t>> pairs;
  pairs.reserve(graph.senders.size());
  for (std::size_t edge = 0; edge < graph.senders.size(); ++edge) {
    std::size_t a = graph.source_atom_rows.at(graph.receivers[edge]);
    std::size_t b = graph.source_atom_rows.at(graph.senders[edge]);
    if (unordered && b < a) std::swap(a, b);
    pairs.emplace_back(a, b);
  }
  std::sort(pairs.begin(), pairs.end());
  return pairs;
}

std::size_t dev19_mismatch(const std::vector<std::pair<std::size_t, std::size_t>> &a,
                           const std::vector<std::pair<std::size_t, std::size_t>> &b) {
  std::size_t i = 0, j = 0, different = 0;
  while (i < a.size() || j < b.size()) {
    if (j == b.size() || (i < a.size() && a[i] < b[j])) {
      ++different;
      ++i;
    } else if (i == a.size() || b[j] < a[i]) {
      ++different;
      ++j;
    } else {
      ++i;
      ++j;
    }
  }
  return different;
}

void dev19_compare(const so3lr::LammpsNativeGraphs &host,
                   const so3lr::LammpsNativeGraphs &device, int rank,
                   std::size_t call, MPI_Comm world) {
  const auto sr_host = dev19_row_pairs(host.short_range, false);
  const auto sr_device = dev19_row_pairs(device.short_range, false);
  const auto lr_host = dev19_row_pairs(host.long_range, true);
  const auto lr_device = dev19_row_pairs(device.long_range, true);
  long long local[2] = {static_cast<long long>(lr_host.size()),
                        static_cast<long long>(lr_device.size())};
  long long total[2] = {0, 0};
  MPI_Allreduce(local, total, 2, MPI_LONG_LONG, MPI_SUM, world);
  std::fprintf(stdout,
               "SO3LR_STAGE6_DEV19_NEIGHBOR_CHECK rank=%d call=%zu sr_host=%zu "
               "sr_device=%zu sr_mismatch=%zu lr_host=%zu lr_device=%zu "
               "lr_mismatch=%zu lr_host_total=%lld lr_device_total=%lld "
               "sr_nodes_host=%zu sr_nodes_device=%zu lr_nodes_host=%zu "
               "lr_nodes_device=%zu\n",
               rank, call, sr_host.size(), sr_device.size(),
               dev19_mismatch(sr_host, sr_device), lr_host.size(),
               lr_device.size(), dev19_mismatch(lr_host, lr_device), total[0],
               total[1], host.short_range.nodes(), device.short_range.nodes(),
               host.long_range.nodes(), device.long_range.nodes());
  std::fflush(stdout);
}

std::size_t count_active_device_edges(
    const DeviceCandidateGraph &candidate, const DoubleView &positions,
    double cutoff, const char *label, bool allow_empty = false) {
  if (!(cutoff > 0.0) || (!allow_empty && candidate.edges == 0) ||
      candidate.source_rows == 0 ||
      candidate.source_atom_rows.extent(0) < candidate.source_rows ||
      candidate.senders.extent(0) < candidate.edges ||
      candidate.receivers.extent(0) < candidate.edges)
    throw std::runtime_error("SO3LR invalid persistent active-edge input");
  const auto source_rows = candidate.source_atom_rows;
  const auto senders = candidate.senders;
  const auto receivers = candidate.receivers;
  const std::size_t edges = candidate.edges;
  const double cutoff2 = cutoff * cutoff;
  std::size_t active = 0;
  Kokkos::parallel_reduce(
      label, Kokkos::RangePolicy<>(0, edges),
      KOKKOS_LAMBDA(const std::size_t edge, std::size_t &count) {
        const std::size_t sender_row = source_rows(senders(edge));
        const std::size_t receiver_row = source_rows(receivers(edge));
        const double dx = positions(receiver_row * 3) -
                          positions(sender_row * 3);
        const double dy = positions(receiver_row * 3 + 1) -
                          positions(sender_row * 3 + 1);
        const double dz = positions(receiver_row * 3 + 2) -
                          positions(sender_row * 3 + 2);
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > 0.0 && r2 < cutoff2) ++count;
      },
      active);
  if (active == 0 && !allow_empty)
    throw std::runtime_error("SO3LR persistent device active graph is empty");
  return active;
}

void upload_padded_atomic_numbers(
    const Int64View &device_z, const HostInt64View &host_z,
    const std::vector<std::int64_t> &atomic_numbers) {
  if (atomic_numbers.empty() || atomic_numbers.size() >= device_z.extent(0) ||
      host_z.extent(0) != device_z.extent(0))
    throw std::runtime_error("SO3LR padded atomic-number capacity mismatch");
  for (std::size_t node = 0; node < host_z.extent(0); ++node)
    host_z(node) = 1;
  for (std::size_t node = 0; node < atomic_numbers.size(); ++node)
    host_z(node) = atomic_numbers[node];
  Kokkos::deep_copy(device_z, host_z);
}

void compact_active_device_graph(
    const DeviceCandidateGraph &candidate, const DoubleView &positions,
    double cutoff, std::size_t active_edges, std::size_t logical_nodes,
    const DoubleView &vectors, const IndexView &senders,
    const IndexView &receivers, const char *prefix) {
  const std::size_t node_capacity =
      logical_nodes + 1;  // caller guarantees at least one dummy node
  const std::size_t edge_capacity = senders.extent(0);
  if (!(cutoff > 0.0) ||
      logical_nodes == 0 || active_edges > edge_capacity ||
      vectors.extent(0) != edge_capacity * 3 ||
      receivers.extent(0) != edge_capacity)
    throw std::runtime_error("SO3LR device compact graph capacity mismatch");

  const std::size_t dummy = logical_nodes;
  const std::string fill_label = std::string(prefix) + "_fill_dummy_tail";
  Kokkos::parallel_for(
      fill_label, Kokkos::RangePolicy<>(0, edge_capacity),
      KOKKOS_LAMBDA(const std::size_t edge) {
        senders(edge) = dummy;
        receivers(edge) = dummy;
        vectors(edge * 3) = cutoff + 1.0;
        vectors(edge * 3 + 1) = 0.0;
        vectors(edge * 3 + 2) = 0.0;
      });

  if (logical_nodes != candidate.source_rows ||
      candidate.source_atom_rows.extent(0) < candidate.source_rows ||
      candidate.senders.extent(0) < candidate.edges ||
      candidate.receivers.extent(0) < candidate.edges)
    throw std::runtime_error("SO3LR persistent compact topology mismatch");
  // The full retained buffer has just been filled with out-of-cutoff dummy
  // pairs. With no physical pairs this is the exact zero LR contribution;
  // do not skip any subsequent field/seed/MPI exchanges for this rank.
  if (active_edges == 0) return;
  const auto source_rows = candidate.source_atom_rows;
  const auto candidate_senders = candidate.senders;
  const auto candidate_receivers = candidate.receivers;
  const double cutoff2 = cutoff * cutoff;
  const std::string compact_label = std::string(prefix) + "_compact_active";
  std::size_t compacted = 0;
  Kokkos::parallel_scan(
      compact_label, Kokkos::RangePolicy<>(0, candidate.edges),
      KOKKOS_LAMBDA(const std::size_t edge, std::size_t &offset,
                    const bool final) {
        const std::size_t sender = candidate_senders(edge);
        const std::size_t receiver = candidate_receivers(edge);
        const std::size_t sender_row = source_rows(sender);
        const std::size_t receiver_row = source_rows(receiver);
        const double dx = positions(receiver_row * 3) -
                          positions(sender_row * 3);
        const double dy = positions(receiver_row * 3 + 1) -
                          positions(sender_row * 3 + 1);
        const double dz = positions(receiver_row * 3 + 2) -
                          positions(sender_row * 3 + 2);
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > 0.0 && r2 < cutoff2) {
          if (final) {
            senders(offset) = sender;
            receivers(offset) = receiver;
            vectors(offset * 3) = dx;
            vectors(offset * 3 + 1) = dy;
            vectors(offset * 3 + 2) = dz;
          }
          ++offset;
        }
      },
      compacted);
  if (compacted != active_edges)
    throw std::runtime_error("SO3LR device active-edge count changed");
  (void)node_capacity;
}

void initialize_active_graph_nodes(
    const so3lr::LammpsCompactGraph &candidate,
    so3lr::LammpsCompactGraph &active) {
  active.source_atom_rows = candidate.source_atom_rows;
  active.tags = candidate.tags;
  active.atomic_numbers = candidate.atomic_numbers;
  active.owned_local = candidate.owned_local;
  active.ghost_local = candidate.ghost_local;
  active.vectors.clear();
  active.senders.clear();
  active.receivers.clear();
  active.original_neighbor_entries.clear();
  active.vectors.reserve(candidate.interactions() * 3);
  active.senders.reserve(candidate.interactions());
  active.receivers.reserve(candidate.interactions());
  active.original_neighbor_entries.reserve(candidate.interactions());
}

void refresh_active_graph(
    const so3lr::LammpsCompactGraph &candidate,
    const so3lr::LammpsAtomSnapshot &atoms, double cutoff,
    so3lr::LammpsCompactGraph &active) {
  if (!(cutoff > 0.0) || candidate.nodes() == 0 ||
      candidate.interactions() == 0 ||
      candidate.senders.size() != candidate.receivers.size() ||
      candidate.senders.size() != candidate.original_neighbor_entries.size() ||
      active.source_atom_rows != candidate.source_atom_rows ||
      active.tags != candidate.tags ||
      active.atomic_numbers != candidate.atomic_numbers)
    throw std::runtime_error("SO3LR cached topology contract changed");
  active.vectors.clear();
  active.senders.clear();
  active.receivers.clear();
  active.original_neighbor_entries.clear();
  const double cutoff2 = cutoff * cutoff;
  for (std::size_t edge = 0; edge < candidate.interactions(); ++edge) {
    const std::size_t sender = candidate.senders[edge];
    const std::size_t receiver = candidate.receivers[edge];
    if (sender >= candidate.nodes() || receiver >= candidate.nodes())
      throw std::runtime_error("SO3LR cached topology endpoint is invalid");
    const std::size_t sender_row = candidate.source_atom_rows[sender];
    const std::size_t receiver_row = candidate.source_atom_rows[receiver];
    if (sender_row >= atoms.tags.size() || receiver_row >= atoms.tags.size())
      throw std::runtime_error("SO3LR cached atom row is no longer valid");
    const double dx = atoms.positions[receiver_row * 3] -
                      atoms.positions[sender_row * 3];
    const double dy = atoms.positions[receiver_row * 3 + 1] -
                      atoms.positions[sender_row * 3 + 1];
    const double dz = atoms.positions[receiver_row * 3 + 2] -
                      atoms.positions[sender_row * 3 + 2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    if (!(r2 > 0.0) || r2 >= cutoff2) continue;
    active.senders.push_back(sender);
    active.receivers.push_back(receiver);
    active.vectors.insert(active.vectors.end(), {dx, dy, dz});
    active.original_neighbor_entries.push_back(
        candidate.original_neighbor_entries[edge]);
  }
  if (active.interactions() == 0)
    throw std::runtime_error("SO3LR active cached graph is empty");
}

IndexView device_indices(const std::vector<std::size_t> &values,
                         const char *label) {
  IndexView result(std::string(label), values.size());
  copy_to_device(result, values);
  return result;
}

struct OwnerRecord {
  int rank = -1;
  std::int64_t atomic_number = 0;
};

struct GlobalOwnership {
  std::unordered_map<std::int64_t, OwnerRecord> owner_by_tag;
  std::unordered_map<std::int64_t, std::size_t> local_by_tag;
  std::size_t global_nodes = 0;
};

GlobalOwnership gather_global_ownership(
    const so3lr::LammpsCompactGraph &sr_graph, std::size_t nlocal,
    MPI_Comm world) {
  int ranks = 0;
  int rank = -1;
  mpi_require(MPI_Comm_size(world, &ranks), "MPI_Comm_size");
  mpi_require(MPI_Comm_rank(world, &rank), "MPI_Comm_rank");
  if (sr_graph.nodes() < nlocal || sr_graph.owned_local.size() != nlocal)
    throw std::runtime_error("invalid SR owned-node prefix");
  if (nlocal > static_cast<std::size_t>(INT_MAX))
    throw std::runtime_error("local atom count exceeds MPI int range");

  const int local_count = static_cast<int>(nlocal);
  std::vector<int> counts(static_cast<std::size_t>(ranks));
  mpi_require(MPI_Allgather(&local_count, 1, MPI_INT, counts.data(), 1,
                            MPI_INT, world),
              "MPI_Allgather owned counts");
  std::vector<int> displacements(static_cast<std::size_t>(ranks), 0);
  for (int peer = 1; peer < ranks; ++peer)
    displacements[peer] = displacements[peer - 1] + counts[peer - 1];
  const int total = displacements.back() + counts.back();
  std::vector<long long> local_tags(nlocal);
  std::vector<long long> local_z(nlocal);
  GlobalOwnership ownership;
  ownership.global_nodes = static_cast<std::size_t>(total);
  ownership.local_by_tag.reserve(nlocal);
  for (std::size_t node = 0; node < nlocal; ++node) {
    if (sr_graph.source_atom_rows[node] != node ||
        sr_graph.owned_local[node] != node)
      throw std::runtime_error("SR graph changed owned atom ordering");
    local_tags[node] = static_cast<long long>(sr_graph.tags[node]);
    local_z[node] = static_cast<long long>(sr_graph.atomic_numbers[node]);
    if (!ownership.local_by_tag.emplace(sr_graph.tags[node], node).second)
      throw std::runtime_error("duplicate locally owned atom tag");
  }
  std::vector<long long> global_tags(static_cast<std::size_t>(total));
  std::vector<long long> global_z(static_cast<std::size_t>(total));
  mpi_require(MPI_Allgatherv(local_tags.data(), local_count, MPI_LONG_LONG,
                             global_tags.data(), counts.data(),
                             displacements.data(), MPI_LONG_LONG, world),
              "MPI_Allgatherv owned tags");
  mpi_require(MPI_Allgatherv(local_z.data(), local_count, MPI_LONG_LONG,
                             global_z.data(), counts.data(),
                             displacements.data(), MPI_LONG_LONG, world),
              "MPI_Allgatherv owned elements");
  ownership.owner_by_tag.reserve(static_cast<std::size_t>(total));
  for (int peer = 0; peer < ranks; ++peer) {
    for (int offset = 0; offset < counts[peer]; ++offset) {
      const int flat = displacements[peer] + offset;
      const auto tag = static_cast<std::int64_t>(global_tags[flat]);
      if (!ownership.owner_by_tag
               .emplace(tag, OwnerRecord{peer, global_z[flat]})
               .second)
        throw std::runtime_error("owned atom tag is not globally unique");
    }
  }
  return ownership;
}

struct ExchangePlan {
  IndexView publish;
  IndexView ghosts;
  std::vector<int> publish_counts;
  std::vector<int> publish_displacements;
  std::vector<int> ghost_counts;
  std::vector<int> ghost_displacements;
  std::size_t remote_or_image_nodes = 0;
};


struct ExchangePayloadArena {
  DoubleView send;
  DoubleView receive;
  std::size_t send_capacity = 0;
  std::size_t receive_capacity = 0;
  std::size_t growths = 0;
  // dev_17: FP32 payloads of the SR feature/adjoint halo exchanges.
  FloatView send_f;
  FloatView receive_f;
  std::size_t send_f_capacity = 0;
  std::size_t receive_f_capacity = 0;
};

std::size_t payload_capacity(std::size_t current, std::size_t required) {
  if (current != 0 && required <= current) return current;
  std::size_t capacity = std::max<std::size_t>(current, 1024);
  while (capacity < required) {
    const std::size_t increment = std::max<std::size_t>(capacity / 2, 1024);
    if (capacity > std::numeric_limits<std::size_t>::max() - increment)
      throw std::runtime_error("SO3LR MPI payload capacity overflow");
    capacity += increment;
  }
  return capacity;
}

std::pair<DoubleView, DoubleView> acquire_payload_views(
    ExchangePayloadArena &arena, std::size_t send_values,
    std::size_t receive_values) {
  const bool grow_send =
      arena.send_capacity == 0 || send_values > arena.send_capacity;
  const bool grow_receive =
      arena.receive_capacity == 0 ||
      receive_values > arena.receive_capacity;
  // An unpack kernel from the previous sequential exchange may still refer
  // to the old arena.  Fence only on the uncommon growth path before a View
  // reassignment can release that allocation.
  if (grow_send || grow_receive) Kokkos::fence();
  if (grow_send) {
    arena.send_capacity = payload_capacity(arena.send_capacity, send_values);
    arena.send = DoubleView("so3lr_mpi_persistent_send",
                            arena.send_capacity);
    ++arena.growths;
  }
  if (grow_receive) {
    arena.receive_capacity =
        payload_capacity(arena.receive_capacity, receive_values);
    arena.receive = DoubleView("so3lr_mpi_persistent_receive",
                               arena.receive_capacity);
    ++arena.growths;
  }
  auto send_prefix = Kokkos::subview(
      arena.send, std::pair<std::size_t, std::size_t>{0, send_values});
  auto receive_prefix = Kokkos::subview(
      arena.receive,
      std::pair<std::size_t, std::size_t>{0, receive_values});
  DoubleView send = send_prefix;
  DoubleView receive = receive_prefix;
  return {send, receive};
}

std::vector<int> displacements(const std::vector<int> &counts) {
  std::vector<int> result(counts.size(), 0);
  for (std::size_t i = 1; i < counts.size(); ++i)
    result[i] = result[i - 1] + counts[i - 1];
  return result;
}

ExchangePlan build_exchange_plan(
    const so3lr::LammpsCompactGraph &target_graph, std::size_t nlocal,
    const GlobalOwnership &ownership, MPI_Comm world, const char *label) {
  int ranks = 0;
  mpi_require(MPI_Comm_size(world, &ranks), "MPI_Comm_size exchange plan");
  if (target_graph.nodes() < nlocal)
    throw std::runtime_error(std::string(label) + " graph is smaller than nlocal");
  for (const auto receiver : target_graph.receivers)
    if (receiver >= nlocal)
      throw std::runtime_error(std::string(label) +
                               " graph contains a non-owned receiver");

  std::vector<std::vector<long long>> tags_by_owner(
      static_cast<std::size_t>(ranks));
  std::vector<std::vector<std::size_t>> ghosts_by_owner(
      static_cast<std::size_t>(ranks));
  for (const auto ghost : target_graph.ghost_local) {
    if (ghost < nlocal || ghost >= target_graph.nodes())
      throw std::runtime_error(std::string(label) + " ghost index is invalid");
    const auto found = ownership.owner_by_tag.find(target_graph.tags[ghost]);
    if (found == ownership.owner_by_tag.end())
      throw std::runtime_error(std::string(label) + " ghost tag has no owner");
    if (found->second.atomic_number != target_graph.atomic_numbers[ghost])
      throw std::runtime_error(std::string(label) +
                               " ghost element differs from its owner");
    tags_by_owner[static_cast<std::size_t>(found->second.rank)].push_back(
        static_cast<long long>(target_graph.tags[ghost]));
    ghosts_by_owner[static_cast<std::size_t>(found->second.rank)].push_back(
        ghost);
  }

  ExchangePlan plan;
  plan.ghost_counts.resize(static_cast<std::size_t>(ranks));
  for (int peer = 0; peer < ranks; ++peer) {
    const auto count = tags_by_owner[static_cast<std::size_t>(peer)].size();
    if (count > static_cast<std::size_t>(INT_MAX))
      throw std::runtime_error("SO3LR ghost request exceeds MPI int range");
    plan.ghost_counts[static_cast<std::size_t>(peer)] =
        static_cast<int>(count);
  }
  plan.ghost_displacements = displacements(plan.ghost_counts);
  plan.publish_counts.resize(static_cast<std::size_t>(ranks));
  mpi_require(MPI_Alltoall(plan.ghost_counts.data(), 1, MPI_INT,
                           plan.publish_counts.data(), 1, MPI_INT, world),
              "MPI_Alltoall ghost request counts");
  plan.publish_displacements = displacements(plan.publish_counts);
  const int total_ghosts = plan.ghost_displacements.back() +
                           plan.ghost_counts.back();
  const int total_publish = plan.publish_displacements.back() +
                            plan.publish_counts.back();
  std::vector<long long> request_tags(static_cast<std::size_t>(total_ghosts));
  std::vector<std::size_t> ghost_indices(static_cast<std::size_t>(total_ghosts));
  for (int peer = 0; peer < ranks; ++peer) {
    const int begin = plan.ghost_displacements[static_cast<std::size_t>(peer)];
    const auto &peer_tags = tags_by_owner[static_cast<std::size_t>(peer)];
    const auto &peer_ghosts = ghosts_by_owner[static_cast<std::size_t>(peer)];
    for (std::size_t i = 0; i < peer_tags.size(); ++i) {
      request_tags[static_cast<std::size_t>(begin) + i] = peer_tags[i];
      ghost_indices[static_cast<std::size_t>(begin) + i] = peer_ghosts[i];
    }
  }
  std::vector<long long> published_tags(static_cast<std::size_t>(total_publish));
  mpi_require(MPI_Alltoallv(
                  request_tags.data(), plan.ghost_counts.data(),
                  plan.ghost_displacements.data(), MPI_LONG_LONG,
                  published_tags.data(), plan.publish_counts.data(),
                  plan.publish_displacements.data(), MPI_LONG_LONG, world),
              "MPI_Alltoallv ghost tag requests");
  std::vector<std::size_t> publish_indices(
      static_cast<std::size_t>(total_publish));
  for (std::size_t i = 0; i < publish_indices.size(); ++i) {
    const auto found = ownership.local_by_tag.find(
        static_cast<std::int64_t>(published_tags[i]));
    if (found == ownership.local_by_tag.end())
      throw std::runtime_error(std::string(label) +
                               " publish request is not locally owned");
    publish_indices[i] = found->second;
  }
  plan.publish = device_indices(publish_indices, "so3lr_mpi_publish_nodes");
  plan.ghosts = device_indices(ghost_indices, "so3lr_mpi_ghost_nodes");
  plan.remote_or_image_nodes = ghost_indices.size();
  return plan;
}

std::vector<int> scaled(const std::vector<int> &values, std::size_t width) {
  std::vector<int> result(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    const auto product = static_cast<long long>(values[i]) *
                         static_cast<long long>(width);
    if (product > INT_MAX) throw std::runtime_error("MPI payload is too large");
    result[i] = static_cast<int>(product);
  }
  return result;
}

void device_alltoallv(const DoubleView &send, const DoubleView &receive,
                      const std::vector<int> &send_counts_items,
                      const std::vector<int> &send_displacements_items,
                      const std::vector<int> &receive_counts_items,
                      const std::vector<int> &receive_displacements_items,
                      std::size_t width, MPI_Comm world,
                      const char *operation) {
  const auto send_counts = scaled(send_counts_items, width);
  const auto send_displacements = scaled(send_displacements_items, width);
  const auto receive_counts = scaled(receive_counts_items, width);
  const auto receive_displacements =
      scaled(receive_displacements_items, width);
  Kokkos::fence();
  mpi_require(MPI_Alltoallv(send.data(), send_counts.data(),
                            send_displacements.data(), MPI_DOUBLE,
                            receive.data(), receive_counts.data(),
                            receive_displacements.data(), MPI_DOUBLE, world),
              operation);
  Kokkos::fence();
}

// ---------------------------------------------------------------- dev_17
// FP32 halo payloads. Same row layout and kernels as KokkosNodeFeatureExchange
// (invariant channels, then equivariant), with float instead of double rows.
std::pair<FloatView, FloatView> dev17_float_payload(
    ExchangePayloadArena &arena, std::size_t send_values,
    std::size_t receive_values) {
  const bool grow_send =
      arena.send_f_capacity == 0 || send_values > arena.send_f_capacity;
  const bool grow_receive =
      arena.receive_f_capacity == 0 || receive_values > arena.receive_f_capacity;
  if (grow_send || grow_receive) Kokkos::fence();
  if (grow_send) {
    arena.send_f_capacity = payload_capacity(arena.send_f_capacity, send_values);
    arena.send_f = FloatView("so3lr_dev17_halo_send", arena.send_f_capacity);
    ++arena.growths;
  }
  if (grow_receive) {
    arena.receive_f_capacity =
        payload_capacity(arena.receive_f_capacity, receive_values);
    arena.receive_f = FloatView("so3lr_dev17_halo_receive", arena.receive_f_capacity);
    ++arena.growths;
  }
  FloatView send = Kokkos::subview(
      arena.send_f, std::pair<std::size_t, std::size_t>{0, send_values});
  FloatView receive = Kokkos::subview(
      arena.receive_f, std::pair<std::size_t, std::size_t>{0, receive_values});
  return {send, receive};
}

std::size_t dev17_nodes(const FloatView &invariant, const FloatView &equivariant,
                        std::size_t fi, std::size_t fe, const IndexView &rows,
                        const FloatView &packed, const char *operation) {
  if (fi == 0 || fe == 0 || invariant.extent(0) % fi != 0 ||
      equivariant.extent(0) % fe != 0 ||
      invariant.extent(0) / fi != equivariant.extent(0) / fe)
    throw std::runtime_error(std::string(operation) + ": feature shape mismatch");
  if (packed.extent(0) != rows.extent(0) * (fi + fe))
    throw std::runtime_error(std::string(operation) + ": packed buffer size mismatch");
  return invariant.extent(0) / fi;
}

void dev17_pack(const FloatView &invariant, const FloatView &equivariant,
                std::size_t fi, std::size_t fe, const IndexView &rows,
                const FloatView &packed) {
  const std::size_t nodes =
      dev17_nodes(invariant, equivariant, fi, fe, rows, packed, "SO3LR dev17 pack");
  const std::size_t width = fi + fe;
  Kokkos::parallel_for(
      "so3lr_dev17_pack_halo", Kokkos::RangePolicy<>(0, packed.extent(0)),
      KOKKOS_LAMBDA(const std::size_t linear) {
        const std::size_t item = linear / width;
        const std::size_t channel = linear % width;
        const std::size_t node = rows(item);
        if (node >= nodes) return;
        packed(linear) = channel < fi ? invariant(node * fi + channel)
                                      : equivariant(node * fe + channel - fi);
      });
}

void dev17_unpack_overwrite(const FloatView &packed, const IndexView &rows,
                            const FloatView &invariant, const FloatView &equivariant,
                            std::size_t fi, std::size_t fe) {
  const std::size_t nodes =
      dev17_nodes(invariant, equivariant, fi, fe, rows, packed, "SO3LR dev17 overwrite");
  const std::size_t width = fi + fe;
  Kokkos::parallel_for(
      "so3lr_dev17_unpack_halo", Kokkos::RangePolicy<>(0, packed.extent(0)),
      KOKKOS_LAMBDA(const std::size_t linear) {
        const std::size_t item = linear / width;
        const std::size_t channel = linear % width;
        const std::size_t node = rows(item);
        if (node >= nodes) return;
        if (channel < fi)
          invariant(node * fi + channel) = packed(linear);
        else
          equivariant(node * fe + channel - fi) = packed(linear);
      });
}

void dev17_unpack_accumulate(const FloatView &packed, const IndexView &rows,
                             const FloatView &invariant, const FloatView &equivariant,
                             std::size_t fi, std::size_t fe) {
  const std::size_t nodes =
      dev17_nodes(invariant, equivariant, fi, fe, rows, packed, "SO3LR dev17 accumulate");
  const std::size_t width = fi + fe;
  Kokkos::parallel_for(
      "so3lr_dev17_accumulate_halo", Kokkos::RangePolicy<>(0, packed.extent(0)),
      KOKKOS_LAMBDA(const std::size_t linear) {
        const std::size_t item = linear / width;
        const std::size_t channel = linear % width;
        const std::size_t node = rows(item);
        if (node >= nodes) return;
        if (channel < fi)
          Kokkos::atomic_add(&invariant(node * fi + channel), packed(linear));
        else
          Kokkos::atomic_add(&equivariant(node * fe + channel - fi), packed(linear));
      });
}

void dev17_alltoallv(const FloatView &send, const FloatView &receive,
                     const std::vector<int> &send_counts_items,
                     const std::vector<int> &send_displacements_items,
                     const std::vector<int> &receive_counts_items,
                     const std::vector<int> &receive_displacements_items,
                     std::size_t width, MPI_Comm world, const char *operation) {
  const auto send_counts = scaled(send_counts_items, width);
  const auto send_displacements = scaled(send_displacements_items, width);
  const auto receive_counts = scaled(receive_counts_items, width);
  const auto receive_displacements = scaled(receive_displacements_items, width);
  Kokkos::fence();
  mpi_require(MPI_Alltoallv(send.data(), send_counts.data(), send_displacements.data(),
                            MPI_FLOAT, receive.data(), receive_counts.data(),
                            receive_displacements.data(), MPI_FLOAT, world),
              operation);
  Kokkos::fence();
}

// Check mode: the FP32 payload must equal the dev_15 FP64 payload converted
// back to float, bit for bit (NaN matches NaN).
void dev17_compare(const FloatView &received, const DoubleView &reference,
                   const char *operation, MPI_Comm world) {
  if (received.extent(0) != reference.extent(0))
    throw std::runtime_error("SO3LR_STAGE6_DEV17 check: payload sizes differ");
  std::size_t mismatches = 0;
  Kokkos::parallel_reduce(
      "so3lr_dev17_halo_check", Kokkos::RangePolicy<>(0, received.extent(0)),
      KOKKOS_LAMBDA(const std::size_t i, std::size_t &bad) {
        const float a = received(i);
        const float b = static_cast<float>(reference(i));
        const bool both_nan = (a != a) && (b != b);
        if (!both_nan && !(a == b && std::signbit(a) == std::signbit(b))) ++bad;
      },
      mismatches);
  int rank = 0;
  MPI_Comm_rank(world, &rank);
  std::fprintf(stdout, "SO3LR_STAGE6_DEV17_HALO_CHECK rank=%d op=%s values=%zu mismatches=%zu\n",
               rank, operation, received.extent(0), mismatches);
  std::fflush(stdout);
}

void exchange_features_forward(
    const ExchangePlan &plan, const so3lr::ArchDims &dims,
    const FloatView &invariant, const FloatView &equivariant,
    MPI_Comm world, ExchangePayloadArena &arena) {
  const so3lr::stage6_fp32::KokkosNodeFeatureExchange exchange(dims.invariant_width,
                                                  dims.equivariant_width);
  const std::size_t width = exchange.row_width();
  if (dev17_halo_fp32()) {
    const std::size_t fi = dims.invariant_width, fe = dims.equivariant_width;
    auto [send_f, receive_f] = dev17_float_payload(
        arena, plan.publish.extent(0) * width, plan.ghosts.extent(0) * width);
    dev17_pack(invariant, equivariant, fi, fe, plan.publish, send_f);
    dev17_alltoallv(send_f, receive_f, plan.publish_counts,
                    plan.publish_displacements, plan.ghost_counts,
                    plan.ghost_displacements, width, world,
                    "MPI_Alltoallv dev17 owner-to-ghost features");
    if (dev17_check()) {
      auto [send_d, receive_d] = acquire_payload_views(
          arena, plan.publish.extent(0) * width, plan.ghosts.extent(0) * width);
      exchange.pack_device(invariant, equivariant, plan.publish, send_d);
      device_alltoallv(send_d, receive_d, plan.publish_counts,
                       plan.publish_displacements, plan.ghost_counts,
                       plan.ghost_displacements, width, world,
                       "MPI_Alltoallv owner-to-ghost features");
      dev17_compare(receive_f, receive_d, "features", world);
    }
    dev17_unpack_overwrite(receive_f, plan.ghosts, invariant, equivariant, fi, fe);
    return;
  }
  auto [send, receive] = acquire_payload_views(
      arena, plan.publish.extent(0) * width,
      plan.ghosts.extent(0) * width);
  exchange.pack_device(invariant, equivariant, plan.publish, send);
  device_alltoallv(send, receive, plan.publish_counts,
                   plan.publish_displacements, plan.ghost_counts,
                   plan.ghost_displacements, width, world,
                   "MPI_Alltoallv owner-to-ghost features");
  exchange.unpack_overwrite_device(receive, plan.ghosts, invariant,
                                   equivariant);
}

void exchange_adjoints_reverse(
    const ExchangePlan &plan, const so3lr::stage6_fp32::KokkosLocalEnergyReverse &reverse,
    const FloatView &grad_inv, const FloatView &grad_ev, MPI_Comm world,
    ExchangePayloadArena &arena) {
  const so3lr::stage6_fp32::KokkosNodeFeatureExchange exchange(
      reverse.dims().invariant_width, reverse.dims().equivariant_width);
  const std::size_t width = exchange.row_width();
  if (dev17_halo_fp32()) {
    const std::size_t fi = reverse.dims().invariant_width;
    const std::size_t fe = reverse.dims().equivariant_width;
    auto [send_f, receive_f] = dev17_float_payload(
        arena, plan.ghosts.extent(0) * width, plan.publish.extent(0) * width);
    dev17_pack(grad_inv, grad_ev, fi, fe, plan.ghosts, send_f);
    dev17_alltoallv(send_f, receive_f, plan.ghost_counts,
                    plan.ghost_displacements, plan.publish_counts,
                    plan.publish_displacements, width, world,
                    "MPI_Alltoallv dev17 ghost-to-owner adjoints");
    if (dev17_check()) {
      auto [send_d, receive_d] = acquire_payload_views(
          arena, plan.ghosts.extent(0) * width, plan.publish.extent(0) * width);
      exchange.pack_device(grad_inv, grad_ev, plan.ghosts, send_d);
      device_alltoallv(send_d, receive_d, plan.ghost_counts,
                       plan.ghost_displacements, plan.publish_counts,
                       plan.publish_displacements, width, world,
                       "MPI_Alltoallv ghost-to-owner adjoints");
      dev17_compare(receive_f, receive_d, "adjoints", world);
    }
    reverse.zero_selected_adjoint_device(plan.ghosts, grad_inv, grad_ev);
    dev17_unpack_accumulate(receive_f, plan.publish, grad_inv, grad_ev, fi, fe);
    return;
  }
  auto [send, receive] = acquire_payload_views(
      arena, plan.ghosts.extent(0) * width,
      plan.publish.extent(0) * width);
  exchange.pack_device(grad_inv, grad_ev, plan.ghosts, send);
  device_alltoallv(send, receive, plan.ghost_counts,
                   plan.ghost_displacements, plan.publish_counts,
                   plan.publish_displacements, width, world,
                   "MPI_Alltoallv ghost-to-owner adjoints");
  reverse.zero_selected_adjoint_device(plan.ghosts, grad_inv, grad_ev);
  exchange.unpack_accumulate_device(receive, plan.publish, grad_inv, grad_ev);
}

void copy_first_rows2(const DoubleView &source_a, const DoubleView &source_b,
                      const DoubleView &target_a, const DoubleView &target_b,
                      std::size_t rows) {
  Kokkos::parallel_for(
      "so3lr_mpi_copy_owned_lr_outputs", Kokkos::RangePolicy<>(0, rows),
      KOKKOS_LAMBDA(const std::size_t row) {
        target_a(row) = source_a(row);
        target_b(row) = source_b(row);
      });
}

void exchange_lr_outputs_forward(
    const ExchangePlan &plan, const DoubleView &source_charges,
    const DoubleView &source_hirshfeld, const DoubleView &target_charges,
    const DoubleView &target_hirshfeld, MPI_Comm world,
    ExchangePayloadArena &arena) {
  constexpr std::size_t width = 2;
  auto [send, receive] = acquire_payload_views(
      arena, plan.publish.extent(0) * width,
      plan.ghosts.extent(0) * width);
  const so3lr::KokkosPhysicalLongRangeExchange exchange;
  exchange.pack_charge_hirshfeld_device(source_charges, source_hirshfeld,
                                        plan.publish, send);
  device_alltoallv(send, receive, plan.publish_counts,
                   plan.publish_displacements, plan.ghost_counts,
                   plan.ghost_displacements, width, world,
                   "MPI_Alltoallv LR charge/Hirshfeld halo");
  exchange.unpack_charge_hirshfeld_overwrite_device(
      receive, plan.ghosts, target_charges, target_hirshfeld);
}

// One scalar per atom, owner -> ghost copies (overwrite). Used for the SO3LR
// C6 ratio (models with a C6 head), which rides alongside the (q, h) halo when the model has a C6
// head; v1 models never call it.
void exchange_scalar_forward(const ExchangePlan &plan, const DoubleView &source,
                             const DoubleView &target, MPI_Comm world,
                             ExchangePayloadArena &arena, const char *label) {
  auto [send, receive] = acquire_payload_views(
      arena, plan.publish.extent(0), plan.ghosts.extent(0));
  const auto publish = plan.publish;
  const auto ghosts = plan.ghosts;
  Kokkos::parallel_for(
      "so3lr_mpi_pack_scalar", Kokkos::RangePolicy<>(0, publish.extent(0)),
      KOKKOS_LAMBDA(const std::size_t i) { send(i) = source(publish(i)); });
  device_alltoallv(send, receive, plan.publish_counts,
                   plan.publish_displacements, plan.ghost_counts,
                   plan.ghost_displacements, 1, world, label);
  Kokkos::parallel_for(
      "so3lr_mpi_unpack_scalar", Kokkos::RangePolicy<>(0, ghosts.extent(0)),
      KOKKOS_LAMBDA(const std::size_t i) { target(ghosts(i)) = receive(i); });
}

// One scalar per atom, ghost copies -> owner (accumulate). The ghost entries
// of `source` are zeroed once packed, matching exchange_lr_reverse_fields.
void exchange_scalar_reverse(const ExchangePlan &plan, const DoubleView &source,
                             const DoubleView &target, MPI_Comm world,
                             ExchangePayloadArena &arena, const char *label) {
  auto [send, receive] = acquire_payload_views(
      arena, plan.ghosts.extent(0), plan.publish.extent(0));
  const auto publish = plan.publish;
  const auto ghosts = plan.ghosts;
  Kokkos::parallel_for(
      "so3lr_mpi_pack_scalar_reverse", Kokkos::RangePolicy<>(0, ghosts.extent(0)),
      KOKKOS_LAMBDA(const std::size_t i) {
        send(i) = source(ghosts(i));
        source(ghosts(i)) = 0.0;
      });
  device_alltoallv(send, receive, plan.ghost_counts, plan.ghost_displacements,
                   plan.publish_counts, plan.publish_displacements, 1, world,
                   label);
  Kokkos::parallel_for(
      "so3lr_mpi_unpack_scalar_reverse",
      Kokkos::RangePolicy<>(0, publish.extent(0)),
      KOKKOS_LAMBDA(const std::size_t i) {
        Kokkos::atomic_add(&target(publish(i)), receive(i));
      });
}

void copy_lr_owned_reverse_fields(
    const so3lr::PhysicalLongRangeWorkspace &lr_workspace,
    const DoubleView &energy, const DoubleView &charge,
    const DoubleView &hirshfeld, std::size_t nlocal) {
  const auto lr_energy = lr_workspace.atomic_energy;
  const auto lr_charge = lr_workspace.charge_gradient;
  const auto lr_hirshfeld = lr_workspace.hirshfeld_gradient;
  Kokkos::parallel_for(
      "so3lr_mpi_copy_owned_lr_reverse_fields",
      Kokkos::RangePolicy<>(0, nlocal),
      KOKKOS_LAMBDA(const std::size_t node) {
        energy(node) += lr_energy(node);
        charge(node) += lr_charge(node);
        hirshfeld(node) += lr_hirshfeld(node);
      });
}

void exchange_lr_reverse_fields(
    const ExchangePlan &plan,
    const so3lr::PhysicalLongRangeWorkspace &lr_workspace,
    const DoubleView &energy, const DoubleView &charge,
    const DoubleView &hirshfeld, MPI_Comm world,
    ExchangePayloadArena &arena) {
  constexpr std::size_t width = 3;
  auto [send, receive] = acquire_payload_views(
      arena, plan.ghosts.extent(0) * width,
      plan.publish.extent(0) * width);
  const so3lr::KokkosPhysicalLongRangeExchange exchange;
  exchange.pack_reverse_fields_device(lr_workspace, plan.ghosts, send);
  device_alltoallv(send, receive, plan.ghost_counts,
                   plan.ghost_displacements, plan.publish_counts,
                   plan.publish_displacements, width, world,
                   "MPI_Alltoallv LR reverse fields");
  exchange.zero_reverse_fields_device(lr_workspace, plan.ghosts);
  exchange.unpack_reverse_fields_accumulate_device(
      receive, plan.publish, energy, charge, hirshfeld);
}

void pack_vectors(const DoubleView &vectors, const IndexView &selected,
                  const DoubleView &packed) {
  if (packed.extent(0) != selected.extent(0) * 3)
    throw std::runtime_error("SO3LR vector pack shape mismatch");
  Kokkos::parallel_for(
      "so3lr_mpi_pack_vectors", Kokkos::RangePolicy<>(0, packed.extent(0)),
      KOKKOS_LAMBDA(const std::size_t flat) {
        const std::size_t item = flat / 3;
        const std::size_t component = flat % 3;
        packed(flat) = vectors(selected(item) * 3 + component);
      });
}

void unpack_vectors_accumulate(const DoubleView &packed,
                               const IndexView &selected,
                               const DoubleView &vectors) {
  if (packed.extent(0) != selected.extent(0) * 3)
    throw std::runtime_error("SO3LR vector unpack shape mismatch");
  Kokkos::parallel_for(
      "so3lr_mpi_accumulate_vectors",
      Kokkos::RangePolicy<>(0, packed.extent(0)),
      KOKKOS_LAMBDA(const std::size_t flat) {
        const std::size_t item = flat / 3;
        const std::size_t component = flat % 3;
        Kokkos::atomic_add(&vectors(selected(item) * 3 + component),
                           packed(flat));
      });
}

void copy_lr_owned_forces(
    const so3lr::PhysicalLongRangeWorkspace &lr_workspace,
    const DoubleView &target, std::size_t nlocal) {
  const auto source = lr_workspace.atomic_forces;
  Kokkos::parallel_for(
      "so3lr_mpi_copy_owned_lr_forces",
      Kokkos::RangePolicy<>(0, nlocal * 3),
      KOKKOS_LAMBDA(const std::size_t flat) { target(flat) += source(flat); });
}

void exchange_lr_forces_reverse(
    const ExchangePlan &plan,
    const so3lr::PhysicalLongRangeWorkspace &lr_workspace,
    const DoubleView &target, MPI_Comm world,
    ExchangePayloadArena &arena) {
  constexpr std::size_t width = 3;
  auto [send, receive] = acquire_payload_views(
      arena, plan.ghosts.extent(0) * width,
      plan.publish.extent(0) * width);
  pack_vectors(lr_workspace.atomic_forces, plan.ghosts, send);
  device_alltoallv(send, receive, plan.ghost_counts,
                   plan.ghost_displacements, plan.publish_counts,
                   plan.publish_displacements, width, world,
                   "MPI_Alltoallv LR direct forces");
  unpack_vectors_accumulate(receive, plan.publish, target);
}

void exchange_sr_forces_reverse(
    const ExchangePlan &plan,
    const so3lr::stage6_fp32::KokkosLocalCartesianForces &force_model,
    const so3lr::stage6_fp32::LocalCartesianForcesWorkspace &workspace,
    MPI_Comm world, ExchangePayloadArena &arena) {
  constexpr std::size_t width = 3;
  auto [send, receive] = acquire_payload_views(
      arena, plan.ghosts.extent(0) * width,
      plan.publish.extent(0) * width);
  force_model.pack_selected_forces_device(plan.ghosts, send, workspace);
  device_alltoallv(send, receive, plan.ghost_counts,
                   plan.ghost_displacements, plan.publish_counts,
                   plan.publish_displacements, width, world,
                   "MPI_Alltoallv SR implicit forces");
  force_model.zero_selected_forces_device(plan.ghosts, workspace);
  force_model.accumulate_packed_forces_device(receive, plan.publish,
                                              workspace);
}

double sum_prefix(const DoubleView &values, std::size_t count,
                  const char *label) {
  if (values.extent(0) < count)
    throw std::runtime_error("SO3LR prefix reduction shape mismatch");
  double result = 0.0;
  Kokkos::parallel_reduce(
      label, Kokkos::RangePolicy<>(0, count),
      KOKKOS_LAMBDA(const std::size_t i, double &sum) { sum += values(i); },
      result);
  return result;
}

struct VirialReductionValue {
  double component[6];
};

struct VirialReduction {
  using value_type = VirialReductionValue;
  DoubleView vectors;
  DoubleView gradients;

  KOKKOS_INLINE_FUNCTION void init(value_type &value) const {
    for (int i = 0; i < 6; ++i) value.component[i] = 0.0;
  }
  KOKKOS_INLINE_FUNCTION void join(value_type &destination,
                                   const value_type &source) const {
    for (int i = 0; i < 6; ++i)
      destination.component[i] += source.component[i];
  }
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t edge,
                                         value_type &value) const {
    const double dx = vectors(edge * 3);
    const double dy = vectors(edge * 3 + 1);
    const double dz = vectors(edge * 3 + 2);
    const double gx = gradients(edge * 3);
    const double gy = gradients(edge * 3 + 1);
    const double gz = gradients(edge * 3 + 2);
    value.component[0] -= dx * gx;
    value.component[1] -= dy * gy;
    value.component[2] -= dz * gz;
    value.component[3] -= 0.5 * (dx * gy + dy * gx);
    value.component[4] -= 0.5 * (dx * gz + dz * gx);
    value.component[5] -= 0.5 * (dy * gz + dz * gy);
  }
};

std::array<double, 6> local_virial(const DoubleView &vectors,
                                   const DoubleView &gradients,
                                   const char *label) {
  if (vectors.extent(0) != gradients.extent(0) ||
      vectors.extent(0) % 3 != 0)
    throw std::runtime_error("SO3LR virial shape mismatch");
  VirialReductionValue reduced{};
  Kokkos::parallel_reduce(label,
                          Kokkos::RangePolicy<>(0, vectors.extent(0) / 3),
                          VirialReduction{vectors, gradients}, reduced);
  return {reduced.component[0], reduced.component[1], reduced.component[2],
          reduced.component[3], reduced.component[4], reduced.component[5]};
}

}  // namespace

namespace so3lr_pme_fp32_pair_detail {

struct PersistentCache {
  so3lr_pme::candidate_keys::CandidateCache pme_global_candidates;
  so3lr_pme::workspace::Workspace pme_workspace;
  // SO3LR_STAGE6_DEV12_DISTRIBUTED_PME state.
  DoubleView dev12_reference_c6;
  DoubleView dev12_send;
  DoubleView dev12_frame;
  std::unique_ptr<so3lr::PhysicalLongRangeWorkspace> dev12_check_ws;
  // SO3LR_STAGE6_DEV13_FRAME state: owned-row layout of this call and the
  // pinned host buffers of the early position gather.
  struct Dev13Frame {
    std::vector<int> rows;
    std::size_t global_atoms = 0, first = 0;
    Dev13Pinned positions, send, charges;
    DoubleView dev17_send;     // device-side charge pack (dev_17)
    Dev13Pinned dev17_check;   // dev_15 kernel output in check mode
    MPI_Request request = MPI_REQUEST_NULL;
    bool pending = false;
    double post_ms = 0.0;
  } dev13_frame;
  Dev19Scratch dev19;  // device topology scratch (dev_19)
  so3lr_pme::candidates::PairCandidateCache pme_candidate_cache;
  bool topology_valid = false;
  std::size_t topology_nlocal = 0;
  std::size_t topology_source_rows = 0;
  so3lr::LammpsNativeGraphs candidate_graphs;
  so3lr::LammpsNativeGraphs active_graphs;
  DeviceCandidateGraph device_sr_candidate;
  DeviceCandidateGraph device_lr_candidate;
  DoubleView device_atom_positions;

  bool plan_valid = false;
  std::size_t plan_nlocal = 0;
  std::size_t global_nodes = 0;
  std::vector<std::int64_t> sr_tags;
  std::vector<std::int64_t> lr_tags;
  std::vector<std::int64_t> sr_atomic_numbers;
  std::vector<std::int64_t> lr_atomic_numbers;
  ExchangePlan sr_plan;
  ExchangePlan lr_plan;
  ExchangePayloadArena payload_arena;
  so3lr::atomic_virial::Workspace thermal_dev1_virial;

  bool workspace_valid = false;
  std::size_t nlocal_capacity = 0;
  std::size_t sr_node_capacity = 0;
  std::size_t sr_edge_capacity = 0;
  std::size_t lr_node_capacity = 0;
  std::size_t lr_pair_capacity = 0;
  Int64View sr_z;
  DoubleView sr_vectors;
  IndexView sr_senders;
  IndexView sr_receivers;
  HostInt64View host_sr_z;
  HostDoubleView host_sr_vectors;
  HostIndexView host_sr_senders;
  HostIndexView host_sr_receivers;
  Int64View lr_z;
  DoubleView lr_vectors;
  IndexView lr_senders;
  IndexView lr_receivers;
  HostInt64View host_lr_z;
  HostDoubleView host_lr_vectors;
  HostIndexView host_lr_senders;
  HostIndexView host_lr_receivers;
  IndexView owned_mask;
  DoubleView energy_seeds;
  DoubleView charge_seeds;
  DoubleView hirshfeld_seeds;
  DoubleView c6_seeds;
  DoubleView physical_energy;
  DoubleView direct_lr_forces;
  DoubleView lr_charges;
  DoubleView lr_hirshfeld;
  DoubleView lr_c6;
  DoubleView owned_energy;
  DoubleView owned_forces;
  std::unique_ptr<so3lr::stage6_fp32::LocalCartesianForcesWorkspace> sr_workspace;
  std::unique_ptr<so3lr::PhysicalZblWorkspace> zbl_workspace;
  std::unique_ptr<so3lr::PhysicalLongRangeWorkspace> lr_workspace;
};

}  // namespace so3lr_pme_fp32_pair_detail

PairSO3LRNativePMEFP32::PairSO3LRNativePMEFP32(LAMMPS *lmp) : Pair(lmp) {
  manybody_flag = 1;
  one_coeff = 1;
  restartinfo = 0;
  single_enable = 0;
  no_virial_fdotr_compute = 1;
  if (!Kokkos::is_initialized()) {
    Kokkos::initialize();
    initialized_kokkos_here_ = true;
  }
}

PairSO3LRNativePMEFP32::~PairSO3LRNativePMEFP32() {
  if (dev14_memory_samples_ != 0) {
    std::fprintf(stdout,
                 "SO3LR_STAGE6_DEV14_GPU_MEMORY rank=%d peak_used_MiB=%.1f total_MiB=%.1f samples=%zu\n",
                 dev14_rank_, dev14_peak_used_mib_, dev14_total_mib_, dev14_memory_samples_);
    std::fflush(stdout);
  }
  persistent_.reset();
  long_range_model_.reset();
  force_model_.reset();
  model_.reset();
  // Every Kokkos allocation this style owns must be released before it
  // finalizes the runtime it started; members destroyed after this body would
  // be freed after Kokkos::finalize() and abort the process.
  nlh_a_ = Kokkos::View<double *>();
  nlh_b_ = Kokkos::View<double *>();
  charge_spin_table_ = Kokkos::View<double *>();
  if (initialized_kokkos_here_ && Kokkos::is_initialized()) Kokkos::finalize();
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
  }
}

void PairSO3LRNativePMEFP32::allocate() {
  allocated = 1;
  const int n = atom->ntypes;
  memory->create(setflag, n + 1, n + 1, "so3lr/tauri:setflag");
  memory->create(cutsq, n + 1, n + 1, "so3lr/tauri:cutsq");
  for (int i = 1; i <= n; ++i)
    for (int j = i; j <= n; ++j) setflag[i][j] = 0;
}

void *PairSO3LRNativePMEFP32::extract(const char *key, int &dimension) {
  if (std::strcmp(key, "so3lr/thermal/v1") != 0) return nullptr;
  dimension = 0;
  thermal_requested_ = true;
  auto &s = thermal_snapshot_;
  s.model = model_.get();
  auto &p = s.parameters;
  p.mesh = pme_settings_.mesh;
  p.dispersion_mesh = pme_settings_.dispersion_grid();
  p.short_cutoff = short_range_cutoff_;
  p.long_cutoff = long_range_cutoff_;
  p.electro_smear = pme_settings_.electro_smearing;
  p.dispersion_smear = pme_settings_.dispersion_smearing;
  if (long_range_model_) {
    const auto &lr = long_range_model_->parameters();
    p.charge_width = lr.electrostatic_sigma;
    p.electro_cuton = lr.electrostatic_cuton;
    p.dispersion_cuton = lr.dispersion_cuton;
  }
  s.projected = pme_settings_.remove_net_force;
  return &s;
}

void PairSO3LRNativePMEFP32::settings(int narg, char **arg) {
  if (narg < 1)
    error->all(FLERR, "Expected pair_style so3lr/tauri MODEL [mesh NX NY NZ] [dispersion_mesh NX NY NZ] [smearing ELECTRO DISPERSION] [profile N] [remove_net_force yes|no]");
  model_path_ = arg[0];
  total_charge_ = 0.0;
  multiplicity_ = 1.0;
  try {
    pme_settings_ = so3lr_pme::parse_settings(narg - 1, arg + 1);
  } catch (const std::exception &exc) {
    error->all(FLERR, "Invalid SO3LR PME settings: {}", exc.what());
  }
  persistent_.reset();
  try {
    if (comm->me == 0) std::printf("SO3LR_STAGE6_RADIAL_TABLE=%d\n",
                                    so3lr::stage6_fp32::radial::enabled() ? 1 : 0);
    model_ = std::make_unique<so3lr::NativeModel>(
        so3lr::NativeModel::load(model_path_));
    short_range_cutoff_ =
        model_->architecture_number("short_range_cutoff_angstrom");
    long_range_cutoff_ =
        model_->architecture_number("long_range_cutoff_angstrom");
    if (!(short_range_cutoff_ > 0.0) ||
        !(long_range_cutoff_ >= short_range_cutoff_))
      throw std::runtime_error("invalid native model cutoffs");
    force_model_ =
        std::make_unique<so3lr::stage6_fp32::KokkosLocalCartesianForces>(*model_);
    long_range_model_ =
        std::make_unique<so3lr::KokkosPhysicalLongRangeModel>(*model_);
    charge_spin_ = so3lr::load_charge_spin_embedding(*model_);
    {
      auto repulsion = so3lr::load_so3lr_repulsion(*model_);
      zbl_parameters_ = repulsion.parameters;
      nlh_a_ = repulsion.nlh_a;
      nlh_b_ = repulsion.nlh_b;
    }
    if (!force_model_->distributed_cartesian_force_contract() ||
        !force_model_->receiver_owned_edge_contract())
      throw std::runtime_error("distributed SR force contract failed");
    if (std::abs(long_range_model_->parameters().cutoff -
                 long_range_cutoff_) > 1.0e-12)
      throw std::runtime_error("distributed LR cutoff contract failed");
  } catch (const std::exception &exc) {
    error->all(FLERR, "Cannot initialize MPI-native SO3LR model: {}",
               exc.what());
  }
}

void PairSO3LRNativePMEFP32::coeff(int narg, char **arg) {
  if (!allocated) allocate();
  if (narg != atom->ntypes + 2 || std::strcmp(arg[0], "*") != 0 ||
      std::strcmp(arg[1], "*") != 0)
    error->all(
        FLERR,
        "Pair coeff for so3lr/tauri must be '* * E1 ... Entypes' "
        "where each E is an element symbol or atomic number");
  type_to_atomic_number_.assign(static_cast<std::size_t>(atom->ntypes) + 1,
                                0);
  for (int type = 1; type <= atom->ntypes; ++type) {
    const int z = so3lr_lammps::atomic_number_from_token(arg[type + 1]);
    if (z == 0)
      error->all(FLERR,
                 "Unknown SO3LR element '{}'; use a symbol or atomic number "
                 "from H/1 through Es/99",
                 arg[type + 1]);
    type_to_atomic_number_[static_cast<std::size_t>(type)] = z;
  }
  for (int i = 1; i <= atom->ntypes; ++i)
    for (int j = i; j <= atom->ntypes; ++j) setflag[i][j] = 1;
}

double PairSO3LRNativePMEFP32::init_one(int i, int j) {
  if (!setflag[i][j])
    error->all(FLERR, "All so3lr/tauri coefficients are not set");

  // SO3LR_STAGE3_OPTIM_DEV6_SPLIT_NEIGHBOR_CONTRACT
  // The default full list belongs to the SR GNN.  The independently
  // requested LR half list below carries the larger model cutoff.  This is
  // a neighbor-list contract change only; compute() still evaluates the
  // unchanged SR and LR mathematical cutoffs stored in the model.
  return short_range_cutoff_;
}

void PairSO3LRNativePMEFP32::init_style() {
  if (total_charge_ != 0.0 || multiplicity_ != 1.0)
    error->all(FLERR, "SO3LR native PME requires neutral singlet");
  if (!domain->xperiodic || !domain->yperiodic || !domain->zperiodic || domain->triclinic)
    error->all(FLERR, "SO3LR native PME requires fully periodic orthorhombic cell");
  if (std::abs(domain->boxlo[0])+std::abs(domain->boxlo[1])+std::abs(domain->boxlo[2]) > 1.e-12)
    error->all(FLERR, "SO3LR native PME requires zero box origin");
  if (std::min({domain->xprd,domain->yprd,domain->zprd}) <= 2.*long_range_cutoff_)
    error->all(FLERR, "SO3LR native PME requires box lengths greater than twice LR cutoff");
  if (!force->newton_pair)
    error->all(FLERR, "Pair style so3lr/tauri requires newton pair on");
  if (!model_ || !force_model_ || !long_range_model_)
    error->all(FLERR,
               "Pair style so3lr/tauri model was not initialized");
  if (type_to_atomic_number_.size() !=
      static_cast<std::size_t>(atom->ntypes) + 1)
    error->all(FLERR,
               "Pair style so3lr/tauri coefficients are missing");
  setup_charge_spin();
  if (comm->me == 0)
    utils::logmesg(lmp, "SO3LR PME remove_net_force: {} (energy and strain virial unchanged)\n",
                   pme_settings_.remove_net_force ? "yes" : "no");

  auto *sr = neighbor->add_request(this, NeighConst::REQ_FULL);
  sr->set_id(0);
  sr->set_cutoff(short_range_cutoff_);
  auto *lr = neighbor->add_request(this);
  lr->set_id(1);
  lr->set_cutoff(long_range_cutoff_);
  // SO3LR_STAGE6_DEV19: the same two lists, built by LAMMPS on the GPU (Kokkos
  // device lists). The check mode also requests the host lists of dev_18.
  dev19_device_neighbor_ = dev19_device_neighbor_enabled() && lmp->kokkos != nullptr;
  if (dev19_device_neighbor_) {
    sr->set_kokkos_device(1);
    sr->set_kokkos_host(0);
    lr->set_kokkos_device(1);
    lr->set_kokkos_host(0);
    if (dev19_neighbor_check()) {
      auto *sr_host = neighbor->add_request(this, NeighConst::REQ_FULL);
      sr_host->set_id(2);
      sr_host->set_cutoff(short_range_cutoff_);
      auto *lr_host = neighbor->add_request(this);
      lr_host->set_id(3);
      lr_host->set_cutoff(long_range_cutoff_);
    }
  }
}

// The charge/spin embedding depends on the whole system's composition, so
// the element counts are reduced over all ranks once per run.
void PairSO3LRNativePMEFP32::setup_charge_spin() {
  so3lr::ElementCounts local{}, counts{};
  for (int i = 0; i < atom->nlocal; ++i) {
    const std::int64_t z =
        type_to_atomic_number_[static_cast<std::size_t>(atom->type[i])];
    if (z > 0 && z <= 118) ++local[static_cast<std::size_t>(z)];
  }
  MPI_Allreduce(local.data(), counts.data(), static_cast<int>(counts.size()),
                MPI_INT64_T, MPI_SUM, world);
  const std::string problem = so3lr::charge_multiplicity_problem(
      counts, total_charge_, multiplicity_);
  if (!problem.empty())
    error->all(FLERR, "Pair style so3lr/tauri: charge {} with "
               "multiplicity {}: {}", total_charge_, multiplicity_, problem);
  charge_spin_table_ = Kokkos::View<double *>();
  if (total_charge_ != 0.0 || multiplicity_ != 1.0) {
    std::vector<double> table;
    try {
      table = so3lr::charge_spin_offset_table(charge_spin_, counts,
                                              total_charge_, multiplicity_ - 1.0);
    } catch (const std::exception &exc) {
      error->all(FLERR, exc.what());
    }
    charge_spin_table_ =
        Kokkos::View<double *>("so3lr_mpi_charge_spin_table", table.size());
    auto host = Kokkos::create_mirror_view(charge_spin_table_);
    for (std::size_t i = 0; i < table.size(); ++i) host(i) = table[i];
    Kokkos::deep_copy(charge_spin_table_, host);
  }
  if (comm->me == 0) {
    utils::logmesg(lmp, "SO3LR: total charge {:g}, spin multiplicity {:g}\n",
                   total_charge_, multiplicity_);
    if (total_charge_ != 0.0 &&
        (domain->xperiodic || domain->yperiodic || domain->zperiodic))
      error->warning(FLERR, "SO3LR: net charge {:g} in a periodic cell. SO3LR's "
                     "long range is truncated real-space Coulomb, so the energy "
                     "is defined, but there is no neutralizing background",
                     total_charge_);
  }
}

void PairSO3LRNativePMEFP32::init_list(int which, NeighList *ptr) {
  if (which == 0)
    short_range_list_ = ptr;
  else if (which == 1)
    long_range_list_ = ptr;
  else if (which == 2)
    dev19_check_sr_list_ = ptr;
  else if (which == 3)
    dev19_check_lr_list_ = ptr;
  else
    error->all(FLERR, "Unexpected so3lr/tauri neighbor-list ID");
}

void PairSO3LRNativePMEFP32::compute(int eflag, int vflag) {
  // The reciprocal mesh currently uses an origin-zero frame. Enforce this
  // throughout MD, not just at run initialization (e.g. an NPT box update).
  if (domain->triclinic || !domain->xperiodic || !domain->yperiodic || !domain->zperiodic ||
      std::abs(domain->boxlo[0])+std::abs(domain->boxlo[1])+std::abs(domain->boxlo[2]) > 1.e-12)
    error->all(FLERR, "SO3LR PME needs an origin-zero orthorhombic periodic box throughout MD; use fix npt fixedpoint 0 0 0");
  ev_init(eflag, vflag);
  if (vflag_atom)
    error->all(
        FLERR,
        "so3lr/tauri does not provide per-atom virial/stress");
  if (short_range_list_ == nullptr || long_range_list_ == nullptr)
    error->all(FLERR, "SO3LR MPI neighbor lists were not initialized");

  try {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const std::size_t call_index = evaluation_count_ + 1;
    static const bool production_quiet = !environment_enabled("SO3LR_PME_VERBOSE");
    const bool phase_profile_requested = pme_settings_.profile_every != 0 ||
        environment_enabled("SO3_NATIVE_MPI_PROFILE");
    const std::size_t phase_profile_every = pme_settings_.profile_every != 0 ?
        pme_settings_.profile_every : environment_interval("SO3_NATIVE_MPI_PROFILE_EVERY");
    static const bool topology_profile_requested =
        environment_enabled("SO3_NATIVE_TOPOLOGY_PROFILE");
    const bool phase_profile = phase_profile_requested &&
        ((call_index - 1) % phase_profile_every == 0);
    so3lr::LammpsAtomSnapshot atoms;
    atoms.nlocal = static_cast<std::size_t>(atom->nlocal);
    const std::size_t source_rows =
        static_cast<std::size_t>(atom->nlocal + atom->nghost);
    atoms.tags.reserve(source_rows);
    atoms.types.reserve(source_rows);
    atoms.positions.reserve(source_rows * 3);
    for (std::size_t row = 0; row < source_rows; ++row) {
      atoms.tags.push_back(static_cast<std::int64_t>(atom->tag[row]));
      atoms.types.push_back(atom->type[row]);
      atoms.positions.push_back(atom->x[row][0]);
      atoms.positions.push_back(atom->x[row][1]);
      atoms.positions.push_back(atom->x[row][2]);
    }
    const auto atom_snapshot_done = Clock::now();
    const std::size_t nlocal = atoms.nlocal;
    if (!persistent_)
      persistent_ =
          std::make_unique<so3lr_pme_fp32_pair_detail::PersistentCache>();
    persistent_->pme_workspace.settings = pme_settings_;
    const int neighbor_ago = neighbor->ago;
    const bool local_topology_match =
        persistent_->topology_valid && neighbor_ago > 0 &&
        persistent_->topology_nlocal == nlocal &&
        persistent_->topology_source_rows == source_rows;
    int local_topology_hit = local_topology_match ? 1 : 0;
    int global_topology_hit = 0;
    mpi_require(MPI_Allreduce(&local_topology_hit, &global_topology_hit, 1,
                              MPI_INT, MPI_MIN, world),
                "MPI_Allreduce topology-cache state");
    const bool topology_cache_hit = global_topology_hit != 0;
    if (!topology_cache_hit) {
      // Snapshot the complete LAMMPS lists, then retain independent
      // skin-expanded candidate radii so SR does not inherit the LR halo.
      // Active interactions are re-filtered at the exact physical cutoffs
      // every call, so cutoff crossings remain safe until reneighboring.
      const double neighbor_skin = neighbor->skin;
      if (!(neighbor_skin >= 0.0) || !std::isfinite(neighbor_skin))
        throw std::runtime_error("SO3LR invalid LAMMPS neighbor skin");
      const double sr_candidate_cutoff =
          short_range_cutoff_ + neighbor_skin;
      const double lr_candidate_cutoff =
          long_range_cutoff_ + neighbor_skin;
      // dev_5 records the rare rebuild path separately from cached calls.
      // Profiling is opt-in; its fences do not affect normal production.
      const auto topology_rebuild_start = Clock::now();
      // SO3LR_STAGE6_DEV19: with device lists the host snapshots are taken only
      // for the check (from the separately requested host lists).
      const bool dev19_device = dev19_device_neighbor_;
      const bool dev19_check = dev19_device && dev19_check_sr_list_ != nullptr &&
                               dev19_check_lr_list_ != nullptr;
      std::size_t dev19_sr_entries = 0, dev19_lr_entries = 0;
      so3lr::LammpsNeighborSnapshot short_snapshot, long_snapshot;
      if (!dev19_device || dev19_check)
        short_snapshot = snapshot_neighbor_list(
            dev19_device ? dev19_check_sr_list_ : short_range_list_);
      const auto short_snapshot_done = Clock::now();
      if (!dev19_device || dev19_check)
        long_snapshot = snapshot_neighbor_list(
            dev19_device ? dev19_check_lr_list_ : long_range_list_);
      const auto long_snapshot_done = Clock::now();
      // SO3LR_STAGE3_OPTIM_DEV7_TOPOLOGY_ONLY_FASTPATH
      // Both snapshots are explicit LAMMPS skin-expanded requests.  Retain
      // endpoint topology only; exact physical vectors/cutoffs are refreshed
      // by device active-graph compaction below on every evaluation.
      auto compact_done = Clock::now();
      auto sr_upload_done = compact_done;
      auto lr_upload_done = compact_done;
      if (dev19_device) {
        if (force->newton_pair == 0)
          throw std::runtime_error("SO3LR native LR requires LAMMPS newton pair on");
        // The PME bridge (and the bridge check) reads the LR edges on the host.
        const bool bridge = !so3lr_pme::distributed::enabled() ||
                            so3lr_pme::distributed::check_enabled();
        so3lr::LammpsNativeGraphs device_graphs;
        dev19_sr_entries = dev19_device_candidate(
            short_range_list_, nlocal, source_rows, atoms, type_to_atomic_number_,
            false, dev19_check, persistent_->device_sr_candidate,
            device_graphs.short_range, persistent_->dev19, "so3lr_dev19_sr");
        dev19_lr_entries = dev19_device_candidate(
            long_range_list_, nlocal, source_rows, atoms, type_to_atomic_number_,
            true, bridge || dev19_check, persistent_->device_lr_candidate,
            device_graphs.long_range, persistent_->dev19, "so3lr_dev19_lr");
        compact_done = sr_upload_done = lr_upload_done = Clock::now();
        if (dev19_check)
          dev19_compare(so3lr::build_lammps_native_candidate_topologies(
                            atoms, short_snapshot, long_snapshot,
                            type_to_atomic_number_, force->newton_pair != 0),
                        device_graphs, comm->me, call_index, world);
        persistent_->candidate_graphs = std::move(device_graphs);
      } else {
        persistent_->candidate_graphs =
            so3lr::build_lammps_native_candidate_topologies(
                atoms, short_snapshot, long_snapshot,
                type_to_atomic_number_, force->newton_pair != 0);
        compact_done = Clock::now();
        // SO3LR_STAGE3_OPTIM_DEV8_PERSISTENT_DIRECT_CANDIDATE_UPLOAD
        upload_device_candidate_graph(
            persistent_->device_sr_candidate,
            persistent_->candidate_graphs.short_range,
            "so3lr_mpi_sr_candidate");
        sr_upload_done = Clock::now();
        upload_device_candidate_graph(
            persistent_->device_lr_candidate,
            persistent_->candidate_graphs.long_range,
            "so3lr_mpi_lr_candidate");
        lr_upload_done = Clock::now();
      }
      persistent_->device_atom_positions = DoubleView(
          "so3lr_mpi_atom_positions", atoms.positions.size());
      const auto allocation_done = Clock::now();
      persistent_->topology_nlocal = nlocal;
      persistent_->topology_source_rows = source_rows;
      persistent_->topology_valid = true;
      ++topology_cache_rebuilds_;
      if (topology_profile_requested) {
        // The unqualified host-to-device deep_copy operations above are
        // synchronous; do not add a diagnostic-only fence to the timed run.
        const auto profile_done = Clock::now();
        const auto elapsed_ms = [](auto begin, auto end) {
          return std::chrono::duration<double, std::milli>(end - begin).count();
        };
        std::fprintf(
            stdout,
            "SO3LR_TOPOLOGY_REBUILD_PROFILE rank=%d call=%zu step=%lld "
            "skin=%.9g sr_candidate_cutoff=%.9g lr_candidate_cutoff=%.9g "
            "sr_list_entries=%zu lr_list_entries=%zu "
            "sr_candidate_edges=%zu lr_candidate_pairs=%zu "
            "sr_snapshot_ms=%.9g lr_snapshot_ms=%.9g compact_ms=%.9g "
            "sr_upload_ms=%.9g lr_upload_ms=%.9g allocation_ms=%.9g "
            "total_ms=%.9g\n",
            comm->me, call_index, static_cast<long long>(update->ntimestep),
            neighbor_skin, sr_candidate_cutoff, lr_candidate_cutoff,
            dev19_device ? dev19_sr_entries : short_snapshot.neighbors.size(),
            dev19_device ? dev19_lr_entries : long_snapshot.neighbors.size(),
            persistent_->device_sr_candidate.edges,
            persistent_->device_lr_candidate.edges,
            elapsed_ms(topology_rebuild_start, short_snapshot_done),
            elapsed_ms(short_snapshot_done, long_snapshot_done),
            elapsed_ms(long_snapshot_done, compact_done),
            elapsed_ms(compact_done, sr_upload_done),
            elapsed_ms(sr_upload_done, lr_upload_done),
            elapsed_ms(lr_upload_done, allocation_done),
            elapsed_ms(topology_rebuild_start, profile_done));
        std::fflush(stdout);
      }
    } else {
      ++topology_cache_hits_;
    }
    const auto topology_done = Clock::now();
    // Node/tag ownership is identical for candidate and active graphs. Edge
    // vectors and exact-cutoff interaction lists are now refreshed on-device.
    const auto &graphs = persistent_->candidate_graphs;
    const bool local_plan_match =
        persistent_->plan_valid && persistent_->plan_nlocal == nlocal &&
        persistent_->sr_tags == graphs.short_range.tags &&
        persistent_->lr_tags == graphs.long_range.tags &&
        persistent_->sr_atomic_numbers == graphs.short_range.atomic_numbers &&
        persistent_->lr_atomic_numbers == graphs.long_range.atomic_numbers;
    int local_plan_hit = local_plan_match ? 1 : 0;
    int global_plan_hit = 0;
    mpi_require(MPI_Allreduce(&local_plan_hit, &global_plan_hit, 1, MPI_INT,
                              MPI_MIN, world),
                "MPI_Allreduce exchange-plan cache state");
    const bool plan_cache_hit = global_plan_hit != 0;
    if (!plan_cache_hit) {
      const auto ownership =
          gather_global_ownership(graphs.short_range, nlocal, world);
      persistent_->sr_plan = build_exchange_plan(
          graphs.short_range, nlocal, ownership, world, "SR");
      persistent_->lr_plan = build_exchange_plan(
          graphs.long_range, nlocal, ownership, world, "LR");
      persistent_->plan_nlocal = nlocal;
      persistent_->global_nodes = ownership.global_nodes;
      persistent_->sr_tags = graphs.short_range.tags;
      persistent_->lr_tags = graphs.long_range.tags;
      persistent_->sr_atomic_numbers = graphs.short_range.atomic_numbers;
      persistent_->lr_atomic_numbers = graphs.long_range.atomic_numbers;
      persistent_->plan_valid = true;
      ++plan_cache_rebuilds_;
    } else {
      ++plan_cache_hits_;
    }
    const auto &sr_plan = persistent_->sr_plan;
    const auto &lr_plan = persistent_->lr_plan;
    const std::size_t global_nodes = persistent_->global_nodes;
    const std::size_t payload_growths_before =
        persistent_->payload_arena.growths;
    if (graphs.long_range.nodes() < nlocal)
      throw std::runtime_error("LR graph changed owned prefix");
    for (std::size_t node = 0; node < nlocal; ++node) {
      if (graphs.short_range.atomic_numbers[node] !=
              graphs.long_range.atomic_numbers[node] ||
          graphs.short_range.tags[node] != graphs.long_range.tags[node])
        throw std::runtime_error("SR/LR owned-node order differs");
    }
    const auto graph_done = Clock::now();

    if (persistent_->device_atom_positions.extent(0) != atoms.positions.size())
      throw std::runtime_error("SO3LR cached device position shape changed");
    using UnmanagedHostPositions = Kokkos::View<
        const double *, Kokkos::HostSpace,
        Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const UnmanagedHostPositions host_positions(
        atoms.positions.data(), atoms.positions.size());
    Kokkos::deep_copy(persistent_->device_atom_positions, host_positions);
    // SO3LR_STAGE6_DEV13_FRAME: owned-row layout for the PME frame, and the
    // position allgather posted now so it completes while the SR model runs.
    const bool dev13_distributed = so3lr_pme::distributed::enabled();
    // dev_17: one rank needs no host-staged frame gather.
    const bool dev13_host_frame = dev13_distributed && so3lr_pme::distributed::host_frame() &&
                                  (comm->nprocs > 1 || !dev17_device_pack());
    if (dev13_distributed) {
      auto &dev13 = persistent_->dev13_frame;
      const auto post_start = Clock::now();
      if (dev13.pending)
        throw std::runtime_error("SO3LR_STAGE6_DEV13 previous position gather still pending");
      if (nlocal > static_cast<std::size_t>(INT_MAX) / 5)
        throw std::runtime_error("SO3LR_STAGE6_DEV13 owned row count exceeds MPI int");
      const int rank_count = comm->nprocs;
      const int owned_rows = static_cast<int>(nlocal);
      dev13.rows.assign(rank_count, 0);
      mpi_require(MPI_Allgather(&owned_rows, 1, MPI_INT, dev13.rows.data(), 1, MPI_INT, world),
                  "MPI_Allgather dev13 owned rows");
      dev13.global_atoms = 0;
      dev13.first = 0;
      for (int r = 0; r < rank_count; ++r) {
        if (dev13.rows[r] < 0) throw std::runtime_error("SO3LR_STAGE6_DEV13 negative row count");
        if (r == comm->me) dev13.first = dev13.global_atoms;
        if (5 * (dev13.global_atoms + static_cast<std::size_t>(dev13.rows[r])) >
            static_cast<std::size_t>(INT_MAX))
          throw std::runtime_error("SO3LR_STAGE6_DEV13 PME frame exceeds MPI int counts");
        dev13.global_atoms += static_cast<std::size_t>(dev13.rows[r]);
      }
      if (dev13_host_frame) {
        const std::size_t total = dev13.global_atoms;
        if (dev13.positions.extent(0) < 3 * total)
          dev13.positions = Dev13Pinned("so3lr_dev13_frame_positions", 3 * (total + total / 10 + 32));
        std::vector<int> counts(rank_count), displacements(rank_count);
        int offset = 0;
        for (int r = 0; r < rank_count; ++r) {
          counts[r] = 3 * dev13.rows[r];
          displacements[r] = offset;
          offset += counts[r];
        }
        // The owned prefix of the host snapshot stays alive for the whole call.
        mpi_require(MPI_Iallgatherv(atoms.positions.data(), counts[comm->me], MPI_DOUBLE,
                                    dev13.positions.data(), counts.data(), displacements.data(),
                                    MPI_DOUBLE, world, &dev13.request),
                    "MPI_Iallgatherv dev13 position frame");
        dev13.pending = true;
      }
      dev13.post_ms = std::chrono::duration<double, std::milli>(Clock::now() - post_start).count();
    }

    const std::size_t sr_nodes = graphs.short_range.nodes();
    const std::size_t sr_edges = count_active_device_edges(
        persistent_->device_sr_candidate,
        persistent_->device_atom_positions, short_range_cutoff_,
        "so3lr_mpi_count_active_sr");
    const std::size_t lr_nodes = graphs.long_range.nodes();
    const std::size_t lr_pairs = count_active_device_edges(
        persistent_->device_lr_candidate,
        persistent_->device_atom_positions, long_range_cutoff_,
        "so3lr_mpi_count_active_lr", true);
    const bool workspace_cache_hit =
        persistent_->workspace_valid &&
        nlocal <= persistent_->nlocal_capacity &&
        sr_nodes < persistent_->sr_node_capacity &&
        sr_edges <= persistent_->sr_edge_capacity &&
        lr_nodes < persistent_->lr_node_capacity &&
        lr_pairs <= persistent_->lr_pair_capacity;
    if (!workspace_cache_hit) {
      Kokkos::fence();
      persistent_->sr_workspace.reset();
      persistent_->zbl_workspace.reset();
      persistent_->lr_workspace.reset();
      persistent_->nlocal_capacity = retained_capacity(
          persistent_->nlocal_capacity, nlocal, 32);
      persistent_->sr_node_capacity = so3lr::workspace_policy::retained_sr_capacity(
          persistent_->sr_node_capacity, sr_nodes + 1, 64);
      persistent_->sr_edge_capacity = so3lr::workspace_policy::retained_sr_capacity(
          persistent_->sr_edge_capacity, sr_edges, 1024);
      persistent_->lr_node_capacity = retained_capacity(
          persistent_->lr_node_capacity, lr_nodes + 1, 64);
      persistent_->lr_pair_capacity = retained_capacity(
          persistent_->lr_pair_capacity,
          std::max<std::size_t>(lr_pairs, 1), 4096);
      const std::size_t sr_node_capacity = persistent_->sr_node_capacity;
      const std::size_t sr_edge_capacity = persistent_->sr_edge_capacity;
      const std::size_t lr_node_capacity = persistent_->lr_node_capacity;
      const std::size_t lr_pair_capacity = persistent_->lr_pair_capacity;
      const std::size_t nlocal_capacity = persistent_->nlocal_capacity;
      persistent_->sr_z = Int64View("so3lr_mpi_sr_z", sr_node_capacity);
      persistent_->sr_vectors =
          DoubleView("so3lr_mpi_sr_vectors", sr_edge_capacity * 3);
      persistent_->sr_senders =
          IndexView("so3lr_mpi_sr_senders", sr_edge_capacity);
      persistent_->sr_receivers =
          IndexView("so3lr_mpi_sr_receivers", sr_edge_capacity);
      persistent_->host_sr_z =
          HostInt64View("so3lr_mpi_host_sr_z", sr_node_capacity);
      persistent_->lr_z = Int64View("so3lr_mpi_lr_z", lr_node_capacity);
      persistent_->lr_vectors =
          DoubleView("so3lr_mpi_lr_vectors", lr_pair_capacity * 3);
      persistent_->lr_senders =
          IndexView("so3lr_mpi_lr_senders", lr_pair_capacity);
      persistent_->lr_receivers =
          IndexView("so3lr_mpi_lr_receivers", lr_pair_capacity);
      persistent_->host_lr_z =
          HostInt64View("so3lr_mpi_host_lr_z", lr_node_capacity);
      persistent_->owned_mask =
          IndexView("so3lr_mpi_owned_mask", sr_node_capacity);
      persistent_->energy_seeds =
          DoubleView("so3lr_mpi_energy_seeds", sr_node_capacity);
      persistent_->charge_seeds =
          DoubleView("so3lr_mpi_charge_seeds", sr_node_capacity);
      persistent_->hirshfeld_seeds =
          DoubleView("so3lr_mpi_hirshfeld_seeds", sr_node_capacity);
      persistent_->c6_seeds =
          DoubleView("so3lr_mpi_c6_seeds", sr_node_capacity);
      persistent_->physical_energy =
          DoubleView("so3lr_mpi_physical_energy", sr_node_capacity);
      persistent_->direct_lr_forces =
          DoubleView("so3lr_mpi_direct_lr_forces", sr_node_capacity * 3);
      persistent_->lr_charges =
          DoubleView("so3lr_mpi_lr_charges", lr_node_capacity);
      persistent_->lr_hirshfeld =
          DoubleView("so3lr_mpi_lr_hirshfeld", lr_node_capacity);
      persistent_->lr_c6 = DoubleView("so3lr_mpi_lr_c6", lr_node_capacity);
      persistent_->owned_energy =
          DoubleView("so3lr_mpi_owned_energy", nlocal_capacity);
      persistent_->owned_forces =
          DoubleView("so3lr_mpi_owned_forces", nlocal_capacity * 3);
    }
    auto &sr_z = persistent_->sr_z;
    auto &sr_vectors = persistent_->sr_vectors;
    auto &sr_senders = persistent_->sr_senders;
    auto &sr_receivers = persistent_->sr_receivers;
    auto &lr_z = persistent_->lr_z;
    auto &lr_vectors = persistent_->lr_vectors;
    auto &lr_senders = persistent_->lr_senders;
    auto &lr_receivers = persistent_->lr_receivers;
    auto &owned_mask = persistent_->owned_mask;
    auto &energy_seeds = persistent_->energy_seeds;
    auto &charge_seeds = persistent_->charge_seeds;
    auto &hirshfeld_seeds = persistent_->hirshfeld_seeds;
    auto &c6_seeds = persistent_->c6_seeds;
    auto &physical_energy = persistent_->physical_energy;
    auto &direct_lr_forces = persistent_->direct_lr_forces;
    auto &lr_charges = persistent_->lr_charges;
    auto &lr_hirshfeld = persistent_->lr_hirshfeld;
    auto &lr_c6 = persistent_->lr_c6;
    auto &owned_energy = persistent_->owned_energy;
    auto &owned_forces = persistent_->owned_forces;
    if (!topology_cache_hit || !workspace_cache_hit) {
      upload_padded_atomic_numbers(
          sr_z, persistent_->host_sr_z,
          graphs.short_range.atomic_numbers);
      upload_padded_atomic_numbers(
          lr_z, persistent_->host_lr_z,
          graphs.long_range.atomic_numbers);
    }
    compact_active_device_graph(
        persistent_->device_sr_candidate,
        persistent_->device_atom_positions, short_range_cutoff_, sr_edges,
        sr_nodes, sr_vectors, sr_senders, sr_receivers,
        "so3lr_mpi_sr");
    compact_active_device_graph(
        persistent_->device_lr_candidate,
        persistent_->device_atom_positions, long_range_cutoff_, lr_pairs,
        lr_nodes, lr_vectors, lr_senders, lr_receivers,
        "so3lr_mpi_lr");
    Kokkos::deep_copy(owned_mask, static_cast<std::size_t>(0));
    Kokkos::deep_copy(energy_seeds, 0.0);
    Kokkos::parallel_for(
        "so3lr_mpi_mark_owned", Kokkos::RangePolicy<>(0, nlocal),
        KOKKOS_LAMBDA(const std::size_t node) {
          owned_mask(node) = 1;
          energy_seeds(node) = 1.0;
        });
    Kokkos::deep_copy(charge_seeds, 0.0);
    Kokkos::deep_copy(hirshfeld_seeds, 0.0);
    Kokkos::deep_copy(c6_seeds, 0.0);
    Kokkos::deep_copy(physical_energy, 0.0);
    Kokkos::deep_copy(direct_lr_forces, 0.0);
    Kokkos::deep_copy(lr_charges, 0.0);
    Kokkos::deep_copy(lr_hirshfeld, 0.0);
    Kokkos::deep_copy(lr_c6, 0.0);
    const auto upload_done = Clock::now();
    if (!workspace_cache_hit) {
      persistent_->sr_workspace =
          std::make_unique<so3lr::stage6_fp32::LocalCartesianForcesWorkspace>(
              persistent_->sr_node_capacity,
              persistent_->sr_edge_capacity, model_->arch());
      persistent_->zbl_workspace =
          std::make_unique<so3lr::PhysicalZblWorkspace>(
              persistent_->nlocal_capacity,
              persistent_->sr_edge_capacity);
      persistent_->lr_workspace =
          std::make_unique<so3lr::PhysicalLongRangeWorkspace>(
              persistent_->lr_node_capacity,
              persistent_->lr_pair_capacity);
      persistent_->workspace_valid = true;
      ++workspace_cache_rebuilds_;
    } else {
      ++workspace_cache_hits_;
    }
    auto &sr_workspace = *persistent_->sr_workspace;
    auto zbl_workspace = *persistent_->zbl_workspace;
    auto zbl_owned_prefix = Kokkos::subview(
        zbl_workspace.atomic_energy,
        std::pair<std::size_t, std::size_t>{0, nlocal});
    zbl_workspace.atomic_energy = zbl_owned_prefix;
    auto &lr_workspace = *persistent_->lr_workspace;
    const auto workspace_done = Clock::now();

    const auto &reverse = force_model_->reverse();
    if (charge_spin_table_.extent(0) != 0)
      so3lr::stage6_fp32::fill_charge_spin_offset_device(
          sr_z, charge_spin_table_, reverse.dims().invariant_width,
          sr_workspace.reverse.embedding_offset);
    force_model_->launch_geometry_forward_device(sr_vectors, sr_workspace);
    so3lr::launch_so3lr_zbl_device(
        sr_z, nlocal, force_model_->distances(sr_workspace), sr_senders,
        sr_receivers, zbl_parameters_, zbl_workspace, nlh_a_, nlh_b_);

    // Interaction blocks, with the ghost rows of each block's output made
    // consistent before the next block reads them. No exchange follows the
    // last block: the output heads only read owned rows.
    const std::size_t layers = reverse.layers();
    for (std::size_t b = 0; b < layers; ++b) {
      reverse.launch_block_forward_device(
          b, sr_z, sr_workspace.sr_distances,
          sr_workspace.sr_sh, sr_senders, sr_receivers,
          sr_workspace.reverse);
      if (b + 1 < layers)
        exchange_features_forward(
            sr_plan, reverse.dims(),
            reverse.block_final_inv(sr_workspace.reverse, b),
            reverse.block_final_ev(sr_workspace.reverse, b), world,
            persistent_->payload_arena);
    }
    reverse.launch_output_heads_device(sr_z, sr_workspace.reverse);
    Kokkos::fence();

    const double local_raw_charge =
        sum_prefix(reverse.raw_charges(sr_workspace.reverse), nlocal,
                   "so3lr_mpi_raw_charge_sum");
    double global_raw_charge = 0.0;
    mpi_require(MPI_Allreduce(&local_raw_charge, &global_raw_charge, 1,
                              MPI_DOUBLE, MPI_SUM, world),
                "MPI_Allreduce raw charge");
    const double charge_correction =
        (total_charge_ - global_raw_charge) / static_cast<double>(global_nodes);
    reverse.launch_distributed_charge_correction_device(charge_correction,
                                                        sr_workspace.reverse);
    const auto sr_forward_done = Clock::now();

    copy_first_rows2(reverse.partial_charges(sr_workspace.reverse),
                     reverse.hirshfeld_ratios(sr_workspace.reverse),
                     lr_charges, lr_hirshfeld, nlocal);
    exchange_lr_outputs_forward(
        lr_plan, reverse.partial_charges(sr_workspace.reverse),
        reverse.hirshfeld_ratios(sr_workspace.reverse), lr_charges,
        lr_hirshfeld, world, persistent_->payload_arena);
    // With a C6 head, the C6 ratio travels as a third field.
    const bool has_c6 = reverse.has_c6_head();
    if (has_c6) {
      const auto head_c6 = reverse.c6_ratios(sr_workspace.reverse);
      const auto target = lr_c6;
      Kokkos::parallel_for(
          "so3lr_mpi_copy_owned_c6", Kokkos::RangePolicy<>(0, nlocal),
          KOKKOS_LAMBDA(const std::size_t node) { target(node) = head_c6(node); });
      exchange_scalar_forward(lr_plan, head_c6, lr_c6, world,
                              persistent_->payload_arena,
                              "MPI_Alltoallv LR C6-ratio halo");
    }
    long_range_model_->launch_device(lr_z, lr_charges, lr_hirshfeld,
                                     lr_vectors, lr_senders, lr_receivers,
                                     lr_workspace, has_c6 ? lr_c6 : DoubleView());
    // SO3LR_STAGE6_DEV12_DISTRIBUTED_PME: the real-space PME deltas on this
    // rank's LR half-pair graph, added before the LR reverse exchanges so the
    // ghost rows reach their owners and the pair forces enter the LR virial.
    const bool dev12_distributed = so3lr_pme::distributed::enabled();
    const bool dev12_check =
        dev12_distributed && so3lr_pme::distributed::check_enabled();
    if (call_index == 1 && comm->me == 0) {
      std::fprintf(stdout, "SO3LR_STAGE6_DEV12_PME_MODE=%s check=%d ranks=%d\n",
                   dev12_distributed ? "distributed" : "bridge",
                   dev12_check ? 1 : 0, comm->nprocs);
      std::fprintf(stdout, "SO3LR_STAGE6_DEV17_MODE halo=%s charge_pack=%s frame=%s check=%d\n",
                   dev17_halo_fp32() ? "fp32" : "fp64",
                   dev17_device_pack() ? "device" : "kernel",
                   (dev12_distributed && so3lr_pme::distributed::host_frame() &&
                    (comm->nprocs > 1 || !dev17_device_pack())) ? "host" : "device",
                   dev17_check() ? 1 : 0);
      std::fprintf(stdout, "SO3LR_STAGE6_DEV19_NEIGHBOR mode=%s check=%d\n",
                   dev19_device_neighbor_ ? "device" : "host",
                   dev19_check_sr_list_ != nullptr ? 1 : 0);
      std::fflush(stdout);
    }
    so3lr_pme::distributed::RealEnergy dev12_real{}, dev12_check_real{};
    double dev12_real_ms = 0.0;
    if (dev12_distributed) {
      if (!has_c6)
        throw std::runtime_error("SO3LR_STAGE6_DEV12 requires an explicit C6 head");
      if (persistent_->dev12_reference_c6.extent(0) == 0) {
        const auto &table = model_->tensor("physical.reference_c6");
        if (table.shape.size() != 1 || table.shape[0] == 0)
          throw std::runtime_error("SO3LR_STAGE6_DEV12 reference C6 table shape");
        HostDoubleView host("so3lr_dev12_reference_c6_host", table.shape[0]);
        for (std::size_t i = 0; i < table.shape[0]; ++i)
          host(i) = model_->float64(table, i);
        persistent_->dev12_reference_c6 =
            DoubleView("so3lr_dev12_reference_c6", table.shape[0]);
        Kokkos::deep_copy(persistent_->dev12_reference_c6, host);
      }
      const auto &dev12_settings = persistent_->pme_workspace.settings;
      const auto &dev12_parameters = long_range_model_->parameters();
      const auto edge_targets = [](const so3lr::PhysicalLongRangeWorkspace &w) {
        return so3lr_pme::distributed::EdgeTargets{
            w.atomic_energy, w.charge_gradient, w.hirshfeld_gradient,
            w.c6_gradient, w.atomic_forces, w.pair_force_vectors};
      };
      if (dev12_check) {
        auto &check = persistent_->dev12_check_ws;
        const std::size_t nodes = lr_workspace.atomic_energy.extent(0);
        const std::size_t pairs = lr_workspace.pair_radial_gradient.extent(0);
        if (!check || check->atomic_energy.extent(0) != nodes ||
            check->pair_radial_gradient.extent(0) != pairs) {
          check = std::make_unique<so3lr::PhysicalLongRangeWorkspace>(nodes, pairs);
          check->c6_gradient = DoubleView("so3lr_dev12_check_c6_gradient", nodes);
        }
        Kokkos::deep_copy(check->atomic_energy, 0.0);
        Kokkos::deep_copy(check->charge_gradient, 0.0);
        Kokkos::deep_copy(check->hirshfeld_gradient, 0.0);
        Kokkos::deep_copy(check->c6_gradient, 0.0);
        Kokkos::deep_copy(check->atomic_forces, 0.0);
        Kokkos::deep_copy(check->pair_force_vectors, 0.0);
        dev12_check_real = so3lr_pme::distributed::add_real_delta(
            lr_z, persistent_->dev12_reference_c6, lr_charges, lr_hirshfeld, lr_c6,
            lr_vectors, lr_senders, lr_receivers, lr_pairs, dev12_parameters,
            dev12_settings, edge_targets(*check));
      }
      if (phase_profile) Kokkos::fence();
      const auto dev12_real_start = Clock::now();
      dev12_real = so3lr_pme::distributed::add_real_delta(
          lr_z, persistent_->dev12_reference_c6, lr_charges, lr_hirshfeld, lr_c6,
          lr_vectors, lr_senders, lr_receivers, lr_pairs, dev12_parameters,
          dev12_settings, edge_targets(lr_workspace));
      dev12_real_ms = std::chrono::duration<double, std::milli>(
          Clock::now() - dev12_real_start).count();
    }
    copy_lr_owned_reverse_fields(lr_workspace, physical_energy, charge_seeds,
                                 hirshfeld_seeds, nlocal);
    exchange_lr_reverse_fields(lr_plan, lr_workspace, physical_energy,
                               charge_seeds, hirshfeld_seeds, world,
                               persistent_->payload_arena);
    if (has_c6) {
      const auto lr_c6_gradient = lr_workspace.c6_gradient;
      const auto seeds = c6_seeds;
      Kokkos::parallel_for(
          "so3lr_mpi_copy_owned_c6_gradient", Kokkos::RangePolicy<>(0, nlocal),
          KOKKOS_LAMBDA(const std::size_t node) { seeds(node) += lr_c6_gradient(node); });
      exchange_scalar_reverse(lr_plan, lr_workspace.c6_gradient, c6_seeds, world,
                              persistent_->payload_arena,
                              "MPI_Alltoallv LR C6-ratio reverse");
    }
    copy_lr_owned_forces(lr_workspace, direct_lr_forces, nlocal);
    exchange_lr_forces_reverse(lr_plan, lr_workspace, direct_lr_forces,
                               world, persistent_->payload_arena);
    so3lr_pme::electrostatic::ElectrostaticCorrection pme_correction;
    so3lr_pme::dispersion::DispersionCorrection dispersion_correction;
    Clock::time_point lr_done = Clock::now();
    if (!dev12_distributed || dev12_check) {
    // dev14 correctness bridge: distributed SR/real-space ownership, replicated
    // full-system PME correction per GPU. Not a distributed FFT implementation.
    const auto dev7_adapter_start=Clock::now();
    if (!has_c6) throw std::runtime_error("dev14 requires explicit C6 head");
    const auto hq=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),reverse.partial_charges(sr_workspace.reverse));
    const auto ha=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),reverse.hirshfeld_ratios(sr_workspace.reverse));
    const auto hc=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),reverse.c6_ratios(sr_workspace.reverse));
    const auto &at=model_->tensor("physical.reference_alphas");
    const auto &ct=model_->tensor("physical.reference_c6");
    std::vector<long long> owned_tags(nlocal);std::vector<double> fields(8*nlocal);
    for(std::size_t i=0;i<nlocal;++i) {
      owned_tags[i]=atoms.tags[i];const auto z=graphs.short_range.atomic_numbers[i];
      if(z<1||std::size_t(z)>at.shape[0]||std::size_t(z)>ct.shape[0])
        throw std::runtime_error("dev14 reference element index");
      for(int c=0;c<3;++c)fields[8*i+c]=atoms.positions[3*i+c];
      fields[8*i+3]=hq(i);fields[8*i+4]=ha(i);fields[8*i+5]=hc(i);
      fields[8*i+6]=model_->float64(at,z-1);fields[8*i+7]=model_->float64(ct,z-1);
    }
    const std::array<double,3> pme_lengths={domain->xprd,domain->yprd,domain->zprd};
    const auto frame=so3lr_pme::ownership::gather_frame(owned_tags,fields,pme_lengths,world);
    if(frame.tags.size()!=global_nodes)throw std::runtime_error("dev14 PME/SR global atom count differs");
    const auto dev16_fields_done=Clock::now();
    const bool dev22_encoded=so3lr_pme::encoded::encoded_enabled(world);
    auto &pc=persistent_->pme_global_candidates;
    const bool pair_hit=pc.refresh(topology_cache_hit,frame,graphs.long_range.tags,
        graphs.long_range.senders,graphs.long_range.receivers,world,dev22_encoded);
    const auto dev16_candidates_done=Clock::now();
    auto &ws=persistent_->pme_workspace;
    ws.begin_frame(phase_profile);
    if(dev22_encoded)ws.update_encoded_pairs(pc.encoded_pairs(),frame.tags.size(),pc.builds);
    else ws.update_pairs(pc.pairs,frame.tags.size(),pc.builds);
    const auto &pme_parameters=long_range_model_->parameters();
    ws.refresh_active(frame.positions,pme_lengths,pme_parameters.cutoff);
    const auto dev16_upload_done=Clock::now();
    if(phase_profile||(!production_quiet&&!pair_hit)) {
      std::fprintf(stdout,"SO3LR_STAGE5_DEV22_STAGING rank=%d call=%zu encoded=%d cache_hit=%d cache_builds=%zu global_pairs=%zu host_pairs=%zu encoded_keys=%zu pair_uploads=%zu pair_reuses=%zu active_refreshes=%zu encoded_uploads=%zu encoded_reuses=%zu device_decodes=%zu encoded_storage_bytes=%zu index_stage_ms=%.9g active_refresh_ms=%.9g\n",
          comm->me,call_index,dev22_encoded?1:0,pair_hit?1:0,pc.builds,pc.dev22_count,pc.pairs.size(),
          dev22_encoded?pc.encoded_pairs().size():std::size_t(0),ws.pair_uploads,ws.pair_reuses,ws.active_refreshes,
          ws.dev22_encoded_uploads,ws.dev22_encoded_reuses,ws.dev22_device_decodes,ws.dev22_key_storage_bytes(),ws.index_stage_ms,ws.active_refresh_ms);
    }
    if(phase_profile||(!production_quiet&&!pair_hit)) {
      const auto &pt=pc.timing;
      std::fprintf(stdout,"SO3LR_STAGE5_DEV16_PREP rank=%d call=%zu optimized=%d cache_hit=%d fields_ms=%.9g lookup_ms=%.9g encode_ms=%.9g local_sort_ms=%.9g pair_mpi_ms=%.9g merge_ms=%.9g decode_ms=%.9g candidate_total_ms=%.9g upload_active_ms=%.9g\n",
          comm->me,call_index,pc.enabled()?1:0,pair_hit?1:0,
          so3lr_pme::candidate_keys::ms(dev7_adapter_start,dev16_fields_done),pt.lookup_ms,pt.encode_ms,pt.sort_ms,
          pt.mpi_ms,pt.merge_ms,pt.decode_ms,pt.total_ms,
          so3lr_pme::candidate_keys::ms(dev16_candidates_done,dev16_upload_done));
    }
    const bool dev20_split=so3lr_pme::tasks::split_enabled(world);
    so3lr_pme::electrostatic::ElectrostaticCorrection global_e;
    so3lr_pme::dispersion::DispersionCorrection global_d;
    double dev20_electro_ms=0.,dev20_dispersion_ms=0.,dev20_exchange_ms=0.;
    const auto dev20_ms=[](auto a,auto b){return std::chrono::duration<double,std::milli>(b-a).count();};
    const auto dev20_start=Clock::now();
    if(dev20_split) {
      // Independent work is started BEFORE either broadcast. Rank0 computes
      // electrostatics concurrently with rank1's dispersion on a distinct GPU.
      if(comm->me==0) {
        const auto start=Clock::now();
        global_e=so3lr_pme::electrostatic::electrostatic_correction(
            frame.positions,frame.charges,pme_lengths,pc.pairs,
            pme_parameters.electrostatic_sigma,pme_parameters.electrostatic_cuton,
            pme_parameters.cutoff,pme_parameters.ke,ws);
        dev20_electro_ms=dev20_ms(start,Clock::now());
      }else if(comm->me==1) {
        const auto start=Clock::now();
        global_d=so3lr_pme::dispersion::dispersion_correction(
            frame.positions,frame.a0,frame.c6,frame.alpha_ref,frame.c6_ref,pme_lengths,pc.pairs,
            pme_parameters.bohr,pme_parameters.hartree,pme_parameters.dispersion_scale,
            pme_parameters.dispersion_cuton,pme_parameters.cutoff,ws);
        dev20_dispersion_ms=dev20_ms(start,Clock::now());
      }
      const auto exchange=Clock::now();
      so3lr_pme::tasks::broadcast_electro(global_e,frame.tags.size(),0,world);
      so3lr_pme::tasks::broadcast_dispersion(global_d,frame.tags.size(),1,world);
      dev20_exchange_ms=dev20_ms(exchange,Clock::now());
    }
    const auto dev7_electro_start=Clock::now();
    if(!dev20_split) {
      global_e=so3lr_pme::electrostatic::electrostatic_correction(
          frame.positions,frame.charges,pme_lengths,pc.pairs,
          pme_parameters.electrostatic_sigma,pme_parameters.electrostatic_cuton,
          pme_parameters.cutoff,pme_parameters.ke,ws);
      dev20_electro_ms=dev20_ms(dev7_electro_start,Clock::now());
    }
    const auto dev7_electro_done=Clock::now();
    pme_correction=global_e;
    pme_correction.atomic_energy=so3lr_pme::ownership::select_owned(global_e.atomic_energy,frame);
    pme_correction.charge_gradient=so3lr_pme::ownership::select_owned(global_e.charge_gradient,frame);
    pme_correction.forces=so3lr_pme::ownership::select_owned(global_e.forces,frame,3);
    pme_correction.energy=std::accumulate(pme_correction.atomic_energy.begin(),pme_correction.atomic_energy.end(),0.);
    pme_correction.virial=so3lr_pme::ownership::share_virial(global_e.virial,frame);
    DoubleView pe("dev14_owned_electro_energy",nlocal),pq("dev14_owned_dq",nlocal),pf("dev14_owned_electro_force",3*nlocal);
    copy_to_device(pe,pme_correction.atomic_energy);copy_to_device(pq,pme_correction.charge_gradient);copy_to_device(pf,pme_correction.forces);
    if(!dev12_distributed)Kokkos::parallel_for("dev14_add_owned_electro_correction",Kokkos::RangePolicy<>(0,nlocal),
        KOKKOS_LAMBDA(const std::size_t i) {
          physical_energy(i)+=pe(i);charge_seeds(i)+=pq(i);
          for(int c=0;c<3;++c)direct_lr_forces(3*i+c)+=pf(3*i+c);
        });
    const auto dev7_dispersion_start=Clock::now();
    if(!dev20_split) {
      global_d=so3lr_pme::dispersion::dispersion_correction(
          frame.positions,frame.a0,frame.c6,frame.alpha_ref,frame.c6_ref,pme_lengths,pc.pairs,
          pme_parameters.bohr,pme_parameters.hartree,pme_parameters.dispersion_scale,
          pme_parameters.dispersion_cuton,pme_parameters.cutoff,ws);
      dev20_dispersion_ms=dev20_ms(dev7_dispersion_start,Clock::now());
    }
    const auto dev7_dispersion_done=Clock::now();
    dispersion_correction=global_d;
    dispersion_correction.atomic_energy=so3lr_pme::ownership::select_owned(global_d.atomic_energy,frame);
    dispersion_correction.a0_gradient=so3lr_pme::ownership::select_owned(global_d.a0_gradient,frame);
    dispersion_correction.c6_gradient=so3lr_pme::ownership::select_owned(global_d.c6_gradient,frame);
    dispersion_correction.forces=so3lr_pme::ownership::select_owned(global_d.forces,frame,3);
    dispersion_correction.energy=std::accumulate(dispersion_correction.atomic_energy.begin(),dispersion_correction.atomic_energy.end(),0.);
    dispersion_correction.virial=so3lr_pme::ownership::share_virial(global_d.virial,frame);
    DoubleView de("dev14_owned_disp_energy",nlocal),da("dev14_owned_da0",nlocal),
               dc("dev14_owned_dc6",nlocal),df("dev14_owned_disp_force",3*nlocal);
    copy_to_device(de,dispersion_correction.atomic_energy);copy_to_device(da,dispersion_correction.a0_gradient);
    copy_to_device(dc,dispersion_correction.c6_gradient);copy_to_device(df,dispersion_correction.forces);
    if(!dev12_distributed)Kokkos::parallel_for("dev14_add_owned_dispersion_correction",Kokkos::RangePolicy<>(0,nlocal),
        KOKKOS_LAMBDA(const std::size_t i) {
          physical_energy(i)+=de(i);hirshfeld_seeds(i)+=da(i);c6_seeds(i)+=dc(i);
          for(int c=0;c<3;++c)direct_lr_forces(3*i+c)+=df(3*i+c);
        });
    // These owned seeds enter the existing global charge projection and SR
    // reverse communication below. No ghost correction is counted a second time.
    if(const char *prefix=std::getenv("SO3LR_PME_AUDIT_PREFIX")) {
      const std::string path=std::string(prefix)+".rank"+std::to_string(comm->me)+".call"+std::to_string(call_index)+".json";
      std::ofstream out(path);if(!out)throw std::runtime_error("dev14 audit open failed");
      out<<std::setprecision(17)<<"{\"rank\":"<<comm->me<<",\"ranks\":"<<frame.ranks
         <<",\"global_atoms\":"<<frame.tags.size()<<",\"pairs\":"<<ws.active_count()<<",\"rows\":[";
      for(std::size_t i=0;i<nlocal;++i) {
        if(i)out<<",";
        out<<"["<<owned_tags[i]<<","<<hq(i)<<","<<ha(i)<<","<<hc(i)<<","<<pme_correction.charge_gradient[i]
           <<","<<dispersion_correction.a0_gradient[i]<<","<<dispersion_correction.c6_gradient[i]<<"]";
      }
      out<<"]}\n";if(!out)throw std::runtime_error("dev14 audit write failed");
    }
    if(!production_quiet||phase_profile)
    std::fprintf(stdout,"SO3LR_STAGE5_DEV14_REPLICATED rank=%d call=%zu ranks=%d owned=%zu global_atoms=%zu candidates=%zu active_pairs=%zu cache_hit=%d cache_builds=%zu cache_hits=%zu electro_global_eV=%.17g dispersion_global_eV=%.17g\n",
        comm->me,call_index,frame.ranks,nlocal,frame.tags.size(),pc.dev22_count,ws.active_count(),pair_hit?1:0,
        pc.builds,pc.hits,global_e.energy,global_d.energy);
    lr_done=Clock::now();
    if(phase_profile) {
      const auto ms=[](auto a,auto b){return std::chrono::duration<double,std::milli>(b-a).count();};
      std::fprintf(stdout,"SO3LR_STAGE5_DEV14_TIMING rank=%d call=%zu gather_mapping_ms=%.9g electro_ms=%.9g dispersion_ms=%.9g adapter_ms=%.9g fft_pair_builds=%zu fft_pair_hits=%zu\n",
          comm->me,call_index,ms(dev7_adapter_start,dev20_start),dev20_electro_ms,
          dev20_dispersion_ms,ms(dev7_adapter_start,lr_done),ws.fft_pair_builds,ws.fft_pair_hits);
    }
    if(phase_profile) {
      std::fprintf(stdout,"SO3LR_STAGE5_DEV19_SPECTRAL rank=%d call=%zu fused=%d electro_calls=%zu dispersion_calls=%zu electro_reductions=%zu dispersion_reductions=%zu electro_mesh_passes=%zu dispersion_mesh_passes=%zu electro_spectral_ms=%.9g dispersion_spectral_ms=%.9g managed_buffer_bytes=%zu\n",
          comm->me,call_index,ws.dev19_fused_spectral()?1:0,ws.dev19_electro_calls,ws.dev19_dispersion_calls,
          ws.dev19_electro_reductions,ws.dev19_dispersion_reductions,ws.dev19_electro_mesh_passes,
          ws.dev19_dispersion_mesh_passes,ws.dev19_electro_spectral_ms,ws.dev19_dispersion_spectral_ms,ws.buffer_bytes);
    }
    if(phase_profile) {
      std::fprintf(stdout,"SO3LR_STAGE5_DEV20_TASKS rank=%d call=%zu split=%d electro_worker=%d dispersion_worker=%d electro_executed=%d dispersion_executed=%d electro_ms=%.9g dispersion_ms=%.9g exchange_ms=%.9g task_wall_ms=%.9g correction_payload_bytes=%zu\n",
          comm->me,call_index,dev20_split?1:0,dev20_split?0:comm->me,dev20_split?1:comm->me,
          (!dev20_split||comm->me==0)?1:0,(!dev20_split||comm->me==1)?1:0,
          dev20_electro_ms,dev20_dispersion_ms,dev20_exchange_ms,dev20_ms(dev20_start,lr_done),
          dev20_split?(11*frame.tags.size()+18)*sizeof(double):std::size_t(0));
    }
    if(!production_quiet||phase_profile)std::fflush(stdout);
    }
    if (dev12_distributed) {
      // SO3LR_STAGE6_DEV12_DISTRIBUTED_PME reciprocal part: allgather owned
      // [x, y, z, q, C6 pseudo-charge], spread every atom on both meshes and
      // gather potentials and forces for owned rows only.
      const auto dev12_start = Clock::now();
      auto &ws = persistent_->pme_workspace;
      ws.begin_frame(phase_profile);
      const auto &dev12_parameters = long_range_model_->parameters();
      const auto &reference_c6 = persistent_->dev12_reference_c6;
      constexpr std::size_t width = 5;
      auto &send = persistent_->dev12_send;
      if (send.extent(0) < width * nlocal)
        send = DoubleView("so3lr_dev12_owned_packet", width * (nlocal + nlocal / 10 + 32));
      const std::size_t bad = so3lr_pme::distributed::pack_owned(
          persistent_->device_atom_positions, lr_charges, lr_c6, lr_z, reference_c6,
          nlocal, send);
      if (bad != 0)
        throw std::runtime_error(
            "SO3LR_STAGE6_DEV12 owned PME input is nonfinite or has a nonpositive C6");
      const int ranks = comm->nprocs;
      auto &dev13 = persistent_->dev13_frame;
      const std::size_t frame_atoms = dev13.global_atoms, first = dev13.first;
      if (dev13.rows.size() != static_cast<std::size_t>(ranks) ||
          dev13.rows[comm->me] != static_cast<int>(nlocal))
        throw std::runtime_error("SO3LR_STAGE6_DEV13 frame layout changed during the call");
      if (frame_atoms != global_nodes)
        throw std::runtime_error("SO3LR_STAGE6_DEV12 PME/SR global atom count differs");
      auto &frame = persistent_->dev12_frame;
      if (frame.extent(0) < width * frame_atoms)
        frame = DoubleView("so3lr_dev12_frame", width * (frame_atoms + frame_atoms / 10 + 32));
      const auto dev12_packed = Clock::now();
      double dev13_wait_ms = 0.0, dev13_charge_ms = 0.0, dev13_interleave_ms = 0.0;
      const auto dev13_ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      if (dev13_host_frame) {
        if (!dev13.pending)
          throw std::runtime_error("SO3LR_STAGE6_DEV13 position gather was not posted");
        std::vector<int> counts(ranks), displacements(ranks);
        int offset = 0;
        for (int r = 0; r < ranks; ++r) {
          counts[r] = 2 * dev13.rows[r];
          displacements[r] = offset;
          offset += counts[r];
        }
        if (dev13.send.extent(0) < 2 * nlocal)
          dev13.send = Dev13Pinned("so3lr_dev13_owned_charges", 2 * (nlocal + nlocal / 10 + 32));
        if (dev13.charges.extent(0) < 2 * frame_atoms)
          dev13.charges = Dev13Pinned("so3lr_dev13_frame_charges",
                                      2 * (frame_atoms + frame_atoms / 10 + 32));
        if (dev17_device_pack()) {
          // dev_17: pack on the device and copy once to pinned memory. A kernel
          // writing pinned host memory directly cost 1.4-2.9 ms per call.
          if (dev13.dev17_send.extent(0) < 2 * nlocal)
            dev13.dev17_send = DoubleView("so3lr_dev17_owned_charges", dev13.send.extent(0));
          const auto source = send;
          const auto packed = dev13.dev17_send;
          Kokkos::parallel_for(
              "so3lr_dev17_owned_charges", Kokkos::RangePolicy<>(0, nlocal),
              KOKKOS_LAMBDA(const std::size_t i) {
                packed(2 * i) = source(5 * i + 3);
                packed(2 * i + 1) = source(5 * i + 4);
              });
          const std::pair<std::size_t, std::size_t> span{0, 2 * nlocal};
          Kokkos::deep_copy(Kokkos::subview(dev13.send, span), Kokkos::subview(packed, span));
          Kokkos::fence();
          if (dev17_check()) {
            if (dev13.dev17_check.extent(0) < dev13.send.extent(0))
              dev13.dev17_check = Dev13Pinned("so3lr_dev17_check_charges", dev13.send.extent(0));
            const auto check = dev13.dev17_check;
            Kokkos::parallel_for(
                "so3lr_dev17_check_charges", Kokkos::RangePolicy<>(0, nlocal),
                KOKKOS_LAMBDA(const std::size_t i) {
                  check(2 * i) = source(5 * i + 3);
                  check(2 * i + 1) = source(5 * i + 4);
                });
            Kokkos::fence();
            std::size_t mismatches = 0;
            for (std::size_t i = 0; i < 2 * nlocal; ++i)
              if (std::memcmp(&check(i), &dev13.send(i), sizeof(double)) != 0) ++mismatches;
            std::fprintf(stdout,
                         "SO3LR_STAGE6_DEV17_PACK_CHECK rank=%d call=%zu values=%zu mismatches=%zu\n",
                         comm->me, call_index, 2 * nlocal, mismatches);
            std::fflush(stdout);
          }
        } else {
          // Owned q and pseudo-charge from the validated dev_12 packet, written
          // straight to pinned host memory.
          const auto source = send;
          const auto target = dev13.send;
          Kokkos::parallel_for(
              "so3lr_dev13_owned_charges", Kokkos::RangePolicy<>(0, nlocal),
              KOKKOS_LAMBDA(const std::size_t i) {
                target(2 * i) = source(5 * i + 3);
                target(2 * i + 1) = source(5 * i + 4);
              });
          Kokkos::fence();
        }
        const auto wait_start = Clock::now();
        mpi_require(MPI_Wait(&dev13.request, MPI_STATUS_IGNORE), "MPI_Wait dev13 position frame");
        dev13.pending = false;
        const auto wait_done = Clock::now();
        mpi_require(MPI_Allgatherv(dev13.send.data(), counts[comm->me], MPI_DOUBLE,
                                   dev13.charges.data(), counts.data(), displacements.data(),
                                   MPI_DOUBLE, world),
                    "MPI_Allgatherv dev13 charge frame");
        const auto charges_done = Clock::now();
        {
          const auto positions = dev13.positions;
          const auto charges = dev13.charges;
          const auto target = frame;
          Kokkos::parallel_for(
              "so3lr_dev13_interleave_frame", Kokkos::RangePolicy<>(0, frame_atoms),
              KOKKOS_LAMBDA(const std::size_t i) {
                target(5 * i) = positions(3 * i);
                target(5 * i + 1) = positions(3 * i + 1);
                target(5 * i + 2) = positions(3 * i + 2);
                target(5 * i + 3) = charges(2 * i);
                target(5 * i + 4) = charges(2 * i + 1);
              });
          Kokkos::fence();
        }
        dev13_wait_ms = dev13_ms(wait_start, wait_done);
        dev13_charge_ms = dev13_ms(wait_done, charges_done);
        dev13_interleave_ms = dev13_ms(charges_done, Clock::now());
      } else {
        // dev_12 gather: one CUDA-aware allgather of the five-column packet.
        std::vector<int> counts(ranks), displacements(ranks);
        int offset = 0;
        for (int r = 0; r < ranks; ++r) {
          counts[r] = static_cast<int>(width) * dev13.rows[r];
          displacements[r] = offset;
          offset += counts[r];
        }
        Kokkos::fence();
        mpi_require(MPI_Allgatherv(send.data(), counts[comm->me], MPI_DOUBLE, frame.data(),
                                   counts.data(), displacements.data(), MPI_DOUBLE, world),
                    "MPI_Allgatherv dev12 PME frame");
      }
      const auto dev12_gathered = Clock::now();
      if (phase_profile)
        std::fprintf(stdout,
            "SO3LR_STAGE6_DEV13_FRAME rank=%d call=%zu mode=%s post_ms=%.9g position_wait_ms=%.9g "
            "charge_allgather_ms=%.9g interleave_ms=%.9g\n",
            comm->me, call_index, dev13_host_frame ? "host" : "device", dev13.post_ms,
            dev13_wait_ms, dev13_charge_ms, dev13_interleave_ms);
      const std::array<double, 3> lengths = {domain->xprd, domain->yprd, domain->zprd};

      if (dev12_check) {
        // Distributed correction per owned atom: the separate real-space
        // workspace through the same reverse exchanges, plus the mesh part.
        // Compared with the dev14 bridge evaluated above on the same inputs.
        auto &check = *persistent_->dev12_check_ws;
        const std::size_t row_capacity = physical_energy.extent(0);
        DoubleView ce("so3lr_dev12_check_energy", row_capacity);
        DoubleView cq("so3lr_dev12_check_charge", row_capacity);
        DoubleView ch("so3lr_dev12_check_hirshfeld", row_capacity);
        DoubleView cc("so3lr_dev12_check_c6", row_capacity);
        DoubleView cf("so3lr_dev12_check_forces", direct_lr_forces.extent(0));
        copy_lr_owned_reverse_fields(check, ce, cq, ch, nlocal);
        exchange_lr_reverse_fields(lr_plan, check, ce, cq, ch, world,
                                   persistent_->payload_arena);
        {
          const auto source = check.c6_gradient;
          const auto target = cc;
          Kokkos::parallel_for(
              "so3lr_dev12_check_owned_c6", Kokkos::RangePolicy<>(0, nlocal),
              KOKKOS_LAMBDA(const std::size_t node) { target(node) += source(node); });
          exchange_scalar_reverse(lr_plan, check.c6_gradient, cc, world,
                                  persistent_->payload_arena,
                                  "MPI_Alltoallv dev12 check C6 reverse");
        }
        copy_lr_owned_forces(check, cf, nlocal);
        exchange_lr_forces_reverse(lr_plan, check, cf, world, persistent_->payload_arena);
        const auto check_real_virial =
            local_virial(lr_vectors, check.pair_force_vectors, "so3lr_dev12_check_real_virial");
        const auto check_mesh = so3lr_pme::distributed::add_mesh(
            frame, frame_atoms, first, nlocal, lr_z, reference_c6, lengths, dev12_parameters, ws,
            so3lr_pme::distributed::OwnedTargets{ce, cq, cc, cf});
        const auto he = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ce);
        const auto hq = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cq);
        const auto hh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ch);
        const auto hc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cc);
        const auto hf = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cf);
        if (pme_correction.charge_gradient.size() != nlocal ||
            pme_correction.forces.size() != 3 * nlocal ||
            dispersion_correction.c6_gradient.size() != nlocal ||
            dispersion_correction.a0_gradient.size() != nlocal ||
            dispersion_correction.forces.size() != 3 * nlocal)
          throw std::runtime_error("SO3LR_STAGE6_DEV12 check bridge row count");
        // max: dq diff, dq scale, dC6 diff, dC6 scale, da0 diff, force diff, force scale
        double local_max[7] = {0., 0., 0., 0., 0., 0., 0.}, global_max[7];
        // sum: distributed electro/dispersion/atom energy, bridge electro/dispersion,
        // distributed virial (6), bridge virial (6)
        double local_sum[17] = {}, global_sum[17];
        for (std::size_t i = 0; i < nlocal; ++i) {
          const double bq = pme_correction.charge_gradient[i];
          const double bc = dispersion_correction.c6_gradient[i];
          local_max[0] = std::max(local_max[0], std::abs(hq(i) - bq));
          local_max[1] = std::max(local_max[1], std::abs(bq));
          local_max[2] = std::max(local_max[2], std::abs(hc(i) - bc));
          local_max[3] = std::max(local_max[3], std::abs(bc));
          local_max[4] = std::max(local_max[4],
                                  std::abs(hh(i) - dispersion_correction.a0_gradient[i]));
          for (std::size_t c = 0; c < 3; ++c) {
            const double bf = pme_correction.forces[3 * i + c] +
                              dispersion_correction.forces[3 * i + c];
            local_max[5] = std::max(local_max[5], std::abs(hf(3 * i + c) - bf));
            local_max[6] = std::max(local_max[6], std::abs(bf));
          }
          local_sum[2] += he(i);
        }
        local_sum[0] = dev12_check_real.electro + check_mesh.electro_energy;
        local_sum[1] = dev12_check_real.dispersion + check_mesh.dispersion_energy;
        local_sum[3] = pme_correction.energy;
        local_sum[4] = dispersion_correction.energy;
        for (std::size_t a = 0; a < 6; ++a) {
          local_sum[5 + a] = check_real_virial[a] +
              (check_mesh.electro_virial[a] + check_mesh.dispersion_virial[a]) / ranks;
          local_sum[11 + a] = pme_correction.virial[a] + dispersion_correction.virial[a];
        }
        mpi_require(MPI_Allreduce(local_max, global_max, 7, MPI_DOUBLE, MPI_MAX, world),
                    "MPI_Allreduce dev12 check maxima");
        mpi_require(MPI_Allreduce(local_sum, global_sum, 17, MPI_DOUBLE, MPI_SUM, world),
                    "MPI_Allreduce dev12 check sums");
        double virial_diff = 0.0, virial_scale = 0.0;
        for (std::size_t a = 0; a < 6; ++a) {
          virial_diff = std::max(virial_diff, std::abs(global_sum[5 + a] - global_sum[11 + a]));
          virial_scale = std::max(virial_scale, std::abs(global_sum[11 + a]));
        }
        if (comm->me == 0) {
          std::fprintf(stdout,
              "SO3LR_STAGE6_DEV12_CHECK call=%zu ranks=%d atoms=%zu "
              "electro_bridge_eV=%.17g electro_distributed_eV=%.17g "
              "dispersion_bridge_eV=%.17g dispersion_distributed_eV=%.17g "
              "atom_energy_sum_eV=%.17g charge_gradient_max_diff=%.6e charge_gradient_max=%.6e "
              "c6_gradient_max_diff=%.6e c6_gradient_max=%.6e a0_gradient_max_diff=%.6e "
              "force_max_diff=%.6e force_max=%.6e virial_max_diff=%.6e virial_max=%.6e\n",
              call_index, ranks, frame_atoms, global_sum[3], global_sum[0], global_sum[4],
              global_sum[1], global_sum[2], global_max[0], global_max[1], global_max[2],
              global_max[3], global_max[4], global_max[5], global_max[6], virial_diff,
              virial_scale);
          std::fflush(stdout);
        }
      }

      const auto mesh = so3lr_pme::distributed::add_mesh(
          frame, frame_atoms, first, nlocal, lr_z, reference_c6, lengths, dev12_parameters, ws,
          so3lr_pme::distributed::OwnedTargets{physical_energy, charge_seeds, c6_seeds,
                                               direct_lr_forces});
      pme_correction = so3lr_pme::electrostatic::ElectrostaticCorrection{};
      dispersion_correction = so3lr_pme::dispersion::DispersionCorrection{};
      pme_correction.real_delta_energy = dev12_real.electro;
      pme_correction.mesh_energy = mesh.electro_energy;
      pme_correction.energy = dev12_real.electro + mesh.electro_energy;
      dispersion_correction.real_energy = dev12_real.dispersion;
      dispersion_correction.mesh_energy = mesh.dispersion_energy;
      dispersion_correction.energy = dev12_real.dispersion + mesh.dispersion_energy;
      // The mesh terms are global on every rank; each rank reports its share.
      for (std::size_t a = 0; a < 6; ++a) {
        pme_correction.virial[a] = mesh.electro_virial[a] / ranks;
        dispersion_correction.virial[a] = mesh.dispersion_virial[a] / ranks;
      }
      lr_done = Clock::now();
      if (!production_quiet || phase_profile) {
        double local[4] = {dev12_real.electro, dev12_real.dispersion, mesh.electro_energy,
                           mesh.dispersion_energy};
        double global[4];
        mpi_require(MPI_Allreduce(local, global, 4, MPI_DOUBLE, MPI_SUM, world),
                    "MPI_Allreduce dev12 PME energies");
        if (comm->me == 0)
          std::fprintf(stdout,
              "SO3LR_STAGE6_DEV12_PME call=%zu ranks=%d global_atoms=%zu "
              "electro_global_eV=%.17g dispersion_global_eV=%.17g electro_real_eV=%.17g "
              "electro_mesh_eV=%.17g dispersion_real_eV=%.17g dispersion_mesh_eV=%.17g\n",
              call_index, ranks, frame_atoms, global[0] + global[2], global[1] + global[3],
              global[0], global[2], global[1], global[3]);
      }
      if (phase_profile) {
        const auto ms = [](auto a, auto b) {
          return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::fprintf(stdout,
            "SO3LR_STAGE6_DEV12_TIMING rank=%d call=%zu atoms=%zu owned=%zu lr_pairs=%zu "
            "real_ms=%.9g pack_ms=%.9g allgather_ms=%.9g electro_mesh_ms=%.9g "
            "dispersion_mesh_ms=%.9g mesh_wall_ms=%.9g fft_pair_builds=%zu fft_pair_hits=%zu\n",
            comm->me, call_index, frame_atoms, nlocal, lr_pairs, dev12_real_ms,
            ms(dev12_start, dev12_packed), ms(dev12_packed, dev12_gathered), mesh.electro_ms,
            mesh.dispersion_ms, ms(dev12_gathered, lr_done), ws.fft_pair_builds,
            ws.fft_pair_hits);
      }
      if (!production_quiet || phase_profile) std::fflush(stdout);
    }

    // Diagnostic-only sampled fences around the actual distributed SR
    // reverse path.  Rank-critical maxima are computed during postprocessing.
    const auto reverse_profile_mark = [&]() {
      if (phase_profile) Kokkos::fence();
      return Clock::now();
    };
    const auto reverse_milliseconds = [](auto begin, auto end) {
      return std::chrono::duration<double, std::milli>(end - begin).count();
    };
    const auto reverse_profile_start = reverse_profile_mark();

    const double local_charge_seed =
        sum_prefix(charge_seeds, nlocal, "so3lr_mpi_charge_seed_sum");
    double global_charge_seed = 0.0;
    mpi_require(MPI_Allreduce(&local_charge_seed, &global_charge_seed, 1,
                              MPI_DOUBLE, MPI_SUM, world),
                "MPI_Allreduce charge seed");
    const double global_charge_seed_mean =
        global_charge_seed / static_cast<double>(global_nodes);
    reverse.launch_owned_multihead_reverse_device(
        sr_z, owned_mask, energy_seeds, charge_seeds, hirshfeld_seeds,
        global_charge_seed_mean, sr_workspace.reverse,
        has_c6 ? c6_seeds : DoubleView());
    const auto reverse_seed_head_done = reverse_profile_mark();
    // Reverse through the blocks, last to first. After block b's reverse, its
    // input adjoint on ghost rows is sent to the owners and accumulated there
    // before block b-1 consumes it; nothing follows block 0.
    std::vector<double> block_ms(layers, 0.0), exchange_ms(layers, 0.0);
    auto previous_mark = reverse_seed_head_done;
    for (std::size_t b = layers; b-- > 0;) {
      reverse.launch_block_reverse_device(
          b, sr_workspace.sr_distances,
          sr_workspace.sr_sh, sr_senders, sr_receivers,
          sr_workspace.reverse, true);
      const auto block_done = reverse_profile_mark();
      block_ms[b] = reverse_milliseconds(previous_mark, block_done);
      previous_mark = block_done;
      if (b > 0) {
        exchange_adjoints_reverse(
            sr_plan, reverse, reverse.block_grad_inv(sr_workspace.reverse, b),
            reverse.block_grad_ev(sr_workspace.reverse, b), world,
            persistent_->payload_arena);
        const auto exchange_done = reverse_profile_mark();
        exchange_ms[b] = reverse_milliseconds(previous_mark, exchange_done);
        previous_mark = exchange_done;
      }
    }
    const auto reverse_block0_done = previous_mark;
    force_model_->launch_geometry_reverse_with_extra_radial_device(
        sr_vectors, sr_senders, sr_receivers,
        zbl_workspace.edge_radial_gradient, sr_workspace);
    const auto reverse_geometry_done = reverse_profile_mark();
    exchange_sr_forces_reverse(sr_plan, *force_model_, sr_workspace, world,
                               persistent_->payload_arena);
    const auto reverse_force_exchange_done = reverse_profile_mark();
    const auto sr_reverse_done = Clock::now();
    {
      // Whole-device use (context, cuFFT, Kokkos and MPI buffers) at the
      // point where every per-call workspace is alive.
      std::size_t free_bytes = 0, total_bytes = 0;
      if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
        const double used = double(total_bytes - free_bytes) / (1024.0 * 1024.0);
        dev14_peak_used_mib_ = std::max(dev14_peak_used_mib_, used);
        dev14_total_mib_ = double(total_bytes) / (1024.0 * 1024.0);
        dev14_rank_ = comm->me;
        ++dev14_memory_samples_;
      }
    }
    if (phase_profile) {
      // Token names match the fixed three-block format (block2_ms=
      // exchange2_ms= ... block0_ms=), so existing log parsers keep working.
      std::string blocks_text;
      char token[64];
      for (std::size_t b = layers; b-- > 0;) {
        std::snprintf(token, sizeof(token), " block%zu_ms=%.9g", b, block_ms[b]);
        blocks_text += token;
        if (b > 0) {
          std::snprintf(token, sizeof(token), " exchange%zu_ms=%.9g", b, exchange_ms[b]);
          blocks_text += token;
        }
      }
      std::fprintf(
          stdout,
          "SO3LR_NATIVE_MPI_SR_REVERSE_PROFILE rank=%d call=%zu owned=%zu "
          "nodes=%zu edges=%zu seed_head_ms=%.9g%s geometry_ms=%.9g "
          "force_exchange_ms=%.9g total_ms=%.9g\n",
          comm->me, call_index, nlocal, sr_nodes, sr_edges,
          reverse_milliseconds(reverse_profile_start, reverse_seed_head_done),
          blocks_text.c_str(),
          reverse_milliseconds(reverse_block0_done, reverse_geometry_done),
          reverse_milliseconds(reverse_geometry_done,
                               reverse_force_exchange_done),
          reverse_milliseconds(reverse_profile_start,
                               reverse_force_exchange_done));
      std::fflush(stdout);
    }

    const auto sr_virial = local_virial(
        sr_vectors, force_model_->edge_energy_gradients(sr_workspace),
        "so3lr_mpi_sr_virial");
    if (const char *prefix = std::getenv("SO3LR_DEV1_SR_VIRIAL_PREFIX")) {
      so3lr::thermal_dev1::audit_sr_path(
          prefix, comm->me, comm->nprocs, static_cast<long long>(update->ntimestep),
          call_index, graphs.short_range.tags, nlocal, sr_edges,
          sr_vectors, force_model_->edge_energy_gradients(sr_workspace),
          sr_senders, sr_receivers, sr_virial, sr_plan, world,
          persistent_->thermal_dev1_virial,
          [&](std::size_t send, std::size_t receive) {
            return acquire_payload_views(persistent_->payload_arena, send, receive);
          },
          [&](const DoubleView &send, const DoubleView &receive) {
            device_alltoallv(send, receive, sr_plan.ghost_counts,
                sr_plan.ghost_displacements, sr_plan.publish_counts,
                sr_plan.publish_displacements, 6, world,
                "MPI_Alltoallv dev1 ghost-to-owner SR atomic virials");
          });
    }
    const auto lr_virial = local_virial(
        lr_vectors, lr_workspace.pair_force_vectors, "so3lr_mpi_lr_virial");
    std::array<double, 6> local_total_virial{};
    for (std::size_t component = 0; component < 6; ++component)
      local_total_virial[component] =
          sr_virial[component] + lr_virial[component] +
          pme_correction.virial[component] + dispersion_correction.virial[component];

    const auto learned_energy = reverse.atomic_energies(sr_workspace.reverse);
    const auto zbl_energy = zbl_workspace.atomic_energy;
    const auto implicit_forces = force_model_->atomic_forces(sr_workspace);
    Kokkos::parallel_for(
        "so3lr_mpi_assemble_owned_energy", Kokkos::RangePolicy<>(0, nlocal),
        KOKKOS_LAMBDA(const std::size_t node) {
          owned_energy(node) = learned_energy(node) + zbl_energy(node) +
                               physical_energy(node);
        });
    Kokkos::parallel_for(
        "so3lr_mpi_assemble_owned_forces",
        Kokkos::RangePolicy<>(0, nlocal * 3),
        KOKKOS_LAMBDA(const std::size_t flat) {
          owned_forces(flat) = implicit_forces(flat) + direct_lr_forces(flat);
        });
    const double local_energy =
        sum_prefix(owned_energy, nlocal, "so3lr_mpi_total_energy");
    const auto host_energy = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), owned_energy);
    const auto host_forces = Kokkos::create_mirror_view_and_copy(
        Kokkos::HostSpace(), owned_forces);
    std::array<double, 3> force_mean{};
    if (pme_settings_.remove_net_force) {
      // Only assembled model forces are projected. External fixes and other
      // contributions already in atom->f must not be modified. Each owned
      // atom contributes exactly once, irrespective of rank population.
      std::array<double, 3> local_sum{}, global_sum{};
      for (std::size_t node = 0; node < nlocal; ++node)
        for (std::size_t c = 0; c < 3; ++c)
          local_sum[c] += host_forces(node * 3 + c);
      mpi_require(MPI_Allreduce(local_sum.data(), global_sum.data(), 3,
                                MPI_DOUBLE, MPI_SUM, world),
                  "MPI_Allreduce model force for net-force removal");
      force_mean = so3lr_pme::mean_model_force(global_sum, global_nodes);
    }
    double global_energy_diagnostic = local_energy;
    double global_max_force = 0.0;
    if (phase_profile || !reported_) {
      double local_max_force = 0.0;
      for (std::size_t flat = 0; flat < nlocal * 3; ++flat)
        local_max_force =
            std::max(local_max_force, std::abs(host_forces(flat) - force_mean[flat % 3]));
      mpi_require(MPI_Allreduce(&local_energy, &global_energy_diagnostic, 1,
                                MPI_DOUBLE, MPI_SUM, world),
                  "MPI_Allreduce diagnostic energy");
      mpi_require(MPI_Allreduce(&local_max_force, &global_max_force, 1,
                                MPI_DOUBLE, MPI_MAX, world),
                  "MPI_Allreduce diagnostic maximum force");
    }
    const auto download_done = Clock::now();

    // Opt-in per-atom decomposition for validation against the JAX reference
    // (tests/jaxref/so3lr_reference.py). Single rank only: a per-atom split of
    // the long-range energy is not meaningful across an owned/ghost boundary,
    // and this is a debugging aid, not an output. The production path does not
    // pay for it: nothing below runs unless the variable is set.
    const char *debug_path = std::getenv("SO3LR_NATIVE_DEBUG_DUMP");
    if (debug_path != nullptr && debug_path[0] != '\0') {
      if (comm->nprocs != 1)
        error->all(FLERR, "SO3LR_NATIVE_DEBUG_DUMP requires a single MPI rank");
      const auto to_host = [](const auto &view) {
        return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), view);
      };
      const auto h_learned = to_host(learned_energy);
      const auto h_zbl = to_host(zbl_energy);
      const auto h_physical = to_host(physical_energy);
      const auto h_charges = to_host(reverse.partial_charges(sr_workspace.reverse));
      const auto h_ratios = to_host(reverse.hirshfeld_ratios(sr_workspace.reverse));
      // The LR workspace is zeroed on every launch, so summing the whole
      // capacity is exact even when fewer pairs are active.
      const auto h_elec = to_host(lr_workspace.electrostatic_pair_energy);
      const auto h_disp = to_host(lr_workspace.dispersion_pair_energy);
      double electrostatic_total = 0.0, dispersion_total = 0.0;
      for (std::size_t pair = 0; pair < h_elec.extent(0); ++pair)
        electrostatic_total += h_elec(pair);
      for (std::size_t pair = 0; pair < h_disp.extent(0); ++pair)
        dispersion_total += h_disp(pair);

      electrostatic_total += pme_correction.energy;
      dispersion_total += dispersion_correction.energy;
      FILE *out = std::fopen(debug_path, "w");
      if (out == nullptr)
        error->one(FLERR, std::string("cannot open SO3LR_NATIVE_DEBUG_DUMP ") + debug_path);
      const auto write_array = [&](const char *name, auto value, bool last) {
        std::fprintf(out, "\"%s\":[", name);
        for (std::size_t node = 0; node < nlocal; ++node)
          std::fprintf(out, node ? ",%.17g" : "%.17g", static_cast<double>(value(node)));
        std::fprintf(out, "]%s", last ? "" : ",");
      };
      std::fprintf(out, "{\"schema\":\"so3lr-native-debug-v1\",\"natoms\":%zu,",
                   static_cast<std::size_t>(nlocal));
      std::fprintf(out, "\"electrostatic_total\":%.17g,\"dispersion_total\":%.17g,",
                   electrostatic_total, dispersion_total);
      write_array("tag", [&](std::size_t i) { return static_cast<double>(atom->tag[i]); }, false);
      write_array("type", [&](std::size_t i) { return static_cast<double>(atom->type[i]); }, false);
      write_array("learned_energy", [&](std::size_t i) { return h_learned(i); }, false);
      write_array("zbl_energy", [&](std::size_t i) { return h_zbl(i); }, false);
      write_array("physical_energy", [&](std::size_t i) { return h_physical(i); }, false);
      write_array("partial_charges", [&](std::size_t i) { return h_charges(i); }, false);
      const bool dump_c6 = reverse.has_c6_head();
      write_array("hirshfeld_ratios", [&](std::size_t i) { return h_ratios(i); }, !dump_c6);
      if (dump_c6) {
        const auto h_c6 = to_host(reverse.c6_ratios(sr_workspace.reverse));
        write_array("c6_ratios", [&](std::size_t i) { return h_c6(i); }, true);
      }
      std::fprintf(out, "}\n");
      std::fclose(out);
    }

    for (std::size_t node = 0; node < nlocal; ++node) {
      for (std::size_t component = 0; component < 3; ++component)
        atom->f[node][component] += host_forces(node * 3 + component) - force_mean[component];
      if (eflag_atom) eatom[node] += host_energy(node);
    }
    // Opt-in current interface captures the ACTUAL ordinary model results.
    // Never reevaluate or overwrite forces/energy here. The current consumer
    // runs separately at completed timesteps and audits its tensor backend
    // against these owned rows. No current request means no snapshot copies.
    if (thermal_requested_) {
      auto &s = thermal_snapshot_;
      ++s.generation;
      s.timestep = static_cast<std::int64_t>(update->ntimestep);
      s.lengths = {domain->xprd, domain->yprd, domain->zprd};
      s.tags.resize(nlocal);s.atomic_numbers.resize(nlocal);
      s.positions.resize(3*nlocal);s.energy.resize(nlocal);s.forces.resize(3*nlocal);
      for (std::size_t i=0;i<nlocal;++i) {
        s.tags[i]=static_cast<std::int64_t>(atom->tag[i]);
        s.atomic_numbers[i]=type_to_atomic_number_[static_cast<std::size_t>(atom->type[i])];
        s.energy[i]=host_energy(i);
        for(int a=0;a<3;++a) {s.positions[3*i+a]=atom->x[i][a];s.forces[3*i+a]=host_forces(3*i+a);}
      }
      s.strain_virial=local_total_virial;
    }
    // LAMMPS performs the inter-rank reduction of these local contributions.
    // Replicating the already-global values here would multiply energy/virial
    // by the number of MPI ranks.
    if (eflag_global) eng_vdwl += local_energy;
    if (vflag_global)
      for (std::size_t component = 0; component < 6; ++component)
        virial[component] += local_total_virial[component];
    const auto update_done = Clock::now();
    if (phase_profile) {
      const auto &rw = sr_workspace.reverse;
      const auto &first = rw.blocks[0].attention;
      std::size_t later_enabled = 0;
      for (std::size_t b = 1; b < rw.blocks.size(); ++b)
        later_enabled += rw.blocks[b].attention.forward.zero_ev_input ? 1 : 0;
      std::fprintf(stdout,"SO3LR_STAGE5_DEV13_ZEROEV call=%zu enabled=%d first_forward=%zu first_reverse=%zu later_enabled=%zu\n",
          call_index,first.forward.zero_ev_input?1:0,
          first.forward.zero_ev_forward_calls,first.zero_ev_reverse_calls,later_enabled);
    }
    if (phase_profile) {
      const auto &rw=sr_workspace.reverse;
      std::size_t computes=0,reuses=0;
      for (const auto &b:rw.blocks) {
        computes+=b.attention.forward.geometry_computes;
        reuses+=b.attention.forward.geometry_reuses;
      }
      std::fprintf(stdout,"SO3LR_STAGE5_DEV12_GEOMETRY call=%zu enabled=%d layers=%zu computes=%zu reuses=%zu radial_vjps=%zu\n",
          call_index,rw.shared_radial_geometry?1:0,rw.blocks.size(),computes,reuses,rw.radial_vjp_calls);
    }

    const bool payload_buffer_hit =
        persistent_->payload_arena.growths == payload_growths_before;
    if (payload_buffer_hit)
      ++payload_cache_hits_;
    payload_cache_growths_ = persistent_->payload_arena.growths;
    ++evaluation_count_;
    const auto milliseconds = [](auto begin, auto end) {
      return std::chrono::duration<double, std::milli>(end - begin).count();
    };
    const auto report = [&](FILE *stream) {
      if (stream == nullptr) return;
      std::fprintf(
          stream,
          "SO3LR_MPI_PHASE_PROFILE rank=%d call=%zu step=%lld owned=%zu "
          "sr_nodes=%zu sr_edges=%zu lr_nodes=%zu lr_pairs=%zu "
          "sr_ghosts=%zu lr_ghosts=%zu neighbor_ago=%d "
          "topology_cache_hit=%d device_active_graph=1 "
          "sr_candidate_cutoff=%.9g "
          "lr_candidate_cutoff=%.9g sr_candidate_edges=%zu "
          "lr_candidate_pairs=%zu atom_snapshot_ms=%.9g "
          "topology_refresh_ms=%.9g exchange_plan_ms=%.9g "
          "graph_plan_ms=%.9g upload_ms=%.9g "
          "workspace_ms=%.9g sr_forward_ms=%.9g native_lr_ms=%.9g "
          "sr_reverse_ms=%.9g download_ms=%.9g lammps_update_ms=%.9g "
          "total_ms=%.9g local_energy=%.17g global_energy=%.17g "
          "global_max_force=%.17g plan_cache_hit=%d "
          "workspace_cache_hit=%d topology_cache_hits=%zu "
          "topology_cache_rebuilds=%zu plan_cache_hits=%zu "
          "plan_cache_rebuilds=%zu workspace_cache_hits=%zu "
          "workspace_cache_rebuilds=%zu workspace_nlocal_capacity=%zu "
          "workspace_sr_node_capacity=%zu "
          "workspace_sr_edge_capacity=%zu "
          "workspace_lr_node_capacity=%zu "
          "workspace_lr_pair_capacity=%zu payload_buffer_hit=%d "
          "payload_send_capacity=%zu payload_receive_capacity=%zu "
          "payload_cache_hits=%zu payload_cache_growths=%zu\n",
          comm->me, evaluation_count_,
          static_cast<long long>(update->ntimestep), nlocal, sr_nodes,
          sr_edges, lr_nodes, lr_pairs, sr_plan.remote_or_image_nodes,
          lr_plan.remote_or_image_nodes, neighbor_ago,
          topology_cache_hit ? 1 : 0,
          short_range_cutoff_ + neighbor->skin,
          long_range_cutoff_ + neighbor->skin,
          persistent_->device_sr_candidate.edges,
          persistent_->device_lr_candidate.edges,
          milliseconds(start, atom_snapshot_done),
          milliseconds(atom_snapshot_done, topology_done),
          milliseconds(topology_done, graph_done),
          milliseconds(start, graph_done),
          milliseconds(graph_done, upload_done),
          milliseconds(upload_done, workspace_done),
          milliseconds(workspace_done, sr_forward_done),
          milliseconds(sr_forward_done, lr_done),
          milliseconds(lr_done, sr_reverse_done),
          milliseconds(sr_reverse_done, download_done),
          milliseconds(download_done, update_done),
          milliseconds(start, update_done), local_energy,
          global_energy_diagnostic, global_max_force,
          plan_cache_hit ? 1 : 0, workspace_cache_hit ? 1 : 0,
          topology_cache_hits_, topology_cache_rebuilds_,
          plan_cache_hits_, plan_cache_rebuilds_,
          workspace_cache_hits_, workspace_cache_rebuilds_,
          persistent_->nlocal_capacity, persistent_->sr_node_capacity,
          persistent_->sr_edge_capacity, persistent_->lr_node_capacity,
          persistent_->lr_pair_capacity, payload_buffer_hit ? 1 : 0,
          persistent_->payload_arena.send_capacity,
          persistent_->payload_arena.receive_capacity,
          payload_cache_hits_, payload_cache_growths_);
    };
    // Profiling is opt-in and may be periodically sampled. This avoids
    // diagnostic reductions, formatting and I/O on normal production calls.
    if (phase_profile) {
      report(stdout);
      std::fflush(stdout);
      if (logfile != nullptr && logfile != stdout) report(logfile);
    }
    if (!reported_) {
      if (comm->me == 0) {
        if (screen)
          std::fprintf(screen,
                       "SO3LR_NATIVE_MPI_FORCE_PATH=PASS ranks=%d "
                       "global_nodes=%zu energy=%.17g max_force=%.17g\n",
                       comm->nprocs, global_nodes,
                       global_energy_diagnostic, global_max_force);
        if (logfile && logfile != screen)
          std::fprintf(logfile,
                       "SO3LR_NATIVE_MPI_FORCE_PATH=PASS ranks=%d "
                       "global_nodes=%zu energy=%.17g max_force=%.17g\n",
                       comm->nprocs, global_nodes,
                       global_energy_diagnostic, global_max_force);
      }
      reported_ = true;
    }
  } catch (const std::exception &exc) {
    // Exceptions can be rank-local while peers are already in a collective.
    // error->all is itself collective and can deadlock in that situation.
    error->one(FLERR, "SO3LR MPI-native LAMMPS evaluation failed: {}",
               exc.what());
  }
}
