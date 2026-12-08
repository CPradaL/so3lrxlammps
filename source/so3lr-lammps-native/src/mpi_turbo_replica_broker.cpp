#include "so3lr/mpi_turbo_replica_broker.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace so3lr {
namespace {

void mpi_check(int code, const char *operation) {
  if (code != MPI_SUCCESS)
    throw std::runtime_error(std::string("SO3LR MPI failure in ") + operation);
}

std::vector<int> checked_counts(const std::vector<std::uint64_t> &values,
                                std::uint64_t multiplier) {
  std::vector<int> result(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    const std::uint64_t value = values[i] * multiplier;
    if (value > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
      throw std::runtime_error("SO3LR MPI count exceeds INT_MAX");
    result[i] = static_cast<int>(value);
  }
  return result;
}

std::vector<int> displacements(const std::vector<int> &counts) {
  std::vector<int> result(counts.size(), 0);
  for (std::size_t i = 1; i < counts.size(); ++i) {
    if (result[i - 1] > std::numeric_limits<int>::max() - counts[i - 1])
      throw std::runtime_error("SO3LR MPI displacement overflow");
    result[i] = result[i - 1] + counts[i - 1];
  }
  return result;
}

bool valid_local_graph(const TurboReplicaGraph &graph) {
  const std::size_t nodes = graph.atomic_numbers.size();
  if (graph.sr_senders.size() != graph.sr_receivers.size() ||
      graph.sr_edge_vectors.size() != graph.sr_senders.size() * 3 ||
      graph.lr_senders.size() != graph.lr_receivers.size() ||
      graph.lr_pair_vectors.size() != graph.lr_senders.size() * 3 ||
      !std::isfinite(graph.total_charge) ||
      !std::isfinite(graph.unpaired_electrons))
    return false;
  for (std::size_t i = 0; i < graph.sr_senders.size(); ++i)
    if (graph.sr_senders[i] >= nodes || graph.sr_receivers[i] >= nodes)
      return false;
  for (std::size_t i = 0; i < graph.lr_senders.size(); ++i)
    if (graph.lr_senders[i] >= nodes || graph.lr_receivers[i] >= nodes)
      return false;
  return true;
}

template <class T>
std::vector<T> gather_vector(const std::vector<T> &local,
                             const std::vector<int> &counts,
                             const std::vector<int> &offsets,
                             MPI_Datatype datatype, int coordinator,
                             int rank, MPI_Comm communicator) {
  if (local.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::runtime_error("SO3LR local MPI vector exceeds INT_MAX");
  std::vector<T> gathered;
  if (rank == coordinator) {
    const int total = counts.empty() ? 0 : offsets.back() + counts.back();
    gathered.resize(static_cast<std::size_t>(total));
  }
  mpi_check(MPI_Gatherv(local.empty() ? nullptr : local.data(),
                        static_cast<int>(local.size()), datatype,
                        rank == coordinator ? gathered.data() : nullptr,
                        rank == coordinator ? counts.data() : nullptr,
                        rank == coordinator ? offsets.data() : nullptr,
                        datatype, coordinator, communicator),
            "MPI_Gatherv");
  return gathered;
}

std::vector<double> flatten(
    const std::vector<TurboReplicaResult> &replicas,
    const std::vector<double> TurboReplicaResult::*member) {
  std::vector<double> result;
  for (const auto &replica : replicas) {
    const auto &values = replica.*member;
    result.insert(result.end(), values.begin(), values.end());
  }
  return result;
}

std::vector<double> scatter_vector(const std::vector<double> &root_values,
                                   const std::vector<int> &counts,
                                   const std::vector<int> &offsets,
                                   int local_count, int coordinator, int rank,
                                   MPI_Comm communicator) {
  std::vector<double> local(static_cast<std::size_t>(local_count));
  mpi_check(MPI_Scatterv(
                rank == coordinator ? root_values.data() : nullptr,
                rank == coordinator ? counts.data() : nullptr,
                rank == coordinator ? offsets.data() : nullptr, MPI_DOUBLE,
                local.data(), local_count, MPI_DOUBLE, coordinator,
                communicator),
            "MPI_Scatterv");
  return local;
}

}  // namespace


// dev_33_turbo: packed broker. The same graphs and results as evaluate(),
// moved with 4 collectives instead of 17: one Gather of (valid, nodes,
// SR edges, LR pairs), one Gatherv of each image's graph packed into 8-byte
// words, the status Bcast, and one Scatterv of each image's results.
// SO3LR_TURBO_PACKED_BROKER=0 restores the dev_32 broker.
namespace {

bool packed_broker_enabled() {
  static const bool value = [] {
    const char *p = std::getenv("SO3LR_TURBO_PACKED_BROKER");
    if (p == nullptr || std::strcmp(p, "1") == 0) return true;
    if (std::strcmp(p, "0") == 0) return false;
    throw std::runtime_error("SO3LR_TURBO_PACKED_BROKER must be 0 or 1");
  }();
  return value;
}

std::uint64_t word_of(double value) {
  std::uint64_t word;
  std::memcpy(&word, &value, sizeof(word));
  return word;
}

double double_of(std::uint64_t word) {
  double value;
  std::memcpy(&value, &word, sizeof(value));
  return value;
}

// Words per image: z[n], SR vectors[3s], SR senders[s], SR receivers[s],
// LR vectors[3l], LR senders[l], LR receivers[l], charge, unpaired electrons.
std::uint64_t graph_words(std::uint64_t n, std::uint64_t s, std::uint64_t l) {
  return n + 5 * s + 5 * l + 2;
}

}  // namespace

TurboReplicaResult MpiTurboReplicaBroker::evaluate_packed(
    const TurboReplicaGraph &local_graph) {
  double mark = MPI_Wtime();
  const auto lap = [&](double &slot) {
    const double now = MPI_Wtime();
    slot += 1000.0 * (now - mark);
    mark = now;
  };
  ++profile_.calls;
  static bool reported = false;
  if (is_coordinator() && !reported) {
    std::printf("SO3LR_TURBO_DEV33_BROKER packed=1 images=%d collectives=4\n", size_);
    std::fflush(stdout);
    reported = true;
  }

  const bool valid = valid_local_graph(local_graph);
  const std::uint64_t n = valid ? local_graph.atomic_numbers.size() : 0;
  const std::uint64_t s = valid ? local_graph.sr_senders.size() : 0;
  const std::uint64_t l = valid ? local_graph.lr_senders.size() : 0;
  const std::uint64_t mine[4] = {valid ? 1u : 0u, n, s, l};
  std::vector<std::uint64_t> all(is_coordinator() ? 4 * static_cast<std::size_t>(size_) : 0);
  mpi_check(MPI_Gather(mine, 4, MPI_UINT64_T, is_coordinator() ? all.data() : nullptr, 4,
                       MPI_UINT64_T, coordinator_, communicator_),
            "MPI_Gather packed counts");
  lap(profile_.counts_ms);

  std::vector<std::uint64_t> payload;
  payload.reserve(static_cast<std::size_t>(graph_words(n, s, l)));
  if (valid) {
    for (const auto z : local_graph.atomic_numbers) payload.push_back(static_cast<std::uint64_t>(z));
    for (const auto v : local_graph.sr_edge_vectors) payload.push_back(word_of(v));
    for (const auto i : local_graph.sr_senders) payload.push_back(static_cast<std::uint64_t>(i));
    for (const auto i : local_graph.sr_receivers) payload.push_back(static_cast<std::uint64_t>(i));
    for (const auto v : local_graph.lr_pair_vectors) payload.push_back(word_of(v));
    for (const auto i : local_graph.lr_senders) payload.push_back(static_cast<std::uint64_t>(i));
    for (const auto i : local_graph.lr_receivers) payload.push_back(static_cast<std::uint64_t>(i));
  }
  payload.push_back(word_of(local_graph.total_charge));
  payload.push_back(word_of(local_graph.unpaired_electrons));
  if (payload.size() != graph_words(n, s, l))
    throw std::runtime_error("SO3LR packed broker payload size");
  if (payload.size() * sizeof(std::uint64_t) > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::runtime_error("SO3LR packed broker payload exceeds INT_MAX bytes");

  std::vector<std::uint64_t> words(static_cast<std::size_t>(size_)), nodes(static_cast<std::size_t>(size_));
  std::vector<int> byte_counts, byte_offsets;
  std::vector<std::uint64_t> gathered;
  if (is_coordinator()) {
    for (int image = 0; image < size_; ++image) {
      const auto *c = &all[4 * static_cast<std::size_t>(image)];
      nodes[image] = c[1];
      words[image] = graph_words(c[1], c[2], c[3]);
    }
    byte_counts = checked_counts(words, sizeof(std::uint64_t));
    byte_offsets = displacements(byte_counts);
    const int total = byte_offsets.back() + byte_counts.back();
    gathered.resize(static_cast<std::size_t>(total) / sizeof(std::uint64_t));
  }
  mpi_check(MPI_Gatherv(payload.data(), static_cast<int>(payload.size() * sizeof(std::uint64_t)), MPI_BYTE,
                        is_coordinator() ? gathered.data() : nullptr,
                        is_coordinator() ? byte_counts.data() : nullptr,
                        is_coordinator() ? byte_offsets.data() : nullptr, MPI_BYTE, coordinator_,
                        communicator_),
            "MPI_Gatherv packed graphs");
  lap(profile_.gather_ms);

  int evaluation_ok = 1;
  std::string evaluation_error;
  if (is_coordinator()) {
    try {
      for (int image = 0; image < size_; ++image)
        if (all[4 * static_cast<std::size_t>(image)] != 1)
          throw std::runtime_error("SO3LR turbo broker received an invalid graph");
      std::vector<TurboReplicaGraph> graphs(static_cast<std::size_t>(size_));
      for (int image = 0; image < size_; ++image) {
        const auto *c = &all[4 * static_cast<std::size_t>(image)];
        const std::size_t gn = c[1], gs = c[2], gl = c[3];
        const std::uint64_t *w = gathered.data() + byte_offsets[image] / sizeof(std::uint64_t);
        auto &graph = graphs[static_cast<std::size_t>(image)];
        graph.atomic_numbers.resize(gn);
        for (std::size_t k = 0; k < gn; ++k) graph.atomic_numbers[k] = static_cast<std::int64_t>(*w++);
        graph.sr_edge_vectors.resize(3 * gs);
        for (std::size_t k = 0; k < 3 * gs; ++k) graph.sr_edge_vectors[k] = double_of(*w++);
        graph.sr_senders.resize(gs);
        for (std::size_t k = 0; k < gs; ++k) graph.sr_senders[k] = static_cast<std::size_t>(*w++);
        graph.sr_receivers.resize(gs);
        for (std::size_t k = 0; k < gs; ++k) graph.sr_receivers[k] = static_cast<std::size_t>(*w++);
        graph.lr_pair_vectors.resize(3 * gl);
        for (std::size_t k = 0; k < 3 * gl; ++k) graph.lr_pair_vectors[k] = double_of(*w++);
        graph.lr_senders.resize(gl);
        for (std::size_t k = 0; k < gl; ++k) graph.lr_senders[k] = static_cast<std::size_t>(*w++);
        graph.lr_receivers.resize(gl);
        for (std::size_t k = 0; k < gl; ++k) graph.lr_receivers[k] = static_cast<std::size_t>(*w++);
        graph.total_charge = double_of(*w++);
        graph.unpaired_electrons = double_of(*w++);
      }
      lap(profile_.unpack_ms);
      coordinator_batch_ = bridge_->evaluate(graphs);
      lap(profile_.bridge_ms);
      if (coordinator_batch_.replicas.size() != static_cast<std::size_t>(size_))
        throw std::runtime_error("SO3LR packed broker: replica count");
      for (int image = 0; image < size_; ++image) {
        const auto &r = coordinator_batch_.replicas[static_cast<std::size_t>(image)];
        const auto gn = static_cast<std::size_t>(nodes[image]);
        if (r.atomic_energies.size() != gn || r.partial_charges.size() != gn ||
            r.hirshfeld_ratios.size() != gn || r.atomic_forces.size() != 3 * gn)
          throw std::runtime_error("SO3LR packed broker: result shape");
      }
    } catch (const std::exception &error) {
      evaluation_ok = 0;
      evaluation_error = error.what();
    }
  }
  mpi_check(MPI_Bcast(&evaluation_ok, 1, MPI_INT, coordinator_, communicator_),
            "MPI_Bcast packed evaluation status");
  if (!evaluation_ok) {
    int length = is_coordinator() ? static_cast<int>(evaluation_error.size()) : 0;
    mpi_check(MPI_Bcast(&length, 1, MPI_INT, coordinator_, communicator_), "MPI_Bcast error length");
    std::vector<char> message(static_cast<std::size_t>(length));
    if (is_coordinator()) std::copy(evaluation_error.begin(), evaluation_error.end(), message.begin());
    mpi_check(MPI_Bcast(message.data(), length, MPI_CHAR, coordinator_, communicator_),
              "MPI_Bcast error message");
    throw std::runtime_error("SO3LR coordinator evaluation failed: " +
                             std::string(message.begin(), message.end()));
  }
  lap(profile_.status_ms);

  // Results per image: energies[n], charges[n], Hirshfeld[n], forces[3n], total energy.
  std::vector<double> root;
  std::vector<int> result_counts, result_offsets;
  if (is_coordinator()) {
    std::vector<std::uint64_t> sizes(static_cast<std::size_t>(size_));
    for (int image = 0; image < size_; ++image) sizes[image] = 6 * nodes[image] + 1;
    result_counts = checked_counts(sizes, 1);
    result_offsets = displacements(result_counts);
    root.reserve(static_cast<std::size_t>(result_offsets.back() + result_counts.back()));
    for (const auto &r : coordinator_batch_.replicas) {
      root.insert(root.end(), r.atomic_energies.begin(), r.atomic_energies.end());
      root.insert(root.end(), r.partial_charges.begin(), r.partial_charges.end());
      root.insert(root.end(), r.hirshfeld_ratios.begin(), r.hirshfeld_ratios.end());
      root.insert(root.end(), r.atomic_forces.begin(), r.atomic_forces.end());
      root.push_back(r.total_energy);
    }
  }
  lap(profile_.flatten_ms);
  const std::size_t local_nodes = local_graph.atomic_numbers.size();
  std::vector<double> local(6 * local_nodes + 1);
  mpi_check(MPI_Scatterv(is_coordinator() ? root.data() : nullptr,
                         is_coordinator() ? result_counts.data() : nullptr,
                         is_coordinator() ? result_offsets.data() : nullptr, MPI_DOUBLE, local.data(),
                         static_cast<int>(local.size()), MPI_DOUBLE, coordinator_, communicator_),
            "MPI_Scatterv packed results");
  TurboReplicaResult result;
  const auto *v = local.data();
  result.atomic_energies.assign(v, v + local_nodes);
  result.partial_charges.assign(v + local_nodes, v + 2 * local_nodes);
  result.hirshfeld_ratios.assign(v + 2 * local_nodes, v + 3 * local_nodes);
  result.atomic_forces.assign(v + 3 * local_nodes, v + 6 * local_nodes);
  result.total_energy = v[6 * local_nodes];
  lap(profile_.scatter_ms);
  return result;
}

MpiTurboReplicaBroker::MpiTurboReplicaBroker(
    MPI_Comm communicator, int coordinator,
    const NativeModel *coordinator_model, bool fp32)
    : communicator_(communicator), coordinator_(coordinator) {
  if (communicator_ == MPI_COMM_NULL)
    throw std::runtime_error("SO3LR turbo broker communicator is null");
  mpi_check(MPI_Comm_rank(communicator_, &rank_), "MPI_Comm_rank");
  mpi_check(MPI_Comm_size(communicator_, &size_), "MPI_Comm_size");
  if (coordinator_ < 0 || coordinator_ >= size_)
    throw std::runtime_error("SO3LR turbo coordinator rank is invalid");
  if (rank_ == coordinator_) {
    if (coordinator_model == nullptr)
      throw std::runtime_error("SO3LR coordinator model is missing");
    bridge_ = std::make_unique<KokkosTurboReplicaBridge>(*coordinator_model, fp32);
  } else if (coordinator_model != nullptr) {
    throw std::runtime_error("SO3LR worker unexpectedly received a model");
  }
}

TurboReplicaResult MpiTurboReplicaBroker::evaluate(
    const TurboReplicaGraph &local_graph) {
  if (packed_broker_enabled()) return evaluate_packed(local_graph);  // dev_33_turbo
  // dev_32_turbo: phase timers.
  double mark = MPI_Wtime();
  const auto lap = [&](double &slot) {
    const double now = MPI_Wtime();
    slot += 1000.0 * (now - mark);
    mark = now;
  };
  ++profile_.calls;
  const int local_graph_ok = valid_local_graph(local_graph) ? 1 : 0;
  int all_graphs_ok = 0;
  mpi_check(MPI_Allreduce(&local_graph_ok, &all_graphs_ok, 1, MPI_INT, MPI_MIN,
                          communicator_),
            "MPI_Allreduce graph validation");
  if (!all_graphs_ok)
    throw std::runtime_error("SO3LR turbo broker received an invalid graph");
  lap(profile_.validate_ms);

  const std::uint64_t local_counts[3] = {
      static_cast<std::uint64_t>(local_graph.atomic_numbers.size()),
      static_cast<std::uint64_t>(local_graph.sr_senders.size()),
      static_cast<std::uint64_t>(local_graph.lr_senders.size())};
  std::vector<std::uint64_t> all_counts(static_cast<std::size_t>(size_) * 3);
  mpi_check(MPI_Gather(local_counts, 3, MPI_UINT64_T,
                       is_coordinator() ? all_counts.data() : nullptr, 3,
                       MPI_UINT64_T, coordinator_, communicator_),
            "MPI_Gather counts");
  mpi_check(MPI_Bcast(all_counts.data(), size_ * 3, MPI_UINT64_T,
                      coordinator_, communicator_),
            "MPI_Bcast counts");
  lap(profile_.counts_ms);

  std::vector<std::uint64_t> nodes(size_), sr_edges(size_), lr_pairs(size_);
  for (int image = 0; image < size_; ++image) {
    nodes[image] = all_counts[static_cast<std::size_t>(image) * 3];
    sr_edges[image] = all_counts[static_cast<std::size_t>(image) * 3 + 1];
    lr_pairs[image] = all_counts[static_cast<std::size_t>(image) * 3 + 2];
  }
  const auto node_counts = checked_counts(nodes, 1);
  const auto node_offsets = displacements(node_counts);
  const auto node3_counts = checked_counts(nodes, 3);
  const auto node3_offsets = displacements(node3_counts);
  const auto sr_counts = checked_counts(sr_edges, 1);
  const auto sr_offsets = displacements(sr_counts);
  const auto sr3_counts = checked_counts(sr_edges, 3);
  const auto sr3_offsets = displacements(sr3_counts);
  const auto lr_counts = checked_counts(lr_pairs, 1);
  const auto lr_offsets = displacements(lr_counts);
  const auto lr3_counts = checked_counts(lr_pairs, 3);
  const auto lr3_offsets = displacements(lr3_counts);

  std::vector<std::uint64_t> local_sr_senders(local_graph.sr_senders.begin(),
                                               local_graph.sr_senders.end());
  std::vector<std::uint64_t> local_sr_receivers(
      local_graph.sr_receivers.begin(), local_graph.sr_receivers.end());
  std::vector<std::uint64_t> local_lr_senders(local_graph.lr_senders.begin(),
                                               local_graph.lr_senders.end());
  std::vector<std::uint64_t> local_lr_receivers(
      local_graph.lr_receivers.begin(), local_graph.lr_receivers.end());

  const auto gathered_z = gather_vector(
      local_graph.atomic_numbers, node_counts, node_offsets, MPI_INT64_T,
      coordinator_, rank_, communicator_);
  const auto gathered_sr_vectors = gather_vector(
      local_graph.sr_edge_vectors, sr3_counts, sr3_offsets, MPI_DOUBLE,
      coordinator_, rank_, communicator_);
  const auto gathered_sr_senders = gather_vector(
      local_sr_senders, sr_counts, sr_offsets, MPI_UINT64_T, coordinator_,
      rank_, communicator_);
  const auto gathered_sr_receivers = gather_vector(
      local_sr_receivers, sr_counts, sr_offsets, MPI_UINT64_T, coordinator_,
      rank_, communicator_);
  const auto gathered_lr_vectors = gather_vector(
      local_graph.lr_pair_vectors, lr3_counts, lr3_offsets, MPI_DOUBLE,
      coordinator_, rank_, communicator_);
  const auto gathered_lr_senders = gather_vector(
      local_lr_senders, lr_counts, lr_offsets, MPI_UINT64_T, coordinator_,
      rank_, communicator_);
  const auto gathered_lr_receivers = gather_vector(
      local_lr_receivers, lr_counts, lr_offsets, MPI_UINT64_T, coordinator_,
      rank_, communicator_);
  // Per image: total charge and number of unpaired electrons.
  const double local_state[2] = {local_graph.total_charge,
                                 local_graph.unpaired_electrons};
  std::vector<double> gathered_state;
  if (is_coordinator()) gathered_state.resize(2 * static_cast<std::size_t>(size_));
  mpi_check(MPI_Gather(local_state, 2, MPI_DOUBLE,
                       is_coordinator() ? gathered_state.data() : nullptr, 2,
                       MPI_DOUBLE, coordinator_, communicator_),
            "MPI_Gather charge and spin");
  lap(profile_.gather_ms);

  int evaluation_ok = 1;
  std::string evaluation_error;
  if (is_coordinator()) {
    try {
      std::vector<TurboReplicaGraph> graphs(static_cast<std::size_t>(size_));
      for (int image = 0; image < size_; ++image) {
        auto &graph = graphs[static_cast<std::size_t>(image)];
        const int nb = node_offsets[image], ne = nb + node_counts[image];
        graph.atomic_numbers.assign(gathered_z.begin() + nb,
                                    gathered_z.begin() + ne);
        const int svb = sr3_offsets[image], sve = svb + sr3_counts[image];
        graph.sr_edge_vectors.assign(gathered_sr_vectors.begin() + svb,
                                     gathered_sr_vectors.begin() + sve);
        const int seb = sr_offsets[image], see = seb + sr_counts[image];
        for (int i = seb; i < see; ++i) {
          graph.sr_senders.push_back(
              static_cast<std::size_t>(gathered_sr_senders[i]));
          graph.sr_receivers.push_back(
              static_cast<std::size_t>(gathered_sr_receivers[i]));
        }
        const int lvb = lr3_offsets[image], lve = lvb + lr3_counts[image];
        graph.lr_pair_vectors.assign(gathered_lr_vectors.begin() + lvb,
                                     gathered_lr_vectors.begin() + lve);
        const int lpb = lr_offsets[image], lpe = lpb + lr_counts[image];
        for (int i = lpb; i < lpe; ++i) {
          graph.lr_senders.push_back(
              static_cast<std::size_t>(gathered_lr_senders[i]));
          graph.lr_receivers.push_back(
              static_cast<std::size_t>(gathered_lr_receivers[i]));
        }
        graph.total_charge = gathered_state[2 * static_cast<std::size_t>(image)];
        graph.unpaired_electrons =
            gathered_state[2 * static_cast<std::size_t>(image) + 1];
      }
      lap(profile_.unpack_ms);
      coordinator_batch_ = bridge_->evaluate(graphs);
      lap(profile_.bridge_ms);
    } catch (const std::exception &error) {
      evaluation_ok = 0;
      evaluation_error = error.what();
    }
  }
  mpi_check(MPI_Bcast(&evaluation_ok, 1, MPI_INT, coordinator_, communicator_),
            "MPI_Bcast evaluation status");
  lap(profile_.status_ms);
  if (!evaluation_ok) {
    int length = is_coordinator() ? static_cast<int>(evaluation_error.size()) : 0;
    mpi_check(MPI_Bcast(&length, 1, MPI_INT, coordinator_, communicator_),
              "MPI_Bcast error length");
    std::vector<char> message(static_cast<std::size_t>(length));
    if (is_coordinator())
      std::copy(evaluation_error.begin(), evaluation_error.end(),
                message.begin());
    mpi_check(MPI_Bcast(message.data(), length, MPI_CHAR, coordinator_,
                        communicator_),
              "MPI_Bcast error message");
    throw std::runtime_error("SO3LR coordinator evaluation failed: " +
                             std::string(message.begin(), message.end()));
  }

  std::vector<double> root_energies, root_charges, root_hirshfeld, root_forces;
  std::vector<double> root_total_energies;
  if (is_coordinator()) {
    root_energies = flatten(coordinator_batch_.replicas,
                            &TurboReplicaResult::atomic_energies);
    root_charges = flatten(coordinator_batch_.replicas,
                           &TurboReplicaResult::partial_charges);
    root_hirshfeld = flatten(coordinator_batch_.replicas,
                             &TurboReplicaResult::hirshfeld_ratios);
    root_forces = flatten(coordinator_batch_.replicas,
                          &TurboReplicaResult::atomic_forces);
    for (const auto &replica : coordinator_batch_.replicas)
      root_total_energies.push_back(replica.total_energy);
  }
  lap(profile_.flatten_ms);
  TurboReplicaResult local_result;
  local_result.atomic_energies = scatter_vector(
      root_energies, node_counts, node_offsets,
      static_cast<int>(local_graph.atomic_numbers.size()), coordinator_, rank_,
      communicator_);
  local_result.partial_charges = scatter_vector(
      root_charges, node_counts, node_offsets,
      static_cast<int>(local_graph.atomic_numbers.size()), coordinator_, rank_,
      communicator_);
  local_result.hirshfeld_ratios = scatter_vector(
      root_hirshfeld, node_counts, node_offsets,
      static_cast<int>(local_graph.atomic_numbers.size()), coordinator_, rank_,
      communicator_);
  local_result.atomic_forces = scatter_vector(
      root_forces, node3_counts, node3_offsets,
      static_cast<int>(local_graph.atomic_numbers.size() * 3), coordinator_,
      rank_, communicator_);
  mpi_check(MPI_Scatter(is_coordinator() ? root_total_energies.data() : nullptr,
                        1, MPI_DOUBLE, &local_result.total_energy, 1,
                        MPI_DOUBLE, coordinator_, communicator_),
            "MPI_Scatter total energy");
  lap(profile_.scatter_ms);
  return local_result;
}

}  // namespace so3lr
