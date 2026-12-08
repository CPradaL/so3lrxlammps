#include "so3lr/kokkos_turbo_replica_bridge.hpp"

#include <algorithm>

#include <Kokkos_Core.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace so3lr {
namespace {

using DoubleView = Kokkos::View<double *>;
using Int64View = Kokkos::View<std::int64_t *>;
using IndexView = Kokkos::View<std::size_t *>;

template <class View, class Values>
void fill_device(const View &device, const Values &values) {
  if (device.extent(0) != values.size())
    throw std::runtime_error("SO3LR turbo bridge upload size mismatch");
  auto host = Kokkos::create_mirror_view(device);
  for (std::size_t i = 0; i < values.size(); ++i) host(i) = values[i];
  Kokkos::deep_copy(device, host);
}

std::vector<double> copy_device(const DoubleView &device) {
  const auto host =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), device);
  std::vector<double> values(device.extent(0));
  for (std::size_t i = 0; i < values.size(); ++i) values[i] = host(i);
  return values;
}

void validate_graph(const TurboReplicaGraph &graph, std::size_t image) {
  const std::size_t nodes = graph.atomic_numbers.size();
  if (nodes == 0 || graph.sr_senders.empty() || graph.lr_senders.empty() ||
      graph.sr_senders.size() != graph.sr_receivers.size() ||
      graph.sr_edge_vectors.size() != graph.sr_senders.size() * 3 ||
      graph.lr_senders.size() != graph.lr_receivers.size() ||
      graph.lr_pair_vectors.size() != graph.lr_senders.size() * 3)
    throw std::runtime_error("SO3LR invalid turbo graph for image " +
                             std::to_string(image));
  for (std::size_t edge = 0; edge < graph.sr_senders.size(); ++edge)
    if (graph.sr_senders[edge] >= nodes ||
        graph.sr_receivers[edge] >= nodes ||
        graph.sr_senders[edge] == graph.sr_receivers[edge])
      throw std::runtime_error("SO3LR invalid turbo SR index");
  for (std::size_t pair = 0; pair < graph.lr_senders.size(); ++pair)
    if (graph.lr_senders[pair] >= nodes ||
        graph.lr_receivers[pair] >= nodes ||
        graph.lr_senders[pair] == graph.lr_receivers[pair])
      throw std::runtime_error("SO3LR invalid turbo LR index");
}

}  // namespace

KokkosTurboReplicaBridge::KokkosTurboReplicaBridge(const NativeModel &model, bool fp32)
    : evaluator_(model), charge_spin_(load_charge_spin_embedding(model)),
      sr_cutoff_(model.architecture_number("short_range_cutoff_angstrom")),
      lr_cutoff_(model.architecture_number("long_range_cutoff_angstrom")),
      evaluator32_(fp32 ? std::make_unique<KokkosPackedSo3lrEvaluatorFP32>(model) : nullptr),
      fp32_(fp32) {
  if (!(sr_cutoff_ > 0.0) || !(lr_cutoff_ > 0.0))
    throw std::runtime_error("SO3LR turbo bridge needs positive SR/LR cutoffs");
  if (!evaluator_.contract_verified())
    throw std::runtime_error("SO3LR turbo replica bridge contract failed");
  if (fp32_ && !evaluator32_->contract_verified())  // dev_34_turbo
    throw std::runtime_error("SO3LR turbo FP32 bridge contract failed");
  std::printf("SO3LR_TURBO_DEV34_ENGINE precision=%s\n", fp32_ ? "fp32" : "fp64");
  std::fflush(stdout);
}

// dev_24_turbo: the 0.6.1 path, unchanged (SO3LR_TURBO_PERSISTENT=0 and the
// check mode's reference).
TurboReplicaBatchResult KokkosTurboReplicaBridge::evaluate_legacy(
    const std::vector<TurboReplicaGraph> &replicas) const {
  if (replicas.empty())
    throw std::runtime_error("SO3LR turbo batch is empty");

  std::vector<std::int64_t> z, image_ids;
  std::vector<double> sr_vectors, lr_vectors, total_charges;
  std::vector<std::size_t> sr_senders, sr_receivers;
  std::vector<std::size_t> lr_senders, lr_receivers, node_offsets{0};
  for (std::size_t image = 0; image < replicas.size(); ++image) {
    const auto &graph = replicas[image];
    validate_graph(graph, image);
    const std::size_t offset = z.size();
    z.insert(z.end(), graph.atomic_numbers.begin(), graph.atomic_numbers.end());
    image_ids.insert(image_ids.end(), graph.atomic_numbers.size(),
                     static_cast<std::int64_t>(image));
    sr_vectors.insert(sr_vectors.end(), graph.sr_edge_vectors.begin(),
                      graph.sr_edge_vectors.end());
    lr_vectors.insert(lr_vectors.end(), graph.lr_pair_vectors.begin(),
                      graph.lr_pair_vectors.end());
    for (const auto index : graph.sr_senders)
      sr_senders.push_back(offset + index);
    for (const auto index : graph.sr_receivers)
      sr_receivers.push_back(offset + index);
    for (const auto index : graph.lr_senders)
      lr_senders.push_back(offset + index);
    for (const auto index : graph.lr_receivers)
      lr_receivers.push_back(offset + index);
    total_charges.push_back(graph.total_charge);
    node_offsets.push_back(z.size());
  }

  Int64View device_z("so3lr_turbo_z", z.size());
  Int64View device_image_ids("so3lr_turbo_image_ids", image_ids.size());
  DoubleView device_sr_vectors("so3lr_turbo_sr_vectors", sr_vectors.size());
  IndexView device_sr_senders("so3lr_turbo_sr_senders", sr_senders.size());
  IndexView device_sr_receivers("so3lr_turbo_sr_receivers", sr_receivers.size());
  DoubleView device_lr_vectors("so3lr_turbo_lr_vectors", lr_vectors.size());
  IndexView device_lr_senders("so3lr_turbo_lr_senders", lr_senders.size());
  IndexView device_lr_receivers("so3lr_turbo_lr_receivers", lr_receivers.size());
  DoubleView device_total_charges("so3lr_turbo_total_charges",
                                  total_charges.size());
  fill_device(device_z, z);
  fill_device(device_image_ids, image_ids);
  fill_device(device_sr_vectors, sr_vectors);
  fill_device(device_sr_senders, sr_senders);
  fill_device(device_sr_receivers, sr_receivers);
  fill_device(device_lr_vectors, lr_vectors);
  fill_device(device_lr_senders, lr_senders);
  fill_device(device_lr_receivers, lr_receivers);
  fill_device(device_total_charges, total_charges);

  PackedSo3lrWorkspace workspace(z.size(), sr_senders.size(),
                                 lr_senders.size(), replicas.size(),
                                 evaluator_.arch());
  // Charge/spin embedding, one table per charged or open-shell image. The
  // tables depend only on composition and (Q, psi), so this is host work of
  // a few F x F products per element present.
  bool any_charge_spin = false;
  for (const auto &graph : replicas)
    any_charge_spin |= graph.total_charge != 0.0 || graph.unpaired_electrons != 0.0;
  if (any_charge_spin) {
    const std::size_t width = charge_spin_.width;
    std::vector<double> offsets(z.size() * width, 0.0);
    for (std::size_t image = 0; image < replicas.size(); ++image) {
      const auto &graph = replicas[image];
      if (graph.total_charge == 0.0 && graph.unpaired_electrons == 0.0) continue;
      ElementCounts counts{};
      for (const auto zi : graph.atomic_numbers)
        if (zi > 0 && zi <= 118) ++counts[static_cast<std::size_t>(zi)];
      const auto table = charge_spin_offset_table(
          charge_spin_, counts, graph.total_charge, graph.unpaired_electrons);
      for (std::size_t node = node_offsets[image]; node < node_offsets[image + 1]; ++node) {
        const std::int64_t zi = z[node];
        if (zi <= 0 || zi > 118) continue;
        std::copy_n(table.begin() + static_cast<std::ptrdiff_t>((zi - 1) * width),
                    width, offsets.begin() + static_cast<std::ptrdiff_t>(node * width));
      }
    }
    workspace.forces.reverse.embedding_offset =
        DoubleView("so3lr_turbo_charge_spin_offset", offsets.size());
    fill_device(workspace.forces.reverse.embedding_offset, offsets);
  }
  evaluator_.launch_device(
      device_z, device_sr_vectors, device_sr_senders, device_sr_receivers,
      device_lr_vectors, device_lr_senders, device_lr_receivers,
      device_image_ids, device_total_charges, workspace);
  Kokkos::fence();

  const auto energies = copy_device(evaluator_.atomic_energies(workspace));
  const auto charges = copy_device(evaluator_.partial_charges(workspace));
  const auto hirshfeld = copy_device(evaluator_.hirshfeld_ratios(workspace));
  const auto forces = copy_device(evaluator_.atomic_forces(workspace));
  const auto image_energies = copy_device(evaluator_.image_energies(workspace));

  TurboReplicaBatchResult result;
  result.packed_nodes = z.size();
  result.packed_sr_edges = sr_senders.size();
  result.packed_lr_pairs = lr_senders.size();
  result.replicas.resize(replicas.size());
  for (std::size_t image = 0; image < replicas.size(); ++image) {
    const std::size_t begin = node_offsets[image];
    const std::size_t end = node_offsets[image + 1];
    auto &output = result.replicas[image];
    output.atomic_energies.assign(energies.begin() + begin,
                                  energies.begin() + end);
    output.partial_charges.assign(charges.begin() + begin,
                                  charges.begin() + end);
    output.hirshfeld_ratios.assign(hirshfeld.begin() + begin,
                                   hirshfeld.begin() + end);
    output.atomic_forces.assign(forces.begin() + begin * 3,
                                forces.begin() + end * 3);
    output.total_energy = image_energies[image];
  }
  return result;
}

// ---------------------------------------------------------------------------
// dev_24_turbo: persistent padded workspace.
namespace {

using HostInt64View = Kokkos::View<std::int64_t *, Kokkos::HostSpace>;
using HostDoubleView = Kokkos::View<double *, Kokkos::HostSpace>;
using HostIndexView = Kokkos::View<std::size_t *, Kokkos::HostSpace>;

std::size_t turbo_capacity(std::size_t current, std::size_t required,
                           std::size_t minimum_slack) {
  if (current >= required) return current;
  if (current == 0) return required + std::max(minimum_slack, required / 100);
  std::size_t capacity = current;
  while (capacity < required)
    capacity += std::max(minimum_slack, std::max<std::size_t>(capacity / 4, 1));
  return capacity;
}

long turbo_env_int(const char *name, long fallback) {
  const char *value = std::getenv(name);
  if (!value || !*value) return fallback;
  char *end = nullptr;
  const long parsed = std::strtol(value, &end, 10);
  if (*end != '\0' || parsed < 0)
    throw std::runtime_error(std::string(name) + " must be a non-negative integer");
  return parsed;
}

double turbo_ms(std::chrono::steady_clock::time_point a,
                std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

template <class Device, class Host>
void download_prefix(const Device &device, const Host &host, std::size_t count) {
  if (count == 0) return;
  if (device.extent(0) < count || host.extent(0) < count)
    throw std::runtime_error("SO3LR turbo download exceeds capacity");
  const auto range = std::make_pair(std::size_t{0}, count);
  Kokkos::deep_copy(Kokkos::subview(host, range), Kokkos::subview(device, range));
}

// Owned rows and energy seeds: 1 for the logical nodes, 0 for the dummy tail.
void mark_logical_nodes(const IndexView &owned, const DoubleView &seeds,
                        std::size_t logical) {
  Kokkos::parallel_for(
      std::string("so3lr_turbo24_mark_logical"),
      Kokkos::RangePolicy<>(0, owned.extent(0)),
      KOKKOS_LAMBDA(const std::size_t node) {
        owned(node) = node < logical ? std::size_t{1} : std::size_t{0};
        seeds(node) = node < logical ? 1.0 : 0.0;
      });
}

double max_abs_difference(const std::vector<double> &a, const std::vector<double> &b) {
  if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = std::abs(a[i] - b[i]);
    if (!(d <= worst)) worst = d;  // NaN propagates
  }
  return worst;
}

}  // namespace

struct KokkosTurboReplicaBridge::Persistent {
  std::size_t node_capacity = 0, sr_capacity = 0, lr_capacity = 0, images = 0;
  std::size_t marked_nodes = 0;
  std::unique_ptr<PackedSo3lrWorkspace> workspace;
  std::unique_ptr<PackedSo3lrWorkspaceFP32> workspace32;  // dev_34_turbo
  Int64View z, image_ids;
  DoubleView sr_vectors, lr_vectors, total_charges;
  IndexView sr_senders, sr_receivers, lr_senders, lr_receivers;
  HostInt64View host_z, host_image_ids;
  HostDoubleView host_sr_vectors, host_lr_vectors, host_total_charges;
  HostIndexView host_sr_senders, host_sr_receivers, host_lr_senders, host_lr_receivers;
  HostDoubleView host_energies, host_charges, host_hirshfeld, host_forces, host_image_energies;
  bool embedding_valid = false;
  std::vector<std::int64_t> embedding_z;
  std::vector<double> embedding_charges, embedding_unpaired;
  DoubleView embedding;
  Kokkos::View<float *> embedding32;  // dev_34_turbo
  std::size_t calls = 0, builds = 0, window_calls = 0, checks = 0;
  double pack_ms = 0.0, upload_ms = 0.0, evaluate_ms = 0.0, download_ms = 0.0;
  double check_max[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
};

KokkosTurboReplicaBridge::~KokkosTurboReplicaBridge() {
  if (persistent_) Kokkos::fence();
}

TurboReplicaBatchResult KokkosTurboReplicaBridge::evaluate(
    const std::vector<TurboReplicaGraph> &replicas) const {
  static const bool persistent = turbo_env_int("SO3LR_TURBO_PERSISTENT", 1) != 0;
  static const bool check = turbo_env_int("SO3LR_TURBO_DEV24_CHECK", 0) != 0;
  static bool announced = false;
  if (!announced) {
    std::printf("SO3LR_TURBO_DEV24_WORKSPACE mode=%s check=%d\n",
                persistent ? "persistent" : "legacy", check ? 1 : 0);
    std::fflush(stdout);
    announced = true;
  }
  if (!persistent && fp32_)  // dev_34_turbo: the legacy path is the FP64 reference
    throw std::runtime_error("so3lr/tauri/turbo needs SO3LR_TURBO_PERSISTENT=1");
  if (!persistent) return evaluate_legacy(replicas);
  auto result = evaluate_persistent(replicas);
  if (!check) return result;

  const auto reference = evaluate_legacy(replicas);
  auto &p = *persistent_;
  if (reference.replicas.size() != result.replicas.size())
    throw std::runtime_error("SO3LR_TURBO_DEV24_CHECK image count differs");
  double worst[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
  for (std::size_t image = 0; image < result.replicas.size(); ++image) {
    const auto &a = result.replicas[image];
    const auto &b = reference.replicas[image];
    worst[0] = std::max(worst[0], max_abs_difference(a.atomic_forces, b.atomic_forces));
    worst[1] = std::max(worst[1], max_abs_difference(a.atomic_energies, b.atomic_energies));
    worst[2] = std::max(worst[2], max_abs_difference(a.partial_charges, b.partial_charges));
    worst[3] = std::max(worst[3], max_abs_difference(a.hirshfeld_ratios, b.hirshfeld_ratios));
    worst[4] = std::max(worst[4], std::abs(a.total_energy - b.total_energy));
  }
  ++p.checks;
  for (int k = 0; k < 5; ++k) p.check_max[k] = std::max(p.check_max[k], worst[k]);
  if (p.checks <= 3 || p.checks % 100 == 0) {
    std::printf("SO3LR_TURBO_DEV24_CHECK calls=%zu force=%.3e atomic_energy=%.3e "
                "charge=%.3e hirshfeld=%.3e image_energy=%.3e\n",
                p.checks, p.check_max[0], p.check_max[1], p.check_max[2],
                p.check_max[3], p.check_max[4]);
    std::fflush(stdout);
  }
  if (fp32_) {  // dev_34_turbo: FP32 engine against the FP64 reference, reported only
    for (int k = 0; k < 5; ++k)
      if (!std::isfinite(worst[k]))
        throw std::runtime_error("SO3LR_TURBO_DEV24_CHECK non-finite FP32 difference");
    return result;
  }
  for (int k = 0; k < 5; ++k)
    if (!(worst[k] <= 1.0e-8))
      throw std::runtime_error("SO3LR_TURBO_DEV24_CHECK persistent and legacy outputs differ");
  return result;
}

TurboReplicaBatchResult KokkosTurboReplicaBridge::evaluate_persistent(
    const std::vector<TurboReplicaGraph> &replicas) const {
  using Clock = std::chrono::steady_clock;
  const auto start = Clock::now();
  if (replicas.empty())
    throw std::runtime_error("SO3LR turbo batch is empty");
  if (!persistent_) persistent_ = std::make_unique<Persistent>();
  auto &p = *persistent_;
  // dev_34_turbo: one persistent padded path for the FP64 and FP32 evaluators.
  const auto run = [&](const auto &evaluator, auto &workspace_ptr,
                       auto &embedding) -> TurboReplicaBatchResult {
    using Workspace = typename std::decay_t<decltype(workspace_ptr)>::element_type;
    using EmbeddingView = std::decay_t<decltype(embedding)>;

    std::size_t nodes = 0, sr_edges = 0, lr_pairs = 0;
    for (std::size_t image = 0; image < replicas.size(); ++image) {
      validate_graph(replicas[image], image);
      nodes += replicas[image].atomic_numbers.size();
      sr_edges += replicas[image].sr_senders.size();
      lr_pairs += replicas[image].lr_senders.size();
    }
    const std::size_t images = replicas.size();
    const bool hit = workspace_ptr && images == p.images && nodes < p.node_capacity &&
                     sr_edges <= p.sr_capacity && lr_pairs <= p.lr_capacity;
    if (!hit) {
      Kokkos::fence();
      workspace_ptr.reset();
      p.node_capacity = turbo_capacity(p.node_capacity, nodes + 1, 64);
      p.sr_capacity = turbo_capacity(p.sr_capacity, sr_edges, 1024);
      p.lr_capacity = turbo_capacity(p.lr_capacity, lr_pairs, 4096);
      p.images = images;
      const std::size_t nc = p.node_capacity, ec = p.sr_capacity, lc = p.lr_capacity;
      p.z = Int64View(std::string("so3lr_turbo24_z"), nc);
      p.image_ids = Int64View(std::string("so3lr_turbo24_image_ids"), nc);
      p.sr_vectors = DoubleView(std::string("so3lr_turbo24_sr_vectors"), ec * 3);
      p.sr_senders = IndexView(std::string("so3lr_turbo24_sr_senders"), ec);
      p.sr_receivers = IndexView(std::string("so3lr_turbo24_sr_receivers"), ec);
      p.lr_vectors = DoubleView(std::string("so3lr_turbo24_lr_vectors"), lc * 3);
      p.lr_senders = IndexView(std::string("so3lr_turbo24_lr_senders"), lc);
      p.lr_receivers = IndexView(std::string("so3lr_turbo24_lr_receivers"), lc);
      p.total_charges = DoubleView(std::string("so3lr_turbo24_total_charges"), images);
      p.host_z = HostInt64View(std::string("so3lr_turbo24_host_z"), nc);
      p.host_image_ids = HostInt64View(std::string("so3lr_turbo24_host_image_ids"), nc);
      p.host_sr_vectors = HostDoubleView(std::string("so3lr_turbo24_host_sr_vectors"), ec * 3);
      p.host_sr_senders = HostIndexView(std::string("so3lr_turbo24_host_sr_senders"), ec);
      p.host_sr_receivers = HostIndexView(std::string("so3lr_turbo24_host_sr_receivers"), ec);
      p.host_lr_vectors = HostDoubleView(std::string("so3lr_turbo24_host_lr_vectors"), lc * 3);
      p.host_lr_senders = HostIndexView(std::string("so3lr_turbo24_host_lr_senders"), lc);
      p.host_lr_receivers = HostIndexView(std::string("so3lr_turbo24_host_lr_receivers"), lc);
      p.host_total_charges = HostDoubleView(std::string("so3lr_turbo24_host_total_charges"), images);
      p.host_energies = HostDoubleView(std::string("so3lr_turbo24_host_energies"), nc);
      p.host_charges = HostDoubleView(std::string("so3lr_turbo24_host_charges"), nc);
      p.host_hirshfeld = HostDoubleView(std::string("so3lr_turbo24_host_hirshfeld"), nc);
      p.host_forces = HostDoubleView(std::string("so3lr_turbo24_host_forces"), nc * 3);
      p.host_image_energies = HostDoubleView(std::string("so3lr_turbo24_host_image_energies"), images);
      workspace_ptr = std::make_unique<Workspace>(nc, ec, lc, images, evaluator.arch());
      p.marked_nodes = 0;
      p.embedding_valid = false;
      embedding = EmbeddingView();
      ++p.builds;
      std::printf("SO3LR_TURBO_DEV24_BUILD builds=%zu images=%zu nodes=%zu sr_edges=%zu "
                  "lr_pairs=%zu node_capacity=%zu sr_capacity=%zu lr_capacity=%zu\n",
                  p.builds, images, nodes, sr_edges, lr_pairs, nc, ec, lc);
      std::fflush(stdout);
    }
    const std::size_t nc = p.node_capacity, ec = p.sr_capacity, lc = p.lr_capacity;

    // Pack the logical prefix, then the dummy tail.
    std::vector<std::size_t> node_offsets;
    node_offsets.reserve(images + 1);
    node_offsets.push_back(0);
    std::size_t node = 0, sr = 0, lr = 0;
    bool any_charge_spin = false;
    for (std::size_t image = 0; image < images; ++image) {
      const auto &graph = replicas[image];
      const std::size_t offset = node;
      for (const auto zi : graph.atomic_numbers) {
        p.host_z(node) = zi;
        p.host_image_ids(node) = static_cast<std::int64_t>(image);
        ++node;
      }
      for (std::size_t e = 0; e < graph.sr_senders.size(); ++e, ++sr) {
        p.host_sr_senders(sr) = offset + graph.sr_senders[e];
        p.host_sr_receivers(sr) = offset + graph.sr_receivers[e];
        for (int a = 0; a < 3; ++a) p.host_sr_vectors(sr * 3 + a) = graph.sr_edge_vectors[e * 3 + a];
      }
      for (std::size_t e = 0; e < graph.lr_senders.size(); ++e, ++lr) {
        p.host_lr_senders(lr) = offset + graph.lr_senders[e];
        p.host_lr_receivers(lr) = offset + graph.lr_receivers[e];
        for (int a = 0; a < 3; ++a) p.host_lr_vectors(lr * 3 + a) = graph.lr_pair_vectors[e * 3 + a];
      }
      p.host_total_charges(image) = graph.total_charge;
      any_charge_spin |= graph.total_charge != 0.0 || graph.unpaired_electrons != 0.0;
      node_offsets.push_back(node);
    }
    const std::size_t dummies = nc - nodes;  // >= 1 by construction
    for (std::size_t n = nodes; n < nc; ++n) {
      p.host_z(n) = 1;
      p.host_image_ids(n) = -1;
    }
    for (std::size_t e = sr_edges; e < ec; ++e) {
      const std::size_t dummy = nodes + (e - sr_edges) % dummies;
      p.host_sr_senders(e) = dummy;
      p.host_sr_receivers(e) = dummy;
      p.host_sr_vectors(e * 3) = sr_cutoff_ + 1.0;
      p.host_sr_vectors(e * 3 + 1) = 0.0;
      p.host_sr_vectors(e * 3 + 2) = 0.0;
    }
    for (std::size_t e = lr_pairs; e < lc; ++e) {
      const std::size_t dummy = nodes + (e - lr_pairs) % dummies;
      p.host_lr_senders(e) = dummy;
      p.host_lr_receivers(e) = dummy;
      p.host_lr_vectors(e * 3) = lr_cutoff_ + 1.0;
      p.host_lr_vectors(e * 3 + 1) = 0.0;
      p.host_lr_vectors(e * 3 + 2) = 0.0;
    }

    // Charge/spin offsets (dummy rows zero), rebuilt only when they change.
    auto &reverse_workspace = workspace_ptr->forces.reverse;
    bool embedding_upload = false;
    std::vector<double> offsets;
    if (!any_charge_spin) {
      if (reverse_workspace.embedding_offset.extent(0) != 0)
        reverse_workspace.embedding_offset = EmbeddingView();
    } else {
      std::vector<std::int64_t> zs(p.host_z.data(), p.host_z.data() + nodes);
      std::vector<double> charges, unpaired;
      for (const auto &graph : replicas) {
        charges.push_back(graph.total_charge);
        unpaired.push_back(graph.unpaired_electrons);
      }
      if (!p.embedding_valid || zs != p.embedding_z || charges != p.embedding_charges ||
          unpaired != p.embedding_unpaired) {
        const std::size_t width = charge_spin_.width;
        offsets.assign(nc * width, 0.0);
        for (std::size_t image = 0; image < images; ++image) {
          const auto &graph = replicas[image];
          if (graph.total_charge == 0.0 && graph.unpaired_electrons == 0.0) continue;
          ElementCounts counts{};
          for (const auto zi : graph.atomic_numbers)
            if (zi > 0 && zi <= 118) ++counts[static_cast<std::size_t>(zi)];
          const auto table = charge_spin_offset_table(
              charge_spin_, counts, graph.total_charge, graph.unpaired_electrons);
          for (std::size_t n = node_offsets[image]; n < node_offsets[image + 1]; ++n) {
            const std::int64_t zi = zs[n];
            if (zi <= 0 || zi > 118) continue;
            std::copy_n(table.begin() + static_cast<std::ptrdiff_t>((zi - 1) * width),
                        width, offsets.begin() + static_cast<std::ptrdiff_t>(n * width));
          }
        }
        if (embedding.extent(0) != offsets.size())
          embedding = EmbeddingView(std::string("so3lr_turbo24_charge_spin_offset"), offsets.size());
        embedding_upload = true;
        p.embedding_z = std::move(zs);
        p.embedding_charges = std::move(charges);
        p.embedding_unpaired = std::move(unpaired);
        p.embedding_valid = true;
      }
      reverse_workspace.embedding_offset = embedding;
    }
    const auto packed = Clock::now();

    Kokkos::deep_copy(p.z, p.host_z);
    Kokkos::deep_copy(p.image_ids, p.host_image_ids);
    Kokkos::deep_copy(p.sr_vectors, p.host_sr_vectors);
    Kokkos::deep_copy(p.sr_senders, p.host_sr_senders);
    Kokkos::deep_copy(p.sr_receivers, p.host_sr_receivers);
    Kokkos::deep_copy(p.lr_vectors, p.host_lr_vectors);
    Kokkos::deep_copy(p.lr_senders, p.host_lr_senders);
    Kokkos::deep_copy(p.lr_receivers, p.host_lr_receivers);
    Kokkos::deep_copy(p.total_charges, p.host_total_charges);
    if (embedding_upload) fill_device(embedding, offsets);
    if (p.marked_nodes != nodes) {
      mark_logical_nodes(workspace_ptr->owned_mask, workspace_ptr->energy_seeds, nodes);
      p.marked_nodes = nodes;
    }
    const auto uploaded = Clock::now();

    evaluator.launch_device(p.z, p.sr_vectors, p.sr_senders, p.sr_receivers,
                            p.lr_vectors, p.lr_senders, p.lr_receivers,
                            p.image_ids, p.total_charges, *workspace_ptr);
    Kokkos::fence();
    const auto evaluated = Clock::now();

    const auto &ws = *workspace_ptr;
    download_prefix(evaluator.atomic_energies(ws), p.host_energies, nodes);
    download_prefix(evaluator.partial_charges(ws), p.host_charges, nodes);
    download_prefix(evaluator.hirshfeld_ratios(ws), p.host_hirshfeld, nodes);
    download_prefix(evaluator.atomic_forces(ws), p.host_forces, nodes * 3);
    download_prefix(evaluator.image_energies(ws), p.host_image_energies, images);

    TurboReplicaBatchResult result;
    result.packed_nodes = nodes;
    result.packed_sr_edges = sr_edges;
    result.packed_lr_pairs = lr_pairs;
    result.replicas.resize(images);
    for (std::size_t image = 0; image < images; ++image) {
      const std::size_t begin = node_offsets[image];
      const std::size_t end = node_offsets[image + 1];
      auto &output = result.replicas[image];
      output.atomic_energies.assign(p.host_energies.data() + begin, p.host_energies.data() + end);
      output.partial_charges.assign(p.host_charges.data() + begin, p.host_charges.data() + end);
      output.hirshfeld_ratios.assign(p.host_hirshfeld.data() + begin, p.host_hirshfeld.data() + end);
      output.atomic_forces.assign(p.host_forces.data() + begin * 3, p.host_forces.data() + end * 3);
      output.total_energy = p.host_image_energies(image);
    }
    const auto finished = Clock::now();

    ++p.calls;
    ++p.window_calls;
    p.pack_ms += turbo_ms(start, packed);
    p.upload_ms += turbo_ms(packed, uploaded);
    p.evaluate_ms += turbo_ms(uploaded, evaluated);
    p.download_ms += turbo_ms(evaluated, finished);
    static const long every = turbo_env_int("SO3LR_TURBO_PROFILE_EVERY", 0);
    if (every > 0 && p.window_calls >= static_cast<std::size_t>(every)) {
      const double k = 1.0 / static_cast<double>(p.window_calls);
      std::printf("SO3LR_TURBO_DEV24_PROFILE calls=%zu builds=%zu images=%zu nodes=%zu "
                  "sr_edges=%zu lr_pairs=%zu node_capacity=%zu sr_capacity=%zu lr_capacity=%zu "
                  "pack_ms=%.4f upload_ms=%.4f evaluate_ms=%.4f download_ms=%.4f total_ms=%.4f\n",
                  p.calls, p.builds, images, nodes, sr_edges, lr_pairs, nc, ec, lc,
                  p.pack_ms * k, p.upload_ms * k, p.evaluate_ms * k, p.download_ms * k,
                  (p.pack_ms + p.upload_ms + p.evaluate_ms + p.download_ms) * k);
      std::fflush(stdout);
      p.window_calls = 0;
      p.pack_ms = p.upload_ms = p.evaluate_ms = p.download_ms = 0.0;
    }
    return result;
  };
  return fp32_ ? run(*evaluator32_, p.workspace32, p.embedding32)
               : run(evaluator_, p.workspace, p.embedding);
}

}  // namespace so3lr
