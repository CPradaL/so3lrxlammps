#include "so3lr/stage6_fp32/precision_cast.hpp"
#include "so3lr/stage6_fp32/kokkos_local_energy_reverse.hpp"

#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace so3lr::stage6_fp32 {
namespace {

bool zero_ev_enabled() {
  const char *v = std::getenv("SO3LR_FOLD_INITIAL_EQUIVARIANTS");
  if (v == nullptr || (v[0] == '1' && v[1] == '\0')) return true;
  if (v[0] == '0' && v[1] == '\0') return false;
  throw std::runtime_error("SO3LR_FOLD_INITIAL_EQUIVARIANTS must be 0 or 1");
}

template <class View, class Reader>
void fill_view(const View &device, std::size_t count, Reader reader) {
  auto host = Kokkos::create_mirror_view(device);
  for (std::size_t i = 0; i < count; ++i) host(i) = reader(i);
  Kokkos::deep_copy(device, host);
}

}  // namespace

void fill_charge_spin_offset_device(const Kokkos::View<std::int64_t *> &atomic_numbers,
                                    const Kokkos::View<double *> &table,
                                    std::size_t width,
                                    Kokkos::View<float *> &offset) {
  const std::size_t nodes = atomic_numbers.extent(0);
  if (table.extent(0) != 118 * width)
    throw std::runtime_error("SO3LR charge/spin table has the wrong size");
  if (offset.extent(0) < nodes * width)
    offset = Kokkos::View<float *>("so3lr_charge_spin_embedding_offset",
                                    nodes * width);
  const auto out = offset;
  Kokkos::parallel_for(
      "so3lr_fill_charge_spin_offset", Kokkos::RangePolicy<>(0, nodes * width),
      KOKKOS_LAMBDA(const std::size_t flat) {
        const std::size_t node = flat / width;
        const std::size_t channel = flat % width;
        const std::int64_t z = atomic_numbers(node);
        out(flat) = z > 0 && z <= 118
                        ? table(static_cast<std::size_t>(z - 1) * width + channel)
                        : 0.0f;
      });
}

LocalEnergyReverseWorkspace::LocalEnergyReverseWorkspace(
    std::size_t nodes, std::size_t local_edges, std::size_t layers,
    const ArchDims &dims, bool share_radial_geometry)
    : shared_radial_geometry(share_radial_geometry),
      tabulated_radial(radial::enabled()),
      embedding("so3lr_local_reverse_embedding",
                nodes * dims.invariant_width),
      initial_ev("so3lr_local_reverse_initial_ev",
                 nodes * dims.equivariant_width),
      final_ev_seed("so3lr_local_reverse_final_ev_seed",
                    nodes * dims.equivariant_width),
      heads(nodes, dims),
      head_input("stage6_fp64_head_input", nodes * dims.invariant_width),
      head_seed("stage6_fp32_head_seed", nodes * dims.invariant_width),
      scaled_inv(layers) {
  if (nodes == 0 || local_edges == 0 || layers == 0)
    throw std::runtime_error("SO3LR local energy reverse workspace empty");
  blocks.reserve(layers);
  for (std::size_t n = 0; n < layers; ++n)
    blocks.emplace_back(nodes, local_edges, dims, tabulated_radial);
  if (tabulated_radial && tiled::all_blocks_enabled() &&
      (tiled::enabled() || tiled::reverse_only_enabled())) {
    // All blocks still own their saved forward scores. Reverse scratch lasts
    // through the current block's Q gather, and the next block runs later on
    // the same Kokkos stream. The entire stack uses the same edge capacity.
    const FloatView reverse_scratch(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "s6_shared_score_adjoints"),
        2 * local_edges * dims.inv_heads);
    for (auto &block : blocks)
      block.attention.forward.tiled_attention.score_adjoints = reverse_scratch;
  }
  // This stack writes initial_ev=0 on every block-zero force callback.
  // Generic standalone attention workspaces keep zero_ev_input=false.
  blocks[0].attention.forward.zero_ev_input = zero_ev_enabled();
  if (shared_radial_geometry) {
    if (!tabulated_radial) {
      combined_grad_basis = FloatView("dev12_combined_grad_basis", local_edges * dims.rbf_width);
      combined_grad_cutoff = FloatView("dev12_combined_grad_cutoff", local_edges);
    }
    for (std::size_t n = 0; n < layers; ++n) {
      auto &attention = blocks[n].attention;
      attention.defer_radial_geometry = !tabulated_radial;
      if (n != 0) {
        attention.forward.cutoff = blocks[0].attention.forward.cutoff;
        attention.forward.radial_basis = blocks[0].attention.forward.radial_basis;
        attention.forward.reuse_geometry = true;
      }
    }
  }
}

KokkosLocalEnergyReverse::KokkosLocalEnergyReverse(const NativeModel &model)
    : dims_(model.arch().dims()),
      heads_(model),
      embedding_weight_("so3lr_local_reverse_embedding_weight",
                        dims_.invariant_width * 118),
      inverse_embedding_scale_(
          1.0f / model.model_number("embedding_scale")) {
  const std::size_t layers = model.arch().layers;
  const std::size_t inv_width = dims_.invariant_width;
  blocks_.reserve(layers);
  for (std::size_t n = 0; n < layers; ++n)
    blocks_.push_back(std::make_unique<KokkosCompleteTransformerReverseBlock>(model, n));
  const auto &weight =
      model.tensor("model.inv_feature_embedding.embedding.weight");
  if (weight.dtype != "float64" ||
      weight.shape != std::vector<std::size_t>({inv_width, 118}))
    throw std::runtime_error("SO3LR local reverse embedding contract changed");
  if (!std::isfinite(inverse_embedding_scale_) ||
      inverse_embedding_scale_ <= 0.0f)
    throw std::runtime_error(
        "SO3LR local reverse embedding scale must be positive and finite");
  fill_view(embedding_weight_, inv_width * 118,
            [&](std::size_t i) { return model.float64(weight, i); });
  residual_scalars_ = model.arch().use_residual_scalars;
  resid_lambdas_.assign(layers, 1.0f);
  x0_lambdas_.assign(layers, 0.0f);
  if (residual_scalars_) {
    const auto &resid = model.tensor("model.resid_lambdas");
    const auto &x0 = model.tensor("model.x0_lambdas");
    const std::vector<std::size_t> expected{blocks_.size()};
    if (resid.dtype != "float64" || x0.dtype != "float64" ||
        resid.shape != expected || x0.shape != expected)
      throw std::runtime_error(
          "SO3LR residual scalars must be float64 vectors of length "
          "interaction_blocks");
    for (std::size_t n = 0; n < blocks_.size(); ++n) {
      resid_lambdas_[n] = model.float64(resid, n);
      x0_lambdas_[n] = model.float64(x0, n);
    }
  }
  staged_reverse_contract_verified_ =
      heads_.checkpoint_contract_verified() && heads_.shared_kokkos_stream();
  for (std::size_t index = 0; index < blocks_.size(); ++index)
    staged_reverse_contract_verified_ =
        staged_reverse_contract_verified_ &&
        blocks_[index]->checkpoint_contract_verified() &&
        blocks_[index]->shared_kokkos_stream() &&
        blocks_[index]->block_index() == index;
  if (!staged_reverse_contract_verified_)
    throw std::runtime_error("SO3LR staged local reverse contract failed");
  Kokkos::fence();
}

const KokkosCompleteTransformerReverseBlock &KokkosLocalEnergyReverse::block(
    std::size_t index) const {
  if (index >= blocks_.size())
    throw std::runtime_error("SO3LR local reverse block index out of range");
  return *blocks_[index];
}

namespace {

// Kernels for the residual scalars. They live here rather than in the member
// functions that use them because nvcc does not allow an extended device
// lambda inside a private member function.
void residual_combine(const Kokkos::View<float *> &input,
                      const Kokkos::View<float *> &previous,
                      const Kokkos::View<float *> &x0, float a, float b) {
  Kokkos::parallel_for(
      "so3lr_local_residual_scalars", Kokkos::RangePolicy<>(0, input.extent(0)),
      KOKKOS_LAMBDA(const std::size_t i) { input(i) = a * previous(i) + b * x0(i); });
}

void scale_in_place(const Kokkos::View<float *> &values, float factor) {
  Kokkos::parallel_for(
      "so3lr_local_residual_scalars_reverse",
      Kokkos::RangePolicy<>(0, values.extent(0)),
      KOKKOS_LAMBDA(const std::size_t i) { values(i) *= factor; });
}

}  // namespace

KokkosLocalEnergyReverse::FloatView KokkosLocalEnergyReverse::block_input(
    std::size_t n, const LocalEnergyReverseWorkspace &workspace) const {
  const FloatView previous =
      n == 0 ? workspace.embedding : blocks_[n - 1]->final_inv(workspace.blocks[n - 1]);
  if (!residual_scalars_) return previous;
  // Optional residual scalars, applied before every block exactly as
  // StackNetSparse does: x = resid[n] * x + x0[n] * x0, with x = x0 for n = 0.
  const std::size_t count = workspace.embedding.extent(0);
  if (workspace.scaled_inv[n].extent(0) != count)
    workspace.scaled_inv[n] =
        FloatView("so3lr_local_residual_input_" + std::to_string(n), count);
  residual_combine(workspace.scaled_inv[n], previous, workspace.embedding,
                   resid_lambdas_[n], x0_lambdas_[n]);
  return workspace.scaled_inv[n];
}

KokkosLocalEnergyReverse::FloatView KokkosLocalEnergyReverse::reverse_block_input(
    std::size_t n, const LocalEnergyReverseWorkspace &workspace) const {
  if (residual_scalars_) return workspace.scaled_inv[n];
  return n == 0 ? workspace.embedding : blocks_[n - 1]->final_inv(workspace.blocks[n - 1]);
}

void KokkosLocalEnergyReverse::scale_input_gradient(
    std::size_t n, const FloatView &gradient) const {
  if (!residual_scalars_) return;
  scale_in_place(gradient, resid_lambdas_[n]);
}




void KokkosLocalEnergyReverse::launch_block_forward_device(
    std::size_t n, const Int64View &atomic_numbers,
    const FloatView &local_distances, const FloatView &local_sh,
    const IndexView &local_senders, const IndexView &local_receivers,
    const LocalEnergyReverseWorkspace &workspace) const {
  if (n >= blocks_.size() || workspace.blocks.size() != blocks_.size())
    throw std::runtime_error("SO3LR local reverse block index out of range");
  const std::size_t inv_width = dims_.invariant_width;
  const std::size_t ev_width = dims_.equivariant_width;
  if (n == 0) {
    for(const auto& block:workspace.blocks)
      block.attention.forward.descriptor_atomic_numbers=atomic_numbers;
    const std::size_t nodes = atomic_numbers.extent(0);
    if (workspace.embedding.extent(0) != nodes * inv_width ||
        workspace.initial_ev.extent(0) != nodes * ev_width)
      throw std::runtime_error("SO3LR local reverse embedding shape mismatch");
    const auto weight = embedding_weight_;
    const float inverse_embedding_scale = inverse_embedding_scale_;
    const auto embedding = workspace.embedding;
    Kokkos::parallel_for(
        "so3lr_local_reverse_atomic_embedding",
        Kokkos::RangePolicy<>(0, nodes * inv_width),
        KOKKOS_LAMBDA(const std::size_t flat) {
          const std::size_t node = flat / inv_width;
          const std::size_t channel = flat % inv_width;
          const std::int64_t z = atomic_numbers(node);
          embedding(flat) =
              z > 0 && z <= 118
                  ? weight(channel * 118 + static_cast<std::size_t>(z - 1)) *
                        inverse_embedding_scale
                  : 0.0f;
        });
    // Charge/spin embedding: inv = (element + charge + spin) / scale.
    if (workspace.embedding_offset.extent(0) != 0) {
      if (workspace.embedding_offset.extent(0) < nodes * inv_width)
        throw std::runtime_error("SO3LR charge/spin embedding offset too small");
      const auto offset = workspace.embedding_offset;
      Kokkos::parallel_for(
          "so3lr_local_reverse_charge_spin_embedding",
          Kokkos::RangePolicy<>(0, nodes * inv_width),
          KOKKOS_LAMBDA(const std::size_t flat) {
            embedding(flat) += offset(flat) * inverse_embedding_scale;
          });
    }
    Kokkos::deep_copy(workspace.initial_ev, 0.0f);
    Kokkos::deep_copy(workspace.final_ev_seed, 0.0f);
  }
  const FloatView ev_input =
      n == 0 ? workspace.initial_ev : blocks_[n - 1]->final_ev(workspace.blocks[n - 1]);
  blocks_[n]->launch_forward_device(block_input(n, workspace), ev_input,
                                    local_distances, local_sh, local_senders,
                                    local_receivers, workspace.blocks[n]);
  if(n==0 && workspace.shared_radial_geometry) {
    const auto& first=workspace.blocks[0].attention.forward;
    for(std::size_t b=1;b<workspace.blocks.size();++b){
      workspace.blocks[b].attention.forward.descriptor_distances=first.descriptor_distances;
      workspace.blocks[b].attention.forward.descriptor_derivatives=first.descriptor_derivatives;
    }
  }
}

void KokkosLocalEnergyReverse::launch_block_reverse_device(
    std::size_t n, const FloatView &local_distances,
    const FloatView &local_sh, const IndexView &local_senders,
    const IndexView &local_receivers,
    const LocalEnergyReverseWorkspace &workspace, bool multihead) const {
  if (n >= blocks_.size() || workspace.blocks.size() != blocks_.size())
    throw std::runtime_error("SO3LR local reverse block index out of range");
  const std::size_t last = blocks_.size() - 1;
  FloatView seed_inv;
  FloatView seed_ev;
  if (n == last) {
    cast_device(workspace.head_seed,
                multihead ? workspace.heads.combined_input_grad
                          : workspace.heads.energy_input_grad);
    seed_inv = workspace.head_seed;
    seed_ev = workspace.final_ev_seed;
  } else {
    // Block n+1 returned d/d(its input); turn that into d/d(block n output).
    scale_input_gradient(n + 1, blocks_[n + 1]->grad_inv(workspace.blocks[n + 1]));
    seed_inv = blocks_[n + 1]->grad_inv(workspace.blocks[n + 1]);
    seed_ev = blocks_[n + 1]->grad_ev(workspace.blocks[n + 1]);
  }
  const FloatView ev_input =
      n == 0 ? workspace.initial_ev : blocks_[n - 1]->final_ev(workspace.blocks[n - 1]);
  blocks_[n]->launch_reverse_device(reverse_block_input(n, workspace), ev_input,
                                    local_distances, local_sh, local_senders,
                                    local_receivers, seed_inv, seed_ev,
                                    workspace.blocks[n]);
}

void KokkosLocalEnergyReverse::launch_shared_radial_reverse_device(
    const FloatView &distances, const LocalEnergyReverseWorkspace &workspace,
    const FloatView &output) const {
  constexpr std::size_t maximum = 8;
  const std::size_t layers = blocks_.size();
  if (!workspace.shared_radial_geometry || layers == 0 || layers > maximum)
    throw std::runtime_error("dev12 shared radial VJP mode/depth mismatch");
  Kokkos::Array<FloatView, maximum> basis_terms, cutoff_terms;
  for (std::size_t b = 0; b < layers; ++b) {
    basis_terms[b] = workspace.blocks[b].attention.grad_radial_basis;
    cutoff_terms[b] = workspace.blocks[b].attention.attention_reverse.grad_cutoff;
  }
  const auto basis = workspace.combined_grad_basis;
  const auto cutoff = workspace.combined_grad_cutoff;
  // Dedicated outputs make repeated evaluation idempotent: do not overwrite
  // any per-block adjoint with its own accumulated sum.
  Kokkos::parallel_for("dev12_sum_radial_basis_adjoints",
      Kokkos::RangePolicy<>(0, basis.extent(0)),
      KOKKOS_LAMBDA(const std::size_t flat) {
        float sum = 0.0f;
        for (std::size_t b = 0; b < layers; ++b) sum += basis_terms[b](flat);
        basis(flat) = sum;
      });
  Kokkos::parallel_for("dev12_sum_cutoff_adjoints",
      Kokkos::RangePolicy<>(0, cutoff.extent(0)),
      KOKKOS_LAMBDA(const std::size_t edge) {
        float sum = 0.0f;
        for (std::size_t b = 0; b < layers; ++b) sum += cutoff_terms[b](edge);
        cutoff(edge) = sum;
      });
  blocks_[0]->launch_radial_reverse_device(distances, basis, cutoff,
                                           workspace.blocks[0], output);
  ++workspace.radial_vjp_calls;
}

void KokkosLocalEnergyReverse::launch_block0_forward_device(
    const Int64View &atomic_numbers, const FloatView &local_distances,
    const FloatView &local_sh, const IndexView &local_senders,
    const IndexView &local_receivers,
    const LocalEnergyReverseWorkspace &workspace) const {
  launch_block_forward_device(0, atomic_numbers, local_distances, local_sh,
                              local_senders, local_receivers, workspace);
}

void KokkosLocalEnergyReverse::launch_block1_forward_device(
    const FloatView &local_distances, const FloatView &local_sh,
    const IndexView &local_senders, const IndexView &local_receivers,
    const LocalEnergyReverseWorkspace &workspace) const {
  launch_block_forward_device(1, Int64View(), local_distances, local_sh,
                              local_senders, local_receivers, workspace);
}

void KokkosLocalEnergyReverse::launch_block2_forward_device(
    const FloatView &local_distances, const FloatView &local_sh,
    const IndexView &local_senders, const IndexView &local_receivers,
    const LocalEnergyReverseWorkspace &workspace) const {
  launch_block_forward_device(2, Int64View(), local_distances, local_sh,
                              local_senders, local_receivers, workspace);
}

void KokkosLocalEnergyReverse::launch_block2_reverse_device(
    const FloatView &local_distances, const FloatView &local_sh,
    const IndexView &local_senders, const IndexView &local_receivers,
    const LocalEnergyReverseWorkspace &workspace) const {
  launch_block_reverse_device(2, local_distances, local_sh, local_senders,
                              local_receivers, workspace, false);
}

void KokkosLocalEnergyReverse::launch_block2_multihead_reverse_device(
    const FloatView &local_distances, const FloatView &local_sh,
    const IndexView &local_senders, const IndexView &local_receivers,
    const LocalEnergyReverseWorkspace &workspace) const {
  launch_block_reverse_device(2, local_distances, local_sh, local_senders,
                              local_receivers, workspace, true);
}

void KokkosLocalEnergyReverse::launch_block1_reverse_device(
    const FloatView &local_distances, const FloatView &local_sh,
    const IndexView &local_senders, const IndexView &local_receivers,
    const LocalEnergyReverseWorkspace &workspace) const {
  launch_block_reverse_device(1, local_distances, local_sh, local_senders,
                              local_receivers, workspace);
}

void KokkosLocalEnergyReverse::launch_block0_reverse_device(
    const FloatView &local_distances, const FloatView &local_sh,
    const IndexView &local_senders, const IndexView &local_receivers,
    const LocalEnergyReverseWorkspace &workspace) const {
  launch_block_reverse_device(0, local_distances, local_sh, local_senders,
                              local_receivers, workspace);
}

void KokkosLocalEnergyReverse::launch_owned_energy_head_reverse_device(
    const Int64View &atomic_numbers, const IndexView &owned_mask,
    const LocalEnergyReverseWorkspace &workspace) const {
  const std::size_t inv_width = dims_.invariant_width;
  const std::size_t nodes = atomic_numbers.extent(0);
  if (owned_mask.extent(0) != nodes)
    throw std::runtime_error("SO3LR owned energy mask shape mismatch");
  cast_device(workspace.head_input, blocks_.back()->final_inv(workspace.blocks.back()));
  heads_.launch_device(workspace.head_input, atomic_numbers, 0.0, workspace.heads);
  heads_.launch_energy_reverse_device(atomic_numbers, workspace.heads);
  const auto gradient = workspace.heads.energy_input_grad;
  Kokkos::parallel_for(
      "so3lr_mask_energy_head_to_owned_nodes",
      Kokkos::RangePolicy<>(0, nodes * inv_width),
      KOKKOS_LAMBDA(const std::size_t flat) {
        const std::size_t node = flat / inv_width;
        if (owned_mask(node) == 0) gradient(flat) = 0.0f;
      });
  Kokkos::deep_copy(workspace.final_ev_seed, 0.0f);
}

void KokkosLocalEnergyReverse::launch_output_heads_device(
    const Int64View &atomic_numbers,
    const LocalEnergyReverseWorkspace &workspace) const {
  cast_device(workspace.head_input, blocks_.back()->final_inv(workspace.blocks.back()));
  heads_.launch_device(workspace.head_input, atomic_numbers, 0.0, workspace.heads);
}

void KokkosLocalEnergyReverse::launch_distributed_charge_correction_device(
    double charge_correction,
    const LocalEnergyReverseWorkspace &workspace) const {
  const auto raw = workspace.heads.raw_charges;
  const auto partial = workspace.heads.partial_charges;
  Kokkos::parallel_for(
      "so3lr_local_distributed_charge_correction",
      Kokkos::RangePolicy<>(0, raw.extent(0)),
      KOKKOS_LAMBDA(const std::size_t node) {
        partial(node) = raw(node) + charge_correction;
      });
}

void KokkosLocalEnergyReverse::launch_owned_multihead_reverse_device(
    const Int64View &atomic_numbers, const IndexView &owned_mask,
    const Kokkos::View<double *> &energy_seeds, const Kokkos::View<double *> &partial_charge_seeds,
    const Kokkos::View<double *> &hirshfeld_seeds, double global_charge_seed_mean,
    const LocalEnergyReverseWorkspace &workspace,
    const Kokkos::View<double *> &c6_seeds) const {
  const std::size_t inv_width = dims_.invariant_width;
  const std::size_t nodes = atomic_numbers.extent(0);
  if (owned_mask.extent(0) != nodes || energy_seeds.extent(0) != nodes ||
      partial_charge_seeds.extent(0) != nodes ||
      hirshfeld_seeds.extent(0) != nodes)
    throw std::runtime_error("SO3LR local multihead seed shape mismatch");
  heads_.launch_multihead_reverse_device(
      atomic_numbers, energy_seeds, partial_charge_seeds, hirshfeld_seeds,
      workspace.heads, global_charge_seed_mean, true, c6_seeds);
  const auto gradient = workspace.heads.combined_input_grad;
  Kokkos::parallel_for(
      "so3lr_mask_multihead_to_owned_nodes",
      Kokkos::RangePolicy<>(0, nodes * inv_width),
      KOKKOS_LAMBDA(const std::size_t flat) {
        const std::size_t node = flat / inv_width;
        if (owned_mask(node) == 0) gradient(flat) = 0.0f;
      });
  Kokkos::deep_copy(workspace.final_ev_seed, 0.0f);
}





void KokkosLocalEnergyReverse::zero_selected_adjoint_device(
    const IndexView &nodes, const FloatView &grad_inv,
    const FloatView &grad_ev) const {
  const std::size_t inv_width = dims_.invariant_width;
  const std::size_t ev_width = dims_.equivariant_width;
  Kokkos::parallel_for(
      "so3lr_zero_selected_adjoint_inv",
      Kokkos::RangePolicy<>(0, nodes.extent(0) * inv_width),
      KOKKOS_LAMBDA(const std::size_t flat) {
        const std::size_t item = flat / inv_width;
        const std::size_t channel = flat % inv_width;
        grad_inv(nodes(item) * inv_width + channel) = 0.0f;
      });
  Kokkos::parallel_for(
      "so3lr_zero_selected_adjoint_ev",
      Kokkos::RangePolicy<>(0, nodes.extent(0) * ev_width),
      KOKKOS_LAMBDA(const std::size_t flat) {
        const std::size_t item = flat / ev_width;
        const std::size_t channel = flat % ev_width;
        grad_ev(nodes(item) * ev_width + channel) = 0.0f;
      });
}

const KokkosLocalEnergyReverse::FloatView &
KokkosLocalEnergyReverse::block_final_inv(
    const LocalEnergyReverseWorkspace &workspace, std::size_t index) const {
  return block(index).final_inv(workspace.blocks[index]);
}

const KokkosLocalEnergyReverse::FloatView &
KokkosLocalEnergyReverse::block_final_ev(
    const LocalEnergyReverseWorkspace &workspace, std::size_t index) const {
  return block(index).final_ev(workspace.blocks[index]);
}

const KokkosLocalEnergyReverse::FloatView &
KokkosLocalEnergyReverse::block_grad_inv(
    const LocalEnergyReverseWorkspace &workspace, std::size_t index) const {
  return block(index).grad_inv(workspace.blocks[index]);
}

const KokkosLocalEnergyReverse::FloatView &
KokkosLocalEnergyReverse::block_grad_ev(
    const LocalEnergyReverseWorkspace &workspace, std::size_t index) const {
  return block(index).grad_ev(workspace.blocks[index]);
}

const KokkosLocalEnergyReverse::FloatView &
KokkosLocalEnergyReverse::block_grad_distances(
    const LocalEnergyReverseWorkspace &workspace, std::size_t index) const {
  return block(index).grad_distances(workspace.blocks[index]);
}

const KokkosLocalEnergyReverse::FloatView &
KokkosLocalEnergyReverse::block_grad_sh(
    const LocalEnergyReverseWorkspace &workspace, std::size_t index) const {
  return block(index).grad_sh(workspace.blocks[index]);
}

const KokkosLocalEnergyReverse::FloatView &
KokkosLocalEnergyReverse::embedding_gradient(
    const LocalEnergyReverseWorkspace &workspace) const {
  return blocks_[0]->grad_inv(workspace.blocks[0]);
}

const KokkosLocalEnergyReverse::FloatView &
KokkosLocalEnergyReverse::initial_ev_gradient(
    const LocalEnergyReverseWorkspace &workspace) const {
  return blocks_[0]->grad_ev(workspace.blocks[0]);
}

}  // namespace so3lr::stage6_fp32
