#pragma once

#include "so3lr/native_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace so3lr::stage6_fp32::radial {

constexpr std::size_t intervals = 4096;
constexpr double bernstein_min = 1.0e-6;

// The native input uses clipped Bernstein functions of exp(-gamma * r).
// Place the first and last polynomial boundaries within the smooth branch.
struct Grid {
  double lower, spacing, upper;
};

class Filter {
 public:
  Filter(const NativeModel &model, std::size_t block, bool invariant)
      : width_(model.arch().dims().invariant_width),
        rbf_(model.arch().dims().rbf_width),
        gamma_(static_cast<float>(model.float64(
            model.tensor("model.radial_embedding.radial_basis_fn.gamma"), 0))) {
    if (!std::isfinite(gamma_) || gamma_ <= 0 || width_ == 0 || rbf_ == 0)
      throw std::runtime_error("Invalid SO3LR radial grid parameters");
    const std::string basis = "model.radial_embedding.radial_basis_fn.";
    b_ = weights(model, basis + "b", {rbf_});
    k_ = indices(model, basis + "k");
    reverse_ = indices(model, basis + "k_rev");
    const std::string stem = "model.euclidean_transformers." + std::to_string(block) +
        (invariant ? ".filter_net_inv" : ".filter_net_ev") + ".mlp_rbf.";
    first_ = weights(model, stem + "0.weight", {width_, rbf_});
    first_bias_ = weights(model, stem + "0.bias", {width_});
    second_ = weights(model, stem + "mlp_rbf_layer_1.0.weight", {width_, width_});
    second_bias_ = weights(model, stem + "mlp_rbf_layer_1.0.bias", {width_});

    const double lower = -std::log1p(-bernstein_min) / gamma_;
    const double upper = std::min(-std::log(bernstein_min) / gamma_,
        std::max(1.55, 1.05 * model.architecture_number("short_range_cutoff_angstrom")));
    if (upper <= lower)
      throw std::runtime_error("Invalid SO3LR radial grid bounds");
    grid_ = {lower, (upper - lower) / intervals, upper};
  }

  std::size_t width() const { return width_; }
  Grid grid() const { return grid_; }

  // Evaluate in double using the FP32 model parameters of dev_1. At a clipped
  // endpoint the slope here is the one-sided slope of the smooth branch.
  std::pair<std::vector<double>, std::vector<double>> evaluate(double r) const {
    std::vector<double> basis(rbf_), dbasis(rbf_);
    const double x = std::clamp(std::exp(-gamma_ * r), bernstein_min, 1.0 - bernstein_min);
    const double logx = std::log(x);
    const double log1mx = std::log1p(-x);
    for (std::size_t k = 0; k < rbf_; ++k) {
      basis[k] = std::exp(b_[k] + k_[k] * logx + reverse_[k] * log1mx);
      dbasis[k] = gamma_ * basis[k] * (-k_[k] + reverse_[k] * x / (1.0 - x));
    }
    std::vector<double> hidden(width_), dhidden(width_);
    for (std::size_t c = 0; c < width_; ++c) {
      double value = first_bias_[c];
      double derivative = 0.0;
      for (std::size_t k = 0; k < rbf_; ++k) {
        const double w = first_[c * rbf_ + k];
        value += w * basis[k];
        derivative += w * dbasis[k];
      }
      const double sigmoid = 1.0 / (1.0 + std::exp(-value));
      hidden[c] = value * sigmoid;
      dhidden[c] = derivative * sigmoid * (1.0 + value * (1.0 - sigmoid));
    }
    std::vector<double> value(width_), slope(width_);
    for (std::size_t c = 0; c < width_; ++c) {
      value[c] = second_bias_[c];
      for (std::size_t k = 0; k < width_; ++k) {
        const double w = second_[c * width_ + k];
        value[c] += w * hidden[k];
        slope[c] += w * dhidden[k];
      }
    }
    return {std::move(value), std::move(slope)};
  }

  // Hermite coefficients stored as [bin][coefficient][channel]. Form the
  // small coefficient differences in FP64 to avoid cancellation in dF/dr.
  std::vector<float> coefficients() const {
    std::vector<float> values(intervals * 4 * width_);
    auto left = evaluate(grid_.lower);
    for (std::size_t bin = 0; bin < intervals; ++bin) {
      auto right = evaluate(grid_.lower + (bin + 1) * grid_.spacing);
      for (std::size_t c = 0; c < width_; ++c) {
        const double delta = right.first[c] - left.first[c];
        const double dl = grid_.spacing * left.second[c];
        const double dr = grid_.spacing * right.second[c];
        const std::size_t offset = bin * 4 * width_ + c;
        values[offset] = left.first[c];
        values[offset + width_] = dl;
        values[offset + 2 * width_] = 3.0 * delta - 2.0 * dl - dr;
        values[offset + 3 * width_] = -2.0 * delta + dl + dr;
      }
      left = std::move(right);
    }
    return values;
  }

 private:
  static std::vector<double> weights(const NativeModel &model, const std::string &name,
                                     const std::vector<std::size_t> &shape) {
    const auto &t = model.tensor(name);
    if (t.shape != shape || t.dtype != "float64")
      throw std::runtime_error("Invalid SO3LR radial tensor " + name);
    std::size_t count = 1;
    for (const auto size : shape) count *= size;
    std::vector<double> data(count);
    for (std::size_t i = 0; i < count; ++i)
      data[i] = static_cast<float>(model.float64(t, i));
    return data;
  }

  std::vector<double> indices(const NativeModel &model, const std::string &name) const {
    const auto &t = model.tensor(name);
    if (t.shape != std::vector<std::size_t>{rbf_} || t.dtype != "int64")
      throw std::runtime_error("Invalid SO3LR radial index tensor " + name);
    std::vector<double> data(rbf_);
    for (std::size_t i = 0; i < rbf_; ++i) data[i] = model.int64(t, i);
    return data;
  }

  const std::size_t width_, rbf_;
  const double gamma_;
  Grid grid_{};
  std::vector<double> b_, k_, reverse_, first_, first_bias_, second_, second_bias_;
};

}  // namespace so3lr::stage6_fp32::radial
