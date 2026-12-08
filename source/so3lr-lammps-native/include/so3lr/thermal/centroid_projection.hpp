#pragma once

#include <array>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace so3lr::thermal {

inline bool factorize_current_normalizer() {
  const char* value = std::getenv("SO3LR_CURRENT_FACTORIZE_NORMALIZER");
  if (!value || (value[0] == '1' && value[1] == '\0')) return true;
  if (value[0] == '0' && value[1] == '\0') return false;
  throw std::runtime_error("SO3LR_CURRENT_FACTORIZE_NORMALIZER must be 0 or 1");
}

inline void project_charge_roots(const std::vector<double>& raw, std::vector<double>& projected,
                                 std::size_t atoms, std::size_t roots) {
  if (!atoms || atoms > roots || roots > raw.size() || projected.size() != raw.size() || &raw == &projected)
    throw std::runtime_error("charge projection shape/alias");
  const double mean = std::accumulate(raw.begin(), raw.begin() + atoms, 0.) / atoms;
  for (std::size_t r = 0; r < roots; ++r) projected[r] = raw[r] - mean;
}

// Seven root-seed sums and the three Cartesian first moments of the force
// seed. The caller accumulates only owned roots before the MPI reduction.
using ChargeMoments = std::array<double, 10>;

inline void accumulate_charge_moments(ChargeMoments& moments, const std::array<double, 7>& seed,
                                      const double* root) {
  for (int k = 0; k < 7; ++k) moments[k] += seed[k];
  for (int a = 0; a < 3; ++a) moments[7 + a] += root[a] * seed[0];
}

inline std::array<double, 7> centroid_charge_delta(const ChargeMoments& moments,
                                                   const double* atom, std::size_t atoms) {
  std::array<double, 7> delta{};
  for (int k = 0; k < 7; ++k) delta[k] = -moments[k] / atoms;
  // Shift the lifted force derivative to the canonical image in the work
  // tensor. This restores the image-position moment through the existing
  // transfer rows. A uniform shift does not change the strain virial: the
  // derivatives of a single translated GNN output sum to zero.
  for (int a = 0; a < 3; ++a) delta[4 + a] += (moments[7 + a] - atom[a] * moments[0]) / atoms;
  return delta;
}

} // namespace so3lr::thermal
