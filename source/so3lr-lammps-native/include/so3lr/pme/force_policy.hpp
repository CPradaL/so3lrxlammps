#pragma once
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace so3lr_pme {
// Input is the MPI sum over owned MODEL forces, never pre-existing atom->f,
// ghost duplicates, or a sum of per-rank means. This is arithmetic, not
// mass-weighted. It reproduces public JAX's without_net_force custom VJP.
inline std::array<double, 3> mean_model_force(
    const std::array<double, 3> &global_sum, std::size_t global_atoms) {
  if (global_atoms == 0)
    throw std::runtime_error("cannot project forces for an empty system");
  std::array<double, 3> result{};
  for (std::size_t c = 0; c < 3; ++c) {
    if (!std::isfinite(global_sum[c]))
      throw std::runtime_error("nonfinite model net force");
    result[c] = global_sum[c] / static_cast<double>(global_atoms);
  }
  return result;
}
} // namespace so3lr_pme
