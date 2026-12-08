#pragma once
#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>

namespace so3lr_pme {
// Defaults reproduce the accepted dev22 finite-grid JAX comparison. They are
// not an automatic mesh-accuracy selection. Alternative settings need convergence tests.
struct Settings {
  std::array<int, 3> mesh{128, 128, 128};
  double electro_smearing = 4.0;     // Angstrom, distinct from model charge width
  double dispersion_smearing = 2.0; // Angstrom
  std::size_t profile_every = 0;    // force callbacks, zero disables profiling
  // Match the public JAX MD adapter only when explicitly requested. The
  // default remains the unprojected gradient of the reported model energy.
  bool remove_net_force = false;
  // Zero denotes the default: use the electrostatic mesh.
  std::array<int, 3> dispersion_mesh{};
  const std::array<int, 3>& dispersion_grid() const {
    return dispersion_mesh[0] ? dispersion_mesh : mesh;
  }
};

inline std::size_t unsigned_setting(std::string_view token) {
  std::size_t out = 0;
  const auto result = std::from_chars(token.data(), token.data() + token.size(), out);
  if (token.empty() || result.ec != std::errc() || result.ptr != token.data() + token.size())
    throw std::runtime_error("expected a nonnegative integer, got '" + std::string(token) + "'");
  return out;
}
inline double positive_setting(const char *token) {
  char *end = nullptr;
  const double out = std::strtod(token, &end);
  if (!*token || end == token || *end || !std::isfinite(out) || !(out > 0.0))
    throw std::runtime_error("expected a positive finite smearing length");
  return out;
}
inline Settings parse_settings(int narg, char **arg) {
  Settings result;
  bool mesh_seen = false, dispersion_seen = false, smear_seen = false, profile_seen = false, force_seen = false;
  for (int i = 0; i < narg;) {
    const std::string key = arg[i++];
    if (((key == "mesh" && !mesh_seen) ||
         (key == "dispersion_mesh" && !dispersion_seen)) && narg - i >= 3) {
      auto& grid = key == "mesh" ? result.mesh : result.dispersion_mesh;
      if (key == "mesh") mesh_seen = true;
      else dispersion_seen = true;
      for (int a = 0; a < 3; ++a) {
        const auto value = unsigned_setting(arg[i++]);
        if (value < 4 || value > 512 || value % 2)
          throw std::runtime_error("mesh dimensions must be even integers from 4 through 512");
        grid[a] = static_cast<int>(value);
      }
    } else if (key == "smearing" && !smear_seen && narg - i >= 2) {
      smear_seen = true;
      result.electro_smearing = positive_setting(arg[i++]);
      result.dispersion_smearing = positive_setting(arg[i++]);
    } else if (key == "profile" && !profile_seen && narg - i >= 1) {
      profile_seen = true;
      result.profile_every = unsigned_setting(arg[i++]);
    } else if (key == "remove_net_force" && !force_seen && narg - i >= 1) {
      force_seen = true;
      const std::string value = arg[i++];
      if (value != "yes" && value != "no")
        throw std::runtime_error("remove_net_force expects yes or no");
      result.remove_net_force = value == "yes";
    } else {
      throw std::runtime_error("unknown, duplicate or incomplete PME keyword '" + key + "'");
    }
  }
  return result;
}
} // namespace so3lr_pme
