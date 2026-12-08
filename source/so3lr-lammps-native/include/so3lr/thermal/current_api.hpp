#pragma once
#include <array>
#include <cstdint>
#include <vector>
namespace so3lr {class NativeModel;}
namespace so3lr::thermal {
struct CurrentParameters {
  std::array<int,3> mesh{32,32,32},dispersion_mesh{32,32,32};
  double short_cutoff=4.5,long_cutoff=12.;
  double electro_smear=4.,dispersion_smear=2.;
  double charge_width=4.,electro_cuton=5.4,dispersion_cuton=10.;
};
inline constexpr std::size_t current_atom_limit=3000;
// Read-only opt-in bridge. Captured from the ORDINARY production force path.
// No pressure/per-atom-stress claim is attached to the spatial-work tensor.
struct PairSnapshot {
  std::uint64_t generation=0;
  std::int64_t timestep=-1;
  const NativeModel* model=nullptr;
  std::array<double,3> lengths{};
  CurrentParameters parameters;
  bool projected=false;
  std::vector<std::int64_t> tags,atomic_numbers;
  std::vector<double> positions,energy,forces;
  std::array<double,6> strain_virial{}; // LOCAL xx yy zz xy xz yz; not C_work
};
} // namespace so3lr::thermal
