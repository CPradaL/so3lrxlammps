// SO3LR_STAGE6_DEV12_DISTRIBUTED_PME
// Included at the end of so3lr_pme.cpp, after the electrostatic and
// dispersion backends. It reuses their device functions unchanged: the real
// deltas, Lagrange assignment, wavevectors, Dev19 spectral modes and the C6
// self/background terms. Arithmetic per pair and per mesh point is the same
// as in the dev14 bridge; only the pair source and the row ownership differ.
#include "so3lr/pme/distributed_pme.hpp"

namespace so3lr_pme::distributed {
// Named (not anonymous) namespace: nvcc extended lambdas need an enclosing
// function with external linkage.
namespace detail {
struct EnergyPack {
  double v[2];
};

// One thread per LR edge (unique half pair). Conventions follow the native
// LR kernel: `radial` is dE/dr, the pair vector times radial/r is added to the
// sender and subtracted from the receiver, and the same vector is stored as
// the pair force used for the virial.
struct RealDelta {
  using value_type = EnergyPack;
  Int64View z;
  View reference_c6, q, h, c, vectors;
  IndexView senders, receivers;
  View energy, q_gradient, h_gradient, c_gradient, forces, pair_forces;
  std::size_t nodes;
  double ke, electro_smearing, electro_on, cutoff, bohr, hartree, scale,
      dispersion_smearing, dispersion_on;

  KOKKOS_INLINE_FUNCTION void init(value_type &s) const { s.v[0] = s.v[1] = 0.0; }
  KOKKOS_INLINE_FUNCTION void join(value_type &d, const value_type &s) const {
    d.v[0] += s.v[0];
    d.v[1] += s.v[1];
  }
  KOKKOS_INLINE_FUNCTION void operator()(std::size_t pair, value_type &sum) const {
    const std::size_t i = senders(pair), j = receivers(pair);
    if (i >= nodes || j >= nodes || i == j) return;
    const double dx = vectors(3 * pair), dy = vectors(3 * pair + 1), dz = vectors(3 * pair + 2);
    const double r = ::sqrt(dx * dx + dy * dy + dz * dz);
    if (!(r > 1.e-12) || r >= cutoff) return;

    double v, dv;
    so3lr_pme::real_reduction::real_delta(r, electro_smearing, electro_on, cutoff, v, dv);
    const double qi = q(i), qj = q(j);
    const double electro = ke * qi * qj * v;
    double radial = ke * qi * qj * dv;

    double dispersion = 0.0, dhi = 0.0, dhj = 0.0, dci = 0.0, dcj = 0.0;
    const std::int64_t zi = z(i) - 1, zj = z(j) - 1;
    const std::int64_t table = static_cast<std::int64_t>(reference_c6.extent(0));
    if (zi >= 0 && zj >= 0 && zi < table && zj < table) {
      // The alpha references are unused by the delta; 1.0 fills their slots.
      const auto e = so3lr_pme::dispersion::real_delta(
          r, h(i), h(j), c(i), c(j), 1.0, 1.0, reference_c6(zi), reference_c6(zj),
          bohr, hartree, scale, dispersion_smearing, dispersion_on, cutoff);
      dispersion = e.v;
      radial += e.d[0];
      dhi = e.d[1];
      dhj = e.d[2];
      dci = e.d[3];
      dcj = e.d[4];
    }

    const double half = 0.5 * (electro + dispersion);
    Kokkos::atomic_add(&energy(i), half);
    Kokkos::atomic_add(&energy(j), half);
    Kokkos::atomic_add(&q_gradient(i), ke * qj * v);
    Kokkos::atomic_add(&q_gradient(j), ke * qi * v);
    Kokkos::atomic_add(&h_gradient(i), dhi);
    Kokkos::atomic_add(&h_gradient(j), dhj);
    Kokkos::atomic_add(&c_gradient(i), dci);
    Kokkos::atomic_add(&c_gradient(j), dcj);
    const double fx = radial * dx / r, fy = radial * dy / r, fz = radial * dz / r;
    pair_forces(3 * pair) += fx;
    pair_forces(3 * pair + 1) += fy;
    pair_forces(3 * pair + 2) += fz;
    Kokkos::atomic_add(&forces(3 * i), fx);
    Kokkos::atomic_add(&forces(3 * i + 1), fy);
    Kokkos::atomic_add(&forces(3 * i + 2), fz);
    Kokkos::atomic_add(&forces(3 * j), -fx);
    Kokkos::atomic_add(&forces(3 * j + 1), -fy);
    Kokkos::atomic_add(&forces(3 * j + 2), -fz);
    sum.v[0] += electro;
    sum.v[1] += dispersion;
  }
};

double frame_sum(const View &frame, std::size_t atoms, int column, const char *label) {
  double result = 0.0;
  Kokkos::parallel_reduce(
      std::string(label), Kokkos::RangePolicy<>(0, atoms),
      KOKKOS_LAMBDA(const std::size_t i, double &s) { s += frame(5 * i + column); }, result);
  return result;
}
}  // namespace detail

RealEnergy add_real_delta(const Int64View &atomic_numbers, const View &reference_c6,
                          const View &charges, const View &hirshfeld, const View &c6_ratios,
                          const View &vectors, const IndexView &senders,
                          const IndexView &receivers, std::size_t pairs,
                          const so3lr::PhysicalLongRangeParameters &p,
                          const Settings &settings, const EdgeTargets &t) {
  const std::size_t nodes = atomic_numbers.extent(0);
  require(pairs <= senders.extent(0) && pairs <= receivers.extent(0) &&
              3 * pairs <= vectors.extent(0) && charges.extent(0) >= nodes &&
              hirshfeld.extent(0) >= nodes && c6_ratios.extent(0) >= nodes &&
              t.atomic_energy.extent(0) >= nodes && t.charge_gradient.extent(0) >= nodes &&
              t.hirshfeld_gradient.extent(0) >= nodes && t.c6_gradient.extent(0) >= nodes &&
              t.atomic_forces.extent(0) >= 3 * nodes &&
              t.pair_force_vectors.extent(0) >= 3 * pairs && reference_c6.extent(0) > 0,
          "SO3LR_STAGE6_DEV12 real-space view sizes");
  require(p.cutoff > p.electrostatic_cuton && p.cutoff > p.dispersion_cuton && p.ke > 0. &&
              p.bohr > 0. && p.hartree > 0. && settings.electro_smearing > 0. &&
              settings.dispersion_smearing > 0.,
          "SO3LR_STAGE6_DEV12 real-space parameters");
  detail::EnergyPack sum{{0.0, 0.0}};
  if (pairs == 0) return {};
  const detail::RealDelta functor{atomic_numbers, reference_c6, charges, hirshfeld, c6_ratios, vectors,
                          senders, receivers, t.atomic_energy, t.charge_gradient,
                          t.hirshfeld_gradient, t.c6_gradient, t.atomic_forces,
                          t.pair_force_vectors, nodes, p.ke, settings.electro_smearing,
                          p.electrostatic_cuton, p.cutoff, p.bohr, p.hartree,
                          p.dispersion_scale, settings.dispersion_smearing,
                          p.dispersion_cuton};
  Kokkos::parallel_reduce("so3lr_dev12_real_delta", Kokkos::RangePolicy<>(0, pairs), functor, sum);
  RealEnergy out;
  out.electro = sum.v[0];
  out.dispersion = sum.v[1];
  return out;
}

std::size_t pack_owned(const View &positions, const View &charges, const View &c6_ratios,
                       const Int64View &atomic_numbers, const View &reference_c6,
                       std::size_t nlocal, const View &packet) {
  require(positions.extent(0) >= 3 * nlocal && charges.extent(0) >= nlocal &&
              c6_ratios.extent(0) >= nlocal && atomic_numbers.extent(0) >= nlocal &&
              packet.extent(0) >= 5 * nlocal && reference_c6.extent(0) > 0,
          "SO3LR_STAGE6_DEV12 owned packet sizes");
  const auto z = atomic_numbers;
  const auto table = reference_c6;
  std::size_t bad = 0;
  Kokkos::parallel_reduce(
      "so3lr_dev12_pack_owned", Kokkos::RangePolicy<>(0, nlocal),
      KOKKOS_LAMBDA(const std::size_t i, std::size_t &count) {
        const std::int64_t zi = z(i) - 1;
        const bool known = zi >= 0 && zi < static_cast<std::int64_t>(table.extent(0));
        const double reference = known ? table(zi) : 0.0;
        const double x = positions(3 * i), y = positions(3 * i + 1), w = positions(3 * i + 2);
        const double qi = charges(i), ci = c6_ratios(i);
        const bool ok = known && Kokkos::isfinite(x) && Kokkos::isfinite(y) &&
                        Kokkos::isfinite(w) && Kokkos::isfinite(qi) && Kokkos::isfinite(ci) &&
                        Kokkos::isfinite(reference) && ci > 0.0 && reference > 0.0;
        packet(5 * i) = x;
        packet(5 * i + 1) = y;
        packet(5 * i + 2) = w;
        packet(5 * i + 3) = qi;
        packet(5 * i + 4) = ok ? ::sqrt(reference * ci) : 0.0;
        if (!ok) ++count;
      },
      bad);
  return bad;
}

MeshResult add_mesh(const View &frame, std::size_t atoms, std::size_t first,
                    std::size_t nlocal, const Int64View &atomic_numbers,
                    const View &reference_c6, const std::array<double, 3> &lengths,
                    const so3lr::PhysicalLongRangeParameters &lr,
                    so3lr_pme::workspace::Workspace &workspace, const OwnedTargets &t) {
  require(atoms > 0 && frame.extent(0) >= 5 * atoms && first + nlocal <= atoms &&
              atomic_numbers.extent(0) >= nlocal && t.energy.extent(0) >= nlocal &&
              t.charge.extent(0) >= nlocal && t.c6.extent(0) >= nlocal &&
              t.forces.extent(0) >= 3 * nlocal && reference_c6.extent(0) > 0,
          "SO3LR_STAGE6_DEV12 mesh view sizes");
  for (int a = 0; a < 3; ++a)
    require(std::isfinite(lengths[a]) && lengths[a] > 2. * lr.cutoff,
            "SO3LR_STAGE6_DEV12 minimum-image cell contract");
  const auto &settings = workspace.settings;
  MeshResult out;
  Exec exec;
  const auto z = atomic_numbers;
  const auto table = reference_c6;
  const auto energy = t.energy, charge = t.charge, c6 = t.c6, forces = t.forces;
  const double total_charge = detail::frame_sum(frame, atoms, 3, "so3lr_dev12_total_charge");
  const double total_pseudo = detail::frame_sum(frame, atoms, 4, "so3lr_dev12_total_c6_pseudocharge");
  require(std::abs(total_charge) < 1.e-7, "SO3LR_STAGE6_DEV12 globally nonneutral charge");

  // Electrostatics: the dev14 evaluate_electrostatic_delta mesh part.
  {
    const auto start = workspace.mark();
    Geometry g{};
    g.volume = 1.;
    for (int a = 0; a < 3; ++a) {
      g.cell[3 * a + a] = lengths[a];
      g.inverse[3 * a + a] = 1. / lengths[a];
      g.mesh[a] = settings.mesh[a];
      g.volume *= lengths[a];
    }
    const Parameters p{lr.electrostatic_sigma, settings.electro_smearing,
                       lr.electrostatic_cuton, lr.cutoff, lr.ke};
    const std::size_t points = std::size_t(g.mesh[0]) * g.mesh[1] * g.mesh[2];
    const std::size_t frequencies = std::size_t(g.mesh[0]) * g.mesh[1] * (g.mesh[2] / 2 + 1);
    View rho = workspace.real("mesh_rho", points), phi = workspace.real("mesh_phi", points);
    Complex spectrum = workspace.complex("mesh_spectrum", frequencies);
    Kokkos::deep_copy(rho, 0.);
    Kokkos::parallel_for(
        "so3lr_dev12_electro_assignment", Kokkos::RangePolicy<Exec>(exec, 0, atoms),
        KOKKOS_LAMBDA(std::size_t i) {
          double pos[3] = {frame(5 * i), frame(5 * i + 1), frame(5 * i + 2)}, w[3][4], dw[3][4];
          int indices[3][4];
          assignment(g, pos, indices, w, dw);
          const double qi = frame(5 * i + 3);
          for (int x = 0; x < 4; ++x)
            for (int y = 0; y < 4; ++y)
              for (int zz = 0; zz < 4; ++zz) {
                const std::size_t idx =
                    (std::size_t(indices[0][x]) * g.mesh[1] + indices[1][y]) * g.mesh[2] +
                    indices[2][zz];
                Kokkos::atomic_add(&rho(idx), qi * w[0][x] * w[1][y] * w[2][zz]);
              }
        });
    workspace.prepare_fft(g.mesh, exec.cuda_stream());
    const auto forward = workspace.forward(), backward = workspace.backward();
    exec.fence();
    fft_check(cufftExecD2Z(forward, rho.data(), spectrum.data()), "dev12 electro forward");
    exec.fence();
    const double bg_energy =
        -p.ke * pi * p.smearing * p.smearing * total_charge * total_charge / g.volume;
    so3lr_pme::spectral::VirialPack moments;
    Kokkos::parallel_reduce(
        "so3lr_dev12_electro_spectral", Kokkos::RangePolicy<Exec>(exec, 0, frequencies),
        so3lr_pme::spectral::SpectralMoments<Complex, Dev19ElectroMode>{spectrum,
                                                                         Dev19ElectroMode{g, p}},
        moments);
    for (int a = 0; a < 6; ++a) out.electro_virial[a] = moments.v[a] + (a < 3 ? bg_energy : 0.);
    exec.fence();
    fft_check(cufftExecZ2D(backward, spectrum.data(), phi.data()), "dev12 electro backward");
    exec.fence();
    const double self_coefficient = ::sqrt(2. / pi) / p.smearing;
    Kokkos::parallel_reduce(
        "so3lr_dev12_electro_gather_owned", Kokkos::RangePolicy<Exec>(exec, 0, nlocal),
        KOKKOS_LAMBDA(std::size_t i, double &s) {
          const std::size_t row = first + i;
          double pos[3] = {frame(5 * row), frame(5 * row + 1), frame(5 * row + 2)}, w[3][4],
                 dw[3][4], gradient_grid[3] = {0., 0., 0.};
          int indices[3][4];
          assignment(g, pos, indices, w, dw);
          double potential = 0.;
          for (int x = 0; x < 4; ++x)
            for (int y = 0; y < 4; ++y)
              for (int zz = 0; zz < 4; ++zz) {
                const std::size_t idx =
                    (std::size_t(indices[0][x]) * g.mesh[1] + indices[1][y]) * g.mesh[2] +
                    indices[2][zz];
                const double value = phi(idx);
                potential += value * w[0][x] * w[1][y] * w[2][zz];
                gradient_grid[0] += value * dw[0][x] * w[1][y] * w[2][zz];
                gradient_grid[1] += value * w[0][x] * dw[1][y] * w[2][zz];
                gradient_grid[2] += value * w[0][x] * w[1][y] * dw[2][zz];
              }
          const double qi = frame(5 * row + 3);
          const double raw = potential / g.volume;
          const double correction = -self_coefficient * qi -
                                    2. * pi * p.smearing * p.smearing * total_charge / g.volume;
          const double e = .5 * p.ke * qi * (raw + correction);
          energy(i) += e;
          charge(i) += p.ke * (raw + correction);
          for (int c = 0; c < 3; ++c) {
            double gradient = 0.;
            for (int axis = 0; axis < 3; ++axis)
              gradient += gradient_grid[axis] * g.mesh[axis] * g.inverse[3 * c + axis];
            forces(3 * i + c) += -p.ke * qi * gradient / g.volume;
          }
          s += e;
        },
        out.electro_energy);
    out.electro_ms = workspace.elapsed(start, workspace.mark());
  }

  // Dispersion: the dev14 dispersion_correction mesh part, in Bohr units.
  {
    const auto start = workspace.mark();
    const double bohr = lr.bohr, hartree = lr.hartree;
    const double smear = settings.dispersion_smearing / bohr;
    Geometry g{};
    g.volume = 1.;
    for (int a = 0; a < 3; ++a) {
      g.cell[3 * a + a] = lengths[a] / bohr;
      g.inverse[3 * a + a] = bohr / lengths[a];
      g.mesh[a] = settings.dispersion_grid()[a];
      g.volume *= lengths[a] / bohr;
    }
    const std::size_t points = std::size_t(g.mesh[0]) * g.mesh[1] * g.mesh[2];
    const std::size_t frequencies = std::size_t(g.mesh[0]) * g.mesh[1] * (g.mesh[2] / 2 + 1);
    View rho = workspace.real("mesh_rho", points), phi = workspace.real("mesh_phi", points);
    Complex spectrum = workspace.complex("mesh_spectrum", frequencies);
    Kokkos::deep_copy(rho, 0.);
    Kokkos::parallel_for(
        "so3lr_dev12_c6_assignment", Kokkos::RangePolicy<Exec>(exec, 0, atoms),
        KOKKOS_LAMBDA(std::size_t i) {
          double pos[3] = {frame(5 * i) / bohr, frame(5 * i + 1) / bohr, frame(5 * i + 2) / bohr},
                 w[3][4], dw[3][4];
          int indices[3][4];
          assignment(g, pos, indices, w, dw);
          const double qi = frame(5 * i + 4);
          for (int x = 0; x < 4; ++x)
            for (int y = 0; y < 4; ++y)
              for (int zz = 0; zz < 4; ++zz) {
                const std::size_t idx =
                    (std::size_t(indices[0][x]) * g.mesh[1] + indices[1][y]) * g.mesh[2] +
                    indices[2][zz];
                Kokkos::atomic_add(&rho(idx), qi * w[0][x] * w[1][y] * w[2][zz]);
              }
        });
    workspace.prepare_fft(g.mesh, exec.cuda_stream());
    const auto forward = workspace.forward(), backward = workspace.backward();
    exec.fence();
    fft_check(cufftExecD2Z(forward, rho.data(), spectrum.data()), "dev12 C6 forward");
    exec.fence();
    const double bg = so3lr_pme::dispersion::c6_background(smear);
    const double self = so3lr_pme::dispersion::c6_self(smear);
    const double bgE = hartree * bg * total_pseudo * total_pseudo / g.volume;
    so3lr_pme::spectral::VirialPack moments;
    Kokkos::parallel_reduce(
        "so3lr_dev12_c6_spectral", Kokkos::RangePolicy<Exec>(exec, 0, frequencies),
        so3lr_pme::spectral::SpectralMoments<Complex, so3lr_pme::dispersion::Dev19DispersionMode>{
            spectrum, so3lr_pme::dispersion::Dev19DispersionMode{g, smear, hartree}},
        moments);
    for (int a = 0; a < 6; ++a) out.dispersion_virial[a] = moments.v[a] + (a < 3 ? bgE : 0.);
    exec.fence();
    fft_check(cufftExecZ2D(backward, spectrum.data(), phi.data()), "dev12 C6 backward");
    exec.fence();
    Kokkos::parallel_reduce(
        "so3lr_dev12_c6_gather_owned", Kokkos::RangePolicy<Exec>(exec, 0, nlocal),
        KOKKOS_LAMBDA(std::size_t i, double &s) {
          const std::size_t row = first + i;
          double pos[3] = {frame(5 * row) / bohr, frame(5 * row + 1) / bohr,
                           frame(5 * row + 2) / bohr},
                 w[3][4], dw[3][4], grad[3] = {0., 0., 0.};
          int indices[3][4];
          assignment(g, pos, indices, w, dw);
          double potential = 0.;
          for (int x = 0; x < 4; ++x)
            for (int y = 0; y < 4; ++y)
              for (int zz = 0; zz < 4; ++zz) {
                const std::size_t idx =
                    (std::size_t(indices[0][x]) * g.mesh[1] + indices[1][y]) * g.mesh[2] +
                    indices[2][zz];
                const double v = phi(idx);
                potential += v * w[0][x] * w[1][y] * w[2][zz];
                grad[0] += v * dw[0][x] * w[1][y] * w[2][zz];
                grad[1] += v * w[0][x] * dw[1][y] * w[2][zz];
                grad[2] += v * w[0][x] * w[1][y] * dw[2][zz];
              }
          const double qi = frame(5 * row + 4);
          const double reference = table(z(i) - 1);
          const double corrected = potential / g.volume - self * qi - 2. * bg * total_pseudo / g.volume;
          const double e = -.5 * hartree * qi * corrected;
          energy(i) += e;
          c6(i) += -hartree * corrected * reference / (2. * qi);
          for (int component = 0; component < 3; ++component) {
            double derivative = 0.;
            for (int axis = 0; axis < 3; ++axis)
              derivative += grad[axis] * g.mesh[axis] * g.inverse[3 * component + axis];
            forces(3 * i + component) += hartree * qi * derivative / (g.volume * bohr);
          }
          s += e;
        },
        out.dispersion_energy);
    out.dispersion_ms = workspace.elapsed(start, workspace.mark());
  }
  for (double v : out.electro_virial) require(std::isfinite(v), "SO3LR_STAGE6_DEV12 nonfinite electro mesh virial");
  for (double v : out.dispersion_virial) require(std::isfinite(v), "SO3LR_STAGE6_DEV12 nonfinite C6 mesh virial");
  require(std::isfinite(out.electro_energy) && std::isfinite(out.dispersion_energy),
          "SO3LR_STAGE6_DEV12 nonfinite mesh energy");
  return out;
}
}  // namespace so3lr_pme::distributed
