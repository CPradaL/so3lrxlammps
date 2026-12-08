# Green–Kubo thermal conductivity

The built-in package registers `compute so3lr/current`. It evaluates the microscopic energy current for the native Tauri PME pair style. The input uses ordinary LAMMPS commands to save the current, accumulate its autocorrelation, and integrate it. The running simulation needs no Python ML runtime.

## Supported setup

The bulk validation used double-precision **Tauri-M 2606, energy head 5**, for 3,000 water atoms. The thermal compute accepts up to 3,000 atoms, a supported three-layer NLH model with an explicit C6 head and matching physical constants, and an origin-zero, fully periodic orthorhombic cell. Box edges must be at least 16 Å and strictly longer than twice the model's LR cutoff. Thermal meshes must have even dimensions from 4 to 128. The validated snapshots use one to four A100 GPUs and the NVE pilot uses four on one node. The distinct ordinary PME MD path has multi-node validation through 16 GPUs. See [VALIDATION.md](../VALIDATION.md).

Use `units metal`, `newton on`, `pair_style so3lr/native/pme` or `pair_style so3lr/tauri`, and `remove_net_force no`. The thermal example enables LAMMPS Kokkos with `-k on`, uses `atom_style atomic/kk` and `run_style verlet/kk`, and uses the conservative host neighbor and communication settings in the launch example. `so3lr/current` is available in the built-in installation. Its supported use is fixed-volume NVE after equilibration.

## What the compute returns

```lammps
compute J all so3lr/current com
```

Entries `c_J[1]` through `c_J[3]` are the total Cartesian energy current. Entries `c_J[4]` through `c_J[6]` contain the convective contribution, which is already included in the total. The `com` option uses velocities in the instantaneous mass-weighted center-of-mass frame. The values are **extensive** and have units of eV Å/ps. Use the total current in the autocorrelation.

At a sampled step the compute reads the ordinary pair style's force snapshot and the current velocities. It builds the periodic dependencies of the message-passing graph, evaluates the energy response of the short-range network and the real-space and reciprocal-space long-range terms, then contracts that response with the velocities. It verifies the corresponding energies, forces and strain virial against the ordinary pair outputs. Use this compute directly for transport. The ordinary global virial supplies pressure and is a separate observable.

## Run the water example

Follow the [thermal example](../examples/thermal/README.md) to export Tauri-M, equilibrate at fixed volume and run NVE. The included cell is 31.14836 Å on each side. The model export uses LR cutoff 10 Å and damping 2 Å. The input sets electrostatic/dispersion meshes to 64³/32³ and both smearing lengths to 2 Å. These are explicit settings for the supplied cell.

The sampling interval is five 0.5 fs steps, or 2.5 fs. `fix ave/time` writes each sample, `fix ave/correlate` accumulates the three Cartesian autocorrelations, and `trap()` integrates each one. With the extensive current, the formula for an isotropic fluid is

\[
\kappa(t)=\frac{1}{3 k_{\mathrm B} T^2 V}
\int_0^t \sum_{\alpha=x,y,z}
\langle\delta J_\alpha(0)\delta J_\alpha(\tau)\rangle\,d\tau.
\]

The input uses a fixed reference temperature for its online diagnostic and raw products `J(0)J(t)`. The optional offline analyzer can reproduce that convention exactly. It also subtracts the sample mean and uses the specified mean NVE temperature for the final running integral. Use the NVE box volume in Å³ and the lag spacing in ps. The unit conversion is 1602.176634 from eV/(Å ps K) to W/(m K).

## Production and restart analysis

1. Equilibrate volume with NPT if needed. Choose a representative fixed-volume state, equilibrate it with NVT, then collect current in NVE. Save energy and temperature alongside the current.
2. Check that the correlation and its integral are insensitive to denser sampling. The 2.5 fs cadence was selected for the validated Tauri-M water case. Other models and state points require their own test.
3. Inspect the running integral over several lag windows and compare uncertainty across long, nonoverlapping blocks and independent trajectories. A 10 ps pilot establishes workflow behavior. A conductivity value requires a stable integration region and adequate independent statistics.
4. Keep the raw current and final checkpoint for each segment. `fix ave/correlate` starts a new accumulator when the job restarts. Continue with the original step counter, preserve velocities and write to a new directory. The optional analyzer can reconstruct correlations across consecutive segments from their raw samples and remove the repeated sample at a common boundary. Keep independent trajectories separate.

On four A100s, the 3,000-atom pilot averaged 304 ms per integration step with sampling every fifth step, about 0.14 ns per day. Peak sampled GPU memory was 9.4 GiB per device. The expanded thermal graph and its GNN response are the principal costs. The 0.6.1 validation record covers the current calculation and the short NVE pilot. [LAMMPS Green–Kubo guide](https://docs.lammps.org/Howto_kappa.html) · [LAMMPS correlation fix](https://docs.lammps.org/fix_ave_correlate.html)

## 0.7: `so3lr/tauri` and cost

Since 0.7 the compute also runs with `so3lr/tauri`. The current is still
computed by the FP64 thermal engine; the pair supplies positions, energies,
forces and virial. The engine checks them against its own: to 1e-7 for the
FP64 pair, and within the FP32 limits (1e-4 eV per-atom energy, 3e-3 eV/Å
force, 3e-5 eV × atoms virial) for `so3lr/tauri`. Measured on 3,000 water
atoms: 5.7e-6 eV, 6.8e-6 eV/Å and 6e-4 eV, and the current itself agrees with
the FP64-pair run to 4e-11 on identical positions. With
`SO3LR_CURRENT_AUDIT` set, the deviations appear in every audit record.

The lifted-graph build is 2.2× faster and the repeat reverse pass runs only
with `SO3LR_CURRENT_REPEAT_CHECK=1`. On four A100s a sample costs ~1.08 s
(was 1.36 s); MD with sampling every fifth step takes 243 ms/step with the
FP64 pair and 233 ms/step with `so3lr/tauri` (was 304 ms/step), about
0.18 ns/day. The sampled current is still FP64 and dominates the cost.

## 0.7.1: 3.5× cheaper heat current

The same current, evaluated faster. 3,000 water atoms, Tauri-M, four A100,
`so3lr/tauri`, current every fifth step: 66 ms per MD step (0.7.0-rc1: 230),
about 0.65 ns/day. One sample takes 0.28 s (was 1.08 s): lifted-graph build
41 ms, network forward 53 ms, response 165 ms, real space 18 ms, mesh 6 ms.
Against the 0.6.1 validation record the current agrees to ≤ 1.1e-10 eV Å/ps,
and 100 NVE steps with the FP64 pair reproduce the previous engine's current to
5e-10.

Each change has a switch; setting it to 0 restores the previous path:

| change | switch |
|---|---|
| interaction blocks evaluated only on the lifted nodes the current needs | `SO3LR_CURRENT_DEPTH_PRUNE` |
| GPU session buffers kept across samples | `SO3LR_CURRENT_SESSION_POOL` |
| four reverse passes instead of seven (passes accumulated into the same work-tensor entries are merged) | `SO3LR_CURRENT_MERGE_PASSES` |
| lifted-graph build with a dense node table and threaded neighbour search (up to 8 host threads per rank: give each rank 8 CPU cores) | `SO3LR_CURRENT_FAST_GRAPH` (`SO3LR_CURRENT_GRAPH_THREADS=N` sets the threads) |
| persistent pinned MPI buffers, ghost checks on the GPU | `SO3LR_CURRENT_EXCHANGE_BUFFERS` |
| GPU buffers sized jointly over the ranks (no single-rank rebuild stalls) | `SO3LR_CURRENT_COLLECTIVE_POOL` |
| mesh terms evaluated on every rank instead of reduced over ranks | `SO3LR_CURRENT_REPLICATED_MESH` |

The engine prints its exchange timing (`SO3LR_CURRENT_DEV27_EXCHANGE`,
`SO3LR_CURRENT_DEV30_EXCHANGE`) for the first 10 samples and every 100th;
`SO3LR_CURRENT_EXCHANGE_PROFILE=1` prints it on every sample. The 3,000-atom
limit and the FP64 current are unchanged.

With `so3lr/tauri` the compute requires `remove_net_force no`, so the
single-precision network's small net force is not removed and the total
momentum is not exactly conserved. Record it with the current, e.g.

```lammps
variable        px atom mass*vx
variable        py atom mass*vy
variable        pz atom mass*vz
compute         P all reduce sum v_px v_py v_pz
```

and check it before the Green–Kubo analysis.
