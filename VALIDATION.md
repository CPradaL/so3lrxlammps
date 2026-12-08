# Validation

## 0.7.1

### Development validation (each step on its own build, A100-40GB)

Heat current, 3,000 water atoms, Tauri-M LR10, four A100 unless noted; every
step compared with the step before (switch off) and with the 0.6.1 record
(dev_40 audit): energies, forces, work tensor, strain virial and current.

| step | GPU job | current vs previous / vs 0.6.1 record | 100-step FP64 NVE current | ms/step with `so3lr/tauri`, current every 5 steps (old → new) |
|---|---|---|---|---|
| dev_25 depth-pruned blocks | 5528303 | exact (forces 1.4e-13) | — | slower alone (allocation), superseded by dev_26 |
| dev_26 session buffers | 5528610 | 7e-11 | 5e-10 | 232.7 → 182.6 |
| dev_27 lean exchanges | 5529500 | 4.7e-11 | 3e-10 | 189.6 → 163.3 |
| dev_28 four reverse passes | 5529628 | 4.9e-11 / 6.7e-11 | 2.8e-10 | 167.1 → 120.5 |
| dev_29 dense graph build (identical graph, host check) | 5530366 | 7.6e-11 / ~1e-10 | 5.7e-10 | 123.9 → 102.1 |
| dev_30 pinned exchange buffers | 5530417 | 5.3e-11 / 7.0e-11 | 6.2e-10 | 101.0 → 76.6 |
| dev_31 joint buffer sizing, replicated mesh | 5530979 | 5.0e-11 / 1.1e-10 | 5.0e-10 | 75.2 → 66.3 |

Turbo, one A100, one rank per molecule:

| step | job | check | result |
|---|---|---|---|
| dev_32 per-phase profile | 5532602 | MPI transport TCP vs shared memory, identical energies | 1.07–1.21× faster with shared memory |
| dev_33 packed broker | 5532838, 5532839 | every call against the legacy path (forces 8e-15); 0.6.1 turbo-vs-ordinary test (legacy, Tauri-M) | PASS; aspirin ×64 10.75 → 9.76 ms/step |
| dev_34 `so3lr/tauri/turbo` | 5533579, 5533580 | FP64 turbo unchanged (forces 9.5e-15, turbo-vs-ordinary PASS); FP32 vs FP64, eleven mixed molecules, every call of 200 steps: forces 2.3e-5 eV/Å, per-atom energy 6.5e-6 eV, charges 8e-7, Hirshfeld 9e-7, molecule energy 7.3e-5 eV | PASS; 1.6–2.3× faster (TURBO.md) |

### Release gates

Run on the build from the pre-gates archive (assembly 5533653, build 5533654),
A100 40 GB nodes. The source files are identical in this archive.

| Gate | Job | Result | Key numbers |
|---|---|---|---|
| Tauri-M, 1 and 4 GPUs (rc1 gate set) | 5533655 | PASS | FP32 vs FP64 force max 6.7e-6 eV/Å, energy 1.3e-7 eV/atom; NVE drift 5.7e-6 eV/atom (FP64 and FP32); 3k water FP32 13.3 ms/step on 1 GPU, 9.4 ms/step on 4 GPUs |
| Thermal current (dev_31 run) | 5533656 | PASS | 74.3 → 66.4 ms/step (×1.12) with current every 5 steps on 4 GPUs; current max difference 5.0e-10; exchange spikes 3 → 0; single-rank pool rebuilds gone |
| Turbo, legacy model (dev_24 check, FP64, TCP) | 5533657 | PASS | single point and MD match the ordinary style to 8e-16 eV/Å |
| so3lr/tauri/turbo FP32 vs FP64 (11 images, 200 calls) | 5533657 | PASS | force 2.3e-5 eV/Å (limit 3e-3), atom energy 6.5e-6 eV (limit 1e-4), charge 8.7e-7, Hirshfeld 8.7e-7, image energy 7.4e-5 eV (limit 1.6e-2) |

| Example | Job | Result | Key numbers |
|---|---|---|---|
| examples/meluxina/04_verify_installation.sh | 5533697 | PASS | all 6 pair styles and compute so3lr/current registered; JAX reference max\|dF\| 5.4e-7 eV/Å; turbo vs ordinary style max\|dF\| 5.7e-15 eV/Å |
| examples/tauri, 1 GPU | 5533698 | PASS | 3k water, 14.24 ms/step, 3.03 ns/day |
| examples/tauri, 4 GPUs | 5533699 | PASS | 3k water, 9.30 ms/step, 4.64 ns/day |
| examples/turbo, so3lr/turbo default (FP64, 4 images) | 5533700 | PASS | 4.47 ms/step |
| examples/turbo, so3lr/tauri/turbo Tauri-M (FP32, 16 images) | 5533701 | PASS | 3.72 ms/step |

## 0.7.0-rc1

All checks below ran on the **build from this archive** (MeluXina build job
5527739: the archive unpacked into a new directory, LAMMPS `patch_11Feb2026`
at `b1ef9f45`, built with the archive's own `examples/meluxina` scripts), with
default settings, A100-40GB. Earlier development steps were validated the
same way on their own builds (stage 6, dev_11 to dev_24).

### Installation and documented examples

| check | job | result |
|---|---|---|
| assembly: the tree installed by `tools/install_into_lammps_source.sh` equals the development tree file by file; manifest; `tools/validate_release.sh` | 5527738, 5527759 | PASS |
| build from the archive; all six styles registered (`so3lr/tauri`, `so3lr/native/pme/fp32`, `so3lr/native/pme`, `so3lr/native/mpi`, `so3lr/turbo`, `so3lr/current`) | 5527739 | PASS |
| `examples/meluxina/04_verify_installation.sh`: registration, `so3lr/native/mpi` against the JAX reference, turbo against the ordinary style | 5527923 | PASS |
| `examples/tauri/submit_meluxina.sh` exactly as documented, 3,000 water atoms, 2,000 NPT steps | 5527924–26 | PASS: 13.64 ms/step (1 GPU), 9.49 (4 GPUs), 9.18 (8 GPUs, two nodes) |

### `so3lr/tauri` against `so3lr/native/pme`

Water, identical configurations, FP64 style from the same build. Snapshot:
FP32 against FP64 energy, forces and virial after a short NPT run. Audit: every
attention tensor of the FP32 kernels against an FP64 evaluation of the same
step (ratio to tolerance; ≤ 1 passes). NVE: 300 steps at 0.5 fs from the same
start with both styles.

| model, atoms, GPUs | energy (eV/atom) | max \|ΔF\| (eV/Å) | RMS ΔF (eV/Å) | virial (eV/atom) | audit worst ratio | NVE drift FP32 / FP64 (eV/atom) | job |
|---|---|---|---|---|---|---|---|
| S, 3,000, 1 | 2.2e-7 | 6.6e-6 | 1.2e-6 | 4.0e-7 | 0.39 | 6.85e-6 / 6.84e-6 | 5527753 |
| S, 3,000, 4 | 2.1e-7 | 4.7e-6 | 1.0e-6 | 3.9e-7 | 0.28 | 6.84e-6 / 6.84e-6 | 5527753 |
| M, 3,000, 1 | 1.4e-7 | 7.0e-6 | 1.4e-6 | 1.7e-7 | 0.16 | 5.69e-6 / 5.67e-6 | 5527754 |
| M, 3,000, 4 | 1.2e-7 | 5.2e-6 | 1.2e-6 | 1.3e-7 | 0.20 | 5.67e-6 / 5.67e-6 | 5527754 |
| M, 24,000, 8 (two nodes) | 1.4e-7 | 7.2e-6 | 1.4e-6 | 1.9e-7 | 0.28 | 4.84e-6 / 4.83e-6 | 5527756 |
| L, 3,000, 1 | 3.5e-7 | 4.4e-6 | 9.2e-7 | 7.4e-8 | 0.12 | 6.30e-6 / 6.33e-6 | 5527755 |
| L, 3,000, 4 | 3.6e-7 | 5.6e-6 | 9.2e-7 | 8.7e-8 | 0.13 | 6.31e-6 / 6.33e-6 | 5527755 |

Limits: 2e-5 eV/atom (energy), 3e-3 eV/Å (max force), 3e-4 eV/Å (RMS force),
3e-5 eV/atom (virial), NVE drift within 3 × FP64's + 2e-5 eV/atom. Every run
used the release defaults (segment attention, fused q/k norm and GEMMs, device
neighbour topology, radial table) with no `SO3LR_STAGE6_*` variable set.
Peak GPU memory, 3,000 atoms on one GPU, FP32 / FP64: 1.8 / 3.4 GB (S),
2.3 / 4.6 GB (M), 4.4 / 10.0 GB (L).

Timing (development builds, paired 600-step NPT runs, Tauri-M water): 3,000
atoms 14.5 ms/step on 1 GPU and 9.2 on 4; 24,000 atoms 70.2 / 26.3 / 19.9 on
1 / 4 / 8 GPUs; 96,000 atoms 49.8 on 8 GPUs.

### Heat current (`compute so3lr/current`), job 5527757

3,000 water atoms, Tauri-M, against the dev_40 audit (the 0.6.1 thermal code):

| check | result |
|---|---|
| FP64 pair, 4 and 1 ranks: atomic energies, forces, work tensor, strain virial, energy current vs 0.6.1 | ≤ 2.2e-14 eV, 1.3e-13 eV/Å, 2.2e-13, 2.3e-12, 8.3e-11 eV Å/ps |
| lifted graph (nodes, SR edges, LR edges, charge roots) | identical |
| reverse passes per sample | 7 (repeat check off by default) |
| FP32 pair (`so3lr/tauri`), same snapshot: energy current vs FP64 pair | 1.9e-11 eV Å/ps (current ≈ 5,000 eV Å/ps) |
| FP32 pair, 100-step NVE: engine vs pair deviations | 5.9e-6 eV, 6.9e-6 eV/Å, 5.7e-4 eV (limits 1e-4, 3e-3, 0.09) |
| NVE with current every 5 steps, 4 GPUs | 248.6 ms/step (FP64 pair), 229.8 (FP32 pair); 0.6.1: 300 |

The thermal development steps (dev_43, stage-6 dev_23_thermal) additionally
compared current.dat and thermo over 100 NVE steps with the 0.6.1 code
(4e-10 eV Å/ps, 6e-12) and the per-sample phase times.

### Turbo, job 5527758

| check | result |
|---|---|
| persistent workspace vs the 0.6.1 path on every call, 8 aspirin × 300 NVE steps | forces 9.3e-15 eV/Å, atomic energies 5.7e-14 eV, image energies 2.3e-12 eV; one workspace allocation |
| `tests/turbo/job_turbo_validate.sh`, 11 molecules (neutral, charged, open-shell), legacy SO3LR model | 11/11, max \|ΔF\| 1.1e-14 eV/Å, positions after 400 steps within 1.2e-13 Å |
| the same with Tauri-M | 11/11, max \|ΔF\| 5.4e-14 eV/Å, positions within 9.2e-14 Å |

Speed (stage-6 dev_24_turbo, one A100, one rank per molecule): water ×16
17.0 → 6.4 ms/step, aspirin ×64 57.1 → 13.7, alanine ×16 88.0 → 23.7.

### Not run for this candidate

- 10,000-step benchmark campaign on the clean package (the timings above are
  from paired 600-step runs on development builds of the same source);
- installation from GitHub with `00_install_meluxina.sh` (the build above used
  a local mirror of the same LAMMPS commit);
- `so3lr/native/pme` against JAX at 1/2/4/8 ranks on this build (its forces
  match the 0.6.1 thermal engine to 1.3e-13 eV/Å above; the PME code changed
  only in the distributed frame exchange and plan cache);
- the external plugin build (not offered for `so3lr/tauri`);
- `so3lr/tauri` beyond two nodes, and on GPUs other than A100.

## 0.6.1 source basis

The ordinary multi-node PME parent passed the 24,000-atom, 10,000-step
NPT case on four nodes and 16 A100 GPUs (MeluXina job 5491640). Its snapshot
test compared energy, forces and global virial against the eight-rank release
reference using the same coordinates and PME settings. The clean 0.6.0-rc1
campaign separately checked current Tauri S, M and L checkpoint exports.

MeluXina build 5495365 added the built-in thermal compute. Its thermal
snapshot checks passed with one, two and four GPUs, through 3,000 atoms.
The follow-up validated an NVE restart and compared sampled and unsampled
trajectories with the same starting state. The integration path was tested
on a short fixture, and the 3,000-atom pilot accumulated raw current from
20,000 NVE steps on four A100s.

| Bulk Tauri-M thermal pilot check | Result |
|---|---:|
| Snapshot total current, 1 vs 4 GPUs | 2.12e-11 eV Å/ps max difference |
| Sampled vs unsampled forces | 4.50e-12 eV/Å max difference |
| Fine vs production dual PME current | 0.0093% relative difference on one snapshot |
| NVE samples and cadence | 4,001 at 2.5 fs |
| Energy excursion over 10 ps | 3.07e-5 eV/atom |
| Ordinary vs sampled step time on four GPUs | 22 ms vs 304 ms |
| Peak sampled GPU memory with current on | 9.4 GiB per device |

The follow-up 400-step bulk probe (job 5496716) used the same built-in
thermal binary. LAMMPS online integrals agreed with an independent calculation
from the saved current over five short windows to 5.8e-15 W/(m K). A replay
from the midpoint restart agreed across the saved current columns to
7.8e-10 in the recorded units.

The 10 ps pilot establishes heat-current collection, numerical agreement
and runtime at this size. Its Green–Kubo integral is unconverged. Thermal
capabilities outside this validated bulk configuration need separate tests.

The 0.6.1 archive passed checksum, host tests, and built-in source integration
against the pinned clean LAMMPS installation fixture. The GPU results above
come from the accepted source builds recorded in [PROVENANCE.md](PROVENANCE.md).

## 0.6.0-rc1 (MeluXina preflight, 18 November 2026)

Preflight jobs 5470645–5470647 tested the dev16 ordinary pair style and
independent dispersion grid promoted into this candidate. A fresh built-in
LAMMPS build passed 84 gates on 3,000-atom periodic water with Tauri-M
2606 and the standard float64 evaluator from SO3LR
`e13d51b094bd7e2e7b8a4758aacdbafea9e82819`.
The comparison used head 5, a 4.5 Å SR cutoff, a 10 Å LR cutoff,
2 Å dispersion damping, 2/2 Å PME smearing and 64³/32³ meshes.

| Maximum absolute difference across the checked configurations | Value |
|---|---:|
| Potential energy versus JAX | 7.04e-10 eV |
| Force component versus JAX | 1.52e-11 eV/Å |
| Global virial component versus JAX | 5.48e-9 eV |
| Position component, 1 versus 4 GPUs at 200 steps | 1.21e-13 Å |

Both 200-step NVE runs used 0.5 fs steps and explicit mean-force projection.
The step-zero comparison checked both raw and projected forces. The
largest sampled total-energy excursion was 1.17e-5 eV/atom. The clean
archive build and the standalone exporter checks for all three Tauri
sizes are separate release-candidate checks.

## 0.5.0-rc2 (MeluXina, November 2026)

NVIDIA A100-40GB, GCCcore 14.2.0, CUDA 12.8.0, NVHPC 25.3, OpenMPI 5.0.7,
LAMMPS `patch_11Feb2026` with its bundled Kokkos 5.0.2. Everything was built
fresh with `examples/meluxina/00_install_meluxina.sh` (compile step 10.5 min
on a CPU node; step 4 passed). Models: SO3LR, and converted checkpoints with
an explicit C6-ratio head for PME; the latter are not distributed.

### Cutoff and turbo styles: regression of the shared changes

0.5 changes eight shared short-range files (shared radial geometry,
zero-equivariant folding), so every 0.4.0 check was repeated:

| check | cases | worst result |
|---|---|---|
| `tests/jaxref` against float64 JAX (`--float64-params`) | 7 models × 8 systems: alanine, water 3,000, and the six charged/open-shell systems below | 1.7e-10 eV/Å (SO3LR), 1.2e-11 eV/Å (others) |
| 1 GPU vs 4 GPUs | every model, water and alanine cation | ΔE ≤ 1e-12 eV, ΔF ≤ 1.5e-14 eV/Å |
| `so3lr/turbo` vs `so3lr/native/mpi` | 11 images × 7 models | 77/77 pass |
| native unit tests | packed evaluator, replica bridge, MPI broker | pass |

With float64 parameters the neutral SO3LR systems now also agree to ~1e-10
eV/Å (alanine 9.7e-11), which confirms that the old 5e-7 floor below was the
reference's float32 parameters.

### `so3lr/native/pme`

**Against JAX.** The reference is the published SO3LR JAX package's PME
evaluator (`tests/pme/make_reference.py`), float64, 3,000-atom water box (31.2 Å), 128³ mesh, smearing
4/2 Å:

| ranks | energy | max\|dF\| (eV/Å) | global virial |
|---|---|---|---|
| 1, 2, 4 (one node) | 8.5e-10 eV | 5.2e-11 | 5.4e-9 eV |
| 8 (two nodes) | 8.5e-10 eV | 5.2e-11 | 5.4e-9 eV |

The 0.5.0-rc1 code left the C6 part of the dispersion real-space residual
outside the long-range switch; the JAX package switches the whole residual.
That differed by 5.7 meV on this box, all in dispersion; rc2 follows the JAX
convention ([docs/PME.md](docs/PME.md)). The `examples/pme` job (1/2/4 ranks
plus 100 NPT steps) passes from a clean installation.

**PME host and MPI tests** (`tools/validate_pme_host.sh`; frame, task and
candidate helpers at 1/2/4/8 ranks): pass.

**24,000 atoms, 10,000 NPT steps** (0.5 fs, 300 K, 1 bar, `fixedpoint 0 0 0`):
the initial single point on 2, 4 and 8 GPUs agrees with 1 GPU to ΔE ≤ 1.5e-11
eV, ΔF ≤ 2.2e-14 eV/Å, Δvirial ≤ 1.8e-12 eV.

| GPUs | ms/step | final T (K) | final density (g/cm³) |
|---:|---:|---:|---:|
| 1 | 367 | 296.7 | 0.993 |
| 2 | 249 | 297.6 | 0.993 |
| 4 | 142 | 304.5 | 0.991 |
| 8, two nodes | 120 | 300.0 | 0.994 |

Step times include a sorted full-precision trajectory dump every 200 steps.
The generated box is not pre-equilibrated: it heats to ~620 K in the first
0.1 ps and the density, after a minimum of 0.927 g/cm³ at 0.7 ps, is still
rising at 5 ps. These runs show stability and multi-GPU agreement, not the
equilibrium density.

### Throughput

`examples/scaling`, 200 steps, three repetitions; atom-steps/s for SO3LR:

| system | 1 GPU | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| 24k strong | 73k | 264k | 407k | 571k | 750k | 884k |
| 96k strong | | 272k | 503k | 865k | 1.35M | 1.74M |
| 192k strong | | | 513k | 940k | 1.59M | 2.26M |
| 12k per GPU, weak | 72k | 258k | 510k | 941k | 1.47M | 3.04M |

The cutoff style is 0–13% faster than 0.4.0 at most points. For a medium C6
model, PME reaches 86% of the cutoff style's throughput on 1 GPU, 69% on 4 and
55% on 8 (24k atoms); 192k atoms run on 8 GPUs at 51%.

**Not yet tested:** the external-plugin build of the PME style
([docs/RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md), gate 6).

## 0.4.0 validation

Everything below ran on MeluXina: NVIDIA A100-40GB, GCCcore 14.2.0,
CUDA 12.8.0, NVHPC 25.3, OpenMPI 5.0.7, LAMMPS `patch_11Feb2026` with its
bundled Kokkos 5.0.2. The model is SO3LR, exported from the JAX checkpoint
with `tools/checkpoint_conversion/export_flax_so3lr.py`.

### Against the JAX reference

`tests/jaxref`: a LAMMPS single point (`in.single_point`) compared atom by atom
with the float64 JAX implementation (`so3lr_reference.py`). Besides energies
and forces, the debug dump compares every term: network energy, repulsion,
partial charges, Hirshfeld ratios and the long-range energy.

**Neutral systems** (alanine peptide, 162 atoms, non-periodic; liquid water,
3,000 atoms, periodic):

| system | max\|dF\| (eV/Å) | network energy | partial charges |
|---|---|---|---|
| alanine | 5.4e-7 | 2.0e-14 | 2.2e-15 |
| water | 1.3e-6 | 3.3e-14 | 2.9e-15 |

Every network term agrees to ~1e-14; the ~5e-7 eV/Å floor in the total force
is most likely the reference's own precision. The JAX checkpoint is stored in
float32, and the reference evaluates it without converting. Dense layers
promote the weights against float64 activations, but some operations use the
float32 parameters directly. `so3lr_reference.py --float64-params` casts the
checkpoint to float64 before use. With it, the runtime agrees to ~1e-10 eV/Å
on every system in the next table. These two neutral references were made
without the flag.

**Charged and open-shell systems**, references with `--float64-params`:

| system | charge, multiplicity | max\|dF\| (eV/Å) |
|---|---|---|
| alanine peptide cation | +1, doublet | 1.3e-10 |
| acetate | −1, singlet | 4.4e-11 |
| methylammonium | +1, singlet | 5.9e-11 |
| methyl radical | 0, doublet | 1.0e-11 |
| O2 | 0, triplet | 6.7e-12 |
| H2O+ | +1, doublet | 1.9e-11 |

Partial charges agree to ≤ 2e-15 e. The charge and spin embedding table
alone, computed on the CPU (`so3lr_charge_spin_table`), matches the
reference's `ChargeSpinEmbedSparse` to ≤ 3e-15. The input checks refuse a
non-integer charge, a multiplicity below 1, a multiplicity whose parity does
not match the electron count, and more unpaired electrons than electrons.

### Multi-GPU consistency

The same single point on 1 and on 4 GPUs (feature and adjoint exchanges
between ranks; for a charged system, the composition reduced over ranks):

| system | energy | max\|dF\| (eV/Å) |
|---|---|---|
| water, 3,000 atoms, periodic | identical | 6.6e-15 |
| alanine cation doublet | identical | 5.6e-15 |

### `so3lr/turbo` against `so3lr/native/mpi`

`tests/turbo/job_turbo_validate.sh`. Eleven images in one pack on one GPU:
- the alanine peptide twice (neutral) and once as a cation doublet;
- a water molecule, ethanol and a cyclic water trimer;
- acetate, methylammonium, the methyl radical, O2 (triplet) and H2O+.

Each image has its own charge and multiplicity. Every image was compared with
the same molecule run alone through the ordinary style, first as a single
point and then after 400 NVE steps (0.5 fs, same seed). The worst image:

| quantity | max difference |
|---|---|
| single-point energy | 3.6e-12 eV |
| single-point force | 6.9e-15 eV/Å |
| positions after 400 steps | 9.4e-14 Å |
| total energy after 400 steps | 1.8e-11 eV |

Native unit tests for turbo:
- **packed evaluator:** four water clusters in one pack against the
  single-rank evaluator, one cluster at a time. Forces agree to 3.2e-15 eV/Å,
  atomic energies to 2.8e-14 eV, and the per-image charge sum is zero to
  4.7e-15.
- **replica bridge:** trajectory difference 3e-22 Å.
- **MPI broker:** 4 ranks; forces agree to 5.6e-15 eV/Å.

The turbo examples (`examples/turbo`) completed on 1 GPU (4 images) and on
4 GPUs (16 images, one GPU per group).

### Regression between versions

The same ten single points with the 0.3.0 and the 0.4.0 builds agree to
≤ 1.1e-14 eV/Å. That is the run-to-run level of the order-dependent atomic
additions in the reductions.

### Installation

`examples/meluxina/00_install_meluxina.sh` was run end to end from a copy of
exactly the distributed files, into an empty directory:
- **step 2:** cloned LAMMPS from GitHub and installed the sources;
- **step 3:** built on a CPU node in 9 minutes;
- **step 4:** passed all of its checks on a GPU in under a minute.

`tools/validate_release.sh` (shell syntax, Python compilation, the element-map
unit test, turbo source integration, the manifest) passes without a GPU.

### Earlier release gates (0.2.0)

- compiled-in LAMMPS build with bundled Kokkos 5.0.2; `so3lr/native/mpi`
  registered without an external plugin;
- the built-in installer applies cleanly to an unmodified LAMMPS
  `patch_11Feb2026` checkout and refuses a second installation;
- 3,000-atom water on one and two GPUs, energies and forces agreeing to
  numerical precision;
- 24,000-atom, 10,000-step NPT runs on 1, 2 and 4 GPUs, and on 8 GPUs across
  two nodes: 888.094 s loop time, 301.318 K final temperature,
  1.054965 g cm⁻³ final density, no dangerous neighbour-list builds;
- the C/H/O/N alanine peptide with element symbols in `pair_coeff`.

The 0.2.0 alanine inputs lacked `comm_modify cutoff 13.0` and could not run
as shipped (`Custom neighbor list cutoff too large for communication
cutoff`). Every input sets it since 0.3.0.
