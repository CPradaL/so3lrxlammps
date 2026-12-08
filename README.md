# so3lr-lammps 0.7.1

Native GPU implementation of the **SO3LR** machine-learned force fields,
including **SO3LR Tauri**, for [LAMMPS](https://www.lammps.org). Forces come
from hand-written C++/CUDA/Kokkos kernels: no Python, JAX or PyTorch runs
during a simulation.

> **0.7.1** follows the 0.7.0-rc1 release candidate: a single-precision turbo
> style, faster turbo exchange and a 3.5× cheaper heat current
> ([CHANGELOG.md](CHANGELOG.md)). Installation and speed tests:
> [docs/EVALUATION.md](docs/EVALUATION.md).

The package provides five pair styles and the built-in `so3lr/current`
compute for Green–Kubo thermal conductivity.

| pair style | for | long range | parallelism |
|---|---|---|---|
| `so3lr/tauri` | **new:** MD with SO3LR Tauri models in a periodic box; mixed precision, the fastest style | electrostatic PME + C6 dispersion PME, with the model's real-space terms | spatial decomposition, one MPI rank per GPU, multi-node |
| `so3lr/native/pme` | the same physics in full double precision (reference) | as `so3lr/tauri` | as `so3lr/tauri` |
| `so3lr/native/mpi` | one system of any size, finite-range long-range terms; the original SO3LR model; molecules without periodic boundaries | electrostatics and dispersion to the model's cutoff | spatial decomposition, multi-node |
| `so3lr/turbo` | many small, independent molecules at once (conformer or replica sampling) | cutoff, as `so3lr/native/mpi` | one LAMMPS partition per molecule, many molecules packed on one GPU |
| `so3lr/tauri/turbo` | **new in 0.7.1:** as `so3lr/turbo` with the `so3lr/tauri` single-precision engine; Tauri models | as `so3lr/turbo` | as `so3lr/turbo` |

## What is new in 0.7.1

- **`so3lr/tauri/turbo`**: turbo on the single-precision engine of
  `so3lr/tauri`, for the Tauri models: 1.6–2.3× faster than `so3lr/turbo`
  (64 Tauri-M aspirin molecules on one A100: 5.5 ms/step), forces within
  2.3e-5 eV/Å of the FP64 path, charged and open-shell molecules included.
  [docs/TURBO.md](docs/TURBO.md)
- **Turbo exchange**: 4 instead of 17 MPI collectives per force call and
  shared-memory MPI in the turbo scripts: `so3lr/turbo` 1.4× faster than in
  0.7.0-rc1, results unchanged.
- **Thermal conductivity**: the heat current is 3.5× cheaper (3,000 water
  atoms, sampling every fifth step: 230 → 66 ms/step), the current itself
  unchanged. [docs/THERMAL_CONDUCTIVITY.md](docs/THERMAL_CONDUCTIVITY.md)

## What is new in 0.7

- **`so3lr/tauri`**: the short-range network runs in single precision on
  restructured GPU kernels; positions, integration, long range, PME and all
  accumulations stay in double precision. Energies agree with the FP64 style
  to ≤ 4e-7 eV/atom and forces to ≤ 8e-6 eV/Å, with the same NVE energy
  drift. About 5× faster than `so3lr/native/pme` for 24,000 water atoms on one
  A100, and about half the memory. [docs/TAURI.md](docs/TAURI.md)
- **Tauri models bundled**: Tauri-S, -M and -L (2606, 10 Å long-range export).
- **Thermal conductivity**: `compute so3lr/current` now also runs with
  `so3lr/tauri`, and a heat-current sample is 1.3× cheaper.
- **Turbo**: 2.7–4.2× faster per step; validated with Tauri-M.

Details: [CHANGELOG.md](CHANGELOG.md).

## Requirements

- LAMMPS `patch_11Feb2026` (commit `b1ef9f45`), the validated host version;
- an NVIDIA GPU with CUDA, cuBLAS and cuFFT (validated on A100, Kokkos `AMPERE80`);
- MPI, CMake ≥ 3.20, a C++20 compiler supported by LAMMPS's bundled Kokkos;
- LAMMPS built with `PKG_KOKKOS=ON` and `PKG_SO3LR=ON` (built-in package).
  `so3lr/tauri` and `so3lr/current` run in the LAMMPS Kokkos runtime
  (`-k on`); `so3lr/native/mpi`, `so3lr/native/pme` and `so3lr/turbo` use
  their internal Kokkos runtime and are launched without it.

## Installation

### On MeluXina

From a login node, inside this directory:

```bash
examples/meluxina/00_install_meluxina.sh
```

It detects your Slurm account and a project directory, asks for confirmation,
and submits three chained jobs:
1. fetch LAMMPS and add SO3LR to it;
2. compile on a CPU node;
3. check the result on a GPU: all pair styles and `so3lr/current`
   registered, single points against the JAX reference, and a short turbo run.

When they finish:

```bash
source <install root>/use-lammps-so3lr.env     # modules, PATH, LD_LIBRARY_PATH
lmp -h | grep so3lr
```

Options and manual steps: [examples/meluxina/README.md](examples/meluxina/README.md).
Use a new installation directory for each version.

### Anywhere else

```bash
git clone --branch patch_11Feb2026 --depth 1 https://github.com/lammps/lammps.git lammps-11Feb2026
tools/install_into_lammps_source.sh lammps-11Feb2026
cmake -S lammps-11Feb2026/cmake -B build \
  -D CMAKE_BUILD_TYPE=Release -D BUILD_MPI=ON -D BUILD_SHARED_LIBS=ON \
  -D PKG_KOKKOS=ON -D PKG_SO3LR=ON \
  -D Kokkos_ENABLE_CUDA=ON -D Kokkos_ENABLE_SERIAL=ON -D Kokkos_ARCH_AMPERE80=ON \
  -D CMAKE_CXX_COMPILER=$PWD/lammps-11Feb2026/lib/kokkos/bin/nvcc_wrapper
cmake --build build --parallel 16 && cmake --install build
```

Set `Kokkos_ARCH_*` for your GPU. Compiler, MPI and CUDA details are in
[docs/INSTALL_BUILTIN.md](docs/INSTALL_BUILTIN.md). `so3lr/tauri`, turbo and
thermal conductivity need this built-in installation; the external plugin
([docs/INSTALL_PLUGIN.md](docs/INSTALL_PLUGIN.md)) covers only the cutoff
and FP64 PME styles.

## Usage

### Periodic Tauri MD: `so3lr/tauri`

```lammps
units           metal
atom_style      atomic/kk
atom_modify     map array sort 0 0.0
boundary        p p p
newton          on
read_data       water.data
run_style       verlet/kk
pair_style      so3lr/tauri models/so3lr-tauri-m-2606-lr10.so3lr mesh 64 64 64 dispersion_mesh 32 32 32 smearing 2.0 2.0 remove_net_force yes
pair_coeff      * * H O                 # element of each atom type, in type order
neighbor        1.0 bin
neigh_modify    every 1 delay 0 check yes
comm_modify     cutoff 11.0             # long-range cutoff (10 Å) + skin
fix             integrator all npt temp 300 300 0.05 iso 1 1 0.5 fixedpoint 0 0 0
```

One MPI rank per GPU, LAMMPS Kokkos enabled
(`-k on g 1 -pk kokkos neigh half newton on comm no sort no atom/map no gpu/aware off`).
[examples/tauri](examples/tauri) has the input and a MeluXina job script for
1 GPU, 4 GPUs and two nodes.

Scope: Tauri models (they have the C6-ratio head the PME dispersion needs),
neutral singlets, a fully periodic orthorhombic box with its origin at (0,0,0)
and every edge longer than twice the long-range cutoff; with NPT keep
`fixedpoint 0 0 0`. Choose the PME meshes for your cell
([docs/PME.md](docs/PME.md)). For a full-FP64 reference, replace
`so3lr/tauri` by `so3lr/native/pme`: the same input and launch line work, and
this is how the two styles were compared in validation.

### Finite-range and non-periodic: `so3lr/native/mpi`

```lammps
units           metal
atom_style      atomic
newton          on
read_data       system.data
pair_style      so3lr/native/mpi models/so3lr.so3lr
pair_coeff      * * C H O N
neighbor        1.0 bin
neigh_modify    every 1 delay 0 check yes
comm_modify     cutoff 13.0            # required: the long-range list is 12 Å
```

Launch with one MPI rank per GPU:

```bash
mpirun -np 1 lmp -in in.lammps                                              # 1 GPU
srun --ntasks=8 --ntasks-per-node=4 --gpus-per-task=1 --gpu-bind=single:1 lmp -in in.lammps   # 2 nodes
```

Element symbols are case-insensitive; atomic numbers are also accepted.
Two optional numbers after the model give the total charge and spin
multiplicity (defaults 0 and 1), for example
`pair_style so3lr/native/mpi models/so3lr.so3lr -1 2` for an anion doublet.

### Green–Kubo thermal conductivity

`compute J all so3lr/current com` supplies the extensive heat current to
LAMMPS `fix ave/correlate`, with `so3lr/tauri` or `so3lr/native/pme`
(`remove_net_force no`). The current itself is always computed in double
precision. [examples/thermal](examples/thermal) has equilibration, sampling,
online integration and an optional analyzer; see
[docs/THERMAL_CONDUCTIVITY.md](docs/THERMAL_CONDUCTIVITY.md).

### Many molecules on one GPU: `so3lr/turbo`

Each molecule is its own LAMMPS partition (one MPI rank) with its own data,
fixes and output; the style batches all partitions on a GPU into one
evaluation per step:

```lammps
variable        DATA world mol_a.data mol_b.data mol_c.data mol_d.data
variable        Q    world 0 -1 1 0
variable        M    world 1 1 1 2
boundary        f f f
read_data       ${DATA}
pair_style      so3lr/turbo models/so3lr.so3lr ${Q} ${M}
pair_coeff      * * C H O N
```

```bash
mpirun -np 4 lmp -partition 4x1 -in in.turbo
```

See [docs/TURBO.md](docs/TURBO.md) and [examples/turbo](examples/turbo).

## Models

| file | model | use with |
|---|---|---|
| `models/so3lr-tauri-{s,m,l}-2606-lr10.so3lr` | SO3LR Tauri S / M / L, Z = 1–85 | `so3lr/tauri`, `so3lr/native/pme` (and the cutoff and turbo styles) |
| `models/so3lr.so3lr` | original SO3LR, Z = 1–99 | `so3lr/native/mpi`, `so3lr/turbo` |

The Tauri weights are under CC BY-NC 4.0. **If you use the models, cite the
SO3LR papers** listed in [models/README.md](models/README.md):
Kabylda et al., arXiv:2611.06237 (2026), <https://doi.org/10.48550/arXiv.2611.06237>;
Kabylda et al., J. Am. Chem. Soc. 147, 33723 (2025), <https://doi.org/10.1021/jacs.5c09558>.

Other checkpoints are converted once with
[tools/checkpoint_conversion](tools/checkpoint_conversion)
([docs/MODEL_CONVERSION.md](docs/MODEL_CONVERSION.md)).

## Performance

`so3lr/tauri`, Tauri-M, water, NPT, 0.5 fs, A100-40GB, ms per step:

| atoms | 1 GPU | 4 GPUs | 8 GPUs (2 nodes) |
|---|---|---|---|
| 3,000 | 14.5 | 9.2 | — |
| 24,000 | 70.2 | 26.3 | 19.9 |
| 96,000 | — | — | 49.8 |

9.2 ms/step is ~4.7 ns/day. At ~440 KiB per atom, an A100-40GB should hold
about 90,000 Tauri-M atoms (estimate; 24,000 atoms use 11.4 GB).
`so3lr/turbo`: 64 aspirin molecules on one A100 take 13.7 ms per step, 24×
the throughput of running them one after another. Earlier figures for the
FP64 styles and the scaling scripts are in [examples/scaling](examples/scaling).

## Examples and tests

| directory | content |
|---|---|
| `examples/tauri` | `so3lr/tauri` water NPT, MeluXina job script (1 GPU, 4 GPUs, 2 nodes) |
| `examples/water`, `examples/alanine` | first runs with the cutoff style: periodic water, an isolated peptide |
| `examples/pme` | FP64 PME check against JAX and an NPT run |
| `examples/thermal` | Tauri-M water equilibration, NVE heat-current sampling, online integration, optional offline analysis |
| `examples/turbo` | turbo on 1 and 4 GPUs |
| `examples/scaling` | strong/weak scaling benchmark |
| `examples/meluxina` | installation and checkpoint conversion jobs |
| `tests/jaxref`, `tests/pme`, `tests/turbo` | single points against the JAX reference; PME host/MPI tests; turbo against the ordinary style |

`tools/validate_release.sh` runs the static checks and the PME host tests (no
GPU needed).

## Documentation

- [docs/TAURI.md](docs/TAURI.md): `so3lr/tauri`, precision, accuracy, performance
- [docs/EVALUATION.md](docs/EVALUATION.md): tests for this release candidate
- [docs/INSTALL_BUILTIN.md](docs/INSTALL_BUILTIN.md), [docs/INSTALL_PLUGIN.md](docs/INSTALL_PLUGIN.md): building
- [docs/PME.md](docs/PME.md): PME settings
- [docs/TURBO.md](docs/TURBO.md): turbo mode
- [docs/THERMAL_CONDUCTIVITY.md](docs/THERMAL_CONDUCTIVITY.md): heat current and Green–Kubo
- [docs/MODEL_CONVERSION.md](docs/MODEL_CONVERSION.md): checkpoints to `.so3lr`
- [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md): what is supported and validated
- [VALIDATION.md](VALIDATION.md), [CHANGELOG.md](CHANGELOG.md), [PROVENANCE.md](PROVENANCE.md),
  [docs/RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md)

## Status and license

See [VALIDATION.md](VALIDATION.md) for what was tested and
[LICENSE_STATUS.md](LICENSE_STATUS.md) for the licenses of the source and models.
