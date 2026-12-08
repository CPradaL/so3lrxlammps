# `so3lr/tauri`: mixed-precision pair style for SO3LR Tauri

`so3lr/tauri` runs SO3LR Tauri models with periodic long range (electrostatic
and C6-dispersion PME), like `so3lr/native/pme`, but evaluates the short-range
neural network in single precision. Everything that decides the trajectory's
accuracy stays in double precision. On an A100 it is about 5× faster than
`so3lr/native/pme` for 24,000 water atoms on one GPU (70 vs ~356 ms per step)
and needs about half the GPU memory, at FP32-level differences in the forces
(below).

Use it for MD of Tauri models in a periodic box. Use `so3lr/native/pme` when
you need a full-FP64 reference, and `so3lr/native/mpi` for finite-range or
non-periodic calculations and the legacy SO3LR model.

## Input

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
timestep        0.0005
fix             integrator all npt temp 300 300 0.05 iso 1 1 0.5 fixedpoint 0 0 0
```

The arguments are those of `so3lr/native/pme`:
`pair_style so3lr/tauri MODEL [mesh NX NY NZ] [dispersion_mesh NX NY NZ] [smearing E D] [profile N] [remove_net_force yes|no]`.
The mesh must suit your cell (see [PME.md](PME.md)); the meshes above are the
ones validated for the 3,000-atom water box (31.1 Å). The 24,000-atom box used
128³ / 64³.

The style needs the LAMMPS Kokkos runtime, one MPI rank per GPU:

```text
lmp -k on g 1 -pk kokkos neigh half newton on comm no sort no atom/map no gpu/aware off -in in.lammps
```

Launch it with `srun`/`mpirun` and one GPU per rank; on several GPUs, the
Kokkos GPU count after `g` must be the number of GPUs each rank sees. The
MeluXina job script in [examples/tauri](../examples/tauri) does this with a
small binding helper (`bind_gpu.py`) and works for one GPU, one node and
several nodes.

`so3lr/native/pme/fp32`, the development name, is registered for the same
class; older inputs keep working.

## Scope

The same as `so3lr/native/pme`:
- a Tauri model with an explicit C6-ratio head (the bundled
  `models/so3lr-tauri-{s,m,l}-2606-lr10.so3lr`);
- neutral singlets;
- a fully periodic orthorhombic box with its origin at (0,0,0), every edge
  longer than twice the model's long-range cutoff;
- with NPT, `fixedpoint 0 0 0`;
- `newton on`; no `pair_style hybrid`; no per-atom virial.

Validated on NVIDIA A100-40GB (Kokkos `AMPERE80`) with LAMMPS `patch_11Feb2026`,
on 1, 4 and 8 GPUs (two nodes). Larger node counts work through the same MPI
decomposition but have not been benchmarked for this style yet
([EVALUATION.md](EVALUATION.md)).

## What runs in single precision

| part | precision |
|---|---|
| short-range network: radial filters, attention (scores, messages), feature MLPs, layer norms, their reverse (forces) | FP32 (FP32 accumulation; segment-sorted attention) |
| neural-network features exchanged between MPI ranks (halo) | FP32 |
| atomic positions, velocities, integration (LAMMPS) | FP64 |
| edge geometry, force and virial assembly | FP64 |
| repulsion, output heads (energy, charges, Hirshfeld and C6 ratios) | FP64 |
| long range: real-space electrostatics and dispersion, both PME meshes and FFTs | FP64 |
| long-range data exchanged between ranks, final accumulators | FP64 |

## Accuracy

Each check compares `so3lr/tauri` with `so3lr/native/pme` (all FP64) on the
same configuration, 3,000-atom water:

| model | energy | max \|ΔF\| | RMS ΔF | virial |
|---|---|---|---|---|
| Tauri-S | 2.2e-7 eV/atom | 6.6e-6 eV/Å | 1.2e-6 eV/Å | 4.0e-7 eV/atom |
| Tauri-M | 1.4e-7 eV/atom | 7.0e-6 eV/Å | 1.4e-6 eV/Å | 1.7e-7 eV/atom |
| Tauri-L | 3.6e-7 eV/atom | 5.6e-6 eV/Å | 9.2e-7 eV/Å | 8.7e-8 eV/atom |

(worst of 1 and 4 GPUs, release-candidate build, default settings.)
Energy conservation: over 300 NVE steps (0.5 fs) the total-energy drift of
`so3lr/tauri` equals that of `so3lr/native/pme` from the same start:
6.85e-6 vs 6.84e-6 eV/atom (S), 5.69e-6 vs 5.67e-6 (M), 6.30e-6 vs 6.33e-6 (L).
Peak GPU memory on 3,000 atoms, one GPU: 1.8 / 2.3 / 4.4 GB (S / M / L)
against 3.4 / 4.6 / 10.0 GB for `so3lr/native/pme`. The
acceptance limits used throughout development were 2e-5 eV/atom (energy),
3e-3 eV/Å (max force), 3e-4 eV/Å (RMS force), 3e-5 eV/atom (virial) and an
NVE drift within 3× FP64's plus 2e-5 eV/atom. Details: [VALIDATION.md](../VALIDATION.md).

## Performance

Tauri-M 2606 LR10, water, NPT, 0.5 fs, A100-40GB, ms per MD step
(paired 600-step runs):

| atoms | 1 GPU | 4 GPUs | 8 GPUs (2 nodes) |
|---|---|---|---|
| 3,000 | 14.5 | 9.2 | — |
| 24,000 | 70.2 | 26.3 | 19.9 |
| 96,000 | — | — | 49.8 |

At 0.5 fs, 9.2 ms/step is ~4.7 ns/day (3,000 atoms, 4 GPUs) and 26.3 ms/step
~1.6 ns/day (24,000 atoms, 4 GPUs). Tauri-S and Tauri-L on 3,000 atoms took
10.0 / 7.6 and 26.8 / 13.2 ms/step on 1 / 4 GPUs (short runs).

Memory: about 440 KiB per atom (24,000 atoms: 11.4 GB on one A100), so an
A100-40GB holds roughly 90,000 Tauri-M atoms. Larger systems need more GPUs;
the style decomposes space across ranks and nodes.

## Heat current

`compute so3lr/current` works with `so3lr/tauri` (needs `remove_net_force no`).
The current is always computed in FP64 by the thermal engine; the pair only
supplies positions and its own energies and forces, which the engine checks
against its own within FP32 limits. See [THERMAL_CONDUCTIVITY.md](THERMAL_CONDUCTIVITY.md).

## Diagnostics and developer switches

The first force call prints one line per optimisation path, for example
`SO3LR_STAGE6_DEV22_GEMM mode=fused` or `SO3LR_STAGE6_DEV19_NEIGHBOR`.
They identify the code path in a log and need no action.

Every optimisation has an environment switch that restores the previous code
path (`=0`), and several have check modes that compare against it. They are
for development and bug reports, not for production:

| variable | default | effect of the non-default value |
|---|---|---|
| `SO3LR_STAGE6_RADIAL_TABLE` | 1 | 0: evaluate the radial basis directly |
| `SO3LR_STAGE6_TILED_REVERSE_ONLY`, `SO3LR_STAGE6_TILED_ALL_BLOCKS` | 1 | 0: earlier attention kernels |
| `SO3LR_STAGE6_SEGMENT_ATTENTION`, `SO3LR_STAGE6_SEGMENT_REVERSE` | 1 | 0: scatter attention |
| `SO3LR_STAGE6_SEGMENT_MAX_EDGES` | 64 | segment length cap |
| `SO3LR_STAGE6_HALO_FP32`, `SO3LR_STAGE6_CHARGE_PACK_DEVICE` | 1 | 0: FP64 halo / host charge packing |
| `SO3LR_STAGE6_DEVICE_NEIGHBOR` | 1 | 0: host neighbour topology |
| `SO3LR_STAGE6_QK_NORM_FUSED`, `SO3LR_STAGE6_GEMM_FUSION` | 1 | 0: unfused kernels |
| `SO3LR_STAGE6_DEV17_CHECK`, `_DEVICE_NEIGHBOR_CHECK`, `_DEV21_CHECK`, `_DEV22_CHECK`, `_TILED_AUDIT` | 0 | 1: run the new and previous path and compare |
| `SO3LR_STAGE6_TILED_PROFILE_EVERY`, `SO3_NATIVE_MPI_PROFILE` | 0 | timing lines |

## Known limits

- Validated only on A100 (sm_80).
- At large rank counts the halo exchanges between ranks dominate the step.
  The PME mesh is not distributed: every rank keeps the whole mesh, so strong
  scaling flattens for large systems at some node count.
- On one GPU, the JAX SO3LR Flash implementation is still ~2.5× faster
  (3,000–24,000 water atoms); its fused per-pair kernels are the next
  development step here. JAX runs on one node only.
