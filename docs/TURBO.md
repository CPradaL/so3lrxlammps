# Independent-image turbo mode

`pair_style so3lr/turbo MODEL.so3lr` batches the SO3LR evaluation for several
independent, single-rank LAMMPS partitions on one GPU. Every partition retains
its own atoms, velocities, fixes, integration, log, and trajectory. The broker
gathers each partition's short- and long-range graphs, evaluates a segmented
batch on one GPU, and sends each image's energy and forces back. It synchronizes
once per force evaluation; images cannot advance asynchronously.

Turbo supports every model `so3lr/native/mpi` supports: since 0.4.0 its
packed evaluator runs the same
generalized pipeline as the ordinary style, with the charge constraint applied
per image. Each image can have its own total charge and spin multiplicity
(see below). Turbo is for **nonperiodic systems only**. It requires at least
two one-rank partitions per GPU. It rejects periodic boundaries and per-atom
virial requests. Do not use it for NPT, for one spatially decomposed system,
or for runs with different force-call schedules among images. Use
`so3lr/native/mpi` for ordinary MD instead.

## Build and load

Turbo is included by `tools/install_into_lammps_source.sh` and built when
LAMMPS is compiled with `PKG_SO3LR=ON`. Both native styles appear in `lmp -h`.
The external `so3lrnativeplugin.so` route remains available for the ordinary
style only. **Do not attempt to build or load an external turbo plugin** from
these sources: an earlier prototype had two Kokkos runtimes and crashed at its
first packed evaluation.

The built-in installation steps in `examples/meluxina` still apply. Use a
*fresh* LAMMPS source and installation directory for this candidate; do not
overlay it on an earlier installation. Before running MD,
check that both `so3lr/native/mpi` and `so3lr/turbo` appear in `lmp -h`.

## LAMMPS input

One image uses ordinary LAMMPS commands, with the turbo style substituted:

```lammps
units           metal
atom_style      atomic
boundary        f f f
read_data       molecule.data
pair_style      so3lr/turbo model.so3lr
pair_coeff      * * C H O N
neighbor        1.0 bin
neigh_modify    every 1 delay 0 check yes
fix             integrator all nve
run             1000
```

Two optional numbers after the model give the image's total charge and spin
multiplicity, as for `so3lr/native/mpi`; the defaults are 0 and 1. With world
variables, every image in a pack can differ:

```lammps
variable        Q world 0 -1 1 0
variable        M world 1 1 1 2
pair_style      so3lr/turbo model.so3lr ${Q} ${M}
```

Each image is checked when the run starts: the charge and multiplicity must
be integers and must match the image's electron count.

`pair_coeff` element names follow LAMMPS atom-type order, just as for the
ordinary style. The example under `examples/turbo` creates image-specific
world variables for image names and velocity seeds. A single-GPU run of four
images uses `lmp -partition 4x1`; it does **not** use four ranks to decompose
one molecule. Four-GPU execution starts four independent groups, each with
its own GPU coordinator and image batch.

## MeluXina example

After a new built-in installation, from any directory:

```bash
export SO3LR_INSTALL_ROOT=/project/home/PROJECT/USER/software/so3lr-lammps-0.7.1
sbatch --account=PROJECT /path/to/release/examples/turbo/submit_1gpu.sh
sbatch --account=PROJECT /path/to/release/examples/turbo/submit_4gpu.sh
```

The default example runs four independent, isolated water-molecule images
per GPU for 1,000 NVE steps. Set `RUN_STEPS`, `SO3LR_MODEL`, or `SO3LR_DATA`
in the submitted environment to change the case;
`SO3LR_TURBO_PAIR=so3lr/tauri/turbo` with
`SO3LR_MODEL=<release>/models/so3lr-tauri-m-2606-lr10.so3lr` runs it on the
single-precision engine. If changing
`IMAGES_PER_GPU`, also pass the matching `sbatch --ntasks` allocation; read
`examples/turbo/README.md` first. The files under each `group_XX/image_XXXX`
are normal LAMMPS outputs for that image. `status.txt` is written only after
every group finishes and every image prints its final marker.

For a production use case, validate the model and chosen integration setup
against separate ordinary `so3lr/native/mpi` runs first.
`tests/turbo/job_turbo_validate.sh` does this for any set of models: eleven
different molecules packed on one GPU, compared image by image with ordinary
single-molecule runs (single point and a short NVE run). The results for this
version are in `VALIDATION.md`.

## Single-precision engine: `so3lr/tauri/turbo` (0.7.1)

`pair_style so3lr/tauri/turbo MODEL.so3lr [charge [multiplicity]]` is
`so3lr/turbo` with the packed molecules evaluated by the single-precision
engine of `so3lr/tauri`: distances, spherical harmonics and the interaction
blocks in FP32 (radial table, segment-sorted attention, fused small GEMMs),
while the repulsion, the per-molecule charge correction, the output heads
(energies, charges, Hirshfeld ratios), the long-range pairs and all
accumulations stay in FP64. Input, partitions, charge and spin per molecule and
the restrictions are those of `so3lr/turbo`; only the style name changes. Use it
with the Tauri models:

```lammps
pair_style      so3lr/tauri/turbo so3lr-tauri-m-2606-lr10.so3lr ${Q} ${M}
pair_coeff      * * C H O
```

Accuracy: eleven molecules in one pack (alanine neutral twice and as a cation
doublet, water, ethanol, a water trimer, acetate −1, methylammonium +1, the
methyl radical, O₂ triplet, H₂O⁺ doublet), Tauri-M, 200 NVE steps, every force
call compared with the FP64 turbo path on the same coordinates: forces
≤ 2.3e-5 eV/Å, per-atom energies ≤ 6.5e-6 eV, charges and Hirshfeld ratios
≤ 1e-6, molecule energies ≤ 7.3e-5 eV. The NVE energy drift equals that of
`so3lr/turbo`. `tests/turbo/job_tauri_turbo_check.sh` repeats this check for
any model (`SO3LR_TURBO_DEV24_CHECK=1` runs the FP64 path beside it on every
call and reports the largest differences).

| one A100, one rank per molecule, 0.1 fs | `so3lr/turbo` ms/step | `so3lr/tauri/turbo` ms/step | speed-up |
|---|---|---|---|
| aspirin ×64, Tauri-S | 7.05 | 4.53 | 1.6× |
| aspirin ×64, Tauri-M | 9.79 | 5.47 | 1.8× |
| aspirin ×64, Tauri-L | 18.2 | 7.79 | 2.3× |
| aspirin ×32, Tauri-M | 7.31 | 4.63 | 1.6× |
| water ×16, Tauri-M | 5.54 | 3.52 | 1.6× |
| alanine ×16, Tauri-M | 20.6 | 10.3 | 2.0× |

64 Tauri-M aspirin molecules at 5.47 ms/step run ~63× faster than the same
molecules one at a time with `so3lr/native/mpi` (5.37 ms/step each).

## Performance (0.7)

Since 0.7 the coordinator keeps its GPU arrays and packed workspace across
force calls; they grow only when a call needs more room (each run prints one
`SO3LR_TURBO_DEV24_BUILD` line per allocation, normally one). One A100,
one rank per molecule, 0.1 fs:

| molecules | 0.6.1 ms/step | 0.7 ms/step | speedup | vs. running them one by one |
|---|---|---|---|---|
| water ×16 (48 atoms) | 17.0 | 6.4 | 2.7× | 13× |
| aspirin ×64 (1,344 atoms) | 57.1 | 13.7 | 4.2× | 24× |
| alanine ×16 (2,592 atoms) | 88.0 | 23.7 | 3.7× | 4.4× |

The model evaluation is now 85–95 % of the coordinator's time; the MPI
exchange and the per-molecule LAMMPS work take the rest.
`SO3LR_TURBO_PERSISTENT=0` restores the 0.6.1 path,
`SO3LR_TURBO_DEV24_CHECK=1` runs both and compares them on every call, and
`SO3LR_TURBO_PROFILE_EVERY=N` prints a time breakdown every N calls.

In 0.7.1 the broker moves a force call's graphs and results with 4 MPI
collectives instead of 17, and the example and test scripts let the
molecules' ranks use shared memory (`OMPI_MCA_btl=self,sm,tcp`; 0.7.0-rc1
used TCP loopback, 7–21 % slower). Legacy model, same cases: water ×16 5.31,
aspirin ×64 9.76, alanine ×16 20.8 ms/step, results unchanged.
`SO3LR_TURBO_PACKED_BROKER=0` restores the previous broker and
`SO3LR_TURBO_DEV32_PROFILE_EVERY=N` prints a per-phase breakdown over all
ranks every N calls. Every molecule needs its own MPI rank, so the CPU cores
of a node bound the molecules per node (64 physical cores on a MeluXina GPU
node); spreading them over a node's four GPUs (`submit_4gpu.sh`) gives more
throughput than packing one GPU.
