# Compatibility matrix

| Component | Ordinary style status |
|---|---|
| LAMMPS `patch_11Feb2026` | validated host version |
| Later LAMMPS releases | unsupported until rebuilt and validated |
| NVIDIA A100 / Kokkos AMPERE80 | validated development target |
| Bundled Kokkos 5.0.2 in LAMMPS 11Feb2026 | clean build validated |
| Other NVIDIA architectures | source-port path exists; not yet validated |
| AMD/SYCL GPUs | not implemented |
| MPI, one rank per GPU | validated from 1 GPU through the ordinary 16-GPU PME case on four nodes |
| Pair runtime | internal Kokkos/CUDA for cutoff and turbo; use the dedicated LAMMPS Kokkos recipe for thermal |
| Neighbor/Newton mode | `newton on`; full SR and half LR lists requested internally |
| Multi-node execution | ordinary PME validated on four MeluXina nodes with host MPI communication |
| Element mapping Z=1--99 | supported by symbols or atomic numbers |
| Total charge, spin multiplicity | `pair_style so3lr/native/mpi MODEL Q M`; uses the model's charge and spin embeddings |
| `pair_style hybrid` with `NULL` | not implemented |
| Python/JAX/PyTorch during MD | not required |
| Original checkpoint conversion | requires Python, PyTorch, and `so3krates_torch` |

Loading a model checks its architecture against the runtime's
declared capabilities (`so3lr_capabilities.cpp`) and refuses anything outside
them; a checkpoint that fails this check must not be forced into the runtime
format.

Compiling LAMMPS with `PKG_KOKKOS=ON` is required for all styles. Use the
launch settings shown for each example. The built-in `so3lr/current`
compute uses the LAMMPS Kokkos runtime and the [thermal input recipe](THERMAL_CONDUCTIVITY.md).

## `so3lr/tauri`

| Component | Scope |
|---|---|
| Installation | built-in package only |
| Runtime | LAMMPS Kokkos (`-k on`, `atom_style atomic/kk`, `run_style verlet/kk`), one MPI rank per GPU |
| Models | Tauri with explicit C6 head; Tauri-S, -M, -L 2606 LR10 validated |
| Boundary | fully periodic, origin-zero orthorhombic box, edges > 2 × LR cutoff; NPT with `fixedpoint 0 0 0` |
| Charge and spin | neutral singlet |
| Precision | FP32 short-range network, FP64 elsewhere ([TAURI.md](TAURI.md)) |
| GPUs and ranks | A100; 1, 4 and 8 GPUs (two nodes) validated |
| Virial | global; no per-atom virial |

## Green–Kubo (`so3lr/current`)

| Component | Thermal scope |
|---|---|
| Installation | built-in package |
| Model | Tauri-M 2606, NLH, three layers, explicit C6, matched constants |
| Pair style | `so3lr/native/pme` or `so3lr/tauri` (the current is FP64 in both) |
| Boundary and ensemble | fully periodic, origin-zero orthorhombic box, fixed-volume NVE |
| Size and ranks | 3,000-atom cap; four-GPU NVE validated on one node |
| PME | even electrostatic and dispersion dimensions through 128 |
| Forces | use `remove_net_force no` |
| Outputs | extensive total and convective current in eV Å/ps |

## Turbo mode (`so3lr/turbo`)

| Component | Turbo scope |
|---|---|
| `so3lr/turbo`, built into LAMMPS | supported; validated against `so3lr/native/mpi` (VALIDATION.md) |
| Models | every model the ordinary style supports (same pipeline); legacy SO3LR and Tauri-M validated |
| External `so3lr/turbo` plugin | unsupported (separate Kokkos runtime crashed in development) |
| Images | nonperiodic, one rank per independent image, two or more per GPU |
| GPUs | one and four A100s (examples/turbo) |
| Ensembles | NVE validated; NVT should be checked per setup; NPT excluded |
| Global/per-atom virial | not computed by turbo; pressure and per-atom stress excluded |
| Charge and spin multiplicity | per image (`pair_style so3lr/turbo MODEL Q M`) |
| Periodic images | excluded |
