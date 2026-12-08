# Changelog

## 0.7.1 — 2026-12-05

Follows 0.7.0-rc1 (same LAMMPS host, models and `so3lr/tauri`).

- **New pair style `so3lr/tauri/turbo`**: `so3lr/turbo` with the packed
  molecules evaluated by the single-precision engine of `so3lr/tauri` (the
  interaction blocks); repulsion, per-molecule charge correction, output heads
  and the long-range pairs stay in double precision. Charge and spin per
  molecule as in `so3lr/turbo`. Against the FP64 turbo path, eleven mixed
  molecules (neutral, charged, open-shell), every force call of a 200-step run:
  forces ≤ 2.3e-5 eV/Å, per-atom energies ≤ 6.5e-6 eV. 64 aspirin molecules on
  one A100: Tauri-S 7.1 → 4.5, Tauri-M 9.8 → 5.5, Tauri-L 18.2 → 7.8 ms/step.
  New test `tests/turbo/job_tauri_turbo_check.sh`.
- **Turbo exchange**: the broker moves a force call's graphs and results with
  4 MPI collectives instead of 17, and the turbo example and test scripts use
  Open MPI shared memory between the molecules' ranks (`OMPI_MCA_btl=self,sm,tcp`;
  TCP loopback before). 64 aspirin molecules, legacy model: 13.7 → 9.8 ms/step,
  results unchanged. `SO3LR_TURBO_PACKED_BROKER=0` gives the previous broker.
  `examples/turbo` selects the style with `SO3LR_TURBO_PAIR`.
- **Heat current 3.5× cheaper**: 3,000 water atoms, four A100, current every
  fifth step with `so3lr/tauri`: 230 → 66 ms/step (one sample 1.08 → 0.28 s);
  the current agrees with the 0.6.1 validation record to ≤ 1.1e-10. Interaction
  blocks evaluated only where the current needs them, GPU buffers kept across
  samples, four instead of seven reverse passes, a threaded lifted-graph build,
  persistent pinned MPI buffers, jointly sized buffers (removes ~120 ms stalls
  on about one sample in five) and a replicated mesh phase; each has a switch
  restoring the previous path (docs/THERMAL_CONDUCTIVITY.md). The exchange
  timing is printed for the first 10 samples and every 100th
  (`SO3LR_CURRENT_EXCHANGE_PROFILE=1`: every sample).

## 0.7.0-rc1 — 2026-12-03

Release candidate for installation and speed tests (docs/EVALUATION.md).

- **New pair style `so3lr/tauri`** (development name `so3lr/native/pme/fp32`,
  still registered): SO3LR Tauri with electrostatic and C6-dispersion PME,
  the short-range network in single precision, everything else (MD state,
  geometry and force assembly, repulsion, output heads, long range, PME,
  accumulators) in double precision. Restructured GPU kernels: radial-basis
  table, segment-sorted attention forward and reverse, fused q/k RMS norm,
  batched head GEMMs with fused filter layers, FP32 feature halos, device-side
  neighbour topology, distributed PME frame exchange and a cuFFT plan cache.
  Tauri-M water on an A100: 24,000 atoms 70.2 ms/step on 1 GPU (FP64 style
  ~356), 26.3 on 4, 19.9 on 8 GPUs (2 nodes); 96,000 atoms 49.8 on 8 GPUs.
  Against FP64 on the same configurations: energy ≤ 4e-7 eV/atom, forces
  ≤ 8e-6 eV/Å, equal NVE drift, for Tauri-S, -M and -L. Built-in only.
- **Tauri models bundled**: `models/so3lr-tauri-{s,m,l}-2606-lr10.so3lr`
  (CC BY-NC 4.0, citation required; models/README.md).
- **Heat current**: `compute so3lr/current` accepts `so3lr/tauri` (the current
  stays FP64; the engine's cross-check against the pair uses FP32 limits and
  is reported in the audit). The lifted-graph build uses a hash index and a
  flat cell list (2.2× faster, identical graph); the repeat reverse pass is
  off unless `SO3LR_CURRENT_REPEAT_CHECK=1`. A sample at 3,000 atoms on four
  A100s: 1.36 → 1.08 s; MD with sampling every fifth step 300 → 243 ms/step
  (FP64 pair) and 233 ms/step (`so3lr/tauri`).
- **Turbo**: the packed GPU workspace is kept across force calls instead of
  being rebuilt each call. Water ×16, aspirin ×64 and alanine ×16 on one A100:
  2.7×, 4.2× and 3.7× faster per step, results unchanged to rounding.
  Validated with Tauri-M (11/11 molecules). `SO3LR_TURBO_PERSISTENT=0` gives
  the previous path.
- Shared PME code changed (distributed backend, plan cache); `so3lr/native/pme`
  is regression-tested against 0.6.1 (VALIDATION.md).

## 0.6.1 — 2026-11-26

- Package the validated multi-node dual-PME source for current Tauri checkpoints.
  The ordinary pair style accepts larger MPI communicators and passed the
  four-node, 16-GPU 24,000-atom NPT test.
- Add the built-in `compute so3lr/current` for Green–Kubo thermal conductivity,
  with periodic GNN response and real-space and reciprocal-space PME terms.
  The bulk validation covers the 3,000-atom Tauri-M water case.
- Include a water fixture, fixed-volume NVT and NVE inputs, a MeluXina launch
  script, online LAMMPS integration and an optional offline analyzer.
- Keep the legacy cutoff and turbo styles, model format, bundled legacy
  weights and checkpoint converters. Document the built-in thermal scope and
  platform-specific installation steps.

## 0.6.0-rc1 — 2026-11-18

- Carry forward the validated descriptor-distance policy and matching reverse
  derivative for current Tauri checkpoints. The model selects the policy.
- Expose independent electrostatic and dispersion PME mesh dimensions. The
  default remains one shared mesh.
- Expose optional mean-force projection in PME MD. Raw conservative forces
  remain the default.
- Export Flax checkpoints using the package's tensor-name table and the
  current scalar angular contraction convention. The PyTorch conversion route
  remains available for legacy PyTorch checkpoints.
- Keep Green–Kubo heat-current development on its own branch in this candidate.

## 0.6.0-dev13 — unreleased compatibility work

- Versioned, model-declared `nlh_tanh_v1` radial-descriptor distance floor,
  with checkpoint-contained pair reference distances and native reverse chain
  rule. Physical distances/cutoffs/angles/NLH/LR are not mapped.
- Both shared and nonshared radial geometry paths use the new rule; atom
  species and descriptor caches are refreshed with each forward callback.
- Flax conversion detects the evaluator's descriptor policy and exports its
  table. Historical files without the policy retain their historical rule.
  Unsupported policy versions/constants/tables are rejected.
- This is a development snapshot, **not a released thermal-conductivity
  implementation**. Assembled PME, MD force-projection policy, distributed
  regressions and complete reciprocal heat current still need release gates.

## 0.5.0-rc2 — 2026-11-09

- **PME dispersion convention**: the whole dispersion real-space residual is
  multiplied by the long-range switch, as in the published SO3LR JAX package.
  rc1 left the C6 long-range remainder unswitched (5.7 meV on 3,000 water
  atoms). Only `dispersion_math.hpp::real_delta` changes.
- Generic PME tests: `tests/pme/make_reference.py` makes a JAX reference for
  any model with a C6-ratio head; `compare_reference.py` checks the model's
  payload hash. The PME example job takes the model and reference as inputs.
- `examples/scaling` runs either style (`PAIR=so3lr/native/pme`);
  `examples/pme/in.water_npt` takes `ELEMENTS`.
- Fresh MeluXina build and full regression: cutoff and turbo against JAX,
  1 vs 4 GPUs, turbo vs ordinary, PME against JAX at 1/2/4/8 ranks, 24k NPT
  on 1–8 GPUs, scaling to 64 GPUs (`VALIDATION.md`). The plugin build of the
  PME style is not yet tested.

## 0.5.0-rc1 — 2026-10-23

- Add explicit `so3lr/native/pme`: electrostatic and C6 dispersion PME,
  real corrections, learned-field derivatives, forces and global virial.
  Neutral singlets, origin-zero orthorhombic 3D PBC, 1/2/4/8 ranks.
- Accepted dev22 plan/workspace reuse, collective candidate epochs, exact
  packed keys/GPU decode, fused reductions and two-worker task split.
  Not distributed FFT; C8/C10 remain finite range; analytical tail off.
- Shared SR radial geometry and valid first-block zero-equivariant folding,
  with matching reverse paths; lower-slack SR growth in the PME adapter.
- Public mesh/smearing settings, opt-in sparse profiling, quiet default,
  per-force-call origin guard and cuFFT linking in both build routes.
- Existing cutoff/turbo APIs, model format and bundled legacy model retained.
  Charge/spin stays available in those modes, not in new PME mode.
- Explicit Flax LR constants convention; optional metadata-only alignment
  writes a new model with byte-identical tensor payload.
- Independent saved JAX point, host/MPI tests, clean-package GPU test job,
  merge guide, provenance and release-gate checklist.
- Status: locally checked RC from passed development parents. Fresh CUDA,
  built-in/plugin and multi-node regression must precede a final tag.

## 0.4.0

Consolidates the two branches that grew from 0.2.0-rc1: the runtime
generalization (0.3.0) and turbo mode (turbo-0.3.0-dev14).

- `so3lr/turbo` (independent images packed on one GPU), with its image
  segmentation, replica bridge and MPI broker, built into LAMMPS next to
  `so3lr/native/mpi`.
- The packed turbo evaluator now runs the same generalized pipeline as
  `so3lr/native/mpi`, with charge correction and its adjoint applied per image,
  so turbo supports every model the ordinary style supports.
- **Total charge and spin multiplicity**:
  - `pair_style so3lr/native/mpi MODEL [charge [multiplicity]]`, and the same
    per image for `so3lr/turbo` (for example through world variables);
  - they feed the model's trained charge and spin embeddings and the
    partial-charge conservation;
  - the embedding is a per-element table built once per run (per image in
    turbo), so it adds no force term and no per-step cost;
  - invalid combinations stop the run; a charged periodic cell gives a
    warning.
- The repulsion setup is shared by both pair styles
  (`so3lr_repulsion_setup.{hpp,cpp}`).
- `tests/turbo/`: turbo against the ordinary style with neutral, charged and
  open-shell molecules. `tests/jaxref` gained `--charge`, `--multiplicity` and
  `--float64-params`, plus references for charged and open-shell molecules.
- MeluXina installer:
  - step 3 builds on a CPU node, linking against the CUDA driver stub (GPU
    nodes load the real driver);
  - it honours `SO3LR_KOKKOS_ARCH`/`SO3LR_CUDA_ARCH`, which were previously
    ignored in favour of a hard-coded AMPERE80;
  - its environment file also loads the runtime modules;
  - new step 4 verifies the installation on a GPU; `00_install_meluxina.sh`
    chains steps 2–4.
- `examples/turbo`: the submit wrappers find `run_meluxina.sh` under Slurm, and
  the runner loads Python for `generate_images.py`.
- Packaging:
  - user-facing README and documentation;
  - `.gitignore` for development material and model files;
  - `tools/update_manifest.sh` builds the manifest over the distributed files.
- The only distributed model is SO3LR, `models/so3lr.so3lr`, re-exported
  from the JAX checkpoint (it matches the JAX reference more closely than the
  0.2.0 conversion).

## 0.3.0

- The runtime reads its widths, interaction depth, attention heads and degree
  layout (including duplicated degrees) from the model's architecture record
  instead of compile-time constants, in every forward and backward kernel and
  in the MPI feature exchanges.
- Capability negotiation: loading a model checks it against a declared table
  of supported architecture features and names every unsupported one, instead
  of failing with `unsupported architecture contract`.
  `so3lr_capability_probe` answers the same question without LAMMPS.
- `export_flax_so3lr.py` exports JAX/flax checkpoints directly to `.so3lr`.
- `tests/jaxref`: single points against the float64 JAX reference, term by
  term.
- `examples/scaling`: strong/weak scaling benchmark and per-GPU capacity.
- Fixed the alanine examples, which lacked `comm_modify cutoff 13.0` and
  aborted at the first run.

## turbo-0.3.0-dev14 (parallel branch, merged in 0.4.0)

- Added the independent-image `so3lr/turbo` style and its packed evaluator to
  the compiled-in LAMMPS installation route.
- Preserved `so3lr/native/mpi`, the ordinary external plugin route, the model
  converter, model data, and their existing examples.
- Added neutral, nonperiodic one- and four-GPU MeluXina turbo examples.
- External turbo plugin loading is **not supported**; it previously failed
  because the plugin and LAMMPS had independent Kokkos runtimes.

## 0.2.0-rc1

- freeze the optimized native numerical implementation from stage-3
  optimization dev_12;
- package one source tree for external-plugin and built-in LAMMPS builds;
- add versioned `PKG_SO3LR` integration for LAMMPS 11Feb2026;
- accept element symbols as well as atomic numbers in `pair_coeff`;
- include the validated general SO3LR checkpoint converter and native-format
  verifier;
- add water and C/H/O/N alanine examples;
- accept Kokkos 5 view labels in the compiled-in LAMMPS adapter;
- correct the runtime contract: the pair style uses internal Kokkos/CUDA and
  must not be launched with LAMMPS global Kokkos switches;
- validate 24,000-atom NPT dynamics on eight GPUs across two MeluXina nodes
  using one MPI rank per GPU and conservative host MPI transport;
- include a converted model for authorized collaboration (no longer
  distributed since 0.4.0).
