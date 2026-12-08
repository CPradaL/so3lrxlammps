# Source provenance

## 0.7.1

Assembled by `SOL3R_stage_6_flash/release_071/assemble_071.sh` from a clean
LAMMPS `patch_11Feb2026` tree (commit
`b1ef9f45934826495efe9b442b39e9c74e20095d`), the 0.6.1 release installer and
the installer chain of 0.7.0-rc1 followed by `dev_25_thermo` … `dev_31_thermo`,
`dev_32_turbo`, `dev_33_turbo`, `dev_34_turbo` and `release_071/install_071.py`
(exchange-timing output), each pinned by its `files.sha256`. The result was
mapped into this layout on top of the 0.7.0-rc1 archive and re-installed into a
second clean tree, identical file by file. Development validation of each step:
thermal GPU jobs 5528303, 5528610, 5529500, 5529628, 5530366, 5530417, 5530979;
turbo 5532602, 5532838, 5532839, 5533567, 5533579, 5533580 (VALIDATION.md).
New source files: `src/kokkos_packed_so3lr_evaluator_fp32.cpp`,
`include/so3lr/kokkos_packed_so3lr_evaluator_fp32.hpp`,
`include/so3lr/thermal/graph_policy.hpp`, `include/so3lr/thermal/dense_graph.hpp`;
the other changed files are listed in the assembly record (`changed-files.txt`).
Models, the CMake module and the LAMMPS patch are unchanged.

## 0.7.0-rc1

Assembled by `SOL3R_stage_6_flash/rc1/assemble_rc1.sh` (MeluXina jobs 5527738
and 5527759) from a clean LAMMPS `patch_11Feb2026` tree (commit
`b1ef9f45934826495efe9b442b39e9c74e20095d`), the 0.6.1 release installer and
the stage-6 installer chain, applied in this order: `dev_1/install_fp32.py`,
the `install_devN.py` of dev_2 to dev_22 (profiling-only steps have none), `dev_23_thermal/install_dev23_thermal.py`
(including `SOL3R_thermal_conductivity/dev_43/install_dev43.py`),
`dev_24_turbo/install_dev24_turbo.py` and `rc1/install_rc1.py` (defaults,
`so3lr/tauri` name). Each step's files are pinned by its `files.sha256`. The
resulting `src/SO3LR` and `SO3LR.cmake` were mapped back into this layout and
re-installed into a second clean tree, which was identical file by file.

Changed relative to 0.6.1: `src/so3lr_pme.cpp`, `src/kokkos_turbo_replica_bridge.cpp`,
`include/so3lr/pme/pme_workspace.hpp`, `include/so3lr/kokkos_turbo_replica_bridge.hpp`,
four headers in `include/so3lr/thermal/`, `plugins/lammps/compute_so3lr_current.{cpp,h}`,
`integration/lammps_builtin/cmake/Packages/SO3LR.cmake` (one source line) and
`tools/install_into_lammps_source.sh` (two copy lines). New: ten
`src/stage6_fp32_*.cpp`, `include/so3lr/stage6_fp32/`,
`include/so3lr/pme/distributed_pme.hpp` and `distributed_backend.inc`,
`plugins/lammps/pair_so3lr_native_pme_fp32.{cpp,h}`. The CMake patch for
LAMMPS is unchanged. The FP32 style contains no code from the JAX SO3LR
package or its Flash kernels; the JAX implementation was used only as a
performance comparison.

Models: `models/so3lr-tauri-{s,m,l}-2606-lr10.so3lr` were exported from the
public Tauri 2606 checkpoints (upstream SO3LR
`e13d51b094bd7e2e7b8a4758aacdbafea9e82819`) in campaign `rc1-5470957`; their
provenance files list the checkpoint SHA-256s. The legacy `so3lr.so3lr` bytes
are unchanged. Build environment on MeluXina: GCCcore 14.2.0, CUDA 12.8.0,
NVHPC 25.3, OpenMPI 5.0.7, Kokkos 5.0.2 bundled with LAMMPS, `AMPERE80`.

## 0.6.1

The numerical source and built-in CMake module are from the source tree of
MeluXina build 5495365, tested by jobs 5495366, 5495922 and 5495923. That build
combined the multi-node PME parent from build 5491639 with the accepted bulk
thermal backend. The parent passed the 16-GPU NPT campaign in job 5491640.
The upstream reference is SO3LR `e13d51b094bd7e2e7b8a4758aacdbafea9e82819`.
The host LAMMPS commit remains `b1ef9f45934826495efe9b442b39e9c74e20095d`.

The distributed thermal water fixture is the dev 41 benchmark input, SHA-256
`dfda8592761b88ff3bfd21fa73b59ef4e0c9038324b3806fdc879f801fd8404e`.
The documentation, examples, and package validation tools are part of the
0.6.1 archive. Native model files for Tauri are generated from the public
checkpoint rather than included in the archive. The legacy model bytes are
identical to the previous package.

## 0.6.0-rc1

Numerical parent: the accepted dev16 ordinary pair style plus the separate
dispersion mesh validated in campaign `rc1-5470645`. Reference: public SO3LR
`e13d51b094bd7e2e7b8a4758aacdbafea9e82819`. Host: LAMMPS
`patch_11Feb2026`, commit `b1ef9f45934826495efe9b442b39e9c74e20095d`.
The direct exporter incorporates the dev14 scalar contraction rule and
Flax-to-native tensor-name table. The table derives from the SO3Krates
PyTorch port (conversion source SHA-256
`6068cdfdaa9011938d05669a4d48668d0a028f446e272b3e6e86bcb7fe7f23fb`).
The dev36 experimental heat-current evaluator remains in the thermal
development tree. The bundled legacy model bytes are unchanged.

## 0.5.0-rc2

0.5.0-rc1 plus one numerical change, the switched dispersion real-space
residual in `include/so3lr/pme/dispersion_math.hpp` (`docs/MERGE_NOTES_0.5.md`),
and generic PME tests: `tests/pme/make_reference.py` writes a JAX reference for
any model with a C6-ratio head. No model reference or weights other than
`models/so3lr.so3lr` are distributed. Documentation updated with the fresh
MeluXina validation.

## 0.5.0-rc1

Base: preserved 0.4.0 snapshot retrieved 2026-10-09. Numerical parent: accepted
Stage5 dev22 frozen sources, plus the passed 24k campaign's explicit eight-rank
union/task guards and quiet patch. The slower dev21 root-only experiment is
not promoted. Eight shared numerical files change (see `docs/MERGE_NOTES_0.5.md`).

Ordinary/turbo adapters and the distributed legacy model are unchanged. New
PME files normalize namespaces/includes and expose settings with tested defaults.
Additional clean-package guard: check origin/periodicity on every force call.
`docs/PME_SOURCE_PROVENANCE.json` records frozen input hashes and changed-core
inventory; `MANIFEST.sha256` identifies this tree. No checkpoint other than
the bundled model, temporary driver, SIF or binary is distributed.

Passed development tests do not automatically validate the newly packaged style.
See `VALIDATION.md` and `docs/RELEASE_CHECKLIST.md` for fresh-build gates.

## 0.4.0

Two parents, both from the `0.2.0-rc1` package below:

- `so3lr-lammps-0.3.0-general`: the numerical `src`/`include` trees, the
  ordinary pair style, the flax exporter, the JAX validation and the
  scaling study. Its shared numerical kernels are carried over unchanged.
- `so3lr-lammps-turbo-0.3.0-dev14`: `pair_so3lr_turbo.{cpp,h}`, image
  segmentation, replica bridge and MPI broker, the turbo example and docs.
  Turbo source was reconstructed from the passed stage-4 dev_1–dev_8
  integration templates.

New in 0.4.0: `kokkos_packed_so3lr_evaluator.{hpp,cpp}` rewritten on the
generalized pipeline; `so3lr_repulsion_setup.{hpp,cpp}` factored out of
`pair_so3lr_native_mpi.cpp`; the charge/spin embedding
(`so3lr_charge_spin.{hpp,cpp}`); `tests/turbo/`.

## Base ordinary-release provenance

The numerical `source/so3lr-lammps-native/src` and
`source/so3lr-lammps-native/include` trees are byte-identical to the dev_12
release snapshot at commit in the **base `0.2.0-rc1` package**:

```text
99674789160d0bda7c92439fe76cbcb6ecf42580
```

Relative to the preceding `0.1.0-rc1` package, changes in the LAMMPS-facing
files are limited to:

- element-symbol parsing in `pair_coeff`, while preserving numeric mappings;
- standard `PairStyle(...)` registration guards needed by a built-in LAMMPS
  compilation;
- a release-neutral internal namespace name;
- package version and registration descriptions.

The built-in integration was authored against the official LAMMPS
`patch_11Feb2026` tag at commit:

```text
b1ef9f45934826495efe9b442b39e9c74e20095d
```

The generic converter is the version validated by the foundational-model
C/H/O/N alanine campaign, with only its release identifier and diagnostic
wording updated.
