# Build and release validation checklist

## 0.7.1

Done (VALIDATION.md): assembly round trip, manifest, `validate_release.sh`;
build from the archive; registration and `04_verify_installation.sh`;
`so3lr/tauri` against `so3lr/native/pme` (Tauri-M, 1 and 4 GPUs); heat
current against 0.6.1 and against the 0.7.0-rc1 engine; `so3lr/turbo`
against its legacy path and the ordinary style; `so3lr/tauri/turbo` against
the FP64 turbo path (eleven molecules); the documented `examples/turbo` job
with both turbo styles and the `examples/tauri` job.

Before a public release: as for 0.7.0-rc1 below, plus the tester's runs of
EVALUATION.md section 5.

## 0.7.0-rc1

Done (VALIDATION.md): assembly round trip, manifest, `validate_release.sh`;
build from the archive; registration and `04_verify_installation.sh`;
`so3lr/tauri` against `so3lr/native/pme` for Tauri S/M/L at 1/4 GPUs and
Tauri-M at 8 GPUs on two nodes; heat current against 0.6.1 with both pairs;
turbo against the ordinary style with two models; the documented
`examples/tauri` job on 1, 4 and 8 GPUs.

Before 0.7.0: the tester's installation from GitHub with
`00_install_meluxina.sh`, speed runs and large-system runs
([EVALUATION.md](EVALUATION.md)); `so3lr/native/pme` against JAX at 1/2/4/8
ranks on the clean package; a 10,000-step benchmark table; license review
(LICENSE_STATUS.md).

## 0.6.1

- Verify the archive and manifest, then run `tools/validate_release.sh`.
- Install into a clean LAMMPS `patch_11Feb2026` source tree. The built-in GPU
  verification checks registration of all pair styles and the thermal compute.
- Recheck the ordinary styles for changes to descriptor evaluation, model
  conversion, or force assembly. For PME changes, compare identical snapshots
  and test the largest target rank count on the project hardware.
- For thermal changes, compare sampled and unsampled trajectories, check a
  binary restart against a continuous run and compare the online correlation
  against the saved current. Review block and lag dependence before reporting
  transport coefficients.
- For public distribution and future pull requests, retain provenance and
  follow [LICENSE_STATUS.md](../LICENSE_STATUS.md).

## 0.6.0-rc1

- Preserve the ordinary dev16 physics and verified independent PME meshes.
- Check manifest and host tests from the distribution archive.
- Install from the archive in a fresh MeluXina directory. Run the bundled
  cutoff and turbo smoke tests and check shared-grid PME input.
- Export the public Tauri S, M and L checkpoints. Check native raw forces,
  energies and global virials against the pinned JAX evaluator, then run
  1/4-GPU NVE with matched force projection on the water fixture.
- Validate the external-plugin build separately and review redistribution
  permission before public promotion.

## Completed locally for 0.5.0-rc1

- Assemble from preserved 0.4.0 plus the accepted dev22 numerical sources and
  tested eight-rank union path; separate the public PME style.
- Preserve native model format and the distributed legacy model bytes.
- Keep old Pair/turbo adapter sources; merge only the eight accepted shared
  numerical files. Record hashes/provenance and namespace/include changes.
- Run host derivative/reduction/settings/integer-key tests, metadata/payload
  preservation tests, shell/Python syntax and manifest checks.

The local validation record lists actual checks performed. This checklist is
not a substitute for their outputs.

## Fresh installation, MeluXina, 2026-11 (rc2)

Status of each gate below: 1–5 **PASSED** (`VALIDATION.md`); 6 **NOT RUN**;
7 open (review of the dispersion change, licence, redistribution).

## Required on a fresh installation before final release

1. Use a **new** clean LAMMPS 11Feb2026 source/build/install root. Build with
   Kokkos CUDA, MPI, cuBLAS and cuFFT. Save compiler, CUDA, MPI, source and
   model hashes. Confirm all three public styles are registered.
2. Run the existing ordinary JAX reference and turbo validation jobs, including
   charge/spin cases. They test regression of shared SR changes.
3. Run `examples/pme/submit_meluxina.sh` with a model that has a C6-ratio
   head and a reference made for it by `tests/pme/make_reference.py`:
   independent JAX E/F/global-virial single points at 1/2/4 ranks, then a
   moving-box NPT smoke test.
4. Repeat that check at 8 ranks across two nodes. Verify separate GPUs and
   the working MPI transport; do not infer two-node correctness from one node.
5. Repeat the 24k, 10k-step, 0.5-fs NPT campaign on the clean package with
   1/2/4/8 GPUs. Compare native single points on identical snapshots and
   sensible thermodynamics, not identical chaotic long MD trajectories.
   Record step time and externally sampled memory, profiling disabled.
6. Validate external-plugin compilation/loading separately. Built-in success
   does not certify the separately linked plugin ABI. Turbo remains built-in.
7. Review documentation, model redistribution permission, source license and
   collaborator architecture merges. Approve/tag a final version only after
   the relevant checks actually pass.

New models, nondefault meshes/smearing, longer runs and larger systems need
their own coverage/convergence tests. The current PME guard exclusions remain
until a deliberate extension is implemented and independently validated.
