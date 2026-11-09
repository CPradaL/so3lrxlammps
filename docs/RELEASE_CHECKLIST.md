# Candidate promotion checklist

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
