# Merge guide: 0.4.0 → 0.5.0

This adds PME; it does not replace the generalized architecture or turbo broker.
Native model format version 1 and existing cutoff/turbo syntax are retained.

## Shared numerical files changed

Under `source/so3lr-lammps-native/`, these eight old files were updated from
the accepted dev22 core, restoring its namespace to `so3lr`:

```
include/so3lr/kokkos_integrated_block0.hpp
include/so3lr/kokkos_block2_attention_input_reverse.hpp
include/so3lr/kokkos_complete_transformer_reverse.hpp
include/so3lr/kokkos_local_energy_reverse.hpp
src/kokkos_integrated_block0.cpp
src/kokkos_block2_attention_input_reverse.cpp
src/kokkos_local_energy_reverse.cpp
src/kokkos_local_cartesian_forces.cpp
```

They implement shared radial geometry and zero-equivariant folding, including
the matching reverse path. Merge headers and sources together. Two stable
environment names replace development `DEV12`/`DEV13` policy names.

Other old numerical files, `pair_so3lr_native_mpi.{cpp,h}`,
`pair_so3lr_turbo.{cpp,h}`, element mapping, charge/spin and turbo brokers are
unchanged. Source preservation is not certification that shared SR changes
have already passed fresh tests of every old mode.

## New runtime files

- `plugins/lammps/pair_so3lr_native_pme.{cpp,h}`: public adapter, ownership,
  head adjoints and accepted candidate/task policies.
- `src/so3lr_pme.cpp`: backend translation unit.
- `include/so3lr/pme/`: electrostatic/dispersion math, reductions, cuFFT
  workspace, frame/candidate/epoch/packet helpers and `settings.hpp`.

Private includes are directory-qualified to avoid selecting a second physical
copy of a development header. Development namespaces move under `so3lr_pme`;
the isolated development core becomes the shared `so3lr` core again. The runtime
requires no temporary driver, development binary, SIF or absolute cluster path.

## Integration, conversion and tests

- CMake adds the PME backend, new Pair and `CUDA::cufft` in both installation
  routes. Source installer copies new Pair files. MeluXina checks require their
  presence and registration; new examples use a new install root.
- Flax export adds `--physical-constants jax-ase|legacy-0.4` and recorded
  conventions. `align_reference_constants.py` optionally writes a new file
  without changing the tensor payload. Model loading never rewrites metadata.
- The distributed legacy model is byte-identical to 0.4.0; no other weights
  are included. Users supply an appropriately licensed checkpoint.
- Host math, integer-key, settings, model-payload and MPI helper tests are
  included, plus a saved independent JAX point for clean-build GPU checks.

## rc2: dispersion real-space convention

`include/so3lr/pme/dispersion_math.hpp::real_delta` now multiplies the C6
geometric-mean long-range remainder by the long-range switch, so the whole
dispersion real-space residual is switched, as in the published SO3LR JAX
package (`DispersionEnergySparse`). rc1 left it unswitched: 5.7 meV on the
3,000-atom water box, all in dispersion. Unused Casimir–Polder terms were
removed from that function; its signature is unchanged. Needs review by the
PME author before a final tag.

## Collaborator merge cautions

Retain architecture improvements not in the 0.4.0 snapshot; review the eight
files rather than overwriting unrelated changes. PME requires an explicit C6
head. New head layouts/reference tables, normalization, charge projection or
exchange rules require equivalence tests. Turbo uses the shared SR core but
does not use PME. Charged/turbo PME cannot be enabled safely just by removing
guards.

Development input migration:

```
so3lr/stage5/dual-pme MODEL 0 1
    → so3lr/native/pme MODEL
```

See `PME_SOURCE_PROVENANCE.json` for frozen-source hashes and
`RELEASE_CHECKLIST.md` before tagging a final release.
