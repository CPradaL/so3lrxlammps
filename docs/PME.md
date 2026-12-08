# Native dual-PME evaluator

Use this pair style as the default choice for current Tauri models in
supported fully periodic LAMMPS simulations. The
[SO3LR command-line MD defaults](https://so3lr.github.io/advanced/electrostatics/)
also use PME for both electrostatics and dispersion in these systems.

## Public interface

```
pair_style so3lr/native/pme MODEL [mesh NX NY NZ] [dispersion_mesh NX NY NZ] [smearing ELECTRO DISPERSION] [profile N] [remove_net_force yes|no]
pair_coeff * * H O ...
```

Each keyword may occur once, in any order. Mesh dimensions must be even
integers 4–512; smearing lengths must be positive, finite and in Å; profile
is a nonnegative force-callback interval (not timesteps). Defaults: 128³ for
both terms, 4 Å/2 Å, profiling off. If `dispersion_mesh` is omitted it uses
the shape supplied through `mesh`. Four-node Lagrange interpolation is fixed. This is
not automatic accuracy selection: other settings need convergence tests.

For the tested 31.1484 Å Tauri-M water box, export with LR cutoff 10 Å and
dispersion damping 2 Å, then match the resolved upstream mesh settings:

```lammps
pair_style so3lr/native/pme tauri-m-2606-lr10.so3lr mesh 64 64 64 dispersion_mesh 32 32 32 smearing 2.0 2.0
```

Use the upstream settings resolved for your own checkpoint and cell size
when comparing with JAX. This example uses raw forces. Add
`remove_net_force yes` when matching the upstream MD force projection.

`remove_net_force` defaults to `no`. The explicit `yes` option subtracts the
arithmetic mean assembled model force across all owned atoms, matching the
public JAX MD policy, without changing energy/global strain virial or external
fix forces. See [MD_FORCE_POLICY.md](MD_FORCE_POLICY.md) for the nonconservative
energy/transport caveat and current validation scope. Do not combine it with a
second mean-force subtraction fix.

This is a separate style, not an implicit change to `so3lr/native/mpi` or
`so3lr/turbo`. No additional `kspace_style pppm` or `coul/long` is needed;
another Coulomb/dispersion evaluator can double count terms. Do not request
a separate analytical tail correction.

## Tested scope and exclusions

Validated: float64, a model with an explicit C6-ratio head, neutral singlets,
fully periodic orthorhombic water boxes (3,000 and 24,000 atoms), zero
origin, LR real-space cutoff 12 Å, mesh 128³, smearing 4/2 Å, tail correction
off. Real-space
cuton, model charge width, dispersion scale and reference tables come from
the model. Both electrostatics and dispersion PME are active together.

The earlier release baseline was validated at 1, 2, 4 and 8 ranks. The 0.6.1
ordinary PME source also passed a four-node, 16-GPU 24,000-atom NPT test
with Tauri-M and a matching eight-rank single-point reference.

Guards reject non-neutral/non-singlet PME,
nonperiodic/slab/triclinic boxes, nonzero origin, box lengths no longer greater
than twice the LR cutoff, and per-atom stress requests. Use `units metal` and
`newton on`. A model needs an explicit C6 ratio head and positive finite
dispersion predictions/reference values. Unsupported fields stop the run;
the code does not silently substitute another model.

NVE/NVT retain a fixed origin-zero box. NPT must use `fixedpoint 0 0 0` to
preserve that convention. Origin/periodicity checks run every force call.
Global virial supports NPT. Green–Kubo transport uses the dedicated
[`so3lr/current` compute](THERMAL_CONDUCTIVITY.md). Generic per-atom stress
is outside the PME interface.
Cutoff/turbo capabilities, including charge/spin input, remain separate; they
are not restricted by PME guards. The shared SR changes passed the cutoff and
turbo regression (`VALIDATION.md`).

## Mathematical decomposition

1. SR GNN kernels evaluate learned local energy, partial charges, Hirshfeld
   and C6 ratios. Repulsion and the finite-range LR engine remain.
2. Electrostatics adds a **PME-minus-cutoff correction**, including its real
   difference, reciprocal mesh, self/background/zero-mode convention and global
   virial. It is not a second full Coulomb energy added to the original one.
3. C6 dispersion receives its mesh correction. Geometric pseudocharges supply
   the reciprocal part. The whole real-space residual (damped C6 with the
   model's Casimir–Polder mixing, the geometric-mean long-range remainder, C8
   and C10) is multiplied by the long-range switch, as in the SO3LR JAX
   package, so it and its derivative vanish at the cutoff. C8/C10 remain
   finite range. No extra homogeneous tail is added.

   0.5.0-rc1 left the C6 part of that residual unswitched (the convention of
   an earlier JAX prototype); on a 3,000-atom water box it differed from the
   published JAX package by 5.7 meV, all in dispersion. rc2 changes only
   `include/so3lr/pme/dispersion_math.hpp::real_delta`.
4. Correction derivatives with respect to the learned fields seed the SR reverse
   pass, before charge-adjoint projection. Thus forces include the learned-field
   response, not only forces between frozen predicted charges/ratios.
5. Ownership and MPI reverse exchange accumulate energy, forces and the six
   global virial components exactly once. No learned weights are retrained.

This reproduces the SO3LR JAX finite-grid evaluator, not stock PPPM. Its
kernel/smearing conventions are not automatically interchangeable with a
generic Coulomb or dispersion solver.

## GPU and MPI organization

Each Pair owns its buffers and cuFFT plans; no process-global FFT workspace.
Positions, cell and fields refresh every force call. Only candidate topology
and uploaded exact integer keys persist across valid neighbor epochs. A miss
or migration on any rank collectively invalidates the global epoch. Physical
cutoff membership refreshes on GPU **every callback**, even on cache hits.

For two or more ranks, rank 0 evaluates the electrostatic correction and rank 1
the dispersion correction concurrently. Correction fields and reverse seeds
are exchanged and selected by ownership. This is task parallelism over
**replicated global data**, not distributed FFT. Global candidate replication
and these two workers remain scaling limits. The candidate merge uses balanced
unions of exact sorted keys from every MPI rank, including odd rank counts.
The slower root-only preparation experiment is not default.

Other accepted optimizations: retained plans/workspaces, GPU packed-key decode,
direct real electrostatic delta, fused real/reciprocal energy/virial reductions.
These policies do not change model cutoffs or weights.

## Shared SR optimizations

Radial basis/cutoff geometry is shared across blocks **within a force call**.
Adjoints are summed before one radial VJP. Geometry is not cached across MD
steps; learned block filters remain distinct. First-block constant/zero-
equivariant paths are folded only where valid, preserving bias/nonzero response
derivatives. Generic model checks and the depth limit are retained. The PME
adapter also uses lower-slack SR workspace growth; old Pair/turbo adapter files
remain unchanged.

## Diagnostics

Production is quiet by default; standard LAMMPS thermo/dumps remain. Use
`profile 1000` for sparse component/cache/FFT reports. Profiling adds fences;
disable it for throughput measurement. Some internal profile labels retain
historical `DEV*` names for accepted analyzer compatibility, not public API.

Advanced A/B flags (identical on all ranks):

| Variable | Default | Fallback |
|---|---|---|
| `SO3LR_SHARED_RADIAL_GEOMETRY` | 1 | 0: separate geometry |
| `SO3LR_FOLD_INITIAL_EQUIVARIANTS` | 1 | 0: generic initial path |
| `SO3LR_PME_FUSED_SPECTRAL` | 1 | 0: separate spectral reductions |
| `SO3LR_PME_TASK_SPLIT` | 1 | 0: replicated correction work |
| `SO3LR_PME_CANDIDATE_POLICY` | optimized | baseline |
| `SO3LR_PME_PACKED_KEYS` | 1 | 0: unpacked pairs |
| `SO3LR_PME_VERBOSE` | unset | 1: verbose diagnostics |

For baseline candidates, also set packed keys to 0. These are comparison
policies, not live-changing settings: restart the process to change them.
`SO3_NATIVE_MPI_PROFILE`/`_EVERY` remain for older profiling workflows.
`SO3LR_PME_AUDIT_PREFIX` writes large per-rank snapshots; leave unset in MD.

## Accuracy and release status

Against the SO3LR JAX package on the 3,000-atom water box, from a fresh
MeluXina build, at 1, 2, 4 and 8 ranks (two nodes): energy 8.5e-10 eV, forces
5.2e-11 eV/Å, global virial 5.4e-9 eV. 24,000 atoms agree across 1–8 GPUs to
rounding and run stable NPT ([VALIDATION.md](../VALIDATION.md)). This verifies
a fixed mesh, not the infinite-grid limit: larger boxes at fixed 128³ need
their own convergence study for accuracy claims.

To check another model, make a reference with `tests/pme/make_reference.py`
and run `examples/pme/submit_meluxina.sh` (see `examples/pme/README.md`).
The external-plugin build of this style is not yet tested.
