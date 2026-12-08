# Explicit PME MD force policy (development gate dev16)

The default `remove_net_force no` preserves the raw model energy gradient and
the previous pair-style behavior. Opt in with:

```
pair_style so3lr/native/pme model.so3lr mesh 128 128 128 remove_net_force yes
pair_coeff * * H O
```

For the complete assembled model force on N atoms this applies
`F_i <- F_i - (sum_j F_j)/N`. The sum counts owned atoms once across the
pair style's MPI communicator. It is not mass weighted and does not subtract
a separate mean on each rank. Ghost atoms are not counted. External forces,
fixes, and pre-existing contributions in the LAMMPS force array are untouched.

This matches `without_net_force` in the pinned public JAX MD adapter
(2bd7f0ea6a09975985608d33c0b3bb249ff8c562). Finite PME grids can give a small
nonzero raw total force. The option does not alter any model tensors, energy,
or strain-derived global virial. It does not reset velocities or angular
momentum, implement a thermostat, or project a chosen group. Use either this
option OR an input-level mean-force subtraction fix, not both.

The projected forces are generally not the gradient of the reported energy.
Exact conservation of that energy is not promised; possible work from the
projection and implications for heat-current/transport must be assessed.
The built-in microscopic current requires `remove_net_force no`. See
[thermal conductivity](THERMAL_CONDUCTIVITY.md) for the conservative NVE
workflow and applicability.
The option does not expand the existing neutral-singlet, fully periodic,
zero-origin orthorhombic PME scope or add restart support. It is unrelated to
the separate cutoff and turbo styles, whose behavior is unchanged.
