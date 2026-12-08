# Licensing status

## Models

The package distributes four converted models (see [models/README.md](models/README.md)):

- `models/so3lr-tauri-{s,m,l}-2606-lr10.so3lr`: SO3LR Tauri weights, licensed
  by their authors under [CC BY-NC 4.0](models/LICENSE.TAURI-WEIGHTS.CC-BY-NC-4.0)
  (attribution, non-commercial use);
- `models/so3lr.so3lr`: the original SO3LR weights, MIT license.

Both licenses are those of the upstream
[SO3LR repository](https://github.com/general-molecular-simulations/so3lr).
The conversion changes only the file format, not the weights. Anyone using
the models must cite the SO3LR papers listed in [models/README.md](models/README.md).

## Source

This package is an independent C++/CUDA implementation; it contains no code
from the JAX SO3LR package or its Flash kernels. The SO3LR authors' agreement
on the source license and third-party notices (including the LAMMPS-derived
integration files) is to be recorded here before the public GitHub release.
