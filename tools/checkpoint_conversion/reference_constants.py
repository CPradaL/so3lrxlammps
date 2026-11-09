"""Explicit LR unit constants; not learned parameters or runtime overrides.

jax-ase means the exact values in the validated supplied JAX/ASE environment,
not a promise to track whichever ASE version happens to be installed later.
"""
CONSTANT_SETS = {
    "jax-ase": {
        "lr_hartree_ev": 27.211386024367243,
        "lr_fine_structure": 0.007297352566206496,
    },
    "legacy-0.4": {
        "lr_hartree_ev": 27.211386245988,
        "lr_fine_structure": 0.0072973525693,
    },
}
