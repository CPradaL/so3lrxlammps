#!/usr/bin/env python3
"""Independent float64 JAX dual-PME single point (energy, forces, global virial)
for a LAMMPS data file, made with the so3lr Python package.

    make_reference.py --model MODEL_NAME_OR_DIR --data reference.data --types H O \
        --output ref.npz [--model-file model.so3lr] [--compare other.npz]

Writes ref.npz and the sidecar ref.json (settings; with --model-file, the
native model's tensor-payload hash, which compare_reference.py checks).
Settings follow the so3lr/native/pme defaults: electrostatic and C6
dispersion PME, mesh 128^3, 4-node interpolation, smearing 4 A
(electrostatics) and 2 A (dispersion), LR cutoff 12 A, dispersion damping
2 A, head 5, neutral singlet, no tail correction. Virial: W_ab = -dE/d(eps_ab)
of a homogeneous strain, LAMMPS order xx yy zz xy xz yz (eV; equals P*V at
zero velocity).
"""
import argparse
import json
import os

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


def read_lammps_data(path, types):
    lines = open(path).read().split("\n")
    n = int(next(l for l in lines if l.strip().endswith("atoms")).split()[0])
    box = []
    for ax in ("x", "y", "z"):
        l = next(l for l in lines if l.strip().endswith(f"{ax}lo {ax}hi"))
        lo, hi = map(float, l.split()[:2])
        assert lo == 0.0, "origin-zero box expected"
        box.append(hi - lo)
    i = next(k for k, l in enumerate(lines) if l.startswith("Atoms"))
    rows = []
    for l in lines[i + 1:]:
        if not l.strip():
            if rows:
                break
            continue
        rows.append(l.split())
    rows = sorted(rows, key=lambda r: int(r[0]))
    assert len(rows) == n
    from ase.data import atomic_numbers
    z = np.array([atomic_numbers[types[int(r[1]) - 1]] for r in rows])
    pos = np.array([[float(x) for x in r[2:5]] for r in rows])
    return z, pos, np.array(box)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--types", nargs="+", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--mesh", type=int, default=128)
    ap.add_argument("--smearing", type=float, nargs=2, default=[4.0, 2.0])
    ap.add_argument("--compare")
    ap.add_argument("--model-file", help="native .so3lr of the same model, to record its payload hash")
    ap.add_argument("--lr-damping", type=float, default=2.0)
    ap.add_argument("--interp", type=int, default=4)
    a = ap.parse_args()

    from jax_md import space
    from so3lr.potential import make_potential_fn
    from so3lr.jaxmd_utils import to_jax_md

    z, pos, L = read_lammps_data(a.data, a.types)
    box = jnp.diag(jnp.asarray(L))
    potential = make_potential_fn(model=a.model, dtype=np.float64, lr_cutoff=12.0,
                                  dispersion_energy_cutoff_lr_damping=a.lr_damping,
                                  coulomb_kspace_method="pme", coulomb_kspace_interp_nodes=a.interp,
                                  dispersion_kspace_method="pme", dispersion_kspace_interp_nodes=a.interp)
    displacement, _ = space.periodic_general(box, fractional_coordinates=True)
    nbr_fn, nbr_fn_lr, energy_fn = to_jax_md(potential, displacement, box, species=jnp.asarray(z),
                                             fractional_coordinates=True, disable_cell_list=True)
    R = jnp.asarray(pos) @ jnp.linalg.inv(box).T          # fractional
    nbrs = nbr_fn.allocate(R)
    nbrs_lr = nbr_fn_lr.allocate(R)
    kgrid = jnp.zeros((a.mesh, a.mesh, a.mesh))
    kw = dict(box=box, k_grid=kgrid, k_smearing=a.smearing[0],
              k_grid_disp=kgrid, k_smearing_disp=a.smearing[1])

    # jax-md's fractional periodic_general displacement carries a custom
    # derivative: the gradient with respect to the fractional positions is
    # already the Cartesian gradient (no extra chain-rule factor).
    def e_of(frac, eps):
        return energy_fn(frac, nbrs.idx, nbrs_lr.idx, perturbation=jnp.eye(3) + eps, **kw)

    eps0 = jnp.zeros((3, 3))
    energy, (g_r, g_eps) = jax.value_and_grad(e_of, argnums=(0, 1))(R, eps0)
    forces = -np.asarray(g_r)
    W = -np.asarray(g_eps)
    W = 0.5 * (W + W.T)
    virial = np.array([W[0, 0], W[1, 1], W[2, 2], W[0, 1], W[0, 2], W[1, 2]])
    np.savez(a.output, energy_eV=float(energy), forces_eV_A=forces, virial_eV=virial,
             positions_A=pos, cell_A=np.asarray(box))
    meta = {"model": a.model, "data": os.path.basename(a.data), "mesh": [a.mesh] * 3, "interpolation_order": a.interp,
            "smearing_angstrom": a.smearing, "lr_cutoff_angstrom": 12.0,
            "lr_damping_angstrom": a.lr_damping, "theory_level": 5, "total_charge": 0,
            "multiplicity": 1, "tail_correction": False, "dtype": "float64"}
    if a.model_file:
        import hashlib, pathlib, sys
        here = pathlib.Path(__file__).resolve().parents[2] / "tools/checkpoint_conversion"
        sys.path.insert(0, str(here))
        from so3lr_native_format import read_native_model
        meta["model_tensor_payload_sha256"] = hashlib.sha256(read_native_model(a.model_file)[1]).hexdigest()
    import pathlib
    pathlib.Path(a.output).with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"energy_eV": float(energy), "max_abs_force": float(np.abs(forces).max()),
                      "virial_eV": virial.tolist()}, indent=1))
    if a.compare:
        ref = np.load(a.compare)
        print(json.dumps({"vs_" + a.compare.split("/")[-1]: {
            "dE": float(abs(float(energy) - float(ref["energy_eV"]))),
            "max_dF": float(np.abs(forces - ref["forces_eV_A"]).max()),
            "max_dW": float(np.abs(virial - ref["virial_eV"]).max()),
            "positions_match": bool(np.abs(pos - ref["positions_A"]).max() < 1e-11)}}, indent=1))


if __name__ == "__main__":
    main()
