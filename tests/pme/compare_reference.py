#!/usr/bin/env python3
"""Compare a so3lr/native/pme single point with an independent JAX reference.

    compare_reference.py --reference ref.npz --model model.so3lr RUN_DIR
    compare_reference.py --reference ref.npz --model model.so3lr --check-model-only

RUN_DIR holds the output of in.reference (process.log with the
SO3LR_PME_REFERENCE line, reference-forces.dump). ref.npz is written by
make_reference.py; its sidecar ref.json records the model's tensor-payload
hash and the settings, and the model given here must match that hash.
Tolerances: energy 1e-6 eV, forces 1e-7 eV/A, virial 2e-5 eV.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/checkpoint_conversion"))
from so3lr_native_format import read_native_model  # noqa: E402

TOLERANCES = {"energy_eV": 1e-6, "forces_eV_A": 1e-7, "virial_eV": 2e-5}


def check_model(model, reference):
    sidecar = reference.with_suffix(".json")
    if not sidecar.exists():
        print(f"note: no {sidecar.name}; the model cannot be checked against the reference")
        return {}
    provenance = json.loads(sidecar.read_text())
    expected = provenance.get("model_tensor_payload_sha256")
    _, payload = read_native_model(model)
    if expected and hashlib.sha256(payload).hexdigest() != expected:
        raise SystemExit(f"{model} is not the model {reference.name} was made with "
                         "(tensor payload differs); make a reference for this model")
    return provenance


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--check-model-only", action="store_true")
    ap.add_argument("directory", type=Path, nargs="?")
    a = ap.parse_args()
    check_model(a.model, a.reference)
    if a.check_model_only:
        print("SO3LR_PME_REFERENCE_MODEL=PASS")
        return
    if a.directory is None:
        ap.error("RUN_DIR is required unless --check-model-only is given")

    values = [[float(x) for x in line.split()[1:]]
              for line in (a.directory / "process.log").read_text().splitlines()
              if line.startswith("SO3LR_PME_REFERENCE ")]
    assert len(values) == 1 and len(values[0]) == 7, "missing or duplicate SO3LR_PME_REFERENCE line"
    lines = (a.directory / "reference-forces.dump").read_text().splitlines()
    assert lines[8] == "ITEM: ATOMS id type x y z fx fy fz"
    rows = np.array([[float(v) for v in line.split()] for line in lines[9:]])
    rows = rows[np.argsort(rows[:, 0])]
    with np.load(a.reference) as ref:
        assert rows.shape[0] == ref["forces_eV_A"].shape[0], "atom count differs from the reference"
        assert np.max(np.abs(rows[:, 2:5] - ref["positions_A"])) < 1e-11, "coordinates differ from the reference"
        actual = {"energy_eV": values[0][0], "forces_eV_A": rows[:, 5:8], "virial_eV": values[0][1:]}
        errors = {k: float(np.max(np.abs(np.asarray(v) - ref[k]))) for k, v in actual.items()}
    passed = all(np.isfinite(v) and v <= TOLERANCES[k] for k, v in errors.items())
    report = dict(status="PASS" if passed else "FAIL", errors=errors, tolerances=TOLERANCES)
    (a.directory / "reference-comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
