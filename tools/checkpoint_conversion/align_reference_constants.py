#!/usr/bin/env python3
"""Write a NEW native model with explicit LR constants; preserve the payload byte-for-byte.

No pickle loading or JAX/PyTorch required. Never overwrites an existing file.
Use only when this convention is the one intended for the reference calculator.
"""
import argparse
import hashlib
from pathlib import Path
from reference_constants import CONSTANT_SETS
from so3lr_native_format import HEADER, MAGIC, VERSION, canonical_json, read_native_model

def align(source: Path, output: Path, convention: str) -> None:
    if source.resolve() == output.resolve() or output.exists():
        raise ValueError("choose a new output file; existing models are never overwritten")
    manifest, payload = read_native_model(source)
    manifest["architecture"].update(CONSTANT_SETS[convention])
    manifest["physical_constants_convention"] = convention
    manifest["reference_constants_alignment"] = {
        "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "tensor_payload_sha256": hashlib.sha256(payload).hexdigest(),
        "convention": convention,
        "learned_tensor_payload_changed": False,
    }
    encoded = canonical_json(manifest)
    header = HEADER.pack(MAGIC, VERSION, 0, len(encoded), len(payload),
                         hashlib.sha256(encoded).digest(), hashlib.sha256(payload).digest(), b"\0"*32)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(header + encoded + payload)
    check, new_payload = read_native_model(output)
    assert new_payload == payload and check["tensors"] == manifest["tensors"]
    print("SO3LR_CONSTANTS_ALIGNMENT=PASS payload_unchanged=1 convention=" + convention)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--convention", choices=tuple(CONSTANT_SETS), default="jax-ase")
    args = parser.parse_args()
    align(args.input, args.output, args.convention)

if __name__ == "__main__":
    main()
