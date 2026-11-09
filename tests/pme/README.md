# PME tests

`tools/validate_pme_host.sh` requires a C++20 host compiler and Python 3 only:

- electrostatic real-kernel and four-node interpolation derivatives;
- dispersion real derivatives, C6 reciprocal derivative/correction signs;
- fused reciprocal moments versus literal separate component formulas;
- settings defaults, malformed/duplicate inputs, exact 64-bit pair decoding,
  active minimum-image filtering, capacity contracts;
- native model metadata alignment with byte-identical tensor payload and
  refusal to overwrite source/existing output models.

`test_frame.cpp`, `test_tasks.cpp` and `test_encoded_candidates.cpp` exercise
the production helper headers with MPI. Compile using the same `mpicxx` as
LAMMPS, e.g.:

```bash
mpicxx -std=c++20 -O2 -I source/so3lr-lammps-native/include \
  tests/pme/test_tasks.cpp -o /path/to/test_tasks
# Run with the site's normal CPU MPI launch at 1, 2, 4 and 8 ranks.
```

These helper tests are not a substitute for GPU Pair tests.

## Checking the GPU pair style against JAX

PME needs a model with an explicit C6-ratio head; no such model is included,
so the reference is made for your model. `reference.data` is a 3,000-atom
water box (31.2 Å, origin zero). In an environment with the `so3lr` Python
package (it brings JAX, jax-md and jax-pme):

```bash
python tests/pme/make_reference.py --model MODEL_NAME_OR_WORKDIR \
    --data tests/pme/reference.data --types H O \
    --output my-ref.npz --model-file my-model.so3lr
```

`--model` is what the `so3lr` package resolves (a bundled checkpoint name or a
training work directory); `--model-file` is the same model exported with
`tools/checkpoint_conversion/export_flax_so3lr.py`. This writes `my-ref.npz`
(energy, forces, global virial at float64) and `my-ref.json` (settings and the
model's tensor-payload hash). Then run `in.reference` with the GPU build and
compare:

```bash
lmp -in tests/pme/in.reference -var MODEL_FILE my-model.so3lr \
    -var DATA_FILE tests/pme/reference.data > run/process.log
python tests/pme/compare_reference.py --reference my-ref.npz --model my-model.so3lr run/
```

`in.reference` writes `reference-forces.dump` in the working directory.
Tolerances are 1e-6 eV (energy), 1e-7 eV/Å (forces) and 2e-5 eV (virial); the
comparison refuses a model whose payload differs from the one the reference
was made with. `examples/pme/submit_meluxina.sh` runs this at 1/2/4 (or 8)
ranks plus an NPT smoke test.
