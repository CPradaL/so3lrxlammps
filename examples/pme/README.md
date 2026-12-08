# Fresh-package PME checks on MeluXina

Choose `so3lr/native/pme` for current Tauri checkpoints in supported fully
periodic MD. For a current-Tauri input with explicit 10 Å cutoff export and
cell-specific PME settings, see the [package quick start](../../README.md#periodic-long-range-so3lrnativepme).
The checks below use the historical validation fixture and its settings.

First compile/install 0.6.1 in a new directory, using the existing
`examples/meluxina/02_prepare_lammps_so3lr_source.sh` and
`03_build_lammps_so3lr.sh` (or the built-in instructions). Preserve the old
installation. Step 4 checks registration and the inherited ordinary/turbo
modes; its numerical tests do **not** certify PME.

The PME job below needs a model with an explicit C6-ratio head (none is
bundled) and an independent JAX reference for it at `tests/pme/reference.data`,
made with `tests/pme/make_reference.py` (see [tests/pme](../../tests/pme/README.md)):

```bash
export SO3LR_RELEASE_ROOT=/path/to/so3lr-lammps-0.6.1
export SO3LR_ENV=/new/install/root/use-lammps-so3lr.env
export SO3LR_PME_MODEL=/path/to/my-model.so3lr
export SO3LR_PME_REFERENCE=/path/to/my-ref.npz      # from make_reference.py
cd "$SO3LR_RELEASE_ROOT/examples/pme"
sbatch --account=YOUR_ACCOUNT submit_meluxina.sh
```

It requests the 30-minute test queue, one node/four GPUs. It compares fresh
LAMMPS single points against the independent JAX energy, forces and global
virial at 1/2/4 ranks, then runs 100 NPT steps on four GPUs. Output is in a new
`pme-rc-JOBID` directory. `PASS` means these checks passed, not full release
certification or a transport-property/convergence result.

For the eight-rank/two-node gate:

```bash
sbatch --account=YOUR_ACCOUNT --nodes=2 --ntasks=8 --ntasks-per-node=4 submit_meluxina.sh
```

To extend the NPT smoke portion to 10k steps, export `SO3LR_PME_STEPS=10000`.
It still uses the supplied **3k** reference geometry. For a larger
system, run `in.water_npt` directly with `DATA_FILE`, `MODEL_FILE`, `STEPS`,
`PROFILE` and, for data files with other atom types, `ELEMENTS` (default
`"H O"`), e.g. the 24k box from `examples/scaling` with `-var ELEMENTS "C H O N"`.
The fixed 128³ mesh is retained, not automatically accuracy-converged.

Export the model with the default `--physical-constants jax-ase`, which is
the convention of the JAX package that makes the reference. For a file made
with the old convention, `tools/checkpoint_conversion/align_reference_constants.py`
writes a new file with aligned LR constants and an unchanged tensor payload.

The included `in.water_npt` uses 0.5 fs, 300 K, 1 bar, seed 574101,
thermo/trajectory every 200 steps and `fixedpoint 0 0 0`. Component profiling
defaults off; set `SO3LR_PME_PROFILE=1000` for diagnostics, not throughput.
