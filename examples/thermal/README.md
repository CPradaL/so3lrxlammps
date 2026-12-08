# Tauri-M water thermal conductivity

This example uses the built-in 0.6.1 package, one MPI rank per GPU, and the 3,000-atom water configuration used in the thermal pilot. Start in the extracted release directory and export the model with the upstream SO3LR Python environment. See [model conversion](../../docs/MODEL_CONVERSION.md) for setup.

```bash
python tools/checkpoint_conversion/export_flax_so3lr.py \
  --model so3lr-tauri-m-2606 --theory-level 5 --lr-cutoff 10.0 \
  --lr-damping 2.0 --physical-constants jax-ase \
  --output "$PWD/models/tauri-m-2606-lr10.so3lr"
export SO3LR_THERMAL_MODEL="$PWD/models/tauri-m-2606-lr10.so3lr"
export SO3LR_ENV=/path/to/install/use-lammps-so3lr.env
cd examples/thermal
```

## MeluXina

The default is a 30-minute smoke job on one four-GPU A100 node. It runs 10,000 NVT steps and 400 NVE steps. Its 0.15 ps integration window checks that the data path runs.

```bash
sbatch --account=YOUR_PROJECT submit_meluxina.sh
```

For a longer example from the same starting configuration, use a 5 ps lag window and report every 20 ps. `NREPEAT` includes lag zero. With five steps between samples, `2001` samples span 5 ps. `NFREQ` must be divisible by five and at least `5*NREPEAT`.

```bash
export SO3LR_THERMAL_NREPEAT=2001
export SO3LR_THERMAL_NFREQ=40000
export SO3LR_THERMAL_THERMO=1000
export SO3LR_THERMAL_STEPS=800000
export SO3LR_THERMAL_CLOCK=47:20:00
export SO3LR_THERMAL_OUTPUT_ROOT=/path/to/writable/project/results
sbatch --account=YOUR_PROJECT --qos=default --time=2-00:00:00 submit_meluxina.sh
```

The NVE timer leaves room for equilibration and writing the final checkpoint. Set `SO3LR_THERMAL_SEED` for independent initial velocities. For multiple statistically independent replicas, use separately equilibrated configurations or verify that the initial states are decorrelated. The Slurm output `so3lr-green-kubo-JOBID.out` streams LAMMPS thermodynamics. The result directory contains `nve/lammps.log`, `nve/current.dat`, `nve/current-acf.dat`, `nve/kappa-online.dat` and binary restarts. `SO3LR_THERMAL_PYTHON` can select a Python 3 executable for the Slurm GPU-binding helper, which uses only the standard library. The LAMMPS processes evaluate the model and the current natively.

To continue the same trajectory, set `SO3LR_THERMAL_RESTART` to the previous `nve/final.restart` and submit a new job. Keep the same model, box, sampling stride and timestep. The wrapper keeps the restart velocities and step counter. Use `SO3LR_THERMAL_STEPS` for the additional step budget. The two rolling checkpoints are overwritten in alternation. For seamless offline correlation, use the raw current from each segment through the checkpoint from which the next job starts.

## Direct launch on another cluster

From `examples/thermal`, run both commands inside a compatible GPU allocation. This one-GPU example assumes the rank sees exactly one GPU. With four ranks, use the scheduler's one-rank-per-GPU binding or adapt the Slurm launcher.

```bash
mpirun -np 1 lmp -k on g 1 -pk kokkos neigh half newton on comm no sort no atom/map no gpu/aware off \
  -var MODEL "$SO3LR_THERMAL_MODEL" -var COMMON "$PWD/in.common" \
  -var DATA "$PWD/water-3000.data" -var SEED 6182974 -var THERMO 1000 -in in.equilibrate
mpirun -np 1 lmp -k on g 1 -pk kokkos neigh half newton on comm no sort no atom/map no gpu/aware off \
  -var MODEL "$SO3LR_THERMAL_MODEL" -var COMMON "$PWD/in.common" \
  -var STATE "$PWD/equilibrated.restart" -var FRESH 1 -var THERMO 100 \
  -var STRIDE 5 -var NREPEAT 61 -var NFREQ 400 -var TREF 300 \
  -var STEPS 400 -var CLOCK 00:15:00 -var CHECKPOINT 10000 -in in.green-kubo
```

## Optional offline analysis

The helper needs NumPy. Replace the sample temperature below with the **mean NVE temperature** from the production thermodynamics and use the logged fixed volume. Use the window list to test agreement over lags. The script outputs the running integral, each component, each contiguous block and the standard deviation across blocks.

```bash
python analyze_current.py /path/to/production/nve/current.dat \
  --temperature 300 --volume 30220.77625717 --windows-ps .5 1 2 5 10 \
  --online /path/to/production/nve/kappa-online.dat --online-window-ps 5
```

For one continuous trajectory split over jobs, pass the `current.dat` files in step order and omit `--online`. For the short smoke trajectory, use `--windows-ps .15 --blocks 1 --online-window-ps .15`. The [thermal conductivity guide](../../docs/THERMAL_CONDUCTIVITY.md) describes the computation and validation scope.
