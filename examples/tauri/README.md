# `so3lr/tauri` example: periodic water NPT

3,000 water atoms (31.1 Å box, the `examples/thermal` data file), Tauri-M
2606 LR10, NPT at 300 K and 1 bar, 0.5 fs, 2,000 steps. The style is
described in [../../docs/TAURI.md](../../docs/TAURI.md).

## On MeluXina

```bash
export SO3LR_ENV=<install root>/use-lammps-so3lr.env
cd examples/tauri
sbatch --account=PROJECT submit_meluxina.sh                                                     # 4 GPUs, one node
sbatch --account=PROJECT --ntasks=1 --ntasks-per-node=1 --gpus-per-node=1 submit_meluxina.sh    # 1 GPU
sbatch --account=PROJECT --nodes=2 --ntasks=8 submit_meluxina.sh                                # 8 GPUs, two nodes
```

Optional: `SO3LR_TAURI_MODEL` (Tauri-S or -L instead of -M),
`SO3LR_TAURI_DATA` with `SO3LR_TAURI_MESH="EM DM"` for another box,
`SO3LR_TAURI_STEPS`. The job writes `tauri-JOBID/lammps.log` and ends with

```text
timing: 9.2 ms/step on 4 GPU(s), 4.70 ns/day at 0.5 fs
SO3LR_TAURI_JOB=PASS
```

Expected times (A100-40GB, Tauri-M): about 14.5 ms/step on 1 GPU and 9.2 on 4.
The first steps include model loading and kernel set-up; use at least 2,000
steps for a timing.

## Launch line

`so3lr/tauri` runs in the LAMMPS Kokkos runtime, one MPI rank per GPU:

```text
lmp -k on g 1 -pk kokkos neigh half newton on comm no sort no atom/map no gpu/aware off \
    -var DATA ../thermal/water-3000.data -var MODEL ../../models/so3lr-tauri-m-2606-lr10.so3lr \
    -var EM 64 -var DM 32 -var STEPS 2000 -in in.water_npt
```

The number after `g` is the number of GPUs each rank sees. With Slurm's
`--gpu-bind=single:1` that is 1; `bind_gpu.py` (also used by
`examples/thermal`) finds the value, records which GPU every rank uses in
`binding-RANK.json`, and starts LAMMPS.

## Other boxes

The data file must give an orthorhombic, fully periodic box with its origin at
(0,0,0) and every edge longer than 20 Å (twice the 10 Å long-range cutoff).
Scale the PME meshes with the box: the validated settings are 64³/32³ for
31.1 Å and 128³/64³ for 62.3 Å (24,000 atoms).
