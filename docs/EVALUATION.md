# Evaluating 0.7.1

0.7.1 follows 0.7.0-rc1; everything below applies to both. For 0.7.1 please
also run section 5.

<!-- 0.7.0-rc1 text follows -->

This release candidate is given to testers before the public release. Their
results decide what changes before 0.7.0. Please report the job outputs
named below (and anything that failed, with its `.err` file).

## 1. Installation

On MeluXina, from the unpacked archive:

```bash
examples/meluxina/00_install_meluxina.sh
```

The three chained jobs fetch LAMMPS `patch_11Feb2026`, add SO3LR, compile on a
CPU node (~15 min) and check the installation on a GPU. Report:
- whether the installer ran without changes, and the install root it chose;
- the last line of the verification job (`SO3LR_MELUXINA_VERIFY=PASS`);
- `lmp -h | grep so3lr`: it must list `so3lr/tauri`, `so3lr/native/pme/fp32`,
  `so3lr/native/pme`, `so3lr/native/mpi`, `so3lr/turbo`, `so3lr/current`
  and (0.7.1) `so3lr/tauri/turbo`.

Elsewhere, follow [INSTALL_BUILTIN.md](INSTALL_BUILTIN.md) and report the
platform, GPU, compiler, CUDA and MPI versions.

## 2. Speed of `so3lr/tauri` (3,000 water atoms)

```bash
export SO3LR_ENV=<install root>/use-lammps-so3lr.env
cd examples/tauri
sbatch --account=PROJECT --ntasks=1 --ntasks-per-node=1 --gpus-per-node=1 submit_meluxina.sh
sbatch --account=PROJECT submit_meluxina.sh                          # 4 GPUs
sbatch --account=PROJECT --nodes=2 --ntasks=8 submit_meluxina.sh     # 8 GPUs
```

Each job prints `timing: X ms/step`. Our numbers (A100-40GB, Tauri-M, 2,000
steps): 1 GPU ~14.5 ms/step, 4 GPUs ~9.2. Repeat with
`SO3LR_TAURI_MODEL=../../models/so3lr-tauri-l-2606-lr10.so3lr` for Tauri-L
(~26.8 / 13.2 ms/step).

## 3. Large systems across nodes

Not benchmarked by us for this style. This is where the MPI version should
pay off: JAX SO3LR Flash runs on one node only.

Known (Tauri-M water, NPT, 0.5 fs, A100-40GB):

| system | JAX Flash | `so3lr/tauri` |
|---|---|---|
| 24,000 atoms | 29.2 ms/step (1 GPU), 16.2 (4 GPUs) | 70.2 (1 GPU), 26.3 (4 GPUs), 19.9 (8 GPUs) |
| 96,000 atoms | 39.7 ms/step (4 GPUs) | 49.8 (8 GPUs) |
| 192,000 atoms | 178.7 ms/step (1 GPU), 73.6 (4 GPUs), "fast" memory mode, ~136 KiB/atom | not measured |
| 768,000 atoms | ~306 ms/step (4 GPUs), chunked mode, ~31 KiB/atom | not measured |

`so3lr/tauri` needs ~440 KiB per atom (an A100-40GB holds ~90,000 atoms).

Suggested runs: 192,000 atoms on 8, 16 and 32 GPUs; 648,000 atoms on 32 and
64 GPUs (the JAX 768,000-atom box works as well), using
`examples/tauri/submit_meluxina.sh` with `SO3LR_TAURI_DATA` and
`SO3LR_TAURI_MESH` scaled with the box edge (64/32 per 31.1 Å, so 256/128 for
4×4×4). `examples/tauri/in.replicate` makes the boxes from the 3,000-atom file:
N = 2, 4, 6 gives 24,000, 192,000 and 648,000 atoms. Report ms per
step, atom-steps per second per GPU, and the peak GPU memory per rank
(`nvidia-smi --query-gpu=memory.used --format=csv -l 5` in the job).

Expected limit: the PME mesh is not distributed (every rank holds the whole
mesh and runs the full FFT), so strong scaling will flatten at some node count.
Where it flattens is the most useful number for the next development cycle.

## 4. Optional

- `examples/thermal`: the Green–Kubo workflow, now also with
  `pair_style so3lr/tauri` (edit `in.common`).
- `examples/turbo` and `tests/turbo/job_turbo_validate.sh`: many molecules
  on one GPU; turbo is 2.7–4.2× faster than in 0.6.1.
- Your own systems: any Tauri-supported chemistry in a periodic box (scope in
  [TAURI.md](TAURI.md)). Compare a short run with `so3lr/native/pme`.

## 5. 0.7.1: turbo on the single-precision engine

```bash
export SO3LR_INSTALL_ROOT=<install root>
SO3LR_TURBO_PAIR=so3lr/tauri/turbo SO3LR_MODEL=$PWD/models/so3lr-tauri-m-2606-lr10.so3lr \
  IMAGES_PER_GPU=16 sbatch --account=PROJECT --ntasks=16 examples/turbo/submit_1gpu.sh
sbatch --account=PROJECT --export=ALL,SO3LR_LMP=$SO3LR_INSTALL_ROOT/install/bin/lmp,SO3LR_RELEASE_ROOT=$PWD \
  tests/turbo/job_tauri_turbo_check.sh
```

Report the last line of each job (`SO3LR_TURBO_EXAMPLE=PASS`,
`SO3LR_TAURI_TURBO_CHECK=PASS`) and the `Loop time` line of
`group_00/image_0000/log.lammps` of the example.
