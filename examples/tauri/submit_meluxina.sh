#!/bin/bash -l
#SBATCH --job-name=so3lr-tauri
#SBATCH --partition=gpu
#SBATCH --qos=test
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --constraint=40ga100
#SBATCH --mem=128G
#SBATCH --output=so3lr-tauri-%j.out
#SBATCH --error=so3lr-tauri-%j.err

# so3lr/tauri water NPT on MeluXina: one MPI rank per GPU.
#   4 GPUs (default):  sbatch --account=PROJECT submit_meluxina.sh
#   1 GPU:             sbatch --account=PROJECT --ntasks=1 --ntasks-per-node=1 --gpus-per-node=1 submit_meluxina.sh
#   2 nodes, 8 GPUs:   sbatch --account=PROJECT --nodes=2 --ntasks=8 submit_meluxina.sh
# Environment (optional except SO3LR_ENV):
#   SO3LR_ENV          <install root>/use-lammps-so3lr.env
#   SO3LR_TAURI_MODEL  default ../../models/so3lr-tauri-m-2606-lr10.so3lr
#   SO3LR_TAURI_DATA   default ../thermal/water-3000.data (3,000 atoms, 31.1 Å)
#   SO3LR_TAURI_MESH   electrostatic/dispersion mesh per edge, default "64 32"
#   SO3LR_TAURI_STEPS  default 2000
set -Eeuo pipefail
umask 0027
HERE=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
[[ -f "$HERE/in.water_npt" && -f "$HERE/bind_gpu.py" ]] || { echo "Submit from examples/tauri" >&2; exit 2; }
: "${SO3LR_ENV:?Set SO3LR_ENV to your use-lammps-so3lr.env}"
MODEL=$(realpath "${SO3LR_TAURI_MODEL:-$HERE/../../models/so3lr-tauri-m-2606-lr10.so3lr}")
DATA=$(realpath "${SO3LR_TAURI_DATA:-$HERE/../thermal/water-3000.data}")
read -r EM DM <<< "${SO3LR_TAURI_MESH:-64 32}"
STEPS=${SO3LR_TAURI_STEPS:-2000}
[[ -s "$MODEL" && -s "$DATA" ]]
source "$SO3LR_ENV"
LMP=$(command -v lmp)
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
unset OMPI_MCA_btl UCX_NET_DEVICES
export OMPI_MCA_pml=ucx OMPI_MCA_mtl=^ofi UCX_TLS=self,sm,rc,tcp,cuda_copy,cuda_ipc

out=$HERE/tauri-${SLURM_JOB_ID}
mkdir "$out"
echo "results=$out ranks=$SLURM_NTASKS nodes=$SLURM_JOB_NUM_NODES model=$MODEL"
cd "$out"
srun --unbuffered --exact --ntasks="$SLURM_NTASKS" --cpus-per-task=8 --gpus-per-task=1 --gpu-bind=single:1 \
  --cpu-bind=cores --kill-on-bad-exit=1 \
  python3 "$HERE/bind_gpu.py" --case "$out" -- "$LMP" -nonbuf -log lammps.log \
  -k on g __SO3LR_VISIBLE_GPU_COUNT__ -pk kokkos neigh half newton on comm no sort no atom/map no gpu/aware off \
  -var DATA "$DATA" -var MODEL "$MODEL" -var EM "$EM" -var DM "$DM" -var STEPS "$STEPS" \
  -in "$HERE/in.water_npt"
grep -q '^SO3LR_TAURI_EXAMPLE=PASS' lammps.log
loop=$(awk '/^Loop time of/ {t=$4; n=$9} END {print t, n}' lammps.log)
read -r seconds steps <<< "$loop"
awk -v s="$seconds" -v n="$steps" -v r="$SLURM_NTASKS" 'BEGIN {
  ms = 1000 * s / n; printf "timing: %.2f ms/step on %d GPU(s), %.2f ns/day at 0.5 fs\n", ms, r, 86400 / (ms / 1000) * 0.5e-6 }'
echo "SO3LR_TAURI_JOB=PASS"
