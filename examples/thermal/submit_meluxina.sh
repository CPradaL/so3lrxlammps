#!/bin/bash -l
#SBATCH --job-name=so3lr-green-kubo
#SBATCH --partition=gpu
#SBATCH --qos=test
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=4
#SBATCH --constraint=40ga100
#SBATCH --mem=128G
#SBATCH --output=so3lr-green-kubo-%j.out
#SBATCH --error=so3lr-green-kubo-%j.err

set -Eeuo pipefail
umask 0027
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# Slurm runs a spooled copy. Submit from this example directory.
HERE=${SLURM_SUBMIT_DIR:-$HERE}
for input in in.common in.equilibrate in.green-kubo water-3000.data bind_gpu.py; do
  [[ -f "$HERE/$input" ]] || { echo "Submit from examples/thermal (missing $input)" >&2; exit 2; }
done
: "${SO3LR_ENV:?Set SO3LR_ENV to your use-lammps-so3lr.env}"
: "${SO3LR_THERMAL_MODEL:?Set SO3LR_THERMAL_MODEL to the exported Tauri-M LR10 model}"
MODEL=$(realpath "$SO3LR_THERMAL_MODEL")
[[ -s "$MODEL" ]]
source "$SO3LR_ENV"
LMP=$(command -v lmp)
PY=${SO3LR_THERMAL_PYTHON:-python3}
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
unset OMPI_MCA_btl UCX_NET_DEVICES
export OMPI_MCA_pml=ucx OMPI_MCA_mtl=^ofi UCX_TLS=self,sm,rc,tcp,cuda_copy,cuda_ipc

out=${SO3LR_THERMAL_OUTPUT_ROOT:-$HERE}/green-kubo-${SLURM_JOB_ID}
mkdir -p "$(dirname "$out")"
mkdir "$out"
out=$(realpath "$out")
echo "results=$out"
printf '%s  %s\n' "$(sha256sum "$MODEL" | cut -d ' ' -f1)" "$MODEL" > "$out/model.sha256"

launch() {
  local case_dir=$1 deck=$2
  shift 2
  mkdir "$case_dir"
  (
    cd "$case_dir"
    srun --unbuffered --exact --nodes=1 --ntasks=4 --ntasks-per-node=4 --cpus-per-task=8 \
      --gpus-per-node=4 --gpus-per-task=1 --gpu-bind=single:1 --cpu-bind=cores --kill-on-bad-exit=1 \
      "$PY" "$HERE/bind_gpu.py" --case "$case_dir" -- "$LMP" -nonbuf -log lammps.log \
      -k on g __SO3LR_VISIBLE_GPU_COUNT__ -pk kokkos neigh half newton on comm no sort no atom/map no gpu/aware off \
      -var COMMON "$HERE/in.common" -var MODEL "$MODEL" -in "$HERE/$deck" "$@"
  )
}

if [[ -n ${SO3LR_THERMAL_RESTART:-} ]]; then
  state=$(realpath "$SO3LR_THERMAL_RESTART")
  [[ -s "$state" ]]
  fresh=0
else
  launch "$out/nvt" in.equilibrate -var DATA "$HERE/water-3000.data" \
    -var SEED "${SO3LR_THERMAL_SEED:-6182974}" -var THERMO 1000
  state=$out/nvt/equilibrated.restart
  fresh=1
fi
launch "$out/nve" in.green-kubo -var STATE "$state" -var FRESH "$fresh" \
  -var STRIDE 5 -var NREPEAT "${SO3LR_THERMAL_NREPEAT:-61}" -var NFREQ "${SO3LR_THERMAL_NFREQ:-400}" \
  -var TREF "${SO3LR_THERMAL_TREF:-300}" -var THERMO "${SO3LR_THERMAL_THERMO:-100}" \
  -var STEPS "${SO3LR_THERMAL_STEPS:-400}" -var CLOCK "${SO3LR_THERMAL_CLOCK:-00:15:00}" \
  -var CHECKPOINT "${SO3LR_THERMAL_CHECKPOINT:-10000}"
