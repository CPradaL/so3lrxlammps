#!/bin/bash -l
#SBATCH --job-name=so3lr-tauri-turbo-check
#SBATCH --partition=gpu
#SBATCH --qos=test
#SBATCH --nodes=1 --ntasks=11 --cpus-per-task=4 --gpus-per-node=1
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
# so3lr/tauri/turbo (single-precision engine) against the FP64 turbo path.
#
#   sbatch --account=PROJECT --export=ALL,SO3LR_LMP=/path/bin/lmp,\
#          SO3LR_RELEASE_ROOT=/path/so3lr-lammps-0.7.1[,MODELS="so3lr-tauri-m-2606-lr10"] \
#          job_tauri_turbo_check.sh
#
# The eleven images of job_turbo_validate.sh (neutral, charged and open-shell)
# in one pack with so3lr/tauri/turbo. SO3LR_TURBO_DEV24_CHECK=1 evaluates the
# FP64 turbo path beside it on every force call (single point and a short NVE
# run) and reports the largest differences; check_tauri_turbo.py compares them
# with the single-precision limits of so3lr/tauri against the FP64 pair.
set -Eeuo pipefail
: "${SO3LR_LMP:?set SO3LR_LMP to the lmp binary}"
: "${SO3LR_RELEASE_ROOT:?set SO3LR_RELEASE_ROOT to the release tree}"
R=$SO3LR_RELEASE_ROOT
T=$R/tests/turbo
OUT=${OUT:-$PWD/tauri-turbo-check-${SLURM_JOB_ID}}
SO3LR_MODEL_DIR=${SO3LR_MODEL_DIR:-$R/models}
MODELS=${MODELS:-"so3lr-tauri-m-2606-lr10"}
RUN_STEPS=${RUN_STEPS:-200}

export MODULEPATH=/apps/USE/system/modules:/apps/USE/easybuild/release/2025.1/modules/all
source /usr/share/lmod/lmod/init/bash
module purge
module load GCCcore/14.2.0 CUDA/12.8.0 NVHPC/25.3-CUDA-12.8.0 OpenMPI/5.0.7-NVHPC-25.3-CUDA-12.8.0 \
            Python/3.13.1-GCCcore-14.2.0
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,sm,tcp OMPI_MCA_mtl=^ofi
LIBDIR=$(dirname "$(dirname "$SO3LR_LMP")")
export LD_LIBRARY_PATH="$LIBDIR/lib64:$LIBDIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SO3LR_TURBO_DEV24_CHECK=1

M=$R/tests/jaxref/molecules
TAGS=(alanine water ethanol trimer alanine_dup alanine_cation acetate methylammonium methyl o2 h2o_cation)
DATA=($R/examples/alanine/alanine.data $T/molecules/water_molecule.data
      $T/molecules/ethanol.data $T/molecules/water_trimer.data
      $R/examples/alanine/alanine.data $R/examples/alanine/alanine.data
      $M/acetate.data $M/methylammonium.data $M/methyl.data $M/o2.data $M/h2o_cation.data)
ELEM=("C H O N" "H O" "C H O" "H O" "C H O N" "C H O N" "C H O" "C H N" "C H" "O" "H O")
CHG=(0 0 0 0 0 1 -1 1 0 0 1)
MLT=(1 1 1 1 1 2 1 1 2 3 2)

mkdir -p "$OUT"
{
  echo "variable TAG world ${TAGS[*]}"
  echo "variable DATA_FILE world ${DATA[*]}"
  printf 'variable ELEMENTS world'; printf ' "%s"' "${ELEM[@]}"; echo
  echo "variable CHARGE world ${CHG[*]}"
  echo "variable MULT world ${MLT[*]}"
  echo "include $T/in.common"
} > "$OUT/in.turbo"

status=0
for m in $MODELS; do
  mkdir -p "$OUT/$m"
  echo "=== $m: so3lr/tauri/turbo, ${#TAGS[@]} images in one pack, FP64 path on every call ==="
  srun --ntasks=${#TAGS[@]} --exact --gpus-per-node=1 --gpu-bind=none "$SO3LR_LMP" \
    -partition ${#TAGS[@]}x1 -plog none -pscreen none \
    -var PAIR so3lr/tauri/turbo -var MODEL_FILE "$SO3LR_MODEL_DIR/$m.so3lr" -var OUT "$OUT/$m" \
    -var RUN_STEPS "$RUN_STEPS" -in "$OUT/in.turbo" > "$OUT/$m/universe.stdout" 2>&1 \
    || { echo "  turbo run FAILED"; tail -5 "$OUT/$m/universe.stdout"; status=1; continue; }
  python3 "$T/check_tauri_turbo.py" "$OUT/$m" --tags "${TAGS[@]}" || status=1
done
[[ $status == 0 ]] && echo "SO3LR_TAURI_TURBO_CHECK=PASS out=$OUT" || { echo "SO3LR_TAURI_TURBO_CHECK=FAIL out=$OUT"; exit 1; }
