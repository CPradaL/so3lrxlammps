#!/bin/bash -l
#SBATCH --job-name=so3lr-pme-rc
#SBATCH --partition=gpu
#SBATCH --qos=test
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=so3lr-pme-rc-%j.out
#SBATCH --error=so3lr-pme-rc-%j.err
set -Eeuo pipefail
: "${SO3LR_ENV:?Export SO3LR_ENV=/new/install/root/use-lammps-so3lr.env}"
: "${SO3LR_PME_MODEL:?Export SO3LR_PME_MODEL=/path/to/model-with-C6-head.so3lr}"
: "${SO3LR_PME_REFERENCE:?Export SO3LR_PME_REFERENCE=/path/to/reference.npz from tests/pme/make_reference.py}"
source "${SO3LR_ENV}"
module load Python/3.13.1-GCCcore-14.2.0 SciPy-bundle/2025.06-gfbf-2025a
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false
# Known working host-MPI transport. Do not globally enable LAMMPS Kokkos mode.
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,tcp OMPI_MCA_mtl=^ofi
R=${SO3LR_RELEASE_ROOT:?Set SO3LR_RELEASE_ROOT to the extracted so3lr-lammps directory}
R=$(readlink -f "${R}")
MODEL=$(readlink -f "${SO3LR_PME_MODEL}")
REF=$(readlink -f "${SO3LR_PME_REFERENCE}")
LMP=$(command -v lmp)
OUT=${SLURM_SUBMIT_DIR}/pme-rc-${SLURM_JOB_ID}
mkdir "${OUT}"
python3 "${R}/tests/pme/compare_reference.py" --reference "${REF}" --model "${MODEL}" --check-model-only
rank_cases=(1 2 4)
[[ ${SLURM_NTASKS} -ge 8 ]] && rank_cases+=(8)
for n in "${rank_cases[@]}"; do
  D=${OUT}/reference-r${n}
  mkdir "${D}"
  # Explicit distribution keeps each rank on a separate GPU, also for 8/2 nodes.
  per_node=$((n < 4 ? n : 4))
  nodes=$(((n + 3) / 4))
  (cd "${D}"
    srun --exclusive --nodes="${nodes}" --ntasks="${n}" --ntasks-per-node="${per_node}" \
      --gpus-per-task=1 --gpu-bind=single:1 "${LMP}" \
      -in "${R}/tests/pme/in.reference" -var MODEL_FILE "${MODEL}" \
      -var DATA_FILE "${R}/tests/pme/reference.data" > process.log 2>&1)
  python3 "${R}/tests/pme/compare_reference.py" --reference "${REF}" --model "${MODEL}" "${D}"
done
mkdir "${OUT}/npt"
(cd "${OUT}/npt"
  srun --exclusive --ntasks="${SLURM_NTASKS}" --ntasks-per-node=4 \
    --gpus-per-task=1 --gpu-bind=single:1 "${LMP}" \
    -in "${R}/examples/pme/in.water_npt" -var MODEL_FILE "${MODEL}" \
    -var DATA_FILE "${R}/tests/pme/reference.data" \
    -var STEPS "${SO3LR_PME_STEPS:-100}" -var PROFILE "${SO3LR_PME_PROFILE:-0}" > process.log 2>&1)
grep -q '^SO3LR_PME_NPT_RUN_COMPLETED$' "${OUT}/npt/process.log"
printf 'status=PASS\nchecks=independent JAX single points plus NPT completion\n' > "${OUT}/status.txt"
echo "SO3LR_PME_CLEAN_PACKAGE_GPU_CHECK=PASS results=${OUT}"
