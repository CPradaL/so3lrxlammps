#!/bin/bash
# No CUDA, MPI allocation, or Python model framework needed for these tests.
set -Eeuo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
CXX=${CXX:-c++}
PYTHON=${SO3LR_VALIDATION_PYTHON:-python3}
T=$(mktemp -d "${TMPDIR:-/tmp}/so3lr-pme-host.XXXXXX")
trap 'rm -rf "${T}"' EXIT
for test in test_pme_settings pme/test_electrostatic_math pme/test_dispersion_math pme/test_spectral; do
  exe=${T}/$(basename "${test}")
  "${CXX}" -std=c++20 -O2 -Wall -Wextra -Wpedantic \
    -I "${R}/source/so3lr-lammps-native/include" "${R}/tests/${test}.cpp" -o "${exe}"
  "${exe}"
done
PYTHONDONTWRITEBYTECODE=1 "${PYTHON}" "${R}/tests/test_model_constants.py"
echo "SO3LR_PME_HOST_VALIDATION=PASS"
