#!/bin/bash
# Regenerate MANIFEST.sha256 over the distributed files: everything in the
# release tree except what .gitignore lists (development material, builds).
# validate_release.sh checks the manifest. Needs git (only to apply the
# .gitignore rules; the tree does not have to be a repository).
set -Eeuo pipefail
RELEASE_ROOT=$(cd "$(dirname "$0")/.." && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/so3lr-manifest.XXXXXX")
trap 'rm -rf "${TMP}"' EXIT
git init -q --bare "${TMP}/git"
cd "${RELEASE_ROOT}"
git --git-dir="${TMP}/git" --work-tree=. ls-files --others --exclude-standard -z > "${TMP}/files"
"${SO3LR_VALIDATION_PYTHON:-python3}" "${RELEASE_ROOT}/tools/write_manifest.py" "${TMP}/files"
echo "MANIFEST.sha256: $(wc -l < MANIFEST.sha256) files"
