#!/usr/bin/env bash
set -euo pipefail

# Non-destructive replacement for the legacy environment setup. This script
# never copies, moves, or deletes a dataset directory.
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${PYTHON_BIN:-python3.10}
env_root=${ROAST_REVISION_ENV_ROOT:-"${repo_root}/.revision_envs"}

if ! command -v "${python_bin}" >/dev/null 2>&1; then
  echo "Python executable not found: ${python_bin}" >&2
  exit 1
fi

mkdir -p "${env_root}"
destination="${env_root}/shared"
if [[ ! -x "${destination}/bin/python" ]]; then
  "${python_bin}" -m venv --system-site-packages "${destination}"
fi
"${destination}/bin/python" -m pip install --upgrade pip wheel
"${destination}/bin/python" -m pip install -r "${repo_root}/revision_requirements.txt"

echo "Fresh revision environments created under ${env_root}"
echo "No dataset directories were modified."
