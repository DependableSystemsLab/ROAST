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

create_attack_env() {
  local name=$1
  local uret_dir=$2
  shift 2
  local attack_env="${env_root}/${name}"
  if [[ ! -x "${attack_env}/bin/python" ]]; then
    "${python_bin}" -m venv --system-site-packages "${attack_env}"
  fi
  "${attack_env}/bin/python" -m pip install --upgrade pip wheel
  # Install the same numerical ABI as the analysis environment. This avoids
  # mixing Ubuntu's pandas wheel with a newer NumPy inside system-site venvs.
  "${attack_env}/bin/python" -m pip install -r "${repo_root}/revision_requirements.txt"
  "${attack_env}/bin/python" -m pip install tqdm simanneal "$@"
  "${attack_env}/bin/python" -m pip install -e "${repo_root}/${uret_dir}"
}

create_attack_env ohiot1dm OhioT1DM/URET
create_attack_env mimic MIMIC/URET import-ipynb imbalanced-learn==0.13.0 captum
create_attack_env physionetcinc PhysioNetCinC/URET

echo "Fresh revision environments created under ${env_root}"
echo "No dataset directories were modified."
