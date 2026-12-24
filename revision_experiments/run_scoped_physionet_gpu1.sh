#!/bin/bash
set -Euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output_dir="${repo_root}/results/tdsc_revision_scoped"
cohort_root="${output_dir}/cohorts/PhysioNetCinC"
raw_root="${output_dir}/raw/PhysioNetCinC"
state_dir="${output_dir}/run_state"
shared_python="${repo_root}/.revision_envs/shared/bin/python"
phys_python="${repo_root}/.revision_envs/physionetcinc/bin/python"
status_file="${state_dir}/gpu1_status.txt"
lock_file="${state_dir}/gpu1_physionet.lock"

mkdir -p "${state_dir}"

write_status() {
  printf '%s\t%s\n' "$(date -Iseconds)" "$*" | tee "${status_file}"
}

cleanup_failure() {
  local exit_code=$?
  jobs -pr | xargs -r kill 2>/dev/null || true
  write_status "FAILED exit=${exit_code}"
  exit "${exit_code}"
}
trap cleanup_failure ERR INT TERM

exec 9>"${lock_file}"
if ! flock -n 9; then
  echo "Another GPU-1 PhysioNet prefetch holds ${lock_file}" >&2
  exit 1
fi

for attack in URET FGSM PGD CW; do
  write_status "GPU1_GENERATING_SCOPED_PHYSIONET_${attack}"
  pids=()
  for cohort in A B; do
    raw_dir="${raw_root}/${attack}/training_set${cohort}"
    if [[ -f "${raw_dir}/REVISION_RAW_COMPLETE" ]]; then
      continue
    fi
    (
      cd "${repo_root}/PhysioNetCinC"
      CUDA_VISIBLE_DEVICES=1 "${phys_python}" driver.py \
        "${cohort_root}/training_set${cohort}" \
        "${raw_dir}" \
        --attack_type="${attack}"
    ) &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "${pid}"
  done

  write_status "GPU1_EXPORTING_SCOPED_PHYSIONET_${attack}"
  "${shared_python}" -m revision_experiments.empirical_export \
    --dataset PhysioNetCinC \
    --attack "${attack}" \
    --repo-root "${repo_root}" \
    --output-dir "${output_dir}" \
    --physionet-source-root "${cohort_root}" \
    --physionet-raw-root "${raw_root}" \
    --resume
done

write_status "GPU1_PHYSIONET_PREFETCH_COMPLETE"
