#!/bin/bash
set -Euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
config="${repo_root}/revision_experiments_scoped.yml"
output_dir="${repo_root}/results/tdsc_revision_scoped"
figure_dir="${repo_root}/../papers/ROAST_Paper/Figures/scoped_confirmatory"
state_dir="${output_dir}/run_state"
shared_python="${repo_root}/.revision_envs/shared/bin/python"
phys_python="${repo_root}/.revision_envs/physionetcinc/bin/python"
compute_gpu="${ROAST_COMPUTE_GPU:-0}"
cohort_root="${output_dir}/cohorts/PhysioNetCinC"
raw_root="${output_dir}/raw/PhysioNetCinC"
mimic_raw_root="${output_dir}/raw/MIMIC"

mkdir -p "${state_dir}" "${figure_dir}"
status_file="${state_dir}/status.txt"
lock_file="${state_dir}/pipeline.lock"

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
  echo "Another scoped confirmatory pipeline holds ${lock_file}" >&2
  exit 1
fi

write_status "PREPARING_SCOPED_REAL_COHORTS"
"${shared_python}" -m revision_experiments.scoped \
  --repo-root "${repo_root}" \
  --output-dir "${output_dir}" \
  --mimic-patients 2000 \
  --physionet-patients-per-cohort 1000 \
  --seed 20260819

for attack in URET FGSM PGD CW; do
  raw_dir="${mimic_raw_root}/${attack}"
  if [[ ! -f "${raw_dir}/REVISION_RAW_COMPLETE" ]]; then
    write_status "GENERATING_SCOPED_MIMIC_${attack}"
    (
      cd "${repo_root}/MIMIC"
      CUDA_VISIBLE_DEVICES="${compute_gpu}" "${repo_root}/.revision_envs/mimic/bin/python" \
        run_revision_attacks.py \
        --out-dir "${raw_dir}" \
        --attack-type "${attack}" \
        --patient-manifest "${output_dir}/cohorts/mimic_patients.csv"
    )
  fi
  write_status "EXPORTING_SCOPED_MIMIC_${attack}"
  "${shared_python}" -m revision_experiments.empirical_export \
    --dataset MIMIC \
    --attack "${attack}" \
    --repo-root "${repo_root}" \
    --output-dir "${output_dir}" \
    --mimic-raw-root "${mimic_raw_root}" \
    --resume
done

for attack in URET FGSM PGD CW; do
  write_status "GENERATING_SCOPED_PHYSIONET_${attack}"
  pids=()
  for cohort in A B; do
    raw_dir="${raw_root}/${attack}/training_set${cohort}"
    if [[ -f "${raw_dir}/REVISION_RAW_COMPLETE" ]]; then
      continue
    fi
    (
      cd "${repo_root}/PhysioNetCinC"
      CUDA_VISIBLE_DEVICES="${compute_gpu}" "${phys_python}" driver.py \
        "${cohort_root}/training_set${cohort}" \
        "${raw_dir}" \
        --attack_type="${attack}"
    ) &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "${pid}"
  done
  write_status "EXPORTING_SCOPED_PHYSIONET_${attack}"
  "${shared_python}" -m revision_experiments.empirical_export \
    --dataset PhysioNetCinC \
    --attack "${attack}" \
    --repo-root "${repo_root}" \
    --output-dir "${output_dir}" \
    --physionet-source-root "${cohort_root}" \
    --physionet-raw-root "${raw_root}" \
    --resume
done

write_status "RUNNING_R1_RISK_VALIDITY"
CUDA_VISIBLE_DEVICES="${compute_gpu}" "${shared_python}" -m revision_experiments run \
  --experiment risk-validity \
  --config "${config}" \
  --figure-dir "${figure_dir}" \
  --resume

write_status "RUNNING_R2_DISCRIMINATION"
CUDA_VISIBLE_DEVICES="${compute_gpu}" "${shared_python}" -m revision_experiments run \
  --experiment discrimination \
  --config "${config}" \
  --figure-dir "${figure_dir}" \
  --resume

write_status "COMPLETE figures=${figure_dir}"
