#!/usr/bin/env bash
set -Eeuo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
config_path="${repo_root}/pipeline_config.yml"
status_dir="${repo_root}/results/tdsc_revision/run_state"
mkdir -p "${status_dir}"
status_file="${status_dir}/status.txt"
lock_file="${status_dir}/pipeline.lock"
exec 9>"${lock_file}"
if ! flock -n 9; then
  echo "Another empirical revision pipeline already holds ${lock_file}" >&2
  exit 1
fi

write_status() {
  printf '%s\t%s\n' "$(date --iso-8601=seconds)" "$*" | tee "${status_file}"
}

failure() {
  code=$?
  write_status "FAILED exit=${code} line=${BASH_LINENO[0]}"
  exit "${code}"
}
trap failure ERR

python3.10 - "${config_path}" <<'PY'
import sys, yaml
with open(sys.argv[1], encoding="utf-8") as handle:
    c = yaml.safe_load(handle)
r = c.get("revision_empirical", {})
assert r.get("enabled") is True, "revision_empirical.enabled must be true"
assert r.get("attacks") == ["URET", "FGSM", "PGD", "CW"]
assert r.get("datasets") == ["OhioT1DM", "MIMIC", "PhysioNetCinC"]
for prefix in ("ohiot1dm", "mimic", "physionetcinc"):
    assert c[f"{prefix}_attack_type"] == "URET"
    assert c[f"{prefix}_eval_attack_type"] == "all"
for key, value in c.items():
    if key.endswith(("risk_profile", "_cluster", "generate_defense_datasets", "evaluate_defense", "plot_defense_results")):
        assert value is False, f"legacy stage must remain disabled: {key}"
assert c["cross_attack_plots"] is False
assert c["per_cluster_report"] is False
PY

readarray -t runtime_settings < <(python3.10 - "${config_path}" <<'PY'
import sys, yaml
from pathlib import Path
path = Path(sys.argv[1]).resolve()
with open(path, encoding="utf-8") as handle:
    r = yaml.safe_load(handle)["revision_empirical"]
print((path.parent / r["output_dir"]).resolve())
print((path.parent / r["figure_dir"]).resolve())
print(int(r.get("max_gpu_utilization_percent", 20)))
print(int(r.get("gpu_poll_seconds", 30)))
print("true" if r.get("wait_for_gpu", True) else "false")
PY
)
output_dir=${runtime_settings[0]}
figure_dir=${runtime_settings[1]}
max_gpu_util=${runtime_settings[2]}
gpu_poll_seconds=${runtime_settings[3]}
wait_for_gpu=${runtime_settings[4]}

wait_for_gpu_capacity() {
  if [[ "${wait_for_gpu}" != "true" ]] || ! command -v nvidia-smi >/dev/null 2>&1; then
    return
  fi
  local consecutive=0
  while (( consecutive < 3 )); do
    local utilization
    utilization=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i 0 | tr -d ' ')
    if [[ "${utilization}" =~ ^[0-9]+$ ]] && (( utilization <= max_gpu_util )); then
      consecutive=$((consecutive + 1))
    else
      consecutive=0
    fi
    if (( consecutive < 3 )); then
      write_status "WAITING_FOR_GPU gpu=0 utilization=${utilization:-unknown}% threshold=${max_gpu_util}%"
      sleep "${gpu_poll_seconds}"
    fi
  done
}

run_gpu() {
  wait_for_gpu_capacity
  CUDA_VISIBLE_DEVICES=0 "$@"
}

write_status "CREATING_COMPATIBLE_ENVIRONMENTS"
bash "${repo_root}/revision_experiments/create_envs.sh"

shared_python="${repo_root}/.revision_envs/shared/bin/python"
ohio_python="${repo_root}/.revision_envs/ohiot1dm/bin/python"
mimic_python="${repo_root}/.revision_envs/mimic/bin/python"
phys_python="${repo_root}/.revision_envs/physionetcinc/bin/python"

write_status "EXPORTING_OHIOT1DM_EMPIRICAL_ATTACKS"
for attack in URET FGSM PGD CW; do
  ohio_artifact="${output_dir}/artifacts/OhioT1DM/${attack}.npz"
  if [[ -f "${ohio_artifact}" ]]; then
    "${ohio_python}" -m revision_experiments.empirical_export \
      --dataset OhioT1DM --attack "${attack}" --repo-root "${repo_root}" \
      --output-dir "${output_dir}" --resume
  else
    run_gpu "${ohio_python}" -m revision_experiments.empirical_export \
      --dataset OhioT1DM --attack "${attack}" --repo-root "${repo_root}" \
      --output-dir "${output_dir}" --resume
  fi
done

for attack in URET FGSM PGD CW; do
  raw_dir="${repo_root}/MIMIC/output/${attack}"
  if [[ ! -f "${raw_dir}/REVISION_RAW_COMPLETE" ]]; then
    write_status "GENERATING_MIMIC_${attack}"
    run_gpu bash -c "cd '${repo_root}/MIMIC' && '${mimic_python}' run_revision_attacks.py --out-dir 'output/${attack}' --attack-type '${attack}'"
  fi
  write_status "EXPORTING_MIMIC_${attack}"
  "${shared_python}" -m revision_experiments.empirical_export \
    --dataset MIMIC --attack "${attack}" --repo-root "${repo_root}" \
    --output-dir "${output_dir}" --resume
done

for attack in URET FGSM PGD CW; do
  for cohort in A B; do
    raw_dir="${repo_root}/PhysioNetCinC/output/${attack}/training_set${cohort}"
    if [[ ! -f "${raw_dir}/REVISION_RAW_COMPLETE" ]]; then
      write_status "GENERATING_PHYSIONETCINC_${attack}_SET_${cohort}"
      run_gpu bash -c "cd '${repo_root}/PhysioNetCinC' && '${phys_python}' driver.py 'input/training_set${cohort}' 'output/${attack}/training_set${cohort}' --attack_type='${attack}'"
    fi
  done
  write_status "EXPORTING_PHYSIONETCINC_${attack}"
  "${shared_python}" -m revision_experiments.empirical_export \
    --dataset PhysioNetCinC --attack "${attack}" --repo-root "${repo_root}" \
    --output-dir "${output_dir}" --resume
done

write_status "VALIDATING_AND_RUNNING_CONFIRMATORY_EXPERIMENTS"
"${shared_python}" -m revision_experiments run \
  --experiment all \
  --config "${repo_root}/revision_experiments.yml" \
  --figure-dir "${figure_dir}" \
  --resume

write_status "COMPLETE figures=${figure_dir}"
