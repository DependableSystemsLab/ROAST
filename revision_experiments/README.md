# Focused ROAST revision experiments

This package implements the three prespecified confirmatory experiments without
touching the legacy result directories. The paper-facing command is:

```bash
python -m revision_experiments run \
  --experiment {risk-validity,discrimination,break-even,all} \
  --config revision_experiments.yml \
  --figure-dir /absolute/path/to/ROAST_Paper/Figures \
  --resume
```

The runner intentionally rejects legacy arrays that lack patient identifiers.
Each attack must first be exported as
`results/tdsc_revision/artifacts/<dataset>/<attack>.npz` using the
`DatasetBundle` schema in `data.py`. Every row must include a patient identifier,
the stratum used by the dataset-specific split, aligned benign/adversarial input
and detector arrays, target and victim losses, and the base indices of input
features. URET artifacts additionally record one synchronized attack wall time
per patient. This strict boundary prevents the row-level leakage in the legacy
MIMIC and PhysioNet defense arrays from entering the revision experiments.

The four attack bundles for a dataset must describe the same patients and row
order. `risk_benign`/`risk_adversarial` are input-space features; victim losses
are MSE for OhioT1DM, BCE for MIMIC, and cross-entropy for PhysioNet CinC. URET
bounds are always parsed from the active YAML transformations listed in
`revision_experiments.yml`.

Complete-linkage DTW is exact for training folds up to 1,000 patients. Above
that prespecified limit, a seeded 1,000-patient reference cohort is clustered
exactly, one medoid is selected per vulnerability cluster, and remaining
training patients are assigned to the nearer DTW medoid. The mode and reference
membership are exported with every fold; held-out patients never participate.

For an end-to-end code-path check that does not claim empirical evidence, add
`--synthetic`. Synthetic outputs are isolated under
`results/tdsc_revision_synthetic`, and every PDF is visibly watermarked.

Raw continuous scores, patient splits, fold metrics, timing samples, aggregate
CSVs, figure trace tables, detector caches, and `manifest.json` are written
under the configured output directory. A cached model is keyed by dataset,
outer fold, strategy, detector, and (where applicable) One-Class SVM `nu`;
baseline fits are reused across all four attacks.

## Empirical submission run

`pipeline_config.yml` enables the isolated empirical orchestrator. Running
`./run_pipeline.sh` now creates compatible ignored environments, waits for an
available GPU, exports/reuses real attack outputs, validates all 12 bundles, and
then runs the command above without `--synthetic`. The raw generators and
exporters are resumable; the legacy risk, clustering, defense-dataset, defense
evaluation, and plotting stages remain disabled.

For a detached run:

```bash
tmux new-session -d -s roast_tdsc_empirical \
  "cd /home/mnawawy/Research/ROAST && ./run_pipeline.sh \
   >> results/tdsc_revision/run_state/pipeline.log 2>&1"
```

Progress is recorded in `results/tdsc_revision/run_state/status.txt`. The MIMIC
revision URET file contains exactly the 72 configured time positions present in
the empirical tensors; the superseded legacy file contains indices beyond the
actual input and is not used by this run.

## Scoped real-data R1/R2 run

`revision_experiments_scoped.yml` is a separately manifested confirmatory scope
for obtaining R1 and R2 without running the lifecycle experiment or fitting on
every available row. It uses all OhioT1DM patients, a deterministic
mortality-stratified sample of 2,000 MIMIC patients, and 1,000 proportionally
sepsis-stratified patients from each PhysioNet cohort. Five patient-disjoint
folds and all four real attacks are retained. KNN, Deep SVDD, and LSTM-AE are
trained on at most 20,000 patient-balanced examples per source; validation and
test scoring use at most 5,000 paired examples each. The caps are applied only
after splitting and never mix patients across roles.

The detached paper run is `revision_experiments/run_scoped_confirmatory.sh`.
It writes raw data, artifacts, results, manifests, and figures under distinct
`tdsc_revision_scoped` / `Figures/scoped_confirmatory` paths. Its R2 acceptance
count is 360 finite cells (3 datasets x 4 attacks x 3 detectors x 2 strategies
x 5 folds). These scoped results must be described as a real-patient
confirmatory cohort, not as the full-cohort five-detector experiment.

The discrimination experiment follows the requested comparison exactly:
ROAST adds an equal-size deterministic URET OE sample from less-vulnerable
training patients to all benign training rows. The lifecycle timing experiment
uses the canonical computationally amortizable ROAST suite—less-vulnerable
benign rows plus an equal-size URET OE sample—and records the training-example
count for both strategies. Training order is deterministically randomized
within each of the three repetitions to avoid a warm-up/order advantage.
