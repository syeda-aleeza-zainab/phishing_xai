# 17 — Reproducibility and Tracking Plan (Phase 1 design)

**Project:** Phishing Email Detection with Explainable Transformers — Phase 1 design.
**Repo:** `~/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`.
**Status:** DRAFT design document. No experiment was run, no file was modified, no tracking system
was built. This plan describes what must be recorded and how; it does not claim any of it exists yet.
**Date:** 10 December 2026.
**Naming note:** this work is **Phase 1 design**. The legacy directory
`results/reproducibility_phase1/phase2_configs/` (draft configs P2-01–P2-08) is referred to only by
path; its "phase2" name is legacy and does not change the status of this work.

## 0. What was actually inspected

| Source | What it contributed |
|---|---|
| `results/canonical_results.json` (482 records) + `results/reproducibility_phase1/build_canonical_results.py` | The existing registry schema (§3) and its conventions; the mapping base for §4 |
| `PHASE1_CONSISTENCY_AUDIT.md` + `PHASE1_DISCREPANCY_REGISTER.md` (D-01–D-18) | The defects this plan is designed to prevent recurring: D-01 (stale summary.json / generator overwrite), D-02/D-03 (ECE claim false / provenance gap), D-06 (376-pass count with no log), D-09 (invalid 3-seed aggregate), D-12 (mislabelled latency), D-13 (second latency run), D-14/D-15 (contradictory stored JSONs), D-16 (paper errors), D-17 (docs in unexpected locations) |
| `results/reproducibility_phase1/checkpoint_manifest.json` + `SHA256SUMS` | Checkpoint storage rules as they exist (5 verified / 6 missing) |
| `requirements-lock.txt` | The pinned CPU environment (Python 3.12.3, torch 2.15.0+cpu, transformers 5.23.0, scikit-learn 1.9.1, pytest 9.2.0) |
| `results/splits.json` | Split manifest (train 11,215 / val 2,803 / test 3,495) |
| `results/reproducibility_phase1/experiment_registry.json` + `experiment_registry_stageA.json` | Existing experiment registries (E01–E50 inventory) |
| `results/reproducibility_phase1/phase2_configs/P2-01`–`P2-08` (legacy names) | Existing draft configs whose manifest expectations this plan generalises |
| `src/phishing_xai/checkpoint.py`, `src/phishing_xai/report.py`, `scripts/make_report.py` | Fail-fast gate; the verdict generator that must be guarded (D-01, D-11, D-18) |
| `src/phishing_xai/config.py` | Config dataclasses whose values must be recorded per run |
| Draft `14_OOD_GENERALISATION_PROTOCOL.md` (TRACK 0–9) | The evaluation tracks whose runs this plan tracks |
| Draft `16_DEPLOYMENT_ARCHITECTURE.md` | The deployment records this plan's manifests must also cover |

**A note on the field list.** The task for this draft requires "the standard experiment manifest (ALL
fields listed in brief §L, plus …)". At coordination (10 Dec 2026) the brief §L field list was checked against §2.1 and two fields were missing as standalone entries (`model_components`, `generator_name`); they are fields 47–48 above, and the full §L mapping is in §4.1. The field list in §2 is otherwise assembled from (a) the existing `canonical_results.json` schema, (b)
the additional fields named explicitly in the task (dataset_hash, generator/prompt versions,
augmentation ratio, ensemble method, checkpoint hash, tokenizer version, precision mode, GPU model,
CUDA version, lockfile, durations, latencies, explanation config, artifact links, status), and (c)
the defect-driven fields required by D-01–D-18. If brief §L lists further fields, they must be added
and the mapping in §4 updated — the manifest is extensible by design (§2.4), and no field may be
dropped silently.

## 1. Purpose and principles

### 1.1 Purpose

Make every number in this study recomputable from the repo alone, by a reviewer who was not present
when the run happened. A reviewer must be able to answer, for any reported value: which code, which
data, which checkpoint, which config, which environment, which command, and which artifact — and to
re-run it and get the same value within stated tolerance.

### 1.2 Principles (each traces to a Phase 1 defect)

1. **Predictions, not summaries.** Every metric is recomputed from saved per-email predictions or
   per-email records. A summary JSON with no records behind it is not evidence (D-02, D-09, D-14).
   The current faithfulness summaries for RoBERTa/BiLSTM have no per-email records — the redo
   (legacy P2-05) exists precisely because of this.
2. **One run, one manifest, one artifact set.** A run that has no manifest did not happen, for
   reporting purposes. A metric cited without a manifest reference is UNVERIFIED.
3. **Provenance is part of the value.** A number without its checkpoint hash, dataset hash, and
   environment is a rumor (D-03: RoBERTa ECE verified as arithmetic but not as a re-scoring, because
   the probabilities file records no checkpoint path).
4. **History is appended, never rewritten.** Historical artifacts are annotated, not silently fixed
   (D-14, D-15: contradictory stored JSONs were documented and left untouched; the registry marks
   them HISTORICAL). Corrections go in a changelog + a new registry version, never by editing the
   old file in place.
5. **Generators never overwrite hand-maintained records.** The `report.py` generator overwriting
   `RESULTS.md` (D-01) and the "Zero Leakage" generator heading (D-11) are the cautionary cases:
   any generator that writes a maintained file must be gated (see §6.3) and must refuse to run
   unless its output is directed at a clearly-marked generated file.
6. **Status is a value, not a mood.** Every record carries an explicit `verification_status`
   (VERIFIED / PARTIALLY VERIFIED / UNVERIFIED / NOT RUN YET / HISTORICAL, §3.2). "Probably fine"
   is not a status.
7. **Nothing is invented to fill a gap.** Where a value is unknown, the manifest says `unknown` and
   the record is UNVERIFIED. No estimate is ever presented as a measurement (cf. MODERN_OOD_SEARCH
   §1.3: uninspected values recorded as unknown, not estimated).

## 2. The standard experiment manifest

One manifest per run (one JSON file per experiment execution). The manifest is written by the run
script at start (planned values) and completed at end (measured values); a manifest with only
planned values and no measured values is marked `status: "incomplete"`.

### 2.1 Required fields

| # | Field | Type | Notes |
|---|---|---|---|
| 1 | `experiment_id` | string | Stable ID, e.g. `E51`, `OOD-PHISHNCHIPS-R1`, or a TRACK reference (`TRACK-1-R1`). New runs continue the existing E-numbering; do not reuse an ID. |
| 2 | `experiment_name` | string | Human-readable title. |
| 3 | `track` | string | TRACK 0–9 reference from draft 14 (or `n/a` for infrastructure runs such as checkpoint recovery). |
| 4 | `date_started_utc` / `date_finished_utc` | ISO 8601 UTC | Both recorded; a run with no finish time is `incomplete`. |
| 5 | `owner` / `operator` | string | Who approved the run and who executed it (for the approval trail, §6). |
| 6 | `approval_reference` | string | Link or ID of the go-ahead (owner approval for the stage + Kaggle quota check for GPU runs). No approval reference → the run is not reportable. |
| 7 | `repo_head` | string | Full commit hash + branch at run time (e.g. `6a23709`, `feature/multimodal-baselines`). Plus `git status` summary (clean / modified files listed) — a run on a dirty tree records exactly which files were modified. |
| 8 | `entry_point` | string | Exact command executed (script path + full argument list), e.g. `experiments/modern_phishing_ood/scripts/run_ood_eval.py --sets phishnchips --models roberta distilbert ...`. |
| 9 | `dataset` | string | Dataset name, e.g. `Kaggle Phishing_Email.csv`, `PhishNChips v5.2`. |
| 10 | `dataset_version` | string | Version + access date + source URL/identifier (HF repo, Kaggle slug, Zenodo record, GitHub commit). |
| 11 | `dataset_hash` | string | **NEW.** SHA-256 of the dataset file(s) as used (or of the download manifest when the file is not stored in the repo). `unknown` until computed — never guessed. |
| 12 | `split` | string | `train` / `val` / `test` / named OOD set; plus a reference to `results/splits.json` (or the OOD split definition) and the split sizes. |
| 13 | `sample_count` | integer | n for this run (per split/set where applicable). |
| 14 | `model` | string | Model name, e.g. `roberta`, `distilbert`, `bilstm`, `tfidf_lr`. |
| 15 | `model_family` | string | e.g. `transformer`, `rnn`, `classical-ml`. |
| 16 | `seed` | integer or null | Seed used. For multi-seed runs, one manifest per seed OR one manifest with a `seeds` array and per-seed artifact links — never a mean without its seeds. |
| 17 | `checkpoint_hash` | string | **NEW (as a manifest field; exists in the registry as `checkpoint_hash`).** SHA-256 of the checkpoint actually loaded, verified against `checkpoint_manifest.json` at load time. `null` only for models with no checkpoint (classical ML) — and then the fitted-artifact hash (field 18) applies instead. A transformer run with a null checkpoint hash is invalid. |
| 18 | `fitted_artifact_hash` | string | **NEW.** SHA-256 of any fitted artifact (TF-IDF vectorizer, scaler, calibrated classifier) saved by the run. |
| 19 | `checkpoint_source` | string | Kaggle dataset slug + version (e.g. `syedaaleezazainab/phishing-xai-checkpoint v1`) or local path; `untrained_fallback: true/false` (see §5.2). |
| 20 | `tokenizer_version` | string | **NEW.** Tokenizer name + version/revision (e.g. `roberta-base` tokenizer from transformers 5.23.0; HF revision hash where available). |
| 21 | `max_length` | integer | Model window actually used (one value per run — the P2-05 defect was three different max_lengths on record: 128 stored, 256 notebook, 512 paper claim). |
| 22 | `hyperparameters` | object | Full config for this run (learning rate, epochs, batch size, dropout, etc.) — by value, not by reference to a notebook. |
| 23 | `threshold` | number or null | Decision threshold used, plus `threshold_source`: `validation-fitted` (with the validation run ID) / `placeholder-0.5` / `transferred` (with the transfer analysis ID). Thresholds fitted on test or OOD are forbidden and must be recorded as a protocol violation if they occur. |
| 24 | `threshold_config_version` | string | **NEW.** Version ID of the threshold config (draft 16, §6–§7) when one exists; `n/a` for research runs using an ad-hoc threshold (which must then be justified in `notes`). |
| 25 | `generator_version` / `prompt_version` | string | **NEW.** For any synthetic data: generator identity + version (model, template set version, augmentation code version) and the exact prompt(s) or template IDs used. For non-synthetic runs: `n/a`. Unknown generator → `unknown` and the run is quarantined per draft 14, TRACK 5, R5.4. |
| 26 | `augmentation_ratio` | number or null | **NEW.** Fraction of training rows that are augmented/synthetic (e.g. 2,863 augmented rows added to train; ratio recorded as augmented / total). `0` or `null` when no augmentation was used — state which. |
| 27 | `ensemble_method` | string or null | **NEW.** Ensemble/fusion method used (`weighted-fusion-0.45/0.20/0.20/0.15`, `max-rule`, `voting`, `stacking`, …) with its parameters, or `null` for a single-model run. The `max` rule is a baseline, never a deployment method (draft 16, §2.6). |
| 28 | `fusion_config_version` | string | **NEW.** `FusionConfig` values actually used (weights, corroboration gate, high-confidence threshold), or `n/a`. |
| 29 | `url_risk_config_version` | string | **NEW.** `UrlRiskConfig` weights + brand-table version, or `n/a` when URL scoring was not used. |
| 30 | `explanation_config` | object | **NEW.** Explainer(s) used, α (LITA), k values, LIME sample count, random-baseline seeds, max_length for explanations. One config per run; the current three-max_length defect (§2.1 field 21) applies here too. |
| 31 | `precision_mode` | string | **NEW.** `fp32` / `fp16` / `bf16` / `int8` (or `n/a` for classical ML). Precision affects both results and latency; a run that does not record it cannot be compared with one that does. |
| 32 | `environment` | object | Python version, torch, transformers, scikit-learn, CUDA version (**NEW** as an explicit field), cuDNN where applicable, OS, CPU model, GPU model (**NEW**), GPU memory, `nvidia-smi` output reference. For CPU runs: `gpu: null` + CPU model. |
| 33 | `lockfile` | string | **NEW.** Reference (path + hash) to the lockfile the environment was built from (`requirements-lock.txt` lineage) or the `pip freeze` output file saved with the run. A run with no lockfile reference is PARTIALLY VERIFIED at best. |
| 34 | `durations` | object | **NEW.** Wall-clock durations: total run, per stage (load, score, explain), in seconds, with start/finish timestamps. |
| 35 | `latencies` | object | **NEW.** Per-email latency: median, P90, P95, n, batch size, device (GPU model or CPU model), per component where measured (scoring vs extraction vs explanation). A latency value without batch size and device is not comparable and must be labelled as such (D-12, D-13). |
| 36 | `metrics` | object | Metric name → value, each with `n`, and (for multi-seed) mean ± SD + 95% CI. Metric names use the canonical vocabulary (§3.3). |
| 37 | `confidence_interval_95` | object or null | 95% CIs (method stated: paired bootstrap with B and seed, or Wilson for proportions). |
| 38 | `statistical_tests` | object | Paired tests run (McNemar exact two-sided p, bootstrap CIs on differences), correction applied (§7 of draft 14), test statistic values. |
| 39 | `source_artifact` | string | Path(s) to the artifact(s) the metrics were computed from (prediction CSV, per-email records JSONL). |
| 40 | `source_script` | string | Script path + version (repo hash) that produced the artifact. |
| 41 | `artifact_links` | object | **NEW.** Relative paths (or registry IDs) of every output: predictions, per-email records, figures, logs, the manifest itself. Absolute paths are forbidden (they break on another machine). |
| 42 | `log_file` | string | Path to the saved run log (stdout/stderr). A run with no saved log is PARTIALLY VERIFIED at best (D-06: the 376-pass claim has no log and is therefore not log-verified). |
| 43 | `experiment_status` | string | `completed` / `failed` / `incomplete` / `superseded`. A failed run is recorded (with the error), not deleted. |
| 44 | `verification_status` | string | VERIFIED / PARTIALLY VERIFIED / UNVERIFIED / NOT RUN YET / HISTORICAL (§3.2). Set at registry ingest, not by the run script. |
| 45 | `limitations` | string | What this run does NOT establish (evidence label, shared-legit-sample caveat, single-seed caveat, synthetic caveat — draft 14, §2.4). Mandatory, never empty for OOD/faithfulness/multimodal runs. |
| 46 | `notes` | string | Anything else: deviations from the plan, anomalies observed, decisions taken during the run. |
| 47 | `model_components` | array of strings or null | **NEW (added at coordination, 10 Dec 2026).** Component model names for a hybrid/ensemble run (e.g. `["roberta", "distilbert", "tfidf_svc"]`), in the order the ensemble combines them; `null` for a single-model run. Required whenever `ensemble_method` is not null. Brief §L field `model_components`. |
| 48 | `generator_name` | string or null | **NEW (added at coordination, 10 Dec 2026).** Generator identity separate from its version (field 25 records name + version together; this field makes the name queryable on its own). `null` / `n/a` when no synthetic data was used. Brief §L field `generator_name`. |

### 2.2 Fields that are conditional (record `n/a` with a reason, never omit)

- Fields 17–19 (checkpoint): `n/a` only for classical-ML models; then field 18 is mandatory.
- Fields 25–26 (generator/augmentation): `n/a` only when no synthetic data was used in any part of
  the run (training, augmentation, or test set).
- Fields 27–29 (ensemble/fusion/URL): `n/a` only when the run did not use fusion or URL scoring.
- Field 30 (explanation config): mandatory for any run that produces explanations; `n/a` otherwise.
- Field 31 (precision mode): `n/a` only for classical ML.
- Field 35 (latencies): mandatory for latency runs (TRACK 8); recommended for all scoring runs
  (record at least the scoring median + n + device).

### 2.3 Worked example (skeleton, not a run)

```json
{
  "experiment_id": "TRACK-1-R1",
  "experiment_name": "PhishNChips v5.2 scoring, all six scorers",
  "track": "TRACK 1",
  "date_started_utc": "2026-12-15T10:00:00Z",
  "date_finished_utc": "2026-12-15T12:30:00Z",
  "owner": "Syeda Aleeza Zainab",
  "operator": "—",
  "approval_reference": "owner go-ahead <date> + Kaggle quota check <remaining>",
  "repo_head": "6a23709 (feature/multimodal-baselines), tree clean",
  "entry_point": "experiments/modern_phishing_ood/scripts/run_ood_eval.py --sets phishnchips --models roberta distilbert bilstm cnn tfidf_lr tfidf_svm --ood_dir <dir> --output_dir <dir>",
  "dataset": "PhishNChips v5.2",
  "dataset_version": "HF AreLit/PhishNChips v5.2, accessed 2026-12-15",
  "dataset_hash": "sha256:<hash of phishnchips_core_emails.csv>",
  "split": "ood-test-only",
  "sample_count": 2000,
  "model": "roberta",
  "model_family": "transformer",
  "seed": 42,
  "checkpoint_hash": "cb4748ca…760fb2",
  "fitted_artifact_hash": null,
  "checkpoint_source": "syedaaleezazainab/phishing-xai-checkpoint v1, results/best_model.pt",
  "tokenizer_version": "roberta-base, transformers 5.23.0",
  "max_length": 512,
  "hyperparameters": {"lr": 1e-05, "epochs": 3, "batch_size": 8},
  "threshold": 0.5,
  "threshold_source": "placeholder-0.5",
  "threshold_config_version": "n/a",
  "generator_version": "n/a (test set is synthetic-stimuli; generator: PhishNChips v5.2 release)",
  "prompt_version": "n/a",
  "augmentation_ratio": 0,
  "ensemble_method": null,
  "fusion_config_version": "n/a",
  "url_risk_config_version": "n/a",
  "explanation_config": "n/a",
  "precision_mode": "fp32",
  "environment": {"python": "3.12.3", "torch": "2.15.0+cpu", "cuda": "n/a (CPU run)", "gpu": null, "cpu": "<host CPU model>"},
  "lockfile": "requirements-lock.txt (sha256:<hash>)",
  "durations": {"total_s": 9000, "scoring_s": 8500},
  "latencies": {"scoring_ms_median": 15.50, "n": 2000, "batch_size": 8, "device": "Tesla T4"},
  "metrics": {"accuracy": 0.9333, "precision": 0.9333, "recall": 0.028, "f1": 0.0544, "roc_auc": 0.7787},
  "confidence_interval_95": {"recall": [0.018, 0.041]},
  "statistical_tests": {"mcnemar_vs_tfidf_lr": "p=… (exact two-sided)"},
  "source_artifact": "experiments/modern_phishing_ood/results/<run>/predictions_roberta.csv",
  "source_script": "experiments/modern_phishing_ood/scripts/run_ood_eval.py",
  "artifact_links": {"predictions": "…", "log": "…", "manifest": "…"},
  "log_file": "experiments/modern_phishing_ood/results/<run>/run.log",
  "experiment_status": "completed",
  "verification_status": "VERIFIED",
  "limitations": "Synthetic stimuli around real verified URLs, not inbox mail. Legit sample shared with four other OOD sets.",
  "notes": "—"
}
```

Values in the example are the already-verified PhishNChips RoBERTa figures, reused as illustration
only; the example is not a run record.

### 2.4 Extensibility rule

New fields may be added (with a one-line definition recorded in the registry's `field_definitions`).
No required field may be dropped or renamed without a registry version bump and a changelog entry.
A run manifest that omits a required field is rejected at ingest (§5.1) and the run is UNVERIFIED
until the field is supplied or explicitly marked `unknown` with a reason.

## 3. The canonical registry (`results/canonical_results.json`)

### 3.1 Current state (verified 10 Dec 2026)

- Registry v1, built by `results/reproducibility_phase1/build_canonical_results.py` from in-repo
  artifacts only. **482 records: 474 VERIFIED / 6 UNVERIFIED / 1 HISTORICAL / 1 PARTIALLY VERIFIED.**
- Coverage: dataset/splits (5), text ladder per-seed + genuine 3-seed means (133), in-distribution
  ECE (8), OOD 5 models × 6 sets (155), robustness (24), faithfulness (66), alpha ablation (30),
  agreement (2), McNemar (2), paired bootstrap CIs (4), latency (10), explanation time (5),
  multimodal (20), checkpoints (5), test-suite runs (6), flagged claims (7).

### 3.2 Existing schema (19 fields — do not rename)

| Field | Meaning |
|---|---|
| `experiment_id` | Stable ID (e.g. `DATA-SPLIT-TRAIN`, `LAT-RERUN1119-ROBERTA_GPU`) |
| `experiment_name` | Human-readable title |
| `model` | Model name or `n/a` |
| `model_family` | e.g. `transformer`, `dataset`, `test-suite` |
| `seed` | Seed or null |
| `dataset` | Dataset name |
| `dataset_version` | Version / provenance string |
| `split` | Split or set |
| `sample_count` | n |
| `threshold` | Threshold used or null |
| `metric_name` | Canonical metric vocabulary (§3.3) |
| `metric_value` | Value at full artifact precision |
| `std_dev` | SD for multi-seed means, else null |
| `confidence_interval_95` | 95% CI or null |
| `source_artifact` | Artifact the value was copied from |
| `source_script` | Script that produced it (or null) |
| `checkpoint_hash` | Checkpoint SHA-256 or null |
| `experiment_status` | VERIFIED / PARTIALLY VERIFIED / UNVERIFIED / NOT RUN YET / HISTORICAL |
| `verification_status` | Same vocabulary (the audit uses both fields; see §3.4) |
| `limitations` | Caveats on the record |
| `notes` | Free text |

Conventions recorded in the registry: binary ECE-10; RoBERTa single seed 42 vs genuine 3-seed means;
thresholds fitted on validation only; values at full artifact precision.

### 3.3 Canonical metric vocabulary

Use exactly these `metric_name` values (existing counts in the registry are shown for scale):

`n_rows`, `accuracy`, `accuracy_mean`, `precision`, `precision_mean`, `recall`, `recall_mean`,
`f1`, `f1_mean`, `roc_auc`, `roc_auc_mean`, `pr_auc`, `fpr`, `false_positive_rate`,
`false_positive_rate_mean`, `fnr`, `ece_10_binary`, `brier`, `comprehensiveness`,
`comprehensiveness_mean`, `sufficiency`, `sufficiency_mean`, `latency_ms_per_email_median`,
`seconds_per_email_median`, `p_exact_two_sided`, `precision_difference_points`, `jaccard_mean`,
`spearman_mean`, `checkpoint_sha256`, `tests_passed`, `n_rows_retained`, `n_augmented_train_rows`,
`precision_mean_of_copies`.

New metric names (e.g. `pr_auc`, `fnr`, `brier`, P90/P95 latency variants) are added to the vocabulary
with a definition before first use; a metric recorded under a non-vocabulary name is rejected at
ingest. Note the existing inconsistency the vocabulary must not repeat: `fpr` and
`false_positive_rate` both exist in the registry (30 + 22 records). New records use `fpr`; the old
records are left as-is and marked in the changelog, not rewritten.

### 3.4 Status definitions (binding)

| Status | Meaning | When used |
|---|---|---|
| VERIFIED | Copied verbatim from a named artifact (cross-checked where a second source exists) | The default for records with a manifest + artifact + log |
| PARTIALLY VERIFIED | Supported, but a provenance element is missing | e.g. a value verified as arithmetic but not as a re-scoring (D-03 RoBERTa ECE provenance gap) |
| UNVERIFIED | No reproducible supporting evidence | e.g. leakage 288/3,727 (D-08); the 376-pass count as a log-verified claim (D-06) |
| NOT RUN YET | Not executed | A planned experiment with no run |
| HISTORICAL | Superseded / deleted, retained for the record | e.g. the RoBERTa duplicated 3-seed aggregate (D-09); `summary.json` claim (D-01) |

`experiment_status` and `verification_status` currently carry the same vocabulary; the audit noted
this duplication without resolving it. **Resolution proposed here:** `experiment_status` records the
run outcome (`completed` / `failed` / `incomplete` / `superseded`), and `verification_status`
records the evidence standing (table above). The registry builder must be updated to enforce this
split at the next registry version (v2) — until then, both fields carry the verification vocabulary
and the run outcome lives in the manifest's `experiment_status` (§2.1 field 43). This is a
registry-builder change, not a data change, and it requires owner review (see §6.3).

## 4. How the manifest extends the canonical schema (field-by-field mapping)

### 4.1 Brief §L field mapping (added at coordination, 10 Dec 2026)

Every field the brief §L requires is present in the §2.1 manifest. Where the manifest uses a
different name, the mapping below is binding; a run that omits a §L field (or records it under an
unmapped name) is PARTIALLY VERIFIED at best.

| Brief §L field | Manifest field (§2.1) | Notes |
|---|---|---|
| `experiment_id` | 1 `experiment_id` | Identical. |
| `dataset_version` | 10 `dataset_version` | Identical. |
| `dataset_hash` | 11 `dataset_hash` | Identical. |
| `generator_name` | 48 `generator_name` | Added at coordination; field 25 also records it with the version. |
| `generator_version` | 25 `generator_version` (with `prompt_version`) | Identical concept; name + version recorded together. |
| `prompt_version` | 25 `prompt_version` (with `generator_version`) | Identical concept. |
| `augmentation_ratio` | 26 `augmentation_ratio` | Identical. |
| `random_seed` | 16 `seed` | Manifest name is `seed`; `random_seed` is the §L alias. One manifest per seed, or a `seeds` array — never a mean without its seeds. |
| `model_name` | 14 `model` | Manifest name is `model`; `model_name` is the §L alias. |
| `model_components` | 47 `model_components` | Added at coordination; mandatory when `ensemble_method` is set. |
| `ensemble_method` | 27 `ensemble_method` | Identical. |
| `model_checkpoint_hash` | 17 `checkpoint_hash` | Manifest name is `checkpoint_hash`; `model_checkpoint_hash` is the §L alias. |
| `tokenizer_version` | 20 `tokenizer_version` | Identical. |
| `batch_size` | 22 `hyperparameters.batch_size` | Recorded by value inside `hyperparameters`. |
| `learning_rate` | 22 `hyperparameters.learning_rate` | Recorded by value inside `hyperparameters`. |
| `epochs` | 22 `hyperparameters.epochs` | Recorded by value inside `hyperparameters`. |
| `precision_mode` | 31 `precision_mode` | Identical. |
| `GPU_model` | 32 `environment.gpu_model` | Inside the `environment` object. |
| `CUDA_version` | 32 `environment.cuda_version` | Inside the `environment` object. |
| `Python_version` | 32 `environment.python_version` | Inside the `environment` object. |
| `dependency_lockfile` | 33 `lockfile` | Manifest name is `lockfile` (path + hash). |
| `training_duration` | 34 `durations` | `durations.total` plus per-stage durations. |
| `inference_latency` | 35 `latencies` | Per-email latency object (median, P90, P95, n, batch, device). |
| `explanation_method` | 30 `explanation_config` | Explainer(s) listed inside `explanation_config`. |
| `explanation_configuration` | 30 `explanation_config` | Identical concept. |
| `evaluation_artifact` | 39 `source_artifact` (+ 41 `artifact_links`) | Manifest name is `source_artifact`. |
| `experiment_status` | 43 `experiment_status` | Identical. |


Every manifest field (§2.1) maps to the canonical schema or is marked NEW. No manifest field is
unmapped.

| Manifest field (§2.1) | Canonical schema field | Mapping |
|---|---|---|
| `experiment_id` | `experiment_id` | Same. One registry record per (experiment, metric); the manifest is per run. |
| `experiment_name` | `experiment_name` | Same. |
| `track` | — | **NEW.** No track field exists in the registry. Add at registry v2. |
| `date_started_utc` / `date_finished_utc` | — | **NEW.** Add at v2 (the registry currently records no dates per record; `generated_at_utc` is registry-level only). |
| `owner` / `operator` | — | **NEW.** Add at v2 (approval trail). |
| `approval_reference` | — | **NEW.** Add at v2. |
| `repo_head` | (registry-level `repo_head`) | Exists at registry level only; **NEW per-record** at v2. |
| `entry_point` | `source_script` (partial) | `source_script` records the script; the full command line is **NEW** at v2. |
| `dataset` | `dataset` | Same. |
| `dataset_version` | `dataset_version` | Same. |
| `dataset_hash` | — | **NEW.** No dataset hash exists anywhere in the registry. Add at v2. |
| `split` | `split` | Same. |
| `sample_count` | `sample_count` | Same. |
| `model` | `model` | Same. |
| `model_family` | `model_family` | Same. |
| `seed` | `seed` | Same. For multi-seed runs the registry holds one record per seed plus one mean record (existing practice for the 133 text-ladder records). |
| `checkpoint_hash` | `checkpoint_hash` | Same field; the manifest makes it mandatory for transformer runs (currently nullable without a rule). |
| `fitted_artifact_hash` | — | **NEW.** Add at v2. |
| `checkpoint_source` | — | **NEW** (partially in `notes` today). Add at v2. |
| `tokenizer_version` | — | **NEW.** Add at v2. |
| `max_length` | — | **NEW** (in `notes` sporadically today — the cause of the three-max_length defect). Add at v2. |
| `hyperparameters` | — | **NEW** (scattered across configs today). Add at v2 as a JSON object. |
| `threshold` | `threshold` | Same. |
| `threshold_source` | — | **NEW.** Add at v2. |
| `threshold_config_version` | — | **NEW.** Add at v2. |
| `generator_version` / `prompt_version` | — | **NEW.** Add at v2. |
| `augmentation_ratio` | — | **NEW** (the count `n_augmented_train_rows` exists as a metric; the ratio as a manifest field is new). Add at v2. |
| `ensemble_method` | — | **NEW.** Add at v2. |
| `fusion_config_version` | — | **NEW.** Add at v2. |
| `url_risk_config_version` | — | **NEW.** Add at v2. |
| `explanation_config` | — | **NEW.** Add at v2. |
| `precision_mode` | — | **NEW.** Add at v2. |
| `environment` | — | **NEW** (environment is prose in audit docs today). Add at v2 as a JSON object. |
| `lockfile` | — | **NEW.** Add at v2. |
| `durations` | — | **NEW.** Add at v2. |
| `latencies` | `latency_ms_per_email_median` / `seconds_per_email_median` (metrics) | Metric names exist; the structured latency object (median + P90/P95 + n + batch + device) is **NEW** at v2. |
| `metrics` | `metric_name` + `metric_value` | Same, one registry record per metric. |
| `confidence_interval_95` | `confidence_interval_95` | Same. |
| `statistical_tests` | `p_exact_two_sided`, `precision_difference_points` (metrics) | Test results exist as metrics; the structured test object (method + correction) is **NEW** at v2. |
| `source_artifact` | `source_artifact` | Same. |
| `source_script` | `source_script` | Same. |
| `artifact_links` | — | **NEW** (paths are in `notes` sporadically today). Add at v2. |
| `log_file` | — | **NEW.** Add at v2. |
| `experiment_status` | `experiment_status` | Same field; meaning split per §3.4 at v2. |
| `verification_status` | `verification_status` | Same. |
| `limitations` | `limitations` | Same. |
| `notes` | `notes` | Same. |

**Registry v2 is a design proposal, not a migration performed here.** The v1 registry (482 records)
is not modified by this plan. Building v2 means: extend `build_canonical_results.py` to emit the
NEW fields, re-ingest the v1 records with the new fields set to `unknown` where they cannot be
recovered (never back-filled by guessing), and record the migration in the changelog. Back-filling
a NEW field from memory or inference is forbidden; `unknown` is the honest value.

## 5. Tracking workflow

### 5.1 What is recorded, when, and by which script

| When | What is recorded | By which script / mechanism |
|---|---|---|
| Before the run (planning) | Manifest skeleton: IDs, track, datasets, models, seeds, hyperparameters, entry point, approval reference, quota check result | The run script writes the manifest skeleton on startup; the operator fills the approval reference before execution. No skeleton → the run does not start. |
| At run start | `repo_head` (+ dirty-tree list), environment capture (`pip freeze` / lockfile hash), `nvidia-smi` output reference (GPU runs), dataset hashes, checkpoint hashes (verified against the manifest — fail-fast on mismatch, §5.2) | Run script startup block (to be added to each entry-point script; see §6.3). Until the startup block exists, the operator records these by hand in the manifest and the record is PARTIALLY VERIFIED. |
| During the run | Per-email predictions / per-email records written incrementally (not only at the end — a crashed run keeps its partial predictions, marked `incomplete`) | Run script (prediction-writing code already exists for OOD; faithfulness per-email records are required by legacy P2-05) |
| At run end | Measured durations, latencies, metrics + CIs, statistical tests, artifact links, log file path, `experiment_status: completed/failed` | Run script completion block; metrics computed FROM the saved predictions by a separate recomputation step (cf. `recompute_metrics.py`) |
| At ingest | Registry records created from the manifest + artifacts; `verification_status` assigned by the ingester (not the operator); manifest validated against §2.4 | Registry builder (`build_canonical_results.py`, extended for v2) run by a second person or a check step — never self-certified by the run operator alone |
| On correction | Changelog entry + new registry version; old record marked HISTORICAL, never edited in place | `PHASE1_CHANGELOG.md` lineage (see §6.2) |

### 5.2 Checkpoint storage rules

1. **Checkpoints live outside Git.** All 5 verified checkpoints are git-ignored and untracked; this
   is permanent. Never `git add` a `.pt` file. (Binaries are also never written via the GitHub file
   API — the DistilBERT precedent: binaries uploaded via the browser web UI, because the file API
   corrupts them.)
2. **SHA-256 manifests are the source of truth.** `results/reproducibility_phase1/checkpoint_manifest.json`
   + `SHA256SUMS` (5 verified / 6 missing as of 10 Dec 2026) record every checkpoint: path, size,
   SHA-256, model, seed, format, parameter count, verification method, verification date.
   `sha256sum -c` must pass (5/5) before any run that loads a checkpoint; a mismatch fails the run.
3. **Retrieval:** checkpoints are retrieved from the private Kaggle datasets recorded in
   `src/phishing_xai/checkpoint.py` `CHECKPOINT_SOURCES` (RoBERTa `syedaaleezazainab/phishing-xai-checkpoint`
   v1, `results/best_model.pt`, 498,672,794 B, SHA-256 `cb4748ca…760fb2`; DistilBERT
   `syedaaleezazainab/phishing-xai-distilbert-checkpoint` v2, three seeds). The Kaggle versions in
   `checkpoint.py` were verified against the repo record on 2026-12-03 but could not be live-verified
   against Kaggle (CLI not installed, datasets private) — if a newer version has since been
   published, update `CHECKPOINT_SOURCES` rather than silently pointing at a stale version.
4. **Fail-fast on load.** `require_checkpoint` raises `FileNotFoundError` naming the missing path and
   the Kaggle dataset to fetch, before any model is loaded. `--allow-pretrained-fallback` is a
   smoke-test-only escape hatch: it returns `None` for a missing checkpoint, the caller emits a
   loud UNTRAINED warning, and the output records `untrained_fallback: true`. Numbers produced
   under the fallback are labelled NOT detection evidence and are never ingested as VERIFIED.
5. **Missing checkpoints stay missing in the manifest.** 6 manifest entries are missing (including
   BiLSTM seeds 1/7 and the CNN checkpoint — no valid CNN checkpoint exists). A run that needs a
   missing checkpoint is NOT RUN YET, not "run on a substitute". The 17 unverified BiLSTM copies
   found on disk are not manifest entries until verified (hash + load + prediction match).
6. **New checkpoints** (e.g. RoBERTa seeds 1/7 if trained) are added to the manifest with size,
   SHA-256, format, parameter count, and verification method before any result using them is
   ingested. The manifest amendment itself is recorded in the manifest's `manifest_updates` array
   (precedent: the 10 Dec 2026 BiLSTM amendment).

### 5.3 Test-suite tracking

- Every full-suite run saves its pytest log with: date, collected/passed/failed/skipped, duration,
  environment (Python, pytest, torch, transformers, scikit-learn versions), and the log file path.
- Log-verified counts (351 passed / 2 skipped, 241.16 s, Stage E Run 2) are the only counts citable
  as log-verified. The 376-pass closure claim (D-06) stays inventory-consistent, NOT log-verified,
  until a fresh full-suite run produces a log — a decision pending owner approval (a ~17–20 min run).
- Targeted re-runs (e.g. the 10 Dec 2026 88-pass run) are recorded with their exact test selection,
  so a partial count is never mistaken for a full-suite count.

### 5.4 Dataset tracking

- Every dataset file used gets a SHA-256 in the manifest (field 11). Datasets already downloaded
  (PhishNChips, PhishFuzzer seeds) are hashed from the local copy; datasets not yet downloaded
  (Zenodo v3, Zero-Day) are hashed at download time and the hash recorded before first use.
- The training data manifest is `results/splits.json` (train 11,215 / val 2,803 / test 3,495;
  17,513 unique retained rows from 18,650 raw; 2,863 augmentation rows added to train). The
  augmentation ratio (field 26) is computed from these numbers, not asserted.
- Leakage audits (draft 14, TRACK 5) produce their own manifest + report per dataset, with overlap
  counts (exact, near-duplicate, URL) — the 288/3,727 figure stays UNVERIFIED until an audit that
  computes it exists as an artifact.

## 6. Governance: approvals, changelog, and generator guards

### 6.1 Approval trail

- Every GPU run needs, in order: Kaggle quota check (remaining quota stated), owner go-ahead for
  that stage, lockfile recorded — then the run. A long brief is not consent to spend quota.
- Every commit/push/merge needs pre-commit checks shown to the owner first, with her explicit
  go-ahead for each specific commit. Nothing uploads anywhere without her reviewing it first.
- The approval reference (manifest field 6) is the link between the run and the approval. A run
  with no approval reference is not ingested as VERIFIED.

### 6.2 Changelog discipline

- All corrections and registry changes go through the changelog lineage (`PHASE1_CHANGELOG.md`;
  addenda dated, bodies preserved). A correction entry records: what was wrong, the evidence, what
  changed, the new value + its artifact, and who approved it.
- The discrepancy register (D-01–D-18) is the open-defect list. Closing a D-item requires the
  evidence artifact + a changelog entry; a D-item is never closed by editing its register text.
- New D-items are appended, never inserted by renumbering (renumbering breaks citations).

### 6.3 Generator guards (D-01, D-11, D-18)

- `src/phishing_xai/report.py` (the verdict generator) and `scripts/make_report.py` must not
  overwrite hand-maintained files. Proposed guard (design, to be implemented and reviewed as a
  code change): the generator refuses to write to any path that is not explicitly marked as
  generated (header comment or a `--generated-output` path), and it writes a `generated_from`
  line naming the script + repo hash. Until the guard exists, the generator is not run (current
  status: not run in this audit; the open item D-18 was closed by marking CORRECTION_LOG.md:527
  DONE with a dated note, original text preserved).
- The same guard applies to any future tracking script: a script that writes a manifest or a
  registry entry must refuse to overwrite an existing manifest for a different `experiment_id`,
  and must never edit a registry record in place (append a new version instead).
- Registry builder changes (including the v2 migration, §4) are reviewed as code changes with the
  owner, like any other change to a results-producing script.

## 7. Paper trail: what a reviewer must be able to reproduce from the repo alone

For the publication, a reviewer with the repo (and the private Kaggle checkpoint access the authors
hold) must be able to:

1. **Recover the data:** identify every dataset from the manifest (name, version, source, hash);
   re-download public sets from the recorded source; confirm the training split from
   `results/splits.json` (indices included).
2. **Recover the environment:** rebuild it from `requirements-lock.txt` (CPU) or the recorded GPU
   lockfile; confirm Python / torch / transformers / scikit-learn / CUDA versions from the manifest.
3. **Recover the models:** retrieve each checkpoint from the recorded Kaggle dataset + version and
   verify its SHA-256 against `checkpoint_manifest.json` + `SHA256SUMS`.
4. **Re-run every experiment:** execute the recorded `entry_point` command with the recorded
   hyperparameters, threshold source, and max_length, and reproduce the recorded metrics within the
   stated tolerance (exact for deterministic CPU runs; within the recorded CI for GPU runs).
5. **Recompute every table:** regenerate each table from the saved per-email predictions (not from
   a summary JSON) using the recorded recomputation script.
6. **Check every statistical claim:** find the paired test (McNemar exact two-sided p), the
   bootstrap CI (B, seed, method), and the multiple-comparison correction in the manifest; verify
   the "not significant" verdicts (e.g. DistilBERT-vs-SVC +0.49, CI [−0.19, +1.18]; multimodal gain
   on n=96) from the saved predictions.
7. **Audit the limitations:** find, for every OOD claim, the evidence label (synthetic-stimuli /
   synthetic-track / small real-human check), the shared-legit-sample caveat, the leakage status
   (D-08 UNVERIFIED), the seed caveat (RoBERTa single-seed), and the faithfulness limits — in the
   same section as the claim, not in a distant appendix.
8. **Trace every correction:** follow the changelog from any corrected value back to the discrepancy
   register entry (D-01–D-18), the evidence artifact, and the approval.
9. **Verify the negative claims:** confirm that "no verified real-world 2023+ corpus was found" is
   stated as a finding of two dated searches with named sources (MODERN_OOD_SEARCH.md + the Phase 0
   hunt), not as a universal claim — and find the search protocol, terms, and per-candidate verdicts.
10. **Distinguish the paper from the repo:** know which paper statements are already corrected in
    the repo but not yet in the paper (D-16: DistilBERT "1.34 GPU hours" vs 0.324 h; unsourced
    validation P 0.9879/R 0.8661; BiLSTM 1.87 s/email provenance; ECE "NOT RUN YET" false) and that
    the paper-correction batch is pending owner approval — so a reviewer is never misled by the
    frozen paper text.

### What the paper trail cannot currently provide (gaps to close before submission)

- Per-email faithfulness records for RoBERTa/BiLSTM (summaries only — legacy P2-05 redo).
- A canonical latency run resolving D-13 (two runs, neither canonical).
- RoBERTa seeds 1/7 checkpoints and a genuine 3-seed mean (D-09).
- A leakage audit that computes the 288/3,727 figure or replaces it (D-08).
- The v2 registry fields (§4) — v1 records lack dataset hashes, environment, and generator versions.
- The 376-pass test log (D-06).

## 8. Assumptions, UNVERIFIED items, and owner decisions needed

### 8.1 Assumptions

1. One manifest per run; one registry record per (experiment, metric). Multi-seed runs produce
   per-seed records plus a mean record.
2. The registry builder is the only writer of `canonical_results.json`; operators never hand-edit it.
3. Checkpoints stay outside Git permanently; Kaggle remains the checkpoint store.
4. The TRACK 0–9 numbering is this design's proposal (draft 14, §0) — if numbering changes, the
   `track` field values change with it and the mapping is recorded in the changelog.

### 8.2 UNVERIFIED / NOT RUN YET

- Registry v2 (all NEW fields in §4) is designed, not built; v1 records cannot supply the NEW
  fields retrospectively except as `unknown`.
- The run-script startup/completion blocks (§5.1) do not exist yet; until they do, manifest fields
  are recorded by hand and records are PARTIALLY VERIFIED at best.
- The generator guard (§6.3) does not exist yet; the generator is not run until it does.
- The `experiment_status` / `verification_status` meaning split (§3.4) is proposed, not implemented.
- No dataset hashes have been computed for the OOD sets; no lockfile hash is recorded per run.
- The 376-pass test count, the 288/3,727 leakage figure, and the D-13 canonical latency are all
  still unresolved (see §7, gaps list).

### 8.3 Owner decisions needed

1. **Registry v2:** approve the migration (extend the builder, add the NEW fields, back-fill as
   `unknown`) — or defer v2 and keep v1 with manifests held separately.
2. **Status split (§3.4):** approve separating run outcome from verification standing.
3. **Manifest enforcement:** approve rejecting manifests with missing required fields at ingest
   (runs become UNVERIFIED until completed) — and who performs the ingest check.
4. **Generator guard (§6.3):** approve implementing the guard before the generator is run again.
5. **Test-suite log:** approve a fresh full-suite run (~17–20 min) to log-verify the 376-pass claim,
   or accept inventory-consistent status.
6. **Back-fill policy:** confirm that NEW v2 fields for old records are `unknown`, never inferred.
7. **Checkpoint manifest updates:** approve the process for adding future checkpoints (e.g. RoBERTa
   seeds 1/7) to the manifest before their results are ingested.

## 9. Traceability

| Design element | Source in repo |
|---|---|
| Existing registry schema + conventions | `results/canonical_results.json`; `results/reproducibility_phase1/build_canonical_results.py` |
| Defects this plan prevents | `PHASE1_DISCREPANCY_REGISTER.md` (D-01–D-18) |
| Checkpoint rules | `results/reproducibility_phase1/checkpoint_manifest.json`, `SHA256SUMS`; `src/phishing_xai/checkpoint.py` |
| Environment pin | `requirements-lock.txt` |
| Splits | `results/splits.json` |
| Experiment inventory | `results/reproducibility_phase1/experiment_registry.json` (E01–E50) |
| Legacy draft configs generalised here | `results/reproducibility_phase1/phase2_configs/P2-01`–`P2-08` (legacy names) |
| Evaluation tracks tracked by this plan | Draft `14_OOD_GENERALISATION_PROTOCOL.md` (TRACK 0–9) |
| Deployment records covered | Draft `16_DEPLOYMENT_ARCHITECTURE.md` (§3, §7, §10) |
| Limitations carried forward | `PHASE1_CONSISTENCY_AUDIT.md` §F (see draft 14, §2.4) |

*End of draft. Design only — no experiment was run, no tracking system was built, and no file
outside this draft was modified.*
