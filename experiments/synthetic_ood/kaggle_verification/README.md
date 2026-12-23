# Kaggle transformer augmentation: independent verification

Local half of the verification of the completed Kaggle run
(`transformer_augmentation_kaggle`, Version 2, committed 20 Dec 2026
21:48 PKT, execution 1h31m, 8/8 runs). The logs showed test F1 = 0.9841
for nearly every run; this package exists to determine, from saved
artifacts only, whether that was rounding, logging, reused predictions,
or a real result. Nothing here re-runs training or touches Kaggle.

Status language (agreed with the reviewer): a result is **Executed**
(the experiment completed), **Verified** (saved artifacts independently
reproduce the reported metrics), or **Supported** (the verified
comparison justifies the scientific claim). Verification ran 21 Dec 2026: the run is now **Verified**
(0 mismatches against results.json; see kaggle_verification_report.md).
Augmentation claims are Supported only within the synthetic evaluations
performed; no real-world OOD claim is made.

## What is in this folder

- `train_transformers_augmentation.py` — the exact training script that
  ran on Kaggle (extracted from the input bundle). Read-only reference.
- `verify_kaggle_results.py` — independent verification script. Imports
  no repo metric code. Given a directory with `results.json` + `probs/`,
  it hashes every artifact, validates probability arrays, recomputes all
  metrics (test n=3,495; synthetic-OOD n=598; PhishNChips n=2,000; at
  threshold 0.5 and at each run's validation-fitted threshold), compares
  against `results.json` (mismatch tolerance 1e-9), pairwise-compares
  probability arrays, and computes paired original-vs-augmented deltas
  with bootstrap CIs (10,000 resamples, seed 42) and exact McNemar tests.
  Fails loudly with an itemised list if files are missing.
  Self-test: `python verify_kaggle_results.py --self-test` (passed
  21 Dec 2026; metric functions also cross-checked against sklearn,
  including tied probabilities).
- `audit_training_conditions.py` + `training_condition_audit.csv` —
  everything verifiable locally: split sizes, synthetic counts, exact
  overlap checks, condition sizes and optimizer steps. Run 21 Dec 2026;
  all local checks VERIFIED (see CSV).
- Verification outputs in this folder, produced by
  `verify_kaggle_results.py`: `artifact_hashes.csv`,
  `run_registry.csv`, `recomputed_metrics.csv`, `mismatches.csv`,
  `paired_comparison_results.csv`, `prediction_similarity_report.md`.

## Evidence package layout (once downloads land)

```
kaggle_verification/
  original_artifacts/        # read-only, exactly as downloaded
    results.json
    probs/                   # 32 prob arrays + 4 y_true arrays
    checkpoints/             # 8 run folders (model + tokenizer/config)
    logs/                    # full Kaggle execution log
    notebook/                # notebook source + version identifier
  verification_outputs/      # produced by verify_kaggle_results.py
  training_condition_audit.csv
  kaggle_verification_report.md   # final report, written after verification
```

## Still pending

1. Checkpoints (8 run folders) — only for the checkpoint-to-probability
   correspondence check: load each checkpoint, score a small fixed
   batch, compare against the saved probability arrays. Pending
   checkpoint download; large (~500 MB RoBERTa, ~256 MB DistilBERT each).
   Internal consistency checks already pass (distinct arrays per run,
   validation thresholds reproduce exactly).
2. Complete execution logs and notebook source/version ID, for the
   evidence record (hash + archive).
3. Cross-generator OOD experiment before any stronger generalisation
   claim.

Done 21 Dec 2026: results.json + probs/ downloaded into
original_artifacts/ (read-only, hashed in artifact_hashes.csv);
verify_kaggle_results.py run (log: verification_execution.log) producing
run_registry.csv, recomputed_metrics.csv, mismatches.csv (0 mismatches),
paired_comparison_results.csv, prediction_similarity_report.md;
kaggle_verification_report.md written.

## Rules

- Original artifacts stay read-only; never overwrite, never re-run the
  notebook (spends GPU quota), never copy-and-edit it.
- Email datasets stay private; nothing from the input bundle is shared
  publicly.
- Synthetic-OOD and PhishNChips are synthetic evaluations. No
  real-world OOD generalisation claim may be drawn from them.
- RoBERTa has one genuine seed pair (42). Never describe it as a
  multi-seed average.
