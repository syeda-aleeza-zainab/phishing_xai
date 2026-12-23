# 06 — Individual Model Experiment Plan (Phase 1 design)

**Status:** DRAFT — design only. No training, no GPU use, no commits, no file edits
to existing code or results. Prepared 2026-12-10, repo
`~/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`.
This document is part of the **Phase 1 design** track. (Legacy files under
`results/reproducibility_phase1/phase2_configs/` carry a legacy directory name; that
name is legacy. This design supersedes nothing and executes nothing.)

**Scope:** per-model experiment plans for all six models — RoBERTa, DistilBERT,
BiLSTM, CNN, TF-IDF+LR, TF-IDF+SVC — covering provenance and validity checks of
each checkpoint, original-data training, synthetic-data augmentation,
multi-seed training, validation-based threshold selection, calibration,
in-distribution testing, existing OOD, unseen-generator testing, latency, GPU
memory, model size, and explainability compatibility. Companion documents:
`07_HYBRID_ENSEMBLE_ARCHITECTURE.md` (combinations and fusion methods),
`08_ENSEMBLE_EXPERIMENT_MATRIX.md` (full experiment matrix, IDs, acceptance
criteria, statistics), `09_MODEL_COMPLEMENTARITY_ANALYSIS_PLAN.md`
(complementarity measurements from saved predictions).

## 1. What was actually inspected

| Source | What was taken from it |
|---|---|
| `src/phishing_xai/model.py` (109 lines) | Transformer loading (`load_tokenizer_and_model`, `AutoModelForSequenceClassification`), `EmailDataset`, `DynamicPaddingCollator` (max_length 512 default). Read-only; not modified. |
| `src/phishing_xai/train.py` (308 lines) | RoBERTa training loop: AdamW, AMP, early stopping on validation F1 (patience 3), best-checkpoint save `{epoch, model_state_dict, val_f1, val_metrics}`, final test evaluation exactly once on the best checkpoint, `latest_checkpoint.pt` deleted unless `keep_latest`. |
| `src/phishing_xai/tune.py` (294 lines) | Random search: batch [8,16,32] × lr [1e-5,2e-5,3e-5] × epochs [3,4,5], `DEFAULT_PARAM_DISTRIBUTIONS`. |
| `src/phishing_xai/baselines.py` (2,983 lines) | All baseline builders and stats: `build_tfidf_lr`, `build_tfidf_svm` (CalibratedClassifierCV, sigmoid, 3-fold, train only), `build_torch_baseline` (BiLSTM/CNN), `train_distilbert`, `fit_threshold_for_recall`, `mcnemar_test`, `bootstrap_precision_ci` / `bootstrap_f1_ci`, `measure_latency` (median of 200, batch 1, warmup 5, CUDA synchronisation), `evaluate_robustness`, `evaluate_explainability`, `load_baseline_model` / `save_baseline_model` (format `phishing_xai.baseline.v1`). |
| `src/phishing_xai/evaluate.py` (170 lines) | `compute_metrics` (accuracy, precision, recall, F1, ROC-AUC at a threshold), confusion-matrix and ROC plotting. |
| `src/phishing_xai/data.py` | `load_data`, `deduplicate_data`, `create_stratified_splits`, `compute_near_dup_hash` (MD5 of first 200 alphanumeric chars). |
| `src/phishing_xai/augment.py` | `synonym_replacement` (WordNet, replace_ratio 0.2, seed-controlled RNG), `balance_training_data` (train only). |
| `scripts/run_baselines.py` (691 lines) | Baseline driver: `--models`, `--seeds` (default 42/1/7), per-model+seed result merging into `baseline_results.json`, `_fit_sklearn`, `_fit_distilbert`, `_balanced_train`. |
| `scripts/run_system_complexity_report.py` (1,857 lines) | System-complexity verdict generator (precision-first ladder, paired bootstrap CIs). |
| `results/RESULTS.md` §§6–11 | Verified ladder, multimodal, robustness, latency, OOD, calibration and threshold-transfer results quoted in §3. |
| `results/baselines/baseline_results.json` | Saved per-seed `y_pred`/`y_prob` for every model (see §4). Recomputed metrics from these predictions match the stored metrics to 0.000000 (see 09, §3). |
| `results/reproducibility_phase1/checkpoint_manifest.json` + `SHA256SUMS` | Checkpoint inventory (§2). 5 verified / 6 missing entries. |
| `results/reproducibility_phase1/phase2_configs/P2-02_roberta_seeds_1_7.json`, `P2-03_modern_ood_evaluation.json`, `P2-04_robustness.json`, `P2-06_latency_complexity.json` + `README.md` | Legacy draft configs (marked DO NOT EXECUTE; names are legacy). Hyperparameters, gates and open decisions reused here with attribution; nothing executed. |
| `results/canonical_results.json` (482 records) | Canonical verified values (474 VERIFIED / 6 UNVERIFIED / 1 HISTORICAL / 1 PARTIALLY VERIFIED). |
| `results/distilbert/seed_{42,1,7}/test_pred.npy`, `test_prob.npy` | Cross-checked against `baseline_results.json`: identical for all three seeds (see 09, §3). |
| `experiments/modern_phishing_ood/` | Existing OOD predictions (30 per-email CSVs), reports, calibration and threshold-transfer analyses. |

No GPU was used, no model was loaded, no checkpoint was re-scored, no file
was modified. All numbers below are quoted from the inspected artifacts or
computed read-only from saved predictions (09).

## 2. Checkpoint inventory (verified state at design time)

| Model | Seed | Checkpoint path | Params | Size (B) | SHA-256 (prefix) | Status |
|---|---|---|---|---|---|---|
| RoBERTa | 42 | `results/best_model.pt` | 124,647,170 | 498,672,794 | `cb4748ca…` | VERIFIED (14 byte-identical copies; subset test 200/200 and 500/500 vs stored predictions) |
| RoBERTa | 1, 7 | — | — | — | — | MISSING — never trained. Stored "seeds 1/7" predictions in `baseline_results.json` are byte-identical copies of seed 42 (verified 2026-12-10: `y_pred` and `y_prob` equal for 42/1/7). The RoBERTa 3-seed aggregate (std 0.0) is therefore invalid. |
| DistilBERT | 42 | `results/distilbert/seed_42/best_distilbert.pt` | 66,955,010 | 267,856,991 | `ffe7fb1f…` | VERIFIED (9 copies; subset 200/200, 500/500) |
| DistilBERT | 1 | `results/distilbert/seed_1/best_distilbert.pt` | 66,955,010 | 267,856,991 | `f08b30e2…` | VERIFIED (4 copies; subset 200/200) |
| DistilBERT | 7 | `results/distilbert/seed_7/best_distilbert.pt` | 66,955,010 | 267,856,991 | `6ebd0507…` | VERIFIED (4 copies; subset 200/200) |
| BiLSTM | 42 | `results/bilstm/best_bilstm.pt` | 6,236,034 | 25,553,742 | `dbdaf7aa…` | VERIFIED (17 byte-identical copies; stored predictions reproduced 3,495/3,495, F1 0.9658) |
| BiLSTM | 1, 7 | — | — | — | — | MISSING — no checkpoint files. Saved predictions exist in `baseline_results.json` (real per-seed runs, see §4) but cannot be re-scored from a checkpoint. |
| CNN | 42 | — (see note) | 6,308,354† | 24.06 MB† | — | MISSING / UNVERIFIED. Manifest status: missing ("never saved"). No `best_cnn.pt` was found in the repo (`find results -name "*.pt"` returns only the five verified files above) or in `~/workspace/kaggle_downloads/stage_d/results/baselines/`. A copy is reported to exist somewhere on disk, but no path or hash was located during this design inspection — treat as UNVERIFIED until a path + SHA-256 + a subset re-score against the stored seed-42 predictions is produced. |
| TF-IDF+LR | 42/1/7 | — | 40,001‡ | 0.89 MB‡ | — | Never saved by design; refit-on-demand (fast, deterministic). No artefact to recover. |
| TF-IDF+SVC | 42/1/7 | — | 3,972,261‡ | 54.81 MB‡ | — | Never saved by design; refit-on-demand. No artefact to recover. |

† CNN param count and size are from `baseline_results.json` (`models.cnn.aggregate`), i.e. from the training run record, not from a checkpoint file.
‡ TF-IDF counts are per the stored aggregate (seed-42 refit values differ by seed; see §6.5–6.6).

Two manifest anomalies remain open: H2, a truncated 22 MB RoBERTa copy (unloadable,
not copied); H3, a distinct 4th DistilBERT weight set misfiled under a RoBERTa
filename (`best_model.pt`, 267,862,521 B, SHA-256 `23b051f1…`) of unknown
provenance — not tested, not to be used unless provenance is established.

## 3. Shared protocol (applies to every model plan)

These rules are not negotiable per model; a per-model section states only what
differs from them.

- **Splits (frozen):** `results/splits.json` — train 11,215 / validation 2,803 /
  test 3,495; retained 17,513 of 18,650 raw rows (16 null, 3 empty-after-cleaning,
  533 conflicting-label rows dropped in full, 585 exact duplicates dropped).
  Near-duplicate groups (first-200-char MD5) are kept in one split by
  construction. No re-splitting. Any new training run uses these splits.
- **Thresholds:** reporting threshold 0.5; operating thresholds are fitted on
  validation only, never on test and never on OOD. Two threshold rules are used
  throughout: precision-first (maximise precision subject to validation recall
  ≥ 0.85, the deployment ladder rule) and recall-floor variants at 0.85 / 0.90 /
  0.95 for OOD threshold-transfer analysis (labelled as target-domain
  recalibration, not pure OOD).
- **Seeds:** 42 / 1 / 7 throughout. Target: 5 seeds (42, 1, 7 plus two further
  seeds to be fixed before the run, e.g. 123 and 2026) for any model whose
  headline claim rests on a seed mean; minimum 3 seeds. A single-seed result is
  reported as single-seed, never as an aggregate.
- **Predictions saved, not F1-only:** every scoring run saves per-email
  `y_pred` + `y_prob` (and `y_true` reference) so every number is recomputable.
  The loaded-checkpoint robustness runs (F1-only) and the RoBERTa/BiLSTM
  faithfulness summaries (no per-email records) are the cautionary examples.
- **Never run on untrained base weights.** Every loader must fail (or refuse
  with a loud warning and a `NOT RUN YET` record) on a missing checkpoint. The
  multimodal precedent (untrained `roberta-base` fallback: all scores 0.43–0.44,
  all samples labelled Safe) must never be repeated as detection evidence.
- **Never silently refit.** `load_scorer` in `baselines.py` fits BiLSTM/TF-IDF
  on the train split when a checkpoint is missing or wrong-kind; any future
  script must verify artefact existence first and record `NOT RUN YET` if it is
  missing (legacy P2-04/P2-06 gating conditions; D7).
- **Calibration:** binary ECE with 10 bins, computed from saved probabilities,
  reported in-distribution and per OOD set; calibration method (Platt/temperature
  vs isotonic) is fitted on validation only. Max-confidence ECE must not be
  mixed with binary ECE (published values differ: RoBERTa binary 0.0108 vs
  max-confidence 0.0088).
- **Latency:** `measure_latency` protocol (`baselines.py:478`) — median of 200
  emails, batch size 1, 5 warmup, CUDA synchronisation before/after each call;
  extended in this design to P90/P95 and batch sizes 1/8/32, GPU and CPU
  separately, with `nvidia-smi` output and host CPU model recorded in every
  latency JSON. GPU and CPU timings from different sessions are labelled as
  separate sessions.
- **Environment:** `pip freeze` recorded before every GPU run; Kaggle quota
  checked and stated (remaining quota, exact stage, expected GPU-hours) before
  any spend; owner go-ahead per stage. No run is authorised by a long brief.
- **Statistics:** paired tests on saved predictions (exact McNemar on errors;
  paired bootstrap, 2,000 resamples, seed 42, on metric differences); Holm
  correction within each family (see 08, §6). A claim is "significant" only when
  its interval excludes zero after correction; "not significant" is reported as
  such, never as "no difference".

## 4. Verified in-distribution baseline (what the new runs must beat or match)

Test n = 3,495 (2,173 safe / 1,322 phishing), threshold 0.5. Values from
`results/RESULTS.md` §6 and `baseline_results.json` aggregates; seed-42 values
recomputed from saved predictions in 09 with zero difference.

| Model | Seeds (real) | Precision | Recall | F1 | ROC-AUC | ECE-10 | GPU ms | CPU ms |
|---|---|---|---|---|---|---|---|---|
| RoBERTa | 1 (42 only) | 0.9690 | 0.9932 | 0.9809 | 0.9986 | 0.0108 | 15.50 | 242.50 |
| DistilBERT | 3 | 0.9890 ± 0.0022 | 0.9476 ± 0.0122 | 0.9678 ± 0.0054 | 0.9983 | 0.0151 | 9.07 | 118.62 |
| BiLSTM (tuned) | 3 | 0.9719 ± 0.0015 | 0.9428 | 0.9571 | 0.9942* | 0.0201 | 8.37 | 19.90 |
| CNN | 1 (42 only) | 0.9732 | 0.9614 | 0.9673 | 0.9969 | 0.0189 | —† | —† |
| TF-IDF+LR | 3 | 0.9701 | 0.9831 | 0.9766 | 0.9981 | 0.0316 | — | 1.09 |
| TF-IDF+SVC | 3 | 0.9820 ± 0.0007 | 0.9889 | 0.9854 | 0.9992 | 0.0060 | — | 8.47 |

\* BiLSTM ROC-AUC 0.9942 is the 3-seed aggregate mean; seed-42 value 0.9955.
† CNN latency: no valid value exists. CPU 1.65 ms WITHDRAWN (timed on CUDA);
GPU 1.33 ms UNVERIFIED (timed without CUDA synchronisation). The
`baseline_results.json` CNN latency entries (CPU 1.42 ms, GPU 1.23 ms) are the
same invalid measurement and must not be quoted.

Deployment pick under the precision-first ladder (highest precision, validation
recall ≥ 0.85): **DistilBERT**. Best F1 / accuracy / ROC-AUC: TF-IDF+SVC.
Best recall: RoBERTa. Lowest latency: TF-IDF+LR. No model wins everywhere; the
generalised verdict, not the ladder alone, governs deployment (RESULTS.md §6).

## 5. Per-model plans

Each plan follows the same eleven stages. Stage 0 is the provenance/validity
gate: no later stage for that model starts until Stage 0 passes or is explicitly
recorded as failed with a recovery plan.

**Stages:** 0 Provenance/validity check · 1 Original-data training (or
re-scoring of the verified checkpoint) · 2 Synthetic-data augmentation ·
3 Multi-seed training · 4 Validation-based threshold selection · 5 Calibration ·
6 In-distribution testing · 7 Existing OOD · 8 Unseen-generator testing ·
9 Latency / GPU memory / model size · 10 Explainability compatibility.

### 5.1 RoBERTa (`roberta-base`, AutoModelForSequenceClassification, 124,647,170 params)

- **Stage 0 — provenance: PASSED for seed 42, FAILED (missing) for seeds 1/7.**
  Seed-42 checkpoint verified (SHA-256 `cb4748ca…`, 14 copies, subset 200/200
  and 500/500). Known quirk, resolved: the checkpoint's `position_embeddings`
  is [514, 768] and `token_type_embeddings` [1, 768] vs a config rebuild's
  [512, 768] / [2, 768] (net +768 params); the checkpoint is correct, the
  rebuild config is wrong — any re-scoring must load the checkpoint weights, not
  rebuild from config. Seeds 1/7 do not exist; the stored "3-seed aggregate" is
  one run copied three times and must be replaced, not cited.
- **Stage 1 — original-data training:** seeds 1 and 7 from the staged tuned
  config (legacy P2-02): batch 8, lr 1e-5, epochs 3, AdamW, AMP, early stopping
  on validation F1 (patience 3). **Open decisions before launch:** (a) final
  `max_length` 512 (match seed 42) vs 256 (match tuning — tuning used 256,
  subsample 4,000); (b) whether seeds 1/7 vary the augmentation sample as well
  as the training seed. Record `train_seconds` and peak memory for both seeds —
  RoBERTa training time is currently unrecorded anywhere, so the legacy
  estimate of 1–2 GPU-hours total for both seeds is UNVERIFIED until measured.
  Save per-seed checkpoints as `results/best_model_seed{1,7}.pt`; never
  overwrite seed-42 `results/best_model.pt`. If the tuning file cannot be
  sourced in-repo (`results/tuning/best_params.json` does not exist in the repo;
  batch 8 is verified only from the out-of-repo staging copy), STOP — batch 8 is
  not re-derivable from the repo alone.
- **Stage 2 — synthetic augmentation:** same four augmentation tracks as §7
  (original only; LLM-only; CTGAN/TVAE-only; combined; controlled NLP — see 08,
  §2). For RoBERTa the augmentation-ratio ladder is 10 / 25 / 50 / 100% of the
  balanced-train size, added to (not replacing) the 2,863 WordNet augmentations
  already in the balanced train set; synthetic rows are labelled by construction
  and must pass the leakage audit (exact + near-duplicate + URL overlap vs the
  17,487 unique training hashes) before training. Hypothesis H-R1: synthetic
  augmentation narrows the PhishNChips recall gap (R 0.0280 at threshold 0.5)
  without dropping in-distribution precision below 0.96. Hypothesis H-R2: LLM
  augmentation helps ranking (ROC-AUC) more than CTGAN/TVAE, which helps only
  calibration. Both are hypotheses, not expectations to be confirmed by
  construction.
- **Stage 3 — multi-seed:** 5 seeds preferred (42, 1, 7 + 2 fixed before the
  run), 3 minimum. After Stage 1, recompute the paired bootstrap CIs on
  3-seed-mean precision differences (DistilBERT-vs-RoBERTa, SVC-vs-RoBERTa,
  LR-vs-RoBERTa) — the comparison the paper currently cannot make — and
  regenerate the system-complexity report.
- **Stage 4 — thresholds:** precision-first threshold on validation; recall
  floors 0.85 / 0.90 / 0.95 recorded for OOD transfer. Note the existing
  pathology: validation-fitted thresholds (~0.99) detect almost nothing on
  PhishNChips; the transfer analysis must report this, not hide it.
- **Stage 5 — calibration:** in-distribution ECE 0.0108 (verified). OOD ECE
  0.483 on PhishNChips (worst-but-one); mean P(phishing) 0.033 on phishing vs
  0.002 on legit — scores squashed near zero. Verdict from RESULTS.md §11.2:
  calibration/threshold failure, not ranking failure (ROC-AUC 0.7787, P@R.90
  0.5636). Temperature scaling fitted on validation is the first calibration
  intervention to test; target-domain recalibration (threshold transfer) is the
  second, labelled as using labelled OOD data.
- **Stage 6 — in-distribution testing:** single test evaluation per seed on the
  frozen test set (train.py final-evaluation rule: test touched once, on the best
  checkpoint). Report P/R/F1/ROC-AUC/PR-AUC/P@R.90/FPR with per-seed values and
  mean ± std.
- **Stage 7 — existing OOD:** PhishNChips (primary), Frontiers LLM, Frontiers
  human, BEC, BEC-poisoned, PhishFuzzer (see 08, OOD tracks 0–5). RoBERTa is
  best on Frontiers LLM (R 0.9394 / F1 0.9686) and worst operationally on
  PhishNChips (R 0.0280). All six sets, all seeds, per-email predictions saved.
- **Stage 8 — unseen-generator testing:** Zenodo v3 and Zero-Day corpus as a
  labelled synthetic track only; PhishFuzzer Manual 300 as the small secondary
  real-human check (n=300; 1 known training-overlapping row dropped). No new-set
  result may be described as real-world phishing performance. Leakage audit
  before scoring (legacy P2-08); template-group-aware splits for Zenodo v3.
- **Stage 9 — latency / memory / size:** GPU 15.50 ms, CPU 242.50 ms (median of
  200, batch 1, T4). **Unresolved:** second run 17.83 ms GPU (D-13) with no
  canonical run named — re-measure in the same session as the P90/P95 extension
  and label the non-canonical value as a second-session measurement if it does
  not reproduce. GPU memory during training and inference: NOT MEASURED for any
  model — record peak allocated + reserved (torch.cuda) per run. Size 475.57 MB.
  Explanation time LITA median 30.87 s/email (mean 36.65, range 14.62–75.92) —
  the cost is LIME perturbation sampling, not the model.
- **Stage 10 — explainability:** LITA-magnitude comp@5 0.1055 / suff 0.0809
  (best sufficiency, best comprehensiveness of the three transformer/DL models);
  LIME comp 0.1115 / suff 0.1640; TI comp 0.0337 / suff 0.2058 (n=97 of 100, 3
  too short after 512-token truncation). Alpha 0.5 is the current LITA setting;
  comprehensiveness peaks at alpha 0.75 (0.1424) — re-test alpha on the new
  seeds rather than assuming 0.5. Top-5 word agreement with BiLSTM is low
  (Jaccard 0.1004, Spearman −0.4974, n=10) — see 09 for the prediction-level
  counterpart (probability Spearman 0.7995, the lowest of any pair).

### 5.2 DistilBERT (`distilbert-base-uncased`, 66,955,010 params)

- **Stage 0 — provenance: PASSED for all three seeds.** Hashes `ffe7fb1f…`
  (42), `f08b30e2…` (1), `6ebd0507…` (7); subset tests 200/200 (all) and
  500/500 (seed 42). Format `phishing_xai.distilbert.v1`. Note the payload
  config lists `DistilBertForMaskedLM` as the architecture — a loading quirk to
  record, not to "fix" silently. Best val F1: 0.9762 (42, epoch 3), 0.9610
  (1, epoch 1), 0.9613 (7, epoch 3).
- **Stage 1 — original-data training:** no retraining needed for seeds 42/1/7.
  Re-scoring from the verified checkpoints is the Stage 1 action (e.g. for new
  OOD sets and robustness). Training config for any new seed: batch 16, lr
  2e-5, epochs 3, max_length 256, `train_distilbert` (`baselines.py:1610`),
  ~389 s/seed on T4 (measured, std 0.42 s — suspiciously tight; re-record on
  any new run).
- **Stage 2 — synthetic augmentation:** same tracks as §7. Hypothesis H-D1:
  DistilBERT's OOD ranking (best ROC-AUC 0.8222, PR-AUC 0.8250, P@R.90 0.6348
  on PhishNChips) transfers best under target-domain recalibration — already
  supported by threshold transfer (holdout F1 0.766, best of five) — so
  augmentation should be judged on recall recovery at fixed FPR, not on
  in-distribution F1. Hypothesis H-D2: augmentation reduces the seed-42-only
  robustness anomaly (see Stage 7 note) — test, do not assume.
- **Stage 3 — multi-seed:** already 3 real seeds; extend to 5 only if the
  ensemble analysis (07/09) needs a tighter seed-mean CI. Seed self-agreement
  measured from saved predictions: 42-vs-1 agreement 0.9800 (70 disagree),
  42-vs-7 0.9794 (72 disagree) — the largest seed instability of any multi-seed
  model except BiLSTM.
- **Stage 4 — thresholds:** precision-first; seed-42 test threshold behaviour is
  the deployment reference (P 0.9868 / R 0.9614 / F1 0.9739 at seed 42).
- **Stage 5 — calibration:** in-distribution ECE 0.0151 (verified). OOD ECE
  0.491 on PhishNChips — worst of the five; mean P(phishing) 0.018. Verdict:
  calibration/threshold failure with the best ranking of the five. Calibration
  is the highest-value intervention for this model; any ensemble using
  DistilBERT probabilities must calibrate them first (07, §4).
- **Stage 6 — in-distribution testing:** 3-seed mean P 0.9890 ± 0.0022
  (highest precision), R 0.9476 ± 0.0122, F1 0.9678 ± 0.0054, ROC-AUC 0.9983.
  Seed-42 paired bootstrap vs RoBERTa: precision +1.78 [+0.96, +2.64] points
  (significant); McNemar on errors p=0.0754 (not significant on errors — the two
  tests answer different questions).
- **Stage 7 — existing OOD:** PhishNChips R 0.0140 (worst recall), F1 0.0276;
  Frontiers human best (R 0.8572 / F1 0.9231); BEC R 0.1502 (worst); BEC-poisoned
  R 0.2344. The model that ranks best OOD detects least at threshold 0.5 — the
  central calibration story of the study.
- **Stage 8 — unseen-generator testing:** as §5.1 Stage 8. DistilBERT is the
  model most likely to benefit from unseen-generator data if the generator
  differs from the training distribution in ranking-preserving ways; measure
  ROC-AUC/PR-AUC per new set, not F1 at 0.5 alone.
- **Stage 9 — latency / memory / size:** GPU 9.07 ms, CPU 118.62 ms (median of
  200, batch 1). The 9.55 ms "CPU" figure from the final-training driver is
  WITHDRAWN (it timed the model on CUDA); the 9.57 ms GPU figure from the same
  driver is a second-session value. Size 255.45 MB. LITA median 15.69 s/email —
  about twice as fast as RoBERTa, ~8x slower than BiLSTM-IG. GPU memory: NOT
  MEASURED — record on the next run.
- **Stage 10 — explainability:** LITA-magnitude comp@5 0.0498 / suff 0.0363 —
  well below RoBERTa (0.1055) and BiLSTM (0.0950); LIME 0.0469 / 0.0538
  (n=97, 3 CUDA OOM failures during explanation; truncation 128 tokens). Alpha
  0.5 is best on both measures for both LITA variants, but the paired 95% CIs
  include zero — no lead is statistically established. The faithfulness gap is
  a deployment-relevant weakness: DistilBERT is the ladder pick, but its
  explanations are the least faithful. Re-measure faithfulness on the same 97
  emails after any augmentation run.

### 5.3 BiLSTM (tuned; SimpleTokenizer vocab 30,000; 6,236,034 params)

- **Stage 0 — provenance: PASSED for seed 42, FAILED (missing) for seeds 1/7.**
  Seed-42 checkpoint verified 2026-12-04 and re-hashed 2026-12-10
  (SHA-256 `dbdaf7aa…`, 17 byte-identical copies; predictions reproduced
  3,495/3,495). The earlier "BiLSTM unrecoverable" decision no longer holds for
  seed 42; no retrain is needed for seed 42. Seeds 1/7 checkpoints are missing;
  their saved predictions in `baseline_results.json` are real per-seed runs
  (they differ from seed 42: 89 and 104 disagreements respectively). The
  bigger hidden-256 variant (8,516,994 params, 1 seed, P 0.9711 / R 0.9652 /
  F1 0.9681) was deliberately not saved — it is a separate model, not a seed.
  **Provenance flag:** the stage_d staging copy's BiLSTM `.npy` prediction
  files match no stored seed in `baseline_results.json` (75–129 disagreements
  vs every seed, and 51–104 vs the big variant) — their provenance is
  UNVERIFIED; do not use them. Only `baseline_results.json` BiLSTM predictions
  are the verified source.
- **Stage 1 — original-data training:** retrain seeds 1/7 (and any new seeds)
  with the tuned config: emb_dim 200, hidden 64, layers 2, dropout 0.5,
  lr 0.002, max_len 128, batch 16, patience 3, vocab 30,000
  (`build_torch_baseline`, `train_torch_classifier`). Tuning ran (6B-1, 10
  trials × 3 epochs, seed 42; best val P 0.9798 / R 0.9364 / F1 0.9576).
  Save artefacts this time (`save_baseline_model`, format
  `phishing_xai.baseline.v1`) — the missing-checkpoint failure must not recur.
  Mean train time 135.80 s ± 38.88 s per seed (3-seed record) — the large std is
  itself a datum (early-stopping epoch varies); record epochs run per seed.
- **Stage 2 — synthetic augmentation:** same tracks as §7. Hypothesis H-B1:
  BiLSTM, the weakest OOD ranker (PhishNChips ROC-AUC 0.6801, P@R.90 0.5263),
  gains ranking from LLM augmentation but not from CTGAN/TVAE tabular
  augmentation, because its failure is representational (ranking), not
  calibration alone. Hypothesis H-B2: augmentation at 100% hurts BiLSTM
  in-distribution F1 more than it helps OOD — the ratio ladder is the test.
- **Stage 3 — multi-seed:** 3 real prediction sets exist; only seed 42 has a
  checkpoint. Retraining seeds 1/7 closes the checkpoint gap; extend to 5 seeds
  if budget allows. Seed self-agreement: 42-vs-1 0.9745 (89 disagree), 42-vs-7
  0.9702 (104 disagree) — the least seed-stable model in the study.
- **Stage 4 — thresholds:** precision-first; note the seed-42 validation
  threshold and the fitted-threshold behaviour on OOD (threshold-transfer fitted
  threshold 3.3e-09 — a symptom of miscalibration, not an operating point).
- **Stage 5 — calibration:** in-distribution ECE 0.0201 (verified; seeds 1/7:
  0.0273 / 0.0216). OOD ECE 0.474 on PhishNChips; mean P(phishing) 0.054. Verdict:
  both ranking and calibration failure (weakest P@R.90 and second-worst ROC-AUC,
  plus squashed scores).
- **Stage 6 — in-distribution testing:** 3-seed mean P 0.9719 ± 0.0015,
  R 0.9428, F1 0.9571; seed-42 F1 0.9658. McNemar vs RoBERTa p=0.0002
  (RoBERTa significantly fewer errors); SVC-vs-BiLSTM McNemar p=3.64e-08
  (recomputed 2026-12-10 from saved predictions: b=16, c=65 — matches the
  published value).
- **Stage 7 — existing OOD:** PhishNChips R 0.0550 / F1 0.1034; Frontiers LLM
  R 0.4787 / F1 0.6467 (worst); Frontiers human R 0.7226 / F1 0.8381; BEC
  R 0.2102 / F1 0.3468. Robustness: truncated F1 exactly equals clean F1
  (0.9658) — legacy P2-04a flags this no-op as an anomaly to re-check with
  predictions saved before any new perturbation is designed around it.
- **Stage 8 — unseen-generator testing:** as §5.1 Stage 8. BiLSTM is the
  canary model for generator shift: if a new generator fixes BiLSTM ranking
  without fixing the transformers, the failure is generator-specific.
- **Stage 9 — latency / memory / size:** GPU 8.37 ms, CPU 19.90 ms (median of
  200, batch 1). Competing CPU value 18.18 ms (second session, unresolved).
  Size 24.37 MB. LITA-IG median 1.87 s/email — **UNVERIFIABLE** (D7: may have
  been measured on a silent 3-epoch refit, not the tuned artefact, via
  `run_latency_explain_time.py:266`); re-measure on the verified seed-42
  checkpoint or withdraw the figure. GPU memory: NOT MEASURED.
- **Stage 10 — explainability:** LITA-magnitude @5 comp 0.0950 / suff −0.0027
  (best sufficiency of any model); LIME @5 comp 0.0814 / suff 0.0002; LITA-IG
  (Captum) @5 comp 0.0752 / suff −0.0044 (n=97, truncation 128 tokens).
  Minmax alpha 0.5 best on both; magnitude alpha 0.5 best comprehensiveness,
  alpha 0.25 best sufficiency. BiLSTM LIME top-word lists contain duplicate
  tokens (subword pieces mapping to the same word), which depresses the
  RoBERTa–BiLSTM top-5 Jaccard (0.1004) slightly — fix the dedup before
  re-measuring explanation agreement.

### 5.4 CNN (1D-CNN; SimpleTokenizer vocab 30,000; 6,308,354 params)

- **Stage 0 — provenance: FAILED (missing / unverified).** No checkpoint in
  the repo; manifest status missing. The single-seed stored predictions
  (seed 42, P 0.9732 / R 0.9614 / F1 0.9673) are the only CNN evidence, and
  they are internally consistent (recomputed metrics match stored metrics to
  0.000000; stage_d `.npy` files match the JSON exactly). But without a
  checkpoint, no CNN result can be re-scored, and no CNN latency can be
  measured on the original model. **Stage 0 recovery is a retrain, not a
  recovery** — label it as a new run.
- **Stage 1 — original-data training (retrain):** config from the run record:
  emb 200, 128 filters, kernels 3/4/5, max_len 256, batch 32, lr 0.001,
  8 epochs (`build_torch_baseline`, kind `cnn`), train time 31.90 s seed 42
  (legacy P2-06 cites 30.05 s — reconcile at retrain time; both are
  single-session records). Best val F1 0.9665 (recorded). Save the artefact
  this time (`best_cnn.pt`, format `phishing_xai.baseline.v1`); record SHA-256
  and add a manifest entry. Needs its own explicit owner approval — it is new
  training, not measurement (legacy P2-06 gate). Retrain seeds 42/1/7 (3
  minimum) so CNN stops being the only single-seed model; 5 seeds if budget
  allows.
- **Stage 2 — synthetic augmentation:** same tracks as §7. Hypothesis H-C1:
  CNN behaves like BiLSTM under augmentation (local n-gram features benefit
  from paraphrase augmentation, suffer from tabular augmentation) — test
  against BiLSTM as the paired control. Hypothesis H-C2: CNN's OOD ranking
  (PhishNChips ROC-AUC not reported for CNN in the existing OOD work — CNN was
  not run on OOD) is between BiLSTM and TF-IDF+SVC; the retrain must include an
  OOD scoring pass to fill this gap.
- **Stage 3 — multi-seed:** from 1 seed to 3 (minimum) as part of the retrain.
  Until then, every CNN claim is single-seed and must be labelled as such; no
  CNN seed-mean, no CNN paired CI on a seed mean.
- **Stage 4 — thresholds:** precision-first on validation, as for all models.
  The stored seed-42 `threshold_val` and `metrics_at_val_threshold` exist in
  `baseline_results.json` — reuse the protocol, do not copy the value to new
  seeds.
- **Stage 5 — calibration:** in-distribution ECE 0.0189 (verified from saved
  probabilities). OOD ECE: NOT RUN YET — CNN was not run on any OOD set.
  Calibration must be measured on the retrained model before any ensemble use.
- **Stage 6 — in-distribution testing:** seed-42 values above; McNemar vs
  RoBERTa p=0.0006 (RoBERTa significantly fewer errors). Re-measure on the
  retrained seeds; do not present the old single-seed numbers as the retrained
  model's results.
- **Stage 7 — existing OOD: NOT RUN YET.** CNN is the only model with no OOD
  row at all. First OOD pass (all six existing sets) is part of the retrain
  stage, using the retrained checkpoint.
- **Stage 8 — unseen-generator testing:** as §5.1 Stage 8, after Stage 7.
- **Stage 9 — latency / memory / size:** NO VALID LATENCY EXISTS. CPU 1.65 ms
  withdrawn, GPU 1.33 ms unverified, and the `baseline_results.json` entries
  (CPU 1.42 ms, GPU 1.23 ms) are the same invalid measurement. First valid
  latency comes from the retrain + fixed `measure_latency` (CUDA
  synchronisation; legacy P2-06b). Size 24.06 MB (run record). GPU memory: NOT
  MEASURED.
- **Stage 10 — explainability:** CNN explainability was never measured
  (no LIME/TI/LITA run, no IG run). `evaluate_explainability`
  (`baselines.py:2263`) supports IG on the embedding for torch baselines, and
  `integrated_gradients_scores` (`baselines.py:2195`) exists — the CNN
  explainability pass is a first measurement, not a repeat. Compatibility is
  therefore UNVERIFIED; do not include CNN in an explanation-fusion ensemble
  until at least an IG faithfulness measurement exists.

### 5.5 TF-IDF+LR (word 1–2 gram, LogisticRegression; 40,001 params)

- **Stage 0 — provenance: NOT APPLICABLE (refit-on-demand).** No checkpoint
  by design; the model is the fitted pipeline (vectorizer + LR). Refit is fast
  (mean train time 8.36 s ± 4.32 s) and deterministic given seed and config.
  The risk is not a missing file but a silently different config: per-seed
  fitted configs differ, and no single seed's config is "the" config. Every
  refit must record C, ngram_range, max_features and vocabulary size. Seed-42
  recorded config: C=10, ngram (1,2), max_features None.
- **Stage 1 — original-data training:** refit per seed on the balanced train
  set (`build_tfidf_lr`, `random_search_tfidf` for any re-tuning; any re-tuning
  is a new experiment, not a repeat — the seed-42 C=10 came from random search
  and must not be assumed optimal for other seeds).
- **Stage 2 — synthetic augmentation:** same tracks as §7, with one extra
  control: TF-IDF models are the most sensitive to vocabulary shift, so the
  augmentation tracks must report out-of-vocabulary rate and vocabulary growth
  per track. Hypothesis H-L1: LLM augmentation helps TF-IDF+LR OOD recall
  (already the best OOD F1, 0.3112 on PhishNChips) more than it helps any neural
  model, because LR's failure is lexical coverage, not ranking. Hypothesis H-L2:
  CTGAN/TVAE augmentation does not help TF-IDF at all (tabular synthetic rows
  carry no new lexical signal) — the combined track tests this.
- **Stage 3 — multi-seed:** 3 real seeds exist; extend to 5 cheaply (CPU-only,
  ~8 s/seed). Seed self-agreement is the highest in the study: 42-vs-1 0.9940
  (21 disagree), 42-vs-7 0.9923 (27 disagree).
- **Stage 4 — thresholds:** precision-first; LR's validation-fitted thresholds
  detect almost nothing on PhishNChips (0.85-floor recall 0.0070) — report the
  threshold-transfer table, including the FPR cost.
- **Stage 5 — calibration:** in-distribution ECE 0.0316 (verified) — the worst
  in-distribution calibration of the six, though still small in absolute terms.
  OOD ECE 0.301 on PhishNChips — the least miscalibrated OOD. LR's native
  `predict_proba` is already a probability, but it still needs a validation-set
  calibration check before ensemble use (07, §4); Platt scaling on validation
  is the default intervention.
- **Stage 6 — in-distribution testing:** 3-seed mean P 0.9701, R 0.9831,
  F1 0.9766. McNemar vs RoBERTa p=0.0771 (seed-42 pairing; not significant);
  paired bootstrap precision difference vs RoBERTa [−0.73, +1.07] points (not
  significant). LR is statistically indistinguishable from RoBERTa on
  precision at seed 42 — the ensemble implication is complementarity, not
  superiority (09).
- **Stage 7 — existing OOD:** best operational model on PhishNChips
  (P 0.9788 / R 0.1850 / F1 0.3112); Frontiers LLM R 0.8187 / F1 0.8999;
  Frontiers human R 0.8400 / F1 0.9126 (tied with RoBERTa); BEC R 0.3164 /
  F1 0.4804; PhishFuzzer R 0.7476 / F1 0.6160 (best F1 on the smallest set,
  n=205 — too small to rank on). LR makes significantly fewer paired errors
  than RoBERTa (McNemar p=9.6e-28), BiLSTM (p=1.9e-22), SVC (p=8.9e-19) and
  DistilBERT (p=1.4e-33) on PhishNChips.
- **Stage 8 — unseen-generator testing:** as §5.1 Stage 8. LR is the model
  whose OOD lead is most likely to survive a generator change if the change is
  lexical; if it does not survive, the lead was dataset-specific.
- **Stage 9 — latency / memory / size:** CPU 1.09 ms/email (median of 200) —
  lowest of all models; no GPU implementation (GPU latency NOT COMPUTABLE, not
  zero). Size 0.89 MB. No explanation time: LR explanations are native
  coefficients (`tfidf_lr_coefficient_scores`, `baselines.py:2142`), effectively
  free — record the coefficient-extraction cost once.
- **Stage 10 — explainability:** native TF-IDF coefficient scores exist and are
  cheap; LIME also applies. No faithfulness measurement (comprehensiveness /
  sufficiency) exists for LR — measure it on the same 97-email protocol before
  claiming LR explanations are faithful. Coefficient explanations are
  word-level and global; they do not need a forward-pass explainer, which is a
  deployment advantage, not a faithfulness claim.

### 5.6 TF-IDF+SVC (char_wb 3–6 gram, LinearSVC + sigmoid calibration; 3,972,261 params)

- **Stage 0 — provenance: NOT APPLICABLE (refit-on-demand).** As §5.5, with
  one extra fact: the probabilities are NOT native. `build_tfidf_svm`
  wraps the pipeline in `CalibratedClassifierCV(method="sigmoid", cv=3)` fitted
  on the train split only — that calibration is what makes `predict_proba`
  exist at all. Any future refit must preserve this (same method, same cv, same
  split discipline) or state the change. Seed-42 recorded config: C=5, char_wb
  ngram (3,6), max_features None (note: the builder default is (3,5) — the
  seed-42 run used (3,6); per-seed configs differ).
- **Stage 1 — original-data training:** refit per seed (`build_tfidf_svm`).
  Mean train time 109.44 s ± 19.65 s (dominated by the 3-fold calibration fit).
  Record calibration method and cv per seed.
- **Stage 2 — synthetic augmentation:** same tracks as §7, same vocabulary
  controls as §5.5. Hypothesis H-S1: SVC's char n-gram features are the most
  robust to paraphrase augmentation (character features survive word
  substitution) and therefore SVC gains least from augmentation in-distribution
  but most under the typo/homoglyph perturbations (legacy P2-04b). Hypothesis
  H-S2: augmentation narrows SVC's OOD ranking gap (worst ROC-AUC 0.6604 on
  PhishNChips) — if it does not, SVC's OOD failure is structural (ranking),
  and the ensemble should use SVC for in-distribution precision, not OOD.
- **Stage 3 — multi-seed:** 3 real seeds; extend to 5 cheaply (CPU-only).
  Seed self-agreement is the highest in the study: 42-vs-1 0.9954 (16
  disagree), 42-vs-7 0.9980 (7 disagree).
- **Stage 4 — thresholds:** precision-first; SVC's validation-fitted thresholds
  detect nothing on PhishNChips at the 0.85 floor (recall 0.0000) — the
  threshold-transfer table must show this.
- **Stage 5 — calibration:** in-distribution ECE 0.0060 (verified) — the best
  calibrated model in-distribution. OOD ECE 0.417 on PhishNChips; mean
  P(phishing) 0.125 on phishing vs 0.042 on legit. Verdict: ranking failure
  first (worst ROC-AUC 0.6604), threshold second. For ensembles: the sigmoid
  calibration fitted on train must be re-checked on validation before fusion,
  and re-fitted (Platt on validation, or isotonic if n allows) if validation
  ECE exceeds 0.05 (07, §4). Never fuse raw decision-function scores.
- **Stage 6 — in-distribution testing:** 3-seed mean P 0.9820 ± 0.0007,
  R 0.9889, F1 0.9854 (best F1, accuracy 0.9889, ROC-AUC 0.9992, PR-AUC
  0.9987). Seed-42 paired bootstrap vs RoBERTa: precision +1.29 [+0.44, +2.17]
  points (significant); McNemar on errors p=0.253 (not significant on errors).
  SVC-vs-BiLSTM McNemar p=3.64e-08; SVC-vs-LR p=0.00041 (both recomputed
  2026-12-10 from saved predictions and matching published values).
- **Stage 7 — existing OOD:** PhishNChips R 0.0810 / F1 0.1486 (second-worst
  F1, worst ranking); Frontiers LLM R 0.6195 / F1 0.7642; Frontiers human
  R 0.8214 / F1 0.9011; BEC R 0.3882 / F1 0.5584 (best on BEC); BEC-poisoned
  R 0.3662; PhishFuzzer R 0.6796 / F1 0.5932. Robustness: highest F1 on clean,
  URL-removed and typo sets; worst drop 1.19 points (truncation, 0.9845 →
  0.9726).
- **Stage 8 — unseen-generator testing:** as §5.1 Stage 8. SVC on BEC is the
  one OOD result where a classical model leads a transformer — test whether it
  survives a generator change before generalising from it.
- **Stage 9 — latency / memory / size:** CPU 8.47 ms/email (median of 200);
  no GPU implementation. Size 54.81 MB (largest of the classical models;
  the 3-fold calibrated wrapper stores three fitted pipelines — record the
  size per fold if size becomes a deployment constraint). No explanation time
  recorded for SVC coefficient/LIME explanations — measure once.
- **Stage 10 — explainability:** no native coefficient path as clean as LR's
  (the calibrated wrapper obscures the underlying LinearSVC coefficients);
  LIME applies, and coefficients can be read from the underlying estimators.
  No faithfulness measurement exists for SVC — measure on the 97-email
  protocol before any explanation claim. For ensembles, SVC contributes
  probabilities only, not explanations, until a faithfulness measurement exists.

## 6. Cross-model summary: what is verified vs what needs new runs

| Check | RoBERTa | DistilBERT | BiLSTM | CNN | TF-IDF+LR | TF-IDF+SVC |
|---|---|---|---|---|---|---|
| Checkpoint verified (seed 42) | Yes | Yes | Yes | **No** | n/a (refit) | n/a (refit) |
| 3 real seeds (predictions) | **No** (1 real) | Yes | Yes | **No** (1) | Yes | Yes |
| 3 real seeds (checkpoints) | **No** | Yes | **No** (1) | **No** (0) | n/a | n/a |
| 5 seeds | No | No | No | No | No | No |
| Valid latency (GPU + CPU) | GPU+CPU* | GPU+CPU | GPU+CPU | **No** | CPU only | CPU only |
| GPU memory measured | No | No | No | No | n/a | n/a |
| In-distribution ECE | Yes | Yes | Yes | Yes | Yes | Yes |
| OOD (6 existing sets) | Yes | Yes | Yes | **No** | Yes | Yes |
| Robustness (3 perturbations) | Yes | Yes | Yes† | Yes† | Yes | Yes |
| Faithfulness measured | Yes | Yes | Yes | **No** | **No** | **No** |
| Explanation time | Yes | Yes | **Unverified** (D7) | No | n/a (coeffs) | No |

\* RoBERTa GPU latency has an unresolved second value (17.83 ms, D-13).
† BiLSTM truncated and DistilBERT urls_removed show exact no-op equality with
clean F1 — legacy P2-04a re-check required before new perturbations are built
on those numbers.

## 7. Augmentation tracks (shared; detailed in 08, §2)

Five tracks, applied identically to every model that trains (retrains for CNN /
BiLSTM seeds 1/7 and RoBERTa seeds 1/7 are the first consumers):

| Track | Name | Construction | Ratio ladder |
|---|---|---|---|
| A0 | Original only | Balanced train set as now (11,215 + 2,863 WordNet) | — (control) |
| A1 | LLM-only | LLM-generated phishing + legit emails, labelled by construction, decontaminated | 10 / 25 / 50 / 100% of balanced-train size, added |
| A2 | CTGAN/TVAE-only | Tabular synthetic rows from the training distribution | 10 / 25 / 50 / 100%, added |
| A3 | Combined | A1 + A2 at the same ratio each | 10 / 25 / 50 / 100%, added |
| A4 | Controlled NLP | WordNet synonym (existing) + controlled typo / paraphrase variants at fixed rates | 10 / 25 / 50 / 100%, added |

Assumptions: synthetic rows are added to, never substituted for, the original
training data; synthetic labels are taken as ground truth by construction and
are therefore only as good as the generator's label discipline — a 200-row
manual audit per generator is required before its track trains (see 08, §2);
leakage audit (exact + near-duplicate + URL overlap) runs on every synthetic
batch before training; augmentation never touches validation or test. The
generators themselves (which LLM, which prompt, which CTGAN/TVAE version and
hyperparameters) are NOT chosen in this design — that is an owner decision
(see §9, D-06). No synthetic data has been generated under this design.

## 8. Research hypotheses (per model; all falsifiable, none assumed true)

- H-R1 / H-R2 (RoBERTa): synthetic augmentation recovers PhishNChips recall
  without dropping in-distribution precision below 0.96; LLM augmentation helps
  ranking more than CTGAN/TVAE.
- H-D1 / H-D2 (DistilBERT): augmentation is judged on recall recovery at fixed
  FPR, not in-distribution F1; augmentation reduces DistilBERT's seed
  instability.
- H-B1 / H-B2 (BiLSTM): LLM augmentation helps BiLSTM ranking, CTGAN/TVAE does
  not; 100% augmentation hurts BiLSTM in-distribution F1.
- H-C1 / H-C2 (CNN): CNN tracks BiLSTM under augmentation; CNN OOD ranking sits
  between BiLSTM and TF-IDF+SVC.
- H-L1 / H-L2 (LR): LLM augmentation helps LR OOD recall most of all models;
  CTGAN/TVAE does not help LR at all.
- H-S1 / H-S2 (SVC): SVC gains least in-distribution from augmentation but most
  under typo/homoglyph perturbation; augmentation does not close SVC's OOD
  ranking gap.
- Cross-model H-X1: no single augmentation track helps all six models — the
  track ranking differs by model family (transformer / recurrent-convolutional /
  classical). H-X2: the 10% ratio is sufficient to detect the direction of an
  augmentation effect; higher ratios change magnitude, not direction.

## 9. What is UNVERIFIED / NOT RUN YET

1. RoBERTa seeds 1/7 training (no checkpoints, no real predictions; stored
   values are copies). RoBERTa training time (no record anywhere).
2. BiLSTM seeds 1/7 checkpoints (predictions exist; checkpoints do not).
3. CNN: everything except single-seed saved predictions — no checkpoint, no
   valid latency, no OOD, no faithfulness, no explanation time. The reported
   on-disk `best_cnn.pt` copy was not located in the repo or in the stage_d
   staging directory during this inspection.
4. GPU memory (peak allocated/reserved) for every model, training and inference.
5. RoBERTa GPU latency second value 17.83 ms (D-13); BiLSTM CPU second value
   18.18 ms; DistilBERT GPU second value 9.57 ms — all second-session values
   awaiting re-measurement or labelling.
6. BiLSTM LITA-IG explanation time 1.87 s/email (D7 — possibly a silent refit).
7. Leakage figure 288/3,727 (7.7%) — STILL UNVERIFIED (Phase 1 consistency
   audit, D-13 area / legacy P2-08).
8. BiLSTM stage_d `.npy` prediction files — provenance UNVERIFIED, match no
   stored seed; excluded from all analysis.
9. Faithfulness for CNN, TF-IDF+LR, TF-IDF+SVC — never measured.
10. Any 5-seed result, any synthetic-augmentation result, any unseen-generator
    result — none exists yet.
11. The 1.34 GPU-hours claim in the paper vs actual 0.324 h, and the paper's
    other Batch 2 errors, are out of scope for this design (paper-correction
    batch, separate decision).

## 10. Owner decisions needed

| ID | Decision | Blocks |
|---|---|---|
| D-01 | RoBERTa seeds 1/7: `max_length` 512 vs 256; vary augmentation sample per seed or not | §5.1 Stage 1 |
| D-02 | CNN retrain: approve as new training (separate go-ahead), seeds 42/1/7, artefact saved | §5.4 Stage 1 |
| D-03 | BiLSTM seeds 1/7 retrain: approve; artefact saved | §5.3 Stage 1 |
| D-04 | 5 seeds vs 3 seeds: which models get 5 seeds, and the two extra seed values | §3, all Stage 3s |
| D-05 | Latency extension (P90/P95, batch 1/8/32, end-to-end timing, GPU-memory recording): approve scope | §3, all Stage 9s |
| D-06 | Generators for tracks A1/A2: which LLM + prompt + seed; which CTGAN/TVAE version + hyperparameters; 200-row manual audit protocol | §7, 08 §2 |
| D-07 | BiLSTM explanation time 1.87 s/email: re-measure on the verified checkpoint or withdraw | §5.3 Stage 9 |
| D-08 | D-13 latency values: re-measure in one session or label as second-session measurements | §5.1/§5.3 Stage 9 |
| D-09 | OOD corpus list for Stage 8 (Zenodo v3 + Zero-Day as synthetic track; PhishFuzzer Manual 300 as secondary check) | §5.1 Stage 8 |
| D-10 | Kaggle quota check + per-stage go-ahead process for each GPU stage (quota stated before spend) | §3 |

## 11. Entry points (existing code; no new code in this design)

- RoBERTa training: `scripts/run_train.py` (+ `src/phishing_xai/train.py`,
  `tune.py`); DistilBERT: `scripts/run_baselines.py --models distilbert`
  (`train_distilbert`, `baselines.py:1610`); BiLSTM/CNN/TF-IDF:
  `scripts/run_baselines.py --models bilstm cnn tfidf_lr tfidf_svm --seeds …`
  (`build_torch_baseline`, `build_tfidf_lr`, `build_tfidf_svm`).
- Thresholds: `fit_threshold_for_recall` (`baselines.py:291`); deployment
  selection: `select_deployment_model` (`baselines.py:313`).
- Latency: `measure_latency` (`baselines.py:478`) — extend to P90/P95 and
  batch 1/8/32 before the run, do not retrofit percentiles afterwards.
- Robustness: `scripts/run_robustness_loaded.py` (existing 3 perturbations) +
  new perturbation functions as a reviewed code change (legacy P2-04b).
- OOD: `experiments/modern_phishing_ood/scripts/run_ood_eval.py` (new sets need
  loader entries — a reviewed code change, not a silent extension).
- Explainability: `evaluate_explainability` / `evaluate_faithfulness_with_proba_fn`
  (`baselines.py:2107, 2263`); LITA/LIME/TI via `src/phishing_xai/explain.py`,
  `faithfulness.py`, `lita.py` (read-only under the hard rule; `model.py` and
  `faithfulness.py` must not be modified).
