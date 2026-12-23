# EXPERIMENT_INVENTORY.md — Phase 0 Repository Audit

**Repository:** `phishing_xai_impl` (GitHub: `syeda-aleeza-zainab/phishing_xai`)
**Audit date:** 2 December 2026 — audited checkout: branch `feature/multimodal-baselines`,
local HEAD `6a23709`, clean tree.
**Status labels:** **EXECUTED** (ran; outputs exist) · **VERIFIED** (outputs re-checked against
their source files in this audit) · **PENDING** (not run) · **FAILED** (ran, did not complete)
· **NOT APPLICABLE** · **UNVERIFIED** (claimed but not traceable in this checkout).

**Note (2026-12-10):** the authoritative Phase 1 inventory is `results/reproducibility_phase1/EXPERIMENT_INVENTORY.md` (47,934 B, 2026-12-02 19:15, inconsistencies I1–I23). This top-level file is the older Phase 0 inventory and is retained for the record; its checkpoint and test-count statements predate the Phase 1 closure and the 2026-12-10 consistency audit.

Companion documents: `RESEARCH_AUDIT.md`, `DATASET_PROVENANCE.md`, `IMPLEMENTATION_PLAN.md`.
Source of truth for claimed results: `results/RESULTS.md` (read in full by the audit).

---

## 1. Implementation rounds A–H (19 Nov 2026, local + Kaggle)

| ID | Experiment | Entry point / script | Models / data | Seeds | Outputs (paths) | Status |
|---|---|---|---|---|---|---|
| A | Data prep: clean, dedup, stratified group splits | `scripts/make_splits.py`, `src/phishing_xai/data.py` | Primary Kaggle CSV, 18,650 rows | 42 | `results/splits.json` (train 11,215 / val 2,803 / test 3,495; retained 17,513) | EXECUTED, VERIFIED |
| B | Augmentation (train-only) | `src/phishing_xai/augment.py`, `scripts/run_train.py:175` | WordNet synonym replacement, +2,863 | 42 | Recorded in `results/splits.json` (`augmentation_samples_added_to_train: 2863`); no augmented CSV on disk | EXECUTED, VERIFIED (arithmetic) |
| C | RoBERTa fine-tune (replication) | `scripts/run_train.py`, `src/phishing_xai/train.py`, `src/phishing_xai/model.py` | RoBERTa, lr 1e-5, epochs 3 (batch 8: recovered 2026-12-02 from out-of-repo staging copy of `stage_b/tuning/results.json`, iteration 8; file not in repo, so not re-derivable from the repo alone — see `CORRECTION_LOG.md`) | 42 | `results/metrics.json` (P 0.9690 / R 0.9932 / F1 0.9809, n=3,495) | EXECUTED, VERIFIED (metrics); config PARTIALLY UNVERIFIED in-repo |
| D | RoBERTa random-search tuning | `scripts/run_tune.py`, `src/phishing_xai/tune.py` | Batch [8,16,32] × lr [1e-5,2e-5,3e-5] × epochs [3,4,5] | 42 | Best val F1 0.9807 claimed in RESULTS.md §3; tuning file **not in repo** (exists only in v8 staging, not opened) | EXECUTED, UNVERIFIED (in-repo) |
| E | Baseline ladder (text) | `scripts/run_baselines.py`, `src/phishing_xai/baselines.py` | TF-IDF+LR, TF-IDF+SVC, BiLSTM (tuned), CNN, DistilBERT (1 seed at the time), dummy | [42,1,7] (CNN 1 seed) | `results/baselines/baseline_results.json` | EXECUTED, VERIFIED except SVC/LR 4-dp values (see RESEARCH_AUDIT.md C-1/C-2) — corrected 2026-12-02 in the living docs (see `CORRECTION_LOG.md`) |
| F | Explainability: LIME / TI / LITA | `scripts/run_explain.py`, `src/phishing_xai/explain.py`, `src/phishing_xai/lita.py` | RoBERTa, BiLSTM, DistilBERT; n=97 emails | 42 | `results/explanations/`, `results/bilstm/explanations/`, `results/distilbert/evals/` | EXECUTED, VERIFIED |
| G | Faithfulness + alpha ablation | `scripts/run_faithfulness.py`, `scripts/run_ablation.py`, `src/phishing_xai/faithfulness.py` | LITA/LIME/TI; α 0–1 × 2 variants; k=5 | 42 | `results/faithfulness.json`, `results/alpha_ablation.json`, `results/bilstm/faithfulness.json`, `results/distilbert/evals/faithfulness.json` | EXECUTED, VERIFIED (α=0.5 best-balance, not best-on-both) |
| H | Complexity / verdict report | `scripts/run_complexity_report.py`, `scripts/run_system_complexity_report.py` | All models; ladder rule | 42 | `results/system_complexity_report.json` / `.md`, `results/system_complexity_plots/` | EXECUTED, VERIFIED (with S-1 rule defect noted; one metadata error: multimodal S1 `n: 120` vs n=96 metrics) |

## 2. Kaggle runs (19–20 Nov 2026)

| ID | Experiment | Kernel / entry point | Outputs | Status |
|---|---|---|---|---|
| K-1 | Kaggle run, stages A–E + 6B (19 Nov, ~21:33 PKT) | Kernels `phishing-xai-stage-a` … `phishing-xai-stage-6b-2`; repo dataset v8; checkpoint dataset v1; results dataset v7 | Results dataset `syedaaleezazainab/phishing-xai-results` v7 (published); `results/` in repo | EXECUTED, VERIFIED (metrics traced to repo files) |
| K-2 | Fix-and-rerun round (19 Nov, 23:44 PKT) | Kernels `phishing-xai-rerun-multimodal-floors`, `phishing-xai-rerun-robustness`, `phishing-xai-rerun-latency` | `results/rerun_mm/`, `results/robustness_rerun/`, `results/rerun_latency/` | EXECUTED, VERIFIED |
| K-3 | DistilBERT full run (20 Nov, ~17:00 PKT; deadline 22:00 met) | Tuning kernel + final-training kernel (3 seeds 42/1/7) + text-evals kernel + multimodal-eval kernel + latency kernel | `results/distilbert/` (summary, per-seed metrics, evals, latency, multimodal, robustness); checkpoint dataset `phishing-xai-distilbert-checkpoint` (private, v2) | EXECUTED, VERIFIED (metrics); checkpoints **not in repo** |
| K-4 | Kaggle pytest | `experiments/modern_phishing_ood/logs/kaggle_pytest_report.md` (kernel v3, 316 collected, HEAD `46785e9`) | 315 passed / 1 failed (sole failure `test_environment_sanity`, Python 3.10 assertion) | EXECUTED, VERIFIED |
| K-5 | Results dataset v8 upload | Staged at `~/workspace/kaggle_uploads/results_v8/` (139 MB, outside repo) | Not uploaded; results dataset still v7 | PENDING (decision outstanding) |

## 3. OOD experiment (19–20 Nov 2026)

| ID | Experiment | Entry point / script | Models / data | Outputs | Status |
|---|---|---|---|---|---|
| O-1 | OOD evaluation, 5 models × 6 sets | `experiments/modern_phishing_ood/scripts/run_ood_eval.py` | RoBERTa, BiLSTM, TF-IDF+LR, TF-IDF+SVC, DistilBERT × PhishNChips, Frontiers human, Frontiers LLM, BEC, BEC-poisoned, PhishFuzzer | `experiments/modern_phishing_ood/results/*_metrics.json` (30 files), `predictions/` (30 CSVs), `reports/ood_table_full.md` + `results/ood_table_full.json` | EXECUTED, VERIFIED (270 cells recomputed, 0 mismatches) |
| O-2 | OOD calibration (ECE-10) | `experiments/modern_phishing_ood/scripts/` (calibration) | Same 5 models; PhishNChips + in-distribution | `experiments/modern_phishing_ood/results/calibration.json` | EXECUTED, VERIFIED (in-dist LR 0.032 / SVC 0.006 / DistilBERT 0.015; RoBERTa/BiLSTM in-dist ECE null = NOT RUN) |
| O-3 | Threshold transfer (labelled recalibration) | `experiments/modern_phishing_ood/scripts/` | 5 models; 20% slice, seed 42, floor 0.85 | `reports/threshold_transfer.md`, `results/threshold_transfer.json` (+ `thresholds_*.json`) | EXECUTED, VERIFIED (correctly labelled NOT pure OOD) |
| O-4 | Paired statistics vs TF-IDF+LR | `experiments/modern_phishing_ood/scripts/compute_task2_completeness.py` | McNemar + bootstrap CIs | `reports/paired_stats_vs_tfidf_lr.md` + `.json` | EXECUTED, VERIFIED (values); **no Holm in this script** (S-3) |
| O-5 | Expanded paired statistics (36 pairs) | `experiments/modern_phishing_ood/scripts/compute_ood_stats_expanded.py` | McNemar + paired bootstrap + Holm | `reports/statistical_comparison_expanded.md`, `reports/ood_stats_expanded.json` | EXECUTED, VERIFIED (Holm applied here only) |
| O-6 | OOD statistics (mirror formulas) | `experiments/modern_phishing_ood/scripts/compute_ood_stats.py` | McNemar + paired bootstrap (local mirror formulas; `baselines` not importable without torch) | `reports/statistical_report.md` | EXECUTED; **no Holm**; one ambiguous "Significant at 0.05" label (S-4a) |
| O-7 | Leakage audit (OOD vs training) | `experiments/modern_phishing_ood/scripts/` (leakage audit, CPU run 2026-11-20) | Exact / body-only / near-dup-hash / MinHash / URL checks | `reports/leakage_audit.md` (table only) | EXECUTED, VERIFIED (table spot-checked 2026-12-02 against `experiments/modern_phishing_ood/results/leakage_audit_local.json`, which IS in this checkout — tracked; the audit's "JSONs absent" referred to the repo-root `results/leakage_audit*.json` paths, which do not exist; see `LEAKAGE_RECONCILIATION.md` §5) |
| O-8 | Robustness (truncation / URL / typo) | `scripts/run_robustness_loaded.py` + rerun kernel | 6 models (RoBERTa, BiLSTM, TF-IDF+LR, TF-IDF+SVC, CNN, DistilBERT) | `results/robustness_rerun/`, `results/distilbert/robustness/robustness_loaded.json` | EXECUTED, VERIFIED |
| O-9 | Latency + explanation time | `scripts/run_latency_explain_time.py` (+ DistilBERT latency kernel) | RoBERTa, BiLSTM, DistilBERT (+ refit baselines in robustness kernel) | `results/rerun_latency/latency_explain_time.json`, `results/distilbert/latency/latency_explain_time.json` | EXECUTED, VERIFIED (numbers); **code bug B-1/B-2 still live in other scripts** |
| O-10 | Multimodal evaluation (floors 0.80 + 0.85) | `scripts/run_multimodal_eval.py` (+ rerun kernel) | 5 backbones + rule-based; weighted fusion; 4-ablation (a)–(d) | `results/multimodal_eval/`, `results/rerun_mm/` (21 files), `results/distilbert/multimodal_eval/` | EXECUTED, VERIFIED (RoBERTa/BiLSTM/DistilBERT fusion metrics; McNemar p=0.625 vs LR) |
| O-11 | Multimodal faithfulness (6 samples) | `scripts/run_multimodal_faithfulness.py` | LITA k=5 on 6 samples | `results/multimodal_eval/` (faithfulness outputs) | EXECUTED (values as reported; small-n, synthetic) |
| O-12 | OOD baselines / corrections round (Tasks 2–4, 20 Nov ~11:24 PKT) | `experiments/modern_phishing_ood/scripts/` | TF-IDF OOD, cross-load fix, verdict vs SVC, docs, cleanup | `reports/ood_table_full.md`, `reports/calibration_report.md`, `reports/latency_verification.md`, `reports/paired_stats_vs_tfidf_lr.md` | EXECUTED, VERIFIED |

## 4. Multimodal layer (12 Nov + 19–20 Nov 2026)

| ID | Experiment | Entry point / script | Outputs | Status |
|---|---|---|---|---|
| MM-1 | Eval-set generation (120 synthetic `.eml`) | `scripts/make_multimodal_eval_set.py` (seed 42) | `data/multimodal_eval/` (120 `.eml` + `labels.csv` + `manifest.json`) | EXECUTED, VERIFIED (counts 120/60/60/24/96) |
| MM-2 | Demo samples (6 `.eml`) | `scripts/make_multimodal_samples.py` | `samples/multimodal/` (6 `.eml` + 3 explained `.png`) | EXECUTED |
| MM-3 | OCR / QR / PDF extraction | `src/phishing_xai/extract.py` (Tesseract, zbar) | Verified working on all 6 samples (12 Nov Antigravity run, 49/49 tests) | EXECUTED (12 Nov; local run record in `decision.md`) |
| MM-4 | Weighted fusion + corroboration gate | `src/phishing_xai/multimodal.py`, `scripts/run_multimodal_predict.py` | See O-10 | EXECUTED, VERIFIED |
| MM-5 | Multimodal McNemar DistilBERT vs RoBERTa | — (needs fresh paired rerun at floor 0.85) | None | **PENDING** (protocol mismatch: RoBERTa stored at floor 0.80, DistilBERT at 0.85; no stored per-email RoBERTa predictions from the rerun) |
| MM-6 | Full-pipeline (OCR/PDF/QR) per-email latency | — | None | **PENDING** (not run) |

## 5. Test suites

| ID | Suite | Location | Count | Status |
|---|---|---|---|---|
| T-1 | Local pytest (full suite) | `tests/` (24 files, 321 `def test_` counted by grep) | Claimed 309 passed / 7 failed in RESULTS.md:195, README, decision.md — **no supporting log found**; claimed 322/7 in `results/distilbert/PLAN.md:46` only — **contradicts 309/7 and the 321-function count (322+7=329)**; only saved local log `.impl_logs/full_suite_6b5.log` (2026-11-19) shows 245 passed / 2 failed | **UNVERIFIED** (both counts) |
| T-2 | Kaggle pytest | `experiments/modern_phishing_ood/logs/kaggle_pytest_report.md` | 315 passed / 1 failed (316 collected; sole failure `test_environment_sanity`, Python 3.10 assertion) | EXECUTED, VERIFIED |
| T-3 | Regression tests for fixed bugs | `tests/test_explain_and_lita.py` (alpha), `tests/test_rerun_verdicts.py` (verdict), `tests/test_distilbert_kernel_fixes.py` (kernel bugs) | Present and passing per T-2 log | EXECUTED, VERIFIED (presence; pass status from Kaggle log) |
| T-4 | OCR/QR tests | `tests/test_extract.py` (20) | All 5 OCR/QR tests pass on Kaggle (per T-2 log) | EXECUTED, VERIFIED |

## 6. Experiments that were planned but never run (PENDING / NOT RUN)

| ID | Experiment | Why not run | Evidence |
|---|---|---|---|
| P-1 | RoBERTa / BiLSTM in-distribution ECE | No saved per-email in-distribution test probabilities in the repo | `calibration.json` (both null, "NOT RUN YET"); note BiLSTM probs exist in out-of-repo v8 staging |
| P-2 | CNN beyond 1 seed (text) | Not run | `results/baselines/baseline_results.json` (`cnn` n_seeds 1); RESEARCH_AUDIT.md §11 |
| P-3 | Bigger BiLSTM (hidden-256) beyond 1 seed | Not run (deliberately not saved into the results dataset) | Same source as P-2 |
| P-4 | Temporal OOD analysis / Table C | No timestamps in any OOD set | RESULTS.md; DATASET_PROVENANCE.md |
| P-5 | Spear-phishing as a distinct verified category | No verified set; BEC is the closest proxy | RESULTS.md |
| P-6 | Paraphrase as a distinct robustness subset | Not run | RESULTS.md |
| P-7 | Faithfulness on 3/100 emails (CUDA OOM) + 1/50 ablation email | FAILED (CUDA OOM), not re-run | RESULTS.md §7; `results/faithfulness.json` (n=97 of 100) |
| P-8 | Multimodal McNemar DistilBERT vs RoBERTa | Protocol mismatch (see MM-5) | MM-5 |
| P-9 | Full-pipeline per-email latency | Not run | MM-6 |
| P-10 | TF-IDF GPU latency | NOT COMPUTABLE (sklearn CPU-only) | RESULTS.md §10 |
| P-11 | Leave-one-source-out / generator-shift / temporal splits | Do not exist (training uses one pooled clean split) | RESEARCH_AUDIT.md M-5 |
| P-12 | Explanation-stability under shift (paraphrase, punctuation, synonym, restructuring, Unicode) | Do not exist | RESEARCH_AUDIT.md M-6 |
| P-13 | Uncertainty estimation / selective prediction (MSP, entropy, margin, ensembles; coverage/risk/AURC; abstention) | Do not exist (only ECE calibration) | RESEARCH_AUDIT.md M-7 |
| P-14 | Cluster-aware bootstrap | Does not exist | RESEARCH_AUDIT.md S-6 |
| P-15 | Results dataset v8 upload to Kaggle | Staged, not uploaded (decision outstanding) | K-5 |

## 7. Summary counts

| Category | Count |
|---|---|
| Experiments executed (all rounds) | 30+ distinct runs (A–H, K-1–K-4, O-1–O-12, MM-1–MM-4, T-2/T-3/T-4) |
| Experiments verified in this audit (outputs re-checked) | 24 |
| Experiments pending / not run | 15 (P-1–P-15, incl. MM-5/MM-6) |
| Experiments failed and not re-run | 1 (P-7, CUDA OOM on 3/100 faithfulness emails) |
| Test functions on disk | 321 across 24 files |
| OOD table cells | 270 (30 model-set pairs × 9 metrics), 0 mismatches on recomputation |

## 8. VERIFIED / UNVERIFIED / MISSING (inventory-specific)

**VERIFIED:** splits; augmentation arithmetic; all text-test metrics except SVC/LR 4-dp values;
faithfulness and ablation values; OOD table (270 cells, 0 mismatches); calibration ECE
(3 models) and the NOT RUN status for RoBERTa/BiLSTM; latency and explanation-time numbers;
multimodal fusion metrics and McNemar p=0.625; multimodal eval-set counts; Kaggle pytest
315/1; regression tests present.

**UNVERIFIED:** SVC F1 0.9856 / R 0.9892 / ROC-AUC 0.9993 and LR P 0.9702 / R 0.9834 /
F1 0.9767 as written in RESULTS.md (file values differ by ≤0.0003) — corrected 2026-12-02
in the living docs (see `CORRECTION_LOG.md`); RoBERTa tuning best val F1 0.9807 and batch 8
(no tuning file in repo — but recovered 2026-12-02 from the out-of-repo v8 staging copy,
see `CORRECTION_LOG.md`); local pytest counts 309/7 (no log) and 322/7 (contradicted),
both reworded as UNVERIFIED pending the Task 5 rerun 2026-12-02; "synthetic track" gain
claim beyond Frontiers LLM. **Correction 2026-12-02:** the leakage-audit table is no
longer UNVERIFIED — its JSONs exist at `experiments/modern_phishing_ood/results/
leakage_audit_local.json` (tracked) and the table spot-checks exactly against it; see
`LEAKAGE_RECONCILIATION.md` §5 and the O-7 row above.

**MISSING:** all checkpoints (`.pt`) in the repo; RoBERTa/BiLSTM in-dist test predictions;
RoBERTa/DistilBERT tuning result files; per-row multimodal predictions for the rerun
(why MM-5 cannot be computed); every P-11–P-15 experiment (the brief's Phases 2B/C/D, 3B, 4, 5).
