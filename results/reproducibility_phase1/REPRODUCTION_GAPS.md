# Reproduction Gaps — Phase 1

**Repo:** `/home/hatch/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`. **Date:** 3 December 2026.

Every gap found in Phase 1: missing checkpoints, missing predictions and records, unverified results, the new paper errors, unresolved competing values, and what is needed to close each gap. Severity: **High** means a headline claim or the central message cannot be checked from the repo; **Medium** means a published number or a reproducibility step is blocked or misleading; **Low** means a documentation or consistency defect that does not change a conclusion. Nothing in this file is fixed here — the paper is frozen for today's presentation, and the paper errors listed in §4 are documented for a future correction round.

## 1. Missing checkpoints

No checkpoint hash is recorded anywhere in the repo, and zero `.pt` files exist in the checkout.

| Gap | Severity | What is needed to close it |
|---|---|---|
| RoBERTa fine-tuned checkpoint (`results/best_model.pt`, 124,647,170 params) absent. Only known copy: private Kaggle dataset `syedaaleezazainab/phishing-xai-checkpoint` v1. | High | Download from Kaggle; verify against the recorded param count; record sha256; place at the expected path or update the loader defaults. Without it, E04, E16, E17, E23, E27 (RoBERTa), E30, E39, E40, E43 cannot be re-scored. |
| DistilBERT checkpoints (`results/distilbert/seed_{42,1,7}/best_distilbert.pt`) absent. Only known copy: private Kaggle dataset `syedaaleezazainab/phishing-xai-distilbert-checkpoint` v2 (per-seed contents not verifiable from here). | High | Download from Kaggle; verify per-seed contents and param count 66,955,010; record sha256. Without them, E07, E18, E19, E29, E34, E41, E44 cannot be re-scored. |
| BiLSTM tuned artefact (`results/bilstm/best_bilstm.pt`) absent, and no published copy is known to exist anywhere. | High | Retrain from the tuned config (emb 200, hidden 64, 2 layers, dropout 0.5, lr 0.002, max_len 128, batch 16, patience 3) on a GPU, or accept that E08, E20, E21, E27 (BiLSTM), E31 can never be re-scored — only refit, which is a different run. This is the most serious checkpoint loss in the project. |
| CNN artefact never saved (`best_cnn.pt` was never written). | Medium | Retrain (emb 200, 128 filters, kernels 3/4/5, max_len 256, batch 32, lr 0.001, 8 epochs) with the fixed latency code before any CNN latency figure is published again. |
| TF-IDF fitted artefacts never saved. | Low | Refit on demand (deterministic given the seed) or save fitted pipelines with `save_baseline_model` so CPU latency can be re-measured without refitting. |
| RoBERTa tuning outputs (`results/tuning/best_params.json`, `results/tuning/results.json`) absent from the repo. | Medium | Copy from the out-of-repo staging copy (`~/workspace/kaggle_uploads/results_v8/results/stage_b/tuning/results.json`, verified 2026-12-02: 10 iterations, best batch 8 / lr 1e-5 / epochs 3, val F1 0.9807) into the repo or the run inputs before any RoBERTa seed 1/7 run. Batch 8 is not re-derivable from the repo alone. |
| DistilBERT tuning outputs absent (no output path recorded; script `scripts/tune_distilbert.py` exists). | Medium | Re-run the 6-trial search or drop the "best batch 16 / lr 2e-5 / epochs 3" claim until it is sourced. |
| Multimodal faithfulness JSON ("Stage E v2") absent; no path recorded. | Medium | Re-run `scripts/run_multimodal_faithfulness.py` with a checkpoint, or withdraw the 6-sample numbers (E26) from the paper. |

## 2. Missing predictions and records

| Gap | Experiments | Severity | What is needed to close it |
|---|---|---|---|
| No per-email faithfulness/ablation records for RoBERTa or BiLSTM (`results/faithfulness_records.jsonl`, `results/ablation_records.jsonl`, `results/global_explanations.json` absent; only DistilBERT has them). Summaries cannot be recomputed, nesting cannot be verified, the 3 missing emails per run cannot be identified. | E16, E17, E20, E21 | High | Re-run faithfulness/ablation with checkpoints present and per-email records saved for all models, same sampled email ids, same LIME sample counts. |
| No predictions/config/log for the replication headline numbers. | E01, E02, E03 | High | Re-run the paper protocol (or locate the original kernel outputs) and archive per-seed accuracies, configs, and predictions. Until then the 97.80% ± 0.07% vs 98.45% comparison the paper is built around is not re-derivable from the checkout. |
| No tuning results file for RoBERTa or DistilBERT. | E12, E14 | Medium | See §1. |
| No predictions for loaded-checkpoint robustness runs (F1 only). | E27, E29 | Medium | Re-run robustness with predictions saved per perturbation, or at minimum save the confusion matrices. |
| No scores JSON for multimodal predict (6 samples); explained PNGs only. | E42 | Medium | Re-run `run_multimodal_predict.py` with a checkpoint and save the scores JSON. |
| No method detail beyond "coefficients" for TF-IDF+LR faithfulness; one summary block only. | E22 | Low | Re-run with the method and per-email records documented. |
| `results/splits.json` has no `empty_after_cleaning` field, so manifest-only arithmetic gives 17,516, not 17,513. | E50 | Low | Add the field to the manifest (3 rows) so the manifest alone reproduces the cleaning arithmetic. |
| No environment lockfile; no pinned versions. Kaggle runs used torch 2.11.0+cu130 / transformers 5.20.2 / Python 3.13.16; this machine uses torch 2.15.0+cpu / transformers 5.23.0 / Python 3.12.3; `README_SUBMISSION.md` cites transformers 4.57.0. | All | Medium | Record a `pip freeze` lockfile and the kernel/notebook identity before any Phase 2 GPU run. |
| No host CPU model recorded in any latency artefact; CPU latencies are "Kaggle host CPU" numbers of unknown model. | E43, E44 | Low | Record `nvidia-smi` output and host CPU model in every future latency JSON. |
| RoBERTa training time and peak memory never recorded anywhere. | E04, E43 | Medium | Unrecoverable without retraining; record both if RoBERTa is ever retrained. |

## 3. Unverified results (14 experiments)

These stay unverified after Phase 1. Each needs a re-run, not a re-check, because there is nothing to check against.

- **E01–E03** (replication 97.80% ± 0.07%, Phase 4 98.57%, Phase 1 99.09%): prose only. The Phase 1 "tuned (batch 16)" label still conflicts with the tuned config batch 8.
- **E12** (RoBERTa tuning): no tuning file in the repo; staging-copy evidence only.
- **E14** (DistilBERT tuning): script exists, no results file; "best batch 16 / lr 2e-5 / epochs 3" unsourced.
- **E16/E17** (RoBERTa faithfulness/ablation): summaries only; produced by silent-fallback scripts, so they cannot be proven from their artifacts to have used the fine-tuned model.
- **E20/E21** (BiLSTM faithfulness/ablation): summaries only; same caveat (and the BiLSTM checkpoint has no known copy).
- **BiLSTM explanation time, stored value unverifiable (D7):** `results/rerun_latency/latency_explain_time.json`, `bilstm_lita_ig` median **1.8724 s/email** (mean 1.7125, n=10, method `lime_ig`), recorded with no `checkpoint` field and no fitted/refit flag. It cannot be proven to come from the tuned checkpoint rather than a silent refit: the tuned artefact is absent with no known copy (§1), and the script that wrote the file (`scripts/run_latency_explain_time.py:266`, pre-fix) loaded BiLSTM explanations via `load_scorer("bilstm", ...)`, which fits a fresh 3-epoch BiLSTM on the real train split when the checkpoint is missing or is a RoBERTa `.pt`. (The `results/bilstm/best_bilstm.pt` checkpoint string appears only in the file's BiLSTM *latency* entries, not in `bilstm_lita_ig`.) The stored JSON was **not** edited — the value stands as recorded, unverified. The script was fixed 2026-12-03 (Phase 1 closure, D7) to load the saved artefact via `load_baseline_model` and record `{"status": "NOT RUN YET"}` when it is missing, so a future rerun cannot silently refit; the BiLSTM *latency* values in the same file (19.90 ms CPU / 8.37 ms GPU) are not implicated, they came through the safe `load_baseline_model` path.
- **E22** (TF-IDF+LR faithfulness): one summary block; no records.
- **E23/E24** (10-email explanations): files exist but record no checkpoint, seed, date, or run; RoBERTa file was recovered from results dataset v7 after a cross-loading overwrite; produced by a silent-fallback script.
- **E26** (multimodal faithfulness, 6 samples): prose only; cited JSON not in the repo.
- **E42** (multimodal predict, 6 samples): PNGs only; no scores JSON.

Also unverified in the sense that no paired interval exists: **no paired CI on any 3-seed-mean precision difference** (RoBERTa ran once). The paper states this honestly. Closing it requires RoBERTa seeds 1 and 7 (see `PHASE2_PLAN.md` and Stage B §6: feasible, ~1–2 GPU-hours for both seeds on a Tesla T4, blockers: no GPU here, Kaggle quota check, owner go-ahead, tuning file from the staging copy, and two protocol decisions — max_length 512 vs 256, and whether seeds vary the augmentation sample).

Other still-unverified items from the Phase 0 audit, confirmed still open by Phase 1: leakage 288/3,727 (7.7%) — no script, JSON, or log in the repo computes it; the identity of the 3 empty-after-clean rows; the ablation-vs-faithfulness mismatch (n=49 vs n=97, differently parameterised: 200 vs 300 LIME samples); multimodal McNemar for DistilBERT vs RoBERTa (stored RoBERTa predictions are from a different recall floor); CNN latency provenance beyond the withdrawal (no valid CNN latency exists); the BiLSTM CPU second measurement (18.18 ms vs the used 19.90 ms, unexplained).

## 4. New paper errors (Stage A I2, I3, I6, I7, I13, I14, I15, I17, I18, I19, I20, I21, I22)

Documented here for a future paper correction round. The paper is frozen for today's presentation; none of these was edited. Severity is judged by whether a reader could draw a wrong conclusion from the paper as printed.

| ID | Error | Severity | Evidence |
|---|---|---|---|
| I2 | §V-A: "The DistilBERT run took 1.34 GPU hours in total (388.7 seconds per seed)". Source `results/distilbert/summary.json`: train_seconds 388.27 / 388.63 / 389.11, total 1,166.0 s = **0.32 GPU-hours**. 1.34 h is ~4.1× too large. (The 1.34 GPU-hours in `docs/PROJECT_LOG.md` is a billing total across 6 kernels, not a training time.) | Medium | `results/distilbert/summary.json`; Stage D §5. |
| I3 | §IV-D: "validation precision 0.9879 and recall 0.8661 for the best configuration" (DistilBERT). No DistilBERT file contains that pair. Best-val per seed: P 0.9853/R 0.9672 (42), P 0.9858/R 0.9374 (1), P 0.9898/R 0.9345 (7). Unsourced. | Medium | `results/distilbert/seed_{42,1,7}/metrics.json`. |
| I6 | Table IV shows "—" for TF-IDF+LR ROC-AUC (source aggregate 0.9981) and FPR (0.0184), CNN ROC-AUC (0.9969), BiLSTM FPR (0.0166). All exist in `baseline_results.json` aggregates. | Low | `results/baselines/baseline_results.json`. |
| I7 | Table IX shows "—" for TF-IDF+LR FPR (source `results/rerun_mm/floor_0.80/tfidf_lr/multimodal_eval.json`, d_weighted FPR 0.0625) and rule-based FPR (0.00, same directory). Both exist. | Low | `results/rerun_mm/floor_0.80/*/multimodal_eval.json`. |
| I13 | Data Availability: "The 10 binary plot and prediction files are committed on the same branch." Tracked binary files actually number **26** (`git ls-files`: 6 `.npy` + 20 `.png`; no `.pdf`/`.pt`/`.bin` tracked). | Low | `git ls-files`. |
| I14 | Stale counts in READMEs. README.md Quickstart: "Run full test suite (193 tests)" (actual 343 collected at finalization, 353 now); "Production model fine-tuning (5 epochs × 14,078…)" (executed run: 3 epochs). `README_SUBMISSION.md`: "41 unit tests" (actual 343). `tests/test_sanity.py::test_environment_sanity` asserted Python 3.10 exactly while runs use 3.12.3 (local) and 3.13.18 (Kaggle) — fixed in Phase 1 (pin updated to 3.12), but the README counts are still stale. | Low | `README.md`, `README_SUBMISSION.md`, `results/finalization_pytest.log`. |
| I15 | Two BiLSTM validation profiles. RESULTS.md §3 / paper §IV-D quote tuning-trial validation P 0.9798 / R 0.9364 / F1 0.9576 (trial 9, 3 epochs). The executed per-seed entries record best_val P 0.9730 / R 0.9711 / F1 0.9720 (seed 42, 7 epochs run). Both are real numbers from different runs; the paper presents only the tuning-trial profile as "the" BiLSTM tuning result. | Medium | `results/bilstm/tuning.json` vs `results/baselines/baseline_results.json` models.bilstm. |
| I17 | Robustness no-op anomalies (flagged, not proven bugs). BiLSTM `truncated` F1 (0.96580547112462) and accuracy are exactly equal to its clean F1/accuracy; DistilBERT `urls_removed` F1 (0.9739463601532568) and accuracy are exactly equal to its clean values. A perturbation that changes nothing to all printed digits on n=3,495 deserves a re-check, not an assumption. | Medium | `results/robustness_rerun/robustness_loaded.json`, `results/distilbert/robustness/robustness_loaded.json`. Needs a re-run with predictions saved. |
| I18 | §V-A overclaims. "All five models produced test predictions, all three explainers produced explanations for the same 97 emails" — TF-IDF+LR faithfulness used native coefficients on n=100, not the same 97 emails; `explanations.json` covers 10 emails, not 97. "The test suite passes 315 of 316 tests on Kaggle" — no Kaggle pytest log file is in the repo (only `experiments/modern_phishing_ood/logs/kaggle_pytest_report.md`); unverifiable from repo files. | Medium | `results/baselines/baseline_results.json` faithfulness block; `results/explanations/explanations.json`. |
| I19 | Token windows. §II-B: "Both models take up to 512 tokens of input in this study". DistilBERT training used max_length 256; faithfulness/ablation 128 (or 256 per the notebook); RoBERTa training max_length is unrecorded (tuning used 256, `run_train.py` default 512). §VII says "truncated to 512 tokens for RoBERTa and 128 for BiLSTM and DistilBERT" — the 512 for RoBERTa is the default, not a recorded run parameter. | Medium | `results/distilbert/seed_42/metrics.json`, `notebooks/kaggle_run.ipynb` Cell 7, `scripts/run_train.py` defaults. |
| I20 | `results/summary.json` is a stale skeleton. Dated 2026-10-20; `run_metadata`, `tuning`, `final_training_and_test` and all explainability fields read "NOT RUN YET" although all of those ran. It must not be cited as a results source. | Low | `results/summary.json`. Fix: regenerate or delete; do not cite. |
| I21 | `results/robustness_rerun/baseline_results.json` is internally contradictory. Top level: `"status": "ok", "untrained_fallback": true` with `roberta: {"status": "NOT RUN YET", "reason": "RoBERTa metrics file not found: results/metrics.json", "checkpoint_exists": true}` — yet `results/metrics.json` exists in this checkout (the file was produced in a different working directory on Kaggle). Its `fairness.hyperparameter_search` says "~8 random trials" while RESULTS.md §3 says 10 trials for RoBERTa tuning. CNN metrics in this file are identical to the ladder's although `train_seconds` differ (36.05 s vs 31.90 s) — a refit reproducing metrics to 4 decimals is possible but unexamined. | Medium | `results/robustness_rerun/baseline_results.json`. |
| I22 | Notebook vs stored artifacts (faithfulness/ablation). `notebooks/kaggle_run.ipynb` Cell 7 runs faithfulness/ablation with `--max_length 256`; stored metadata says 128 (see I8). Cell 10 runs BiLSTM with `--epochs 8 --hidden 128 --max_len 256`, but the stored BiLSTM uses tuned hidden 64 / max_len 128 (epochs_run 7) — the notebook command does not reproduce the stored BiLSTM. Cell 18 (consolidated ladder) is commented out; the per-stage cells each rewrite `baseline_results.json`, so the merged file's provenance depends on the merge logic, not on a single recorded invocation. | Medium | `notebooks/kaggle_run.ipynb`; `results/bilstm/tuning.json`; `results/baselines/baseline_results.json`. |

Related inconsistencies resolved in this phase (not paper errors to fix, but record corrections): I1 (test-suite duration — paper's 239.49 s is correct; README/RESULTS misattribute 321.03 s to the logged run), I4 (verdict quotations — paper substitutes verified bootstrap CIs for generator McNemar text; presentational, not numerical), I5 (ECE "NOT RUN YET" is false — corrected values RoBERTa 0.0108, BiLSTM seed 42 0.0201; see `REPRODUCIBILITY_AUDIT.md` §4.4), I8 (faithfulness max_length / skip accounting — three different max_lengths for one run, unresolvable from the artifacts; the claimed 97/97 email-id overlap is not file-verifiable), I9 (E01–E03 prose-only), I10 (two McNemar p-values for one pair: 3.64e-08 exact binomial vs 9.64e-08 chi-square; same conclusion, one method should be stated), I11 (RoBERTa 3-seed aggregate invalid), I12 (competing latency values — explained as run-to-run variation, canonical values identified), I16 ("216 cells" → 270, correct), I23 (prior-audit verification — mostly confirmed, with the corrections noted in the audit §4.6).

## 5. Unresolved competing values

Each has a correct value identifiable by audit, but the repo stores both without reconciliation. Until the losing value is removed or labelled, a reader can cite either.

| Measurement | Competing values | Correct / canonical value | Where the wrong one lives |
|---|---|---|---|
| Test-suite duration (finalization run) | 239.49 s vs 321.03 s | 239.49 s (log-backed). 321.03 s is Worker E's separate unlogged re-run, misattributed. | `README.md:16`, `results/RESULTS.md` §11.7 |
| DistilBERT GPU-hours | 0.32 h vs 1.34 h | 0.32 h (1,166 s train total). 1.34 h is a 6-kernel billing total. | Paper §V-A |
| RoBERTa GPU latency | 15.50 vs 17.83 ms | 15.50 ms (canonical; 17.83 is a second session, run-to-run variation). | `results/distilbert/latency/latency_explain_time.json` |
| BiLSTM CPU latency | 19.90 vs 18.18 ms | 19.90 ms (canonical; 18.18 is a second session). | `results/distilbert/latency/latency_explain_time.json` |
| DistilBERT GPU latency | 9.07 vs 9.57 ms | 9.07 ms (dedicated latency kernel; 9.57 is the mean of per-seed driver medians). | `results/distilbert/seed_*/metrics.json` |
| DistilBERT CPU latency | 118.62 vs 9.55 ms | 118.62 ms. 9.55 ms is a withdrawn mislabelled GPU timing. | `results/distilbert/summary.json` (still carries 9.55) |
| McNemar p, SVC vs BiLSTM | 3.64e-08 vs 9.64e-08 | Both computed correctly under different tests (exact binomial vs chi-square with continuity correction). One method must be stated. | `results/paper_audit/bootstrap_precision_results.json` vs `results/paired_mcnemar_seed42.json` |
| CNN latency | CPU 1.65 / GPU 1.33 ms | Neither is valid (withdrawn / unverified). No valid CNN latency exists. | `results/robustness_rerun/baseline_results.json` |
| RoBERTa param count | 124,647,170 vs 124,646,402 | Recorded value is canonical (counted on the actual fitted model); 768-param gap (0.0006%) is immaterial and unresolvable without the checkpoint. | Stage D rebuild |
| TF-IDF+LR param count | 40,001 vs 955,571 | Both correct for their own fitted vectorizer (max_features 20000 vs None). Never quote without the qualifier. | `results/baselines/baseline_results.json` vs `results/robustness_rerun/baseline_results.json` |

## 6. Stale or misleading artifacts still in the tree

These contradict the corrected paper and each other. They were not removed in this phase (removal is a repo change needing owner approval), but they must not be cited.

- `results/summary.json` — "NOT RUN YET" skeleton (I20).
- `results/robustness_rerun/baseline_results.json` — top-level `untrained_fallback: true` + NOT RUN YET RoBERTa (I21).
- `results/system_complexity_report.json` — stale `text_only_verdict` field with old-rule McNemar output and the "best simple baseline" mislabel (see audit §4.3).
- `results/distilbert/summary.json` — CPU latency 9.55 ms (withdrawn mislabelled GPU timing).
- `results/rerun_mm/verdicts.json` — old McNemar/LR verdict text.
- `results/baselines/baseline_results.json` — RoBERTa per-seed entries triplicated (I11); `comparisons_vs_roberta` mixes reference seeds without labelling (TF-IDF+LR p=0.349 is the seed-1 pairing; the rest are seed 42); top-level `roberta` block says `checkpoint_exists: true`, a stale run-time snapshot that is false now.
- `README.md:16` and `results/RESULTS.md` §11.7 — 321.03 s misattribution (I1). Note: `CORRECTION_LOG.md:366` also records that README/RESULTS still cite the baseline 326/333 count in places; the regenerated report states 334/343.
