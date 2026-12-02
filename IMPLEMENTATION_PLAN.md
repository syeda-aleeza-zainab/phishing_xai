# IMPLEMENTATION_PLAN.md — Phase 0 Repository Audit

**Repository:** `phishing_xai_impl` (GitHub: `syeda-aleeza-zainab/phishing_xai`)
**Audit date:** 2 December 2026 — audited checkout: branch `feature/multimodal-baselines`,
local HEAD `6a23709`, clean tree.
**Status:** PROPOSAL ONLY. Nothing in this plan has been implemented. No file listed here
has been created or modified by this audit. Each phase requires the owner's explicit approval
before work starts, one phase at a time, and no commit or push happens without approval.

Companion documents: `RESEARCH_AUDIT.md` (findings), `EXPERIMENT_INVENTORY.md`
(experiments), `DATASET_PROVENANCE.md` (datasets). Finding IDs (B-*, M-*, S-*, R-*, C-*)
refer to `RESEARCH_AUDIT.md` §8–§9.

**Governing rules (from the brief):** do not delete existing experiments or overwrite
original datasets; do not fabricate results; do not use test data for model/threshold
selection; do not introduce leakage; keep fixed seeds, saved configs, documented commands;
if a decision cannot be justified from evidence, document it and ask instead of assuming.
Do not run expensive GPU experiments without checking hardware, memory and execution time
first — and per standing project rules, no Kaggle run without checking quota first and
getting explicit go-ahead for that stage.

---

## Phase 0 follow-up (do first, before Phase 1)

These are audit findings that must be resolved before new experiments are built on top of
the current tree. They are documentation and reconciliation work, not new experiments.

| # | Action | Files | Acceptance |
|---|---|---|---|
| 0.1 | Decide the canonical tree and reconcile local HEAD / remote branch tip / main (RESEARCH_AUDIT.md §1, R-remote). Local HEAD `6a23709` is not an ancestor of either remote tip; 161 files differ between `6a23709` and `698eb12`. Record the decision in `decision.md`; then make the three trees agree (or document why they intentionally differ). | `decision.md` (edit); git operations only on approval | One stated canonical tree; `git diff` between the three refs is 0 or explicitly documented |
| 0.2 | Correct the untraceable 4-dp values in RESULTS.md (C-1, C-2): TF-IDF+SVC F1 0.9856→0.9854, R 0.9892→0.9889, ROC-AUC 0.9993→0.9992; TF-IDF+LR P 0.9702→0.9701, R 0.9834→0.9831, F1 0.9767→0.9766. Cite `results/baselines/baseline_results.json` as the source. | `results/RESULTS.md` (edit) | Every 4-dp value in RESULTS.md traces to a file in the repo |
| 0.3 | Fix the `system_complexity_report.json` metadata error: multimodal S1 `n: 120` → `n: 96` (C-8). | `results/system_complexity_report.json` (edit) | Field matches the metrics' n |
| 0.4 | Resolve the leakage figure (C-10): either locate the external source (Phase 3 replication log / Kaggle results dataset v7) and cite it, or re-run the leakage computation from the saved paper-protocol splits and store the output, or downgrade the claim in RESULTS.md and the IEEE report to UNVERIFIED with the reason. Do not keep citing 288/3,727 as established without a source. | `results/RESULTS.md` (edit); new output file if recomputed; IEEE report note | 288/3,727 is either sourced or explicitly marked UNVERIFIED everywhere it appears |
| 0.5 | Reconcile the duplicate accounting (M-2): one short note (in `DATASET_PROVENANCE.md` or `results/RESULTS.md`) explaining that 1,112 / 17,487 and 17,513 come from different normalisations, and naming `splits.json` as authoritative. | `DATASET_PROVENANCE.md` or `results/RESULTS.md` (edit) | One authoritative statement; no unexplained contradiction |
| 0.6 | Record the pytest-count position (C-3, C-9): re-run the local full suite, save the log, and replace the 309/7 and 322/7 claims with the measured count; fix `tests/test_sanity.py:3` (Python == 3.10) as part of the same change (B-6). | `tests/test_sanity.py` (edit); new log file under `results/` or `.impl_logs/`; `results/RESULTS.md`, `README.md` (edit) | A saved log supports the cited count; sanity test passes on 3.12/3.13 |

## Phase 1 — Dataset and experiment design

**Goal:** a dataset manifest, verified leakage accounting, and group/source-aware splits.
Depends on: Phase 0 follow-up (0.1, 0.4, 0.5).

| # | Action | Files to create / modify |
|---|---|---|
| 1.1 | Create a machine-readable dataset manifest (`configs/datasets.yaml` or `data/manifest.json`) from `DATASET_PROVENANCE.md` §1: name, source, dates, label provenance, category, human/LLM, generator/version, campaign/source IDs, licence, duplicate-group IDs. Include the two unknown licences as `unknown` (do not invent values). | CREATE `configs/datasets.yaml` (new); `DATASET_PROVENANCE.md` stays the human-readable record |
| 1.2 | Fix the BEC files: drop or repair the 30 blank-label rows in both `synthetic_emails.csv` files; add a per-row poison flag (by diffing poisoned vs clean) and record generation metadata (model, date, poison rate actually achieved: 1,187/4,211). Keep the originals untouched — write corrected copies under a new name and record the transformation. | CREATE `experiments/modern_phishing_ood/datasets/yoadjei_bec/synthetic_emails_cleaned.csv` (+ poisoned equivalent) and a short transform note; do NOT overwrite the originals |
| 1.3 | Repair-or-quarantine the human–LLM Kaggle set: either fix the mislabeled legit rows and the malformed phishing CSV with a documented, reviewed transform, or formally exclude the set from all generator-shift work and record the exclusion. Do not use it until one of these is done. | CREATE transform script + note, or CREATE exclusion note in `DATASET_PROVENANCE.md` |
| 1.4 | Implement group-aware and source-aware splitting: add source/corpus IDs to the primary set where recoverable (or record that they are unrecoverable and use the near-dup groups instead); extend `src/phishing_xai/data.py` with a source-aware split function; **log the group counts** the current pipeline never logs. | MODIFY `src/phishing_xai/data.py` (add function; do not change existing split behaviour for the canonical manifest); CREATE `scripts/make_source_splits.py`; CREATE `results/source_splits.json` |
| 1.5 | Add a real near-duplicate check beyond the first-200-char MD5: TF-IDF-cosine and/or MinHash (the OOD leakage audit already uses MinHash — reuse that code) as a pre-split check for the training pipeline, with a logged report. | CREATE `src/phishing_xai/near_dup.py`; MODIFY `scripts/make_splits.py` (add check + logging); CREATE `results/near_dup_report.json` |
| 1.6 | Re-run the OOD-vs-training leakage audit so its JSONs exist in the repo (the markdown table in `reports/leakage_audit.md` is currently unverifiable). Store `results/leakage_audit_local.json` in the repo. | MODIFY the leakage-audit script if needed; CREATE `experiments/modern_phishing_ood/results/leakage_audit_local.json` (or `results/leakage_audit_local.json`) |
| 1.7 | Vendor the missing licence record: add `SOURCE_LICENSES.md` copy (or a note that it is external) and add a root `LICENSES.md` pointer; add a root `LICENSE` file for the project's own code. | CREATE `LICENSE` (new); CREATE root `LICENSES.md` (pointer to the OOD one + primary-set status) |
| 1.8 | Decide the fate of the 122 eval-set files (local-only, not on remote/main) and the 4 locally-only PNGs + 9 OOD plots: push them, or record the decision not to. (Owner decision required; no push without approval.) | Decision in `decision.md`; git operations only on approval |

**Acceptance for Phase 1:** manifest exists and matches `DATASET_PROVENANCE.md`; BEC files
fixed with originals intact; human–LLM set repaired or excluded in writing; source-aware
splits exist with logged group counts; near-dup report exists; leakage-audit JSONs exist;
licences recorded (unknowns marked unknown, not invented).

## Phase 2 — Generalization experiments

**Goal:** controlled, comparable ID/OOD evaluation with source-aware protocols. Depends on:
Phase 1 (splits, manifest). GPU work needs quota check + go-ahead per stage.

| # | Action | Files to create / modify |
|---|---|---|
| 2.1 | Fix the live latency-labelling bugs first (B-1, B-2): add the missing `set_device(cpu)` in `scripts/run_distilbert_final.py` before CPU timing; fix `evaluate_baseline` in `src/phishing_xai/baselines.py:1940-1942` to switch device before labelling a measurement CPU. Add a regression test asserting the device is CPU when a CPU latency is recorded. | MODIFY `scripts/run_distilbert_final.py`, `src/phishing_xai/baselines.py`; CREATE/EXTEND test in `tests/test_baselines.py` |
| 2.2 | Fix the runner-defaults mismatch (M-9, B-4): make `scripts/run_baselines.py` and `scripts/run_train.py` load the tuned configs (`results/bilstm/tuning.json`, `results/distilbert/tuning/results.json`, `results/tuning/best_params.json`) by default, or fail loudly if the tuning file is absent. Recover the missing RoBERTa and DistilBERT tuning files from the Kaggle results datasets (v7/v8) and vendor them into the repo; if unrecoverable, re-run tuning and save the files. | MODIFY `scripts/run_baselines.py`, `scripts/run_train.py`; CREATE `results/tuning/best_params.json`, `results/distilbert/tuning/results.json` (recovered or re-run) |
| 2.3 | In-distribution evaluation (A): re-run the text ladder under the fixed protocol with comparable partitions/preprocessing/tuning budgets; multi-seed CNN (P-2) and bigger BiLSTM (P-3) to 3 seeds; save per-email predictions for **all** models (RoBERTa/BiLSTM currently have none in-repo). | MODIFY `scripts/run_baselines.py` (save predictions); CREATE `results/predictions/` (per-model per-seed test predictions + probabilities) |
| 2.4 | Cross-source / leave-one-source-out evaluation (B): train on all-but-one source (using the Phase 1 source-aware splits) and test on the held-out source; report per-source tables. | CREATE `scripts/run_loso.py`; CREATE `experiments/loso/` (results) |
| 2.5 | Generator-shift evaluation (C): hold out unseen generators/templates (Frontiers LLM models; BEC poison variants) from training and validation; report per-generator tables. | CREATE `scripts/run_generator_shift.py`; CREATE `experiments/generator_shift/` (results) |
| 2.6 | Temporal evaluation (D): only if reliable timestamps can be obtained; if not, record as NOT APPLICABLE with the reason (no timestamps in any OOD set; primary set has no per-email dates). | Decision note in `EXPERIMENT_INVENTORY.md` / `results/RESULTS.md` |
| 2.7 | Report per dataset/source: precision, recall, F1, PR-AUC, ROC-AUC, FPR, FNR, and ID→OOD degradation. Prioritise phishing recall, PR-AUC and FPR over accuracy. | MODIFY `src/phishing_xai/report.py` / `scripts/make_report.py` (extend tables); CREATE per-experiment result JSONs |
| 2.8 | Vendor the missing checkpoints or document the fetch: add a `scripts/fetch_checkpoints.py` (or documented manual step) that downloads the private Kaggle checkpoint datasets into `results/` so checkpoint-dependent scripts run from a fresh clone; fix the default `results/best_model.pt` paths (B-5). | CREATE `scripts/fetch_checkpoints.py`; MODIFY default checkpoint paths in `scripts/run_baselines.py`, `scripts/run_latency_explain_time.py`, `scripts/run_multimodal_eval.py`, `scripts/run_multimodal_predict.py` |

**Acceptance for Phase 2:** all five baseline models evaluated under one protocol with saved
per-email predictions; LOSO and generator-shift tables exist; per-source metrics reported;
latency labels verified correct by the new regression test; tuning files present in-repo.

## Phase 3 — XAI reliability

**Goal:** faithfulness and stability under shift, measured correctly. Depends on: Phase 2
(predictions for all models).

| # | Action | Files to create / modify |
|---|---|---|
| 3.1 | Fix the faithfulness truncation mismatch (M-4): run faithfulness at `max_length=512` (matching training/eval) and report both 128 and 512, or justify 128 and label it. Update `src/phishing_xai/faithfulness.py` default and `scripts/run_faithfulness.py:50`. | MODIFY `src/phishing_xai/faithfulness.py`, `scripts/run_faithfulness.py`; CREATE `results/faithfulness_512.json` |
| 3.2 | Complete faithfulness: re-run the 3 CUDA-OOM emails (P-7) with a smaller batch / CPU fallback; add deletion/insertion evaluation and infidelity/sensitivity where appropriate. | MODIFY `scripts/run_faithfulness.py`; CREATE `results/faithfulness_deletion_insertion.json` |
| 3.3 | Implement explanation-stability evaluation (M-6): semantic-preserving paraphrase, punctuation/formatting changes, synonym substitution, sentence restructuring, character-level and Unicode transforms. Measure top-k Jaccard, Spearman rank correlation, attribution overlap, explanation variance. **Separate prediction stability from explanation stability**: prediction change = prediction robustness failure; unchanged prediction + substantially changed explanation = explanation instability. | CREATE `src/phishing_xai/stability.py`; CREATE `scripts/run_stability.py`; CREATE `experiments/stability/` (results) |
| 3.4 | Explanation sanity checks: model-parameter randomisation and label-randomisation tests where applicable. | CREATE in `scripts/run_stability.py` (or separate `scripts/run_sanity_checks.py`); CREATE results under `experiments/stability/` |
| 3.5 | Re-run the multimodal McNemar DistilBERT vs RoBERTa (MM-5) with a protocol-matched paired rerun at floor 0.85 and stored per-email predictions. | MODIFY `scripts/run_multimodal_eval.py` (store per-email predictions); CREATE `results/rerun_mm/mcnemar_distilbert_vs_roberta.json` |

**Acceptance for Phase 3:** faithfulness at 512 with OOM cases resolved; stability tables
(prediction vs explanation stability separated) for ID and OOD; sanity checks recorded;
multimodal McNemar computed.

## Phase 4 — Uncertainty and selective prediction

**Goal:** the brief's third pillar, which does not exist yet. Depends on: Phase 2
(predictions + probabilities for all models).

| # | Action | Files to create / modify |
|---|---|---|
| 4.1 | Implement uncertainty estimation: maximum softmax probability, predictive entropy, prediction margin (from saved probabilities); ensemble disagreement if computationally feasible (multi-seed models already exist — use seed disagreement as the ensemble). | CREATE `src/uncertainty/` (new module: `metrics.py`, `selective.py`); CREATE `scripts/run_uncertainty.py` |
| 4.2 | Test whether uncertainty is associated with incorrect predictions, OOD examples, explanation instability, and poor faithfulness (correlations + stratified tables, ID and OOD). | CREATE `experiments/uncertainty/` (results: association tables) |
| 4.3 | Implement selective prediction with three outcomes (phishing / legitimate / human review): confidence-only, entropy-based, ensemble-disagreement (if available), and combined uncertainty + explanation-stability selection. **Do not assume the combination helps — test it against the baselines.** | CREATE in `src/uncertainty/selective.py` + `scripts/run_selective.py`; CREATE `experiments/uncertainty/selective/` (results) |
| 4.4 | Evaluate coverage, selective risk, risk–coverage curves, AURC, error rates at coverage levels, and human-review workload. | CREATE result JSONs + figures under `experiments/uncertainty/` |
| 4.5 | Complete the missing calibration: compute RoBERTa/BiLSTM in-distribution ECE (P-1) — BiLSTM probabilities exist in v8 staging; RoBERTa needs a re-score run (GPU, quota check + go-ahead). | CREATE `experiments/modern_phishing_ood/results/calibration_indist_roberta_bilstm.json` (extend `calibration.json`) |

**Acceptance for Phase 4:** uncertainty metrics for all models ID and OOD; association
results; selective-prediction comparison (all four selection rules) with coverage/risk/AURC;
human-review workload quantified; ECE complete for all five models in-distribution.

## Phase 5 — Statistical validation

**Goal:** a defensible, consistently applied statistical protocol. Depends on: Phases 2–4
(the numbers it validates). This phase fixes S-1–S-6.

| # | Action | Files to create / modify |
|---|---|---|
| 5.1 | Replace the verdict-generator rule (S-1): "significant precision gain" must be established by a **bootstrap 95% CI on the precision difference excluding 0** (with a positive gap), not by McNemar. McNemar stays for paired classification errors only. Apply the corrected rule in `run_complexity_report.py::build_verdict`, `run_system_complexity_report.py::_check_set` / `build_best_baseline_verdict`, and update the restated rule in `statistical_report.md:17`, `methodology.md:134-136`, `final_comparative_report.md` Q1. Add a regression test with a case where McNemar is significant but the precision CI includes 0 (and vice versa). | MODIFY `scripts/run_complexity_report.py`, `scripts/run_system_complexity_report.py`, the three report files; EXTEND `tests/test_rerun_verdicts.py`, `tests/test_system_complexity_report.py` |
| 5.2 | Apply Holm consistently (S-3, S-4): define the multiple-comparison families **once**, in a single module (`src/statistics/` — see Phase 6), and use them everywhere: text ladder (7 comparisons), paired-stats vs LR (5 comparisons), OOD expanded (within-set 6 pairs/set; global 36 pairs×sets). Show both within-set and global Holm where both exist; never print a "significant" label without stating which correction governs. Re-issue the ambiguous labels (S-4a–d) with corrected wording. | CREATE `src/statistics/holm.py` (or in the Phase 6 module); MODIFY `experiments/modern_phishing_ood/scripts/compute_ood_stats.py` (add Holm; remove mirror formulas or document them), `compute_task2_completeness.py` (add Holm), `scripts/regen_rerun_verdicts.py` (add Holm for the ladder family); EDIT the affected report files |
| 5.3 | Add cluster-aware bootstrap (S-6): group resampling by duplicate-group / campaign where dependencies exist; document where clustering is and is not applied. | CREATE `src/statistics/cluster_bootstrap.py`; MODIFY the stats scripts to use it |
| 5.4 | Write the statistical protocol document: seeds, CIs, paired bootstrap, cluster bootstrap, paired tests, McNemar scope, Holm families, exploratory vs confirmatory distinction. Save raw predictions and per-example explanations so aggregates are independently reproducible (Phase 2.3 already saves predictions; add per-example explanation outputs). | CREATE `EXPERIMENT_PROTOCOL.md` (root); CREATE `results/explanations_per_example/` (or extend `results/explanations/`) |
| 5.5 | Re-verify the two soft spots (S-5): the "significant gain … p≈0" claim in `final_comparative_report.md:208` (verify for every synthetic set or narrow it to Frontiers LLM) and the 4-dp "0.0000" p-values in `statistical_comparison_expanded.md` (print exact values or scientific notation). | EDIT `experiments/modern_phishing_ood/reports/final_comparative_report.md`, `statistical_comparison_expanded.md` |

**Acceptance for Phase 5:** one Holm implementation used everywhere; no "significant" label
without a stated correction; McNemar used only for paired errors; cluster bootstrap
implemented; protocol document exists; the two soft spots resolved.

## Phase 6 — Reproducible experiment pipeline

**Goal:** the repo runs from a fresh clone. Depends on: Phases 1–5 (the pipeline organises
work that exists). Adapt the suggested structure to the existing repo rather than
duplicating files: keep `src/phishing_xai/` as the package and add modules inside it
(`src/phishing_xai/uncertainty/`, `src/phishing_xai/statistics/`) instead of creating a
parallel `src/` tree; keep `scripts/` as the entry points.

| # | Action | Files to create / modify |
|---|---|---|
| 6.1 | Centralise configuration: move tuned configs and experiment parameters into `configs/` (extend the `configs/datasets.yaml` from Phase 1 with `configs/models.yaml`, `configs/experiments/*.yaml`); make scripts load configs by default (fixes M-9). | CREATE `configs/` (+ YAML files); MODIFY `scripts/run_train.py`, `scripts/run_baselines.py`, `scripts/run_distilbert_final.py`, `scripts/tune_*.py` (config loading) |
| 6.2 | Create the one-command-per-experiment mapping (M-11): a table in `README.md` (and `REPRODUCIBILITY.md`) mapping every experiment in `EXPERIMENT_INVENTORY.md` to one exact command, with its required inputs and expected outputs. | MODIFY `README.md`; CREATE `REPRODUCIBILITY.md` (see Phase 7) |
| 6.3 | Pin dependencies: add a lockfile (`requirements.lock` or `uv.lock`) and record the exact environment (Python version, torch/transformers versions) used for each published result; fix `requirements-colab.txt` (add numpy, scipy, qrcode, opencv-python-headless, python-docx) and `requirements-kaggle.txt` (add pytest); fix `tests/test_sanity.py` to accept the Python versions actually used (B-6, 0.6). Consider a Dockerfile or `environment.yml`. | CREATE lockfile (+ optionally `Dockerfile`/`environment.yml`); MODIFY `requirements*.txt`, `tests/test_sanity.py`, `pyproject.toml` |
| 6.4 | Fix the security item (B-3): `torch.load(..., weights_only=True)` with an allowlist at `baselines.py:1211, 1522, 1664`; add a test loading a checkpoint with `weights_only=True`. | MODIFY `src/phishing_xai/baselines.py`; EXTEND `tests/test_baseline_save_load.py` |
| 6.5 | Fix the scorer interface (B-7): add `set_device` to `RobertaScorer` and `DistilBertScorer`, or route all device switching through one wrapper; remove the library→script import (`baselines.py:2469-2490` importing `scripts.run_multimodal_predict`) by moving `score_text` into `src/phishing_xai/`. | MODIFY `src/phishing_xai/baselines.py`; MOVE `score_text` into `src/phishing_xai/` (new module or `multimodal.py`); UPDATE `scripts/run_multimodal_predict.py` (import from the package) |
| 6.6 | Refactor the god-modules only as far as needed for Phases 2–5 (do not rewrite for style): split `baselines.py` (2,932 lines) at least into models/statistics/latency/scorers if new work touches it; same for `run_system_complexity_report.py` (1,659 lines) if the verdict rule changes there. Keep all existing tests passing. | MODIFY as needed, with tests green before/after |
| 6.7 | Fresh-clone check: after 6.1–6.6, clone the repo to a clean directory, follow the one-command table for one cheap experiment (e.g. TF-IDF baselines), and record the result. Fix whatever breaks. | CREATE `REPRODUCIBILITY.md` §fresh-clone-check (record); no repo file changes unless fixes are needed |
| 6.8 | Fix the stale artifacts (B-8): regenerate `results/summary.json` (or delete it if superseded by `results/metrics.json` + `results/RESULTS.md`); correct the README test count to the measured 321 functions. | MODIFY/REGENERATE `results/summary.json`, `README.md` |

**Acceptance for Phase 6:** fresh-clone check passes for at least one cheap experiment;
every experiment in the inventory has one documented command; dependencies pinned; all
tests pass on the pinned environment; no script defaults to a nonexistent checkpoint.

## Phase 7 — Documentation

**Goal:** documentation updated only after implementation and validation. Depends on:
Phases 1–6. Every reported metric must trace back to an actual experiment output.

| # | Action | Files to create / modify |
|---|---|---|
| 7.1 | Update `README.md`: current status, the three-pillar framing, the one-command table (from 6.2), checkpoint-fetch step, test counts from a saved log. | MODIFY `README.md` |
| 7.2 | Create `METHODOLOGY.md`: data, cleaning, splits (canonical + source-aware), models, tuning budgets, XAI methods, uncertainty/selective prediction, statistics — the full method, with file references. | CREATE `METHODOLOGY.md` (root) |
| 7.3 | Create `EXPERIMENT_PROTOCOL.md`: the Phase 5 statistical protocol + per-experiment protocol (inputs, commands, seeds, outputs). | CREATE `EXPERIMENT_PROTOCOL.md` (root; Phase 5.4 already drafts it) |
| 7.4 | Update `results/RESULTS.md`: incorporate the corrected values (0.2), the new Phase 2–4 results, and label every result as reproduced / newly implemented / successfully executed / pending execution / failed / not applicable. | MODIFY `results/RESULTS.md` |
| 7.5 | Create `REPRODUCIBILITY.md`: environment, lockfile, fresh-clone check, checkpoint fetch, known nondeterminism (GPU), and the local-vs-remote reconciliation (0.1). | CREATE `REPRODUCIBILITY.md` (root; Phase 6.7 already drafts it) |
| 7.6 | Create `LIMITATIONS.md`: all limitations found in this audit and discovered in Phases 1–6 (synthetic OOD sets, shared legit, old training data, synthetic multimodal set, single-seed models, missing temporal analysis, ECE gaps until closed). | CREATE `LIMITATIONS.md` (root) |
| 7.7 | Update `DATASET_PROVENANCE.md`: the manifest gains the Phase 1 fixes (BEC cleaned files, human–LLM repair/exclusion, source IDs, licence resolutions). | MODIFY `DATASET_PROVENANCE.md` |
| 7.8 | Note the IEEE report dependency: the report (on GitHub main, 13 pp.) cites the 288/3,727 leakage figure (C-10) and the SVC/LR 4-dp values (C-1/C-2). If those change, the report needs a revision note; do not silently leave a published report inconsistent with the repo. | Decision note in `decision.md`; report revision only on owner approval |

**Acceptance for Phase 7:** every metric in RESULTS.md traces to an output file; every
result carries one of the six status labels; the limitations document covers the audit's
findings; the IEEE report is either consistent with the repo or has a revision note.

---

## Execution strategy (binding)

1. **Phase 0 first.** The owner approves this audit and the implementation plan before any
   Phase 1 work. The Phase 0 follow-up (0.1–0.6) is the first work item.
2. **One phase at a time.** For each phase: (a) explain what will change; (b) list files to
   be created or modified; (c) implement; (d) run relevant tests; (e) report test results;
   (f) identify unresolved issues; (g) provide exact commands to reproduce the experiment.
3. **No commit or push without the owner's approval** (for each specific commit, with
   pre-commit checks shown first — secret scan + what changed — per standing project rules).
4. **No deletions** of files, datasets, notebooks, or historical results without explicit
   approval. The 34 dataset files + 6 PNGs question from the 20 Nov round is still open and
   is not decided by this plan.
5. **GPU work:** check Kaggle quota first, state remaining quota, the exact stage, expected
   GPU hours and what will be spent, and get explicit go-ahead for that stage. Never start a
   long unattended run on a general brief.
6. **A repeated brief is one job, run once.** Status only from a fresh live check with a
   timestamp.
7. **New work that this plan does not cover** (e.g. a new architecture) needs its own
   approval; the brief forbids building a new neural architecture simply to claim novelty.

## Final acceptance criteria (from the brief, mapped to phases)

| Criterion | Phase(s) | Current state |
|---|---|---|
| Leakage-aware, source-separated experimental evaluation | 1, 2 | Not present (M-5); planned |
| Reproducible ID and OOD model comparisons | 2, 6 | Partially present (OOD table verified; ID comparison has untraceable values + missing predictions) |
| Quantitative explanation faithfulness and stability evaluation | 3 | Faithfulness present (needs 512 fix); stability absent |
| Uncertainty and selective-prediction analysis | 4 | Absent (only ECE) |
| Statistical validation with confidence intervals | 5 | Partially present (CIs exist; Holm and the verdict rule need fixing) |
| Per-example predictions and explanations | 2, 5 | Partial (DistilBERT `.npy` + 30 OOD CSVs only) |
| Fully traceable results and documented limitations | 7 (and 0) | Not present (C-1/C-2/C-10 untraceable; no LIMITATIONS.md) |

Scientific integrity is more important than achieving high scores. No number in this plan
is a result; every number it cites is an audit finding about work already done.
