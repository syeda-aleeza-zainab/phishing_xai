# Phase 1 Consistency Audit — Research Integrity, Results Reconciliation & Documentation Consistency

**Project:** Phishing Email Detection with Explainable Transformers: Replication, Leakage, Faithfulness, and Out-of-Distribution Evaluation.
**Repo:** `/home/hatch/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`.
**Audit date:** 10 December 2026. **Auditor:** Phase 1 consistency audit (coordinator + three investigation tracks).
**Status:** Phase 1 complete. Phase 2 NOT started; no Phase 2 work was done or approved here.

## 1. Git state at audit start (recorded first, before any investigation)

- Branch: `feature/multimodal-baselines`; HEAD `6a23709` ("Add DistilBERT full run + OOD completeness (Tasks 2-4)").
- Working tree: 23 modified tracked files (1,300 insertions / 309 deletions), `results/summary.json` deleted (approved closure deletion, uncommitted), plus untracked Phase 0/Phase 1 audit docs, `requirements-lock.txt`, `src/phishing_xai/checkpoint.py`, and new test files.
- `origin/main` verified at `0c7b716a` (the 3 Dec 2026 direct push). Local HEAD is diverged from main; no merge, rebase, or history operation was performed in this audit.
- No Git writes of any kind were made in this audit (no commit, push, merge, reset, rebase, or history rewrite).

## 2. Scope and rules observed

- Full-repo audit per brief §B: README, IEEE paper (read-only), Phase 1 docs, `results/RESULTS.md`, `results/summary.json` state, checkpoint manifest + SHA256SUMS, all experiment manifests, CSV/JSON results, test logs, generation scripts, prediction files.
- No model training, GPU jobs, hyperparameter tuning, Kaggle use, or Phase 2 experiments. No model architecture, weight, prediction, label, dataset, or experimental-metric file was modified. The only result artifact amended was the checkpoint manifest + SHA256SUMS (BiLSTM entry, evidence-backed — see §5.4). The IEEE paper was not edited.
- Nothing was deleted. Every file edited was backed up first to `results/reproducibility_phase1/backup_consistency_20261210/`.
- Anything unverifiable is labelled UNVERIFIED or NOT RUN YET. No value was invented or reconstructed from memory.

## 3. File inventory — what exists and what does not

Phase 1 audit docs live under `results/reproducibility_phase1/`, **not** at the repo top level. The brief's §B names assumed top-level locations; the actual locations are:

| File (brief §B) | Actual location | Status |
|---|---|---|
| README.md | top level | Exists (28,019 B) |
| PHASE1_EXECUTIVE_SUMMARY.md | `results/reproducibility_phase1/` | Exists (14,569 B) — missing at top level |
| EXPERIMENT_INVENTORY.md | `results/reproducibility_phase1/` (47,934 B, current) + top level (15,772 B, older Phase 0 version) | Both exist; Phase 1 version is authoritative |
| REPRODUCIBILITY_AUDIT.md | `results/reproducibility_phase1/` | Exists (30,931 B) — missing at top level |
| REPRODUCTION_GAPS.md | `results/reproducibility_phase1/` | Exists (20,592 B) — missing at top level |
| STATISTICAL_VERIFICATION.md | `results/reproducibility_phase1/` | Exists (22,809 B) — missing at top level |
| COMPUTATIONAL_COMPLEXITY.md | `results/reproducibility_phase1/` | Exists (34,122 B) — missing at top level |
| TEST_SUITE_AUDIT.md | `results/reproducibility_phase1/` | Exists (25,731 B) — missing at top level |
| IMPLEMENTATION_CHANGELOG.md | `results/reproducibility_phase1/` | Exists (12,971 B) — missing at top level |
| PHASE2_PLAN.md | `results/reproducibility_phase1/` | Exists (12,497 B) — missing at top level; Phase 2 NOT started |
| results/RESULTS.md | `results/` | Exists (42,266 B, 198 lines) |
| results/summary.json | — | **Deleted locally 2026-12-03** (still tracked in HEAD; backup copy survives) |
| checkpoint_manifest.json | `results/reproducibility_phase1/` | Exists (17,488 B); BiLSTM entry updated 2026-12-10 |
| SHA256SUMS | `results/reproducibility_phase1/` | Exists; now 5 lines (`sha256sum -c` 5/5 OK) |

Other evidence used: `results/baselines/baseline_results.json` (2,454,081 B, embedded `y_prob`), `results/metrics.json`, `results/splits.json`, `results/system_complexity_report.json/.md`, `results/distilbert/summary.json` + per-seed `metrics.json`/`test_prob.npy`, `results/faithfulness.json`, `results/alpha_ablation.json`, `results/paired_mcnemar_seed42.json`, `results/robustness_rerun/`, `results/rerun_latency/`, `results/distilbert/latency/`, `results/multimodal_eval/`, `experiments/modern_phishing_ood/results/ood_table_full.json` (270 cells, 0 mismatches) + `calibration.json`, `results/reproducibility_phase1/ece_verification.py`, `phase1_pytest.log`, `results/finalization_pytest.log`, `results/reproducibility_baseline_pytest.log`, `src/phishing_xai/report.py` (generator), `scripts/make_report.py`.

## 4. Per-issue verdicts (brief §C)

### Issue 1 — Stale summary.json: CONFIRMED STALE, DELETED, NOT REGENERATED
`results/summary.json` does not exist in the working tree (`D results/summary.json`, deletion uncommitted); it is still tracked in HEAD (2026-10-20 skeleton, `final_training_and_test: NOT RUN YET`). `RESULTS.md:5` documents the deletion with the reason (stale since 2026-10-20; could not be honestly regenerated — no in-repo RoBERTa tuning or global-words artifact exists). A copy survives at `results/reproducibility_phase1/backup_closure_20261203/results/summary.json`. The generator `src/phishing_xai/report.py:446-452` would recreate it (marking tuning and global-words NOT RUN YET) and overwrite the hand-maintained `RESULTS.md`; it was not run. Registry record `CLAIM-SUMMARY-JSON` is HISTORICAL.

### Issue 2 — ECE and calibration: VERIFIED (with one provenance gap)
Binary ECE-10 values re-verified by re-running `results/reproducibility_phase1/ece_verification.py` on 2026-12-10 (CPU-only, exit 0): RoBERTa seed 42 **0.0108**, BiLSTM seed 42 **0.0201** (seeds 1/7: 0.0273/0.0216), CNN seed 42 **0.0189**. Method validated first (LR 0.0316, SVC 0.0060, DistilBERT 0.0151 all reproduce). Probabilities exist: `y_prob` (P(phishing), n=3,495 per seed) embedded in `results/baselines/baseline_results.json`, distinct from `y_pred` labels; DistilBERT arrays exactly match standalone `test_prob.npy`. The paper's and `RESULTS.md`'s "NOT RUN YET — no saved probabilities exist" claim was **false**; `RESULTS.md` §11.2 is corrected in this audit, the paper is not edited (correction batch pending). **Provenance gap:** `baseline_results.json` records no checkpoint path for the RoBERTa probabilities (single real seed only; seeds 1/7 are byte-identical copies), so the values are verified as arithmetic on stored probabilities, not as a fresh re-scoring from `results/best_model.pt`. Max-confidence ECE-10 differs (RoBERTa 0.0088) — the binary convention must always be stated.

### Issue 3 — Checkpoint recovery: VERIFIED (5 checkpoints, manifest amended)
All 4 closure checkpoints re-hashed 2026-12-10 and match the manifest exactly; `sha256sum -c` 5/5 OK after the BiLSTM amendment:

| File | Size (B) | SHA-256 |
|---|---|---|
| `results/best_model.pt` (RoBERTa, seed 42) | 498,672,794 | `cb4748ca…760fb2` |
| `results/distilbert/seed_42/best_distilbert.pt` | 267,856,991 | `ffe7fb1f…9033` |
| `results/distilbert/seed_1/best_distilbert.pt` | 267,856,991 | `f08b30e2…c52` |
| `results/distilbert/seed_7/best_distilbert.pt` | 267,856,991 | `6ebd0507…85ca` |
| `results/bilstm/best_bilstm.pt` (BiLSTM, seed 42) | 25,553,742 | `dbdaf7aa…63bd5` |

All are git-ignored and untracked. BiLSTM seed 42 was verified 2026-12-04 (17 byte-identical copies; stored predictions reproduced 3,495/3,495; F1 0.9658); this audit additionally confirmed by direct load (`weights_only=True`): format `phishing_xai.baseline.v1`, 19 tensors, 6,236,034 params (match). The manifest's BiLSTM entry was updated from missing to verified 2026-12-10 (manifest now 5 verified / 6 missing; amendment recorded in a new `manifest_updates` array). H2/H3 anomalies remain recorded and excluded. BiLSTM seeds 1/7 checkpoints remain missing. The Phase 1 summaries' "zero checkpoints / no checkpoint was recovered / no hash recorded" statements are superseded (addenda added; bodies preserved).

### Issue 4 — Test-suite history: RECONCILED, with one unverified claim
| Run | Date | Collected | Passed | Failed | Skipped | Duration | Evidence |
|---|---|---|---|---|---|---|---|
| Kaggle pytest kernel v3 (Python 3.13) | 20 Nov 2026 | 316 | 315 | 1 | 0 | 203.11 s | `experiments/modern_phishing_ood/logs/kaggle_pytest_report.md` |
| Baseline (333-test tree) | 2 Dec 2026 13:44 | 333 | 326 | 7 | 0 | 288.21 s | `results/reproducibility_baseline_pytest.log` |
| Finalization (343-test tree) | 2 Dec 2026 14:09 | 343 | 334 | 7 | 2 | 239.49 s | `results/finalization_pytest.log` |
| Worker E unlogged re-run | 2 Dec 2026 | 343 | 334 | 7 | 2 | 321.03 s | `CORRECTION_LOG.md:366` only (no log) |
| Stage E Run 1 (pre-fix) | 2 Dec 2026 19:06 UTC | 345 | 341 | 2 | 2 | 506.15 s | figures only in `TEST_SUITE_AUDIT.md`/`REPRODUCIBILITY_AUDIT.md` (no raw log) |
| Stage E Run 2 (post-fix certification) | 2 Dec 2026 19:20 UTC | 353 | 351 | 0 | 2 | 241.16 s | `results/reproducibility_phase1/phase1_pytest.log` |
| **Closure claim** | 3 Dec 2026 | 378 (implied) | **376** | 0 (implied) | 2 | not recorded | **NO log or doc in the repo — UNVERIFIED** |
| Targeted re-run (this audit) | 10 Dec 2026 | 88 | 88 | 0 | 0 | 38.59 s / 90.61 s | this audit (fallback/helper/complexity/baselines, CPU-only) |

Reconciliation: 334 → 351 = +8 new fallback-warning tests + 7 environment/dependency fixes (5 OCR/QR binaries, TI install, Python pin 3.10→3.12), collected 343 → 353. 351 → 376 = +25 tests, evidenced file-by-file (fallback-warning 8→19 collected, new `test_require_checkpoint.py` 9, baselines 39→40, scorer-adapter 20→22, system-complexity 18→20). Current inventory collects 378, exactly consistent with 376+2 — but **the 376 pass count itself has no saved log** (no `376` string in any repo `.md`/`.log`/`.txt` outside this audit's own notes), so it is recorded as consistent-with-inventory, NOT log-verified. The 321.03 s duration was misattributed to the finalization log in `README.md`/`RESULTS.md`; the logged run is 239.49 s. Both files are corrected in this audit. Environment (current): Python 3.12.3, pytest 9.2.0, torch 2.15.0+cpu, transformers 5.23.0, scikit-learn 1.9.1, CPU-only; lockfile `requirements-lock.txt` matches. Full suite (~20 min) was deliberately not re-run; targeted subsets only.

### Issue 5 — Leakage 288/3,727 (7.7%): STILL UNVERIFIED
Repo-wide search (excluding `.venv`/`.git`): no script, JSON, log, or notebook computes or stores a 288 overlap count. All mentions label it UNVERIFIED (`README.md:138`, `LEAKAGE_RECONCILIATION.md`, `DATASET_PROVENANCE.md`, `RESEARCH_AUDIT.md`, `REPRODUCTION_GAPS.md:54`, `PHASE2_PLAN.md:34`, `results/paper_audit/leakage_wording.md`). The `3,727` hits are the paper-protocol test-set size only. Retained as UNVERIFIED; not used as a finding; no replacement percentage invented. Distinction preserved: first-200-character MD5 hash grouping prevents exact-duplicate/same-hash-group overlap only (enforced by construction in `data.py`, but no group count is ever logged); campaign-, sender-, and source-level leakage are not established.

### Issue 6 — Seed protocol: MOSTLY CORRECT, TWO DEFECTS FOUND
- RoBERTa text: single seed 42 — stated correctly in the paper and `RESULTS.md` §4.
- DistilBERT: 3 seeds (42/1/7) — correct in §6 and the paper; **`RESULTS.md:193` (§11.6 item 5) wrongly said "DistilBERT 1 seed" — fixed in this audit.**
- BiLSTM, TF-IDF+LR/SVC: 3 seeds on text. CNN: 1 seed. Correct.
- **Stored-JSON defect (not fixed, documented):** `results/baselines/baseline_results.json` lists RoBERTa `per_seed` as 3 entries [42, 1, 7] with byte-identical `y_pred`/`y_prob`, and its aggregate reports precision mean 0.9690, std 0.0, n=3; `results/system_complexity_report.json` does the same. These present duplicated seed-42 copies as a 3-seed mean. The files are historical artifacts and were not modified; the canonical registry records seed 42 only and marks the aggregate HISTORICAL/UNVERIFIED.
- Minor gaps: `RESULTS.md:49` shows no ±/seed for TF-IDF+LR and no seed restatement for RoBERTa in that line; §11 OOD tables carry no per-row seed labels (DistilBERT seed-42 only, stated in §11.1 prose).

### Issue 7 — Deployment wording: FIXED (one live overclaim; rest are historical)
Sweep for production-grade / production-ready / real-world validated / fully leakage-free / universally reliable / deployment-ready: 6 hits; zero for most terms. Fixed: `README.md:3` "production-grade" removed (opening line; directly contradicted by `README.md:20` "No model is deployment-ready on modern phishing"). Left as-is (deliberately, per prior decision): `docs/PROJECT_LOG.md` "Generate Leakage-Free Dataset Splits" heading and `scripts/run_train.py:160` comment and `src/phishing_xai/data.py` docstring "zero leakage" — these are historical log entries / code comments whose scope is the first-200-char-hash definition only (`PROJECT_LOG.md:51` qualifies it; `LEAKAGE_RECONCILIATION.md:225-229` records the deliberate-retention decision). The generator heading "Zero Leakage" in `src/phishing_xai/report.py:230` is part of the generator that would rewrite `RESULTS.md` and was not run.

## 5. Canonical results registry

`results/canonical_results.json` (registry v1, built by `results/reproducibility_phase1/build_canonical_results.py` from in-repo artifacts only):

- **482 records: 474 VERIFIED, 6 UNVERIFIED, 1 HISTORICAL, 1 PARTIALLY VERIFIED.**
- Coverage: dataset/splits (5), text ladder per-seed + genuine 3-seed means (133), in-distribution ECE (8), OOD 5 models x 6 sets (155), robustness (24), faithfulness (66), alpha ablation (30), agreement (2), McNemar (2), paired bootstrap CIs (4), latency (10), explanation time (5), multimodal (20), checkpoints (5), test-suite runs (6), flagged claims (7).
- Statuses: VERIFIED = copied verbatim from a named artifact (cross-checked where a second source exists); PARTIALLY VERIFIED = supported but a provenance element is missing; UNVERIFIED = no reproducible supporting evidence; NOT RUN YET = not executed; HISTORICAL = superseded/deleted, retained for the record.
- Conventions recorded in the registry: binary ECE-10; RoBERTa single seed 42 vs 3-seed means; thresholds fitted on validation only; values at full artifact precision.
- New finding from the build: `results/distilbert/latency/latency_explain_time.json` is a **second latency measurement run** with different values from the 2026-11-19 rerun (RoBERTa GPU 17.83 vs 15.50 ms, CPU 234.58 vs 242.50 ms; RoBERTa LITA 34.04 vs 30.87 s; BiLSTM LITA-IG 1.66 vs 1.87 s). Both runs are recorded as separate records; neither is declared canonical. The stored `results/distilbert/summary.json` `latency_cpu_ms_median` 9.55 ms remains a WITHDRAWN mislabelled GPU timing (true CPU 118.62 ms) — documented, file not modified.

## 6. Documentation changes made (surgical only)

- `results/RESULTS.md`: §11.2 ECE corrected; §11.6 item 5 seed fix; §3 summary.json citation annotated; §11.7 duration corrected + current-tree test note.
- `README.md`: "production-grade" removed; stale verdict-generator note updated (generator fixed in closure); Test Suite duration corrected + current-tree test note.
- `CORRECTION_LOG.md:527`: open item 1 (verdict-generator McNemar condition) marked DONE with dated resolution note; original text preserved.
- Addenda (history preserved, not rewritten) dated 2026-12-10 in `results/reproducibility_phase1/PHASE1_EXECUTIVE_SUMMARY.md`, `REPRODUCIBILITY_AUDIT.md`, `REPRODUCTION_GAPS.md`, `EXPERIMENT_INVENTORY.md`; pointer note in top-level `EXPERIMENT_INVENTORY.md`; entry appended to `results/reproducibility_phase1/IMPLEMENTATION_CHANGELOG.md`.
- `checkpoint_manifest.json` + `SHA256SUMS`: BiLSTM entry amended (see §4 Issue 3).

## 7. Limitations — still visible (brief §F)

1. Primary PhishNChips v5.2 set: synthetic stimuli around real verified URLs, not actual inbox email.
2. Five OOD sets share the same 1,000-email legitimate sample — false-positive estimates are not independent.
3. Broader near-duplicate and campaign-level leakage not established.
4. RoBERTa single-seed; DistilBERT and certain baselines multi-seed.
5. Explanation faithfulness is low in absolute terms (RoBERTa LITA comp 0.1055 / suff 0.0809 at k=5, n=97).
6. Alpha ablation does not establish a universally optimal LITA blending weight (RoBERTa comp peaks at α=0.75; no selection criterion ever existed).
7. Multimodal evaluation is synthetic and exploratory (n=96 test; gain not significant).
8. High in-distribution F1 must not be presented as evidence of reliable modern phishing detection (best OOD F1 0.3112).
9. DistilBERT's precision-first selection does not imply best for every deployment setting.

## 8. What was not done / needs a decision

- **Paper errors not fixed** (paper frozen in this phase): DistilBERT "1.34 GPU hours" vs 0.324 h computed; unsourced validation P 0.9879/R 0.8661; BiLSTM 1.87 s/email unverified as a tuned-model measurement; paper §VII ECE "NOT RUN YET" false. All queued for the paper-correction batch — **owner decision needed** on whether to apply the batch and show the new DOCX/PDF for review first (as previously offered).
- **376 test count:** needs a fresh full-suite run to log-verify (deliberately not run here; ~20 min). Owner may approve a full run, or accept the inventory-consistent status.
- **RoBERTa ECE provenance gap:** closable only by a fresh re-scoring from `results/best_model.pt` (GPU) or by recording the kernel/run link if it can be found in Kaggle records — owner decision.
- **Stored-JSON defects** (RoBERTa duplicate aggregate; DistilBERT 9.55 ms; `robustness_rerun/baseline_results.json` contradiction; `rerun_mm/verdicts.json` old McNemar text): documented, files left untouched as historical artifacts. Owner may approve regenerating or annotating them.
- **Phase 2:** not started; `PHASE2_PLAN.md` configs remain marked DO NOT EXECUTE pending owner go-ahead.
