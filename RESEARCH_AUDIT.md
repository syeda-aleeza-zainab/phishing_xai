# RESEARCH_AUDIT.md — Phase 0 Repository Audit

**Repository:** `phishing_xai_impl` (GitHub: `syeda-aleeza-zainab/phishing_xai`)
**Audit date:** 2 December 2026
**Audited checkout:** branch `feature/multimodal-baselines`, local HEAD `6a23709`, working tree clean
**Method:** read-only inspection by four parallel auditors (code, datasets, results, statistics/docs). No file was modified, no training was run, no commit was made. Every material claim below cites a file path. Status labels used throughout:

- **VERIFIED** — checked against a file in this checkout and matches.
- **UNVERIFIED** — no file in this checkout supports the claim; reason given.
- **CONTRADICTED** — a file in this checkout disagrees with the claim.
- **MISSING** — the item does not exist and is required by the brief.

**Companion documents (same directory):** `EXPERIMENT_INVENTORY.md` (every experiment),
`DATASET_PROVENANCE.md` (every dataset), `IMPLEMENTATION_PLAN.md` (Phases 1–7).

**Base paper:** Uddin, Mahiuddin & Sarker, "An explainable transformer-based model for
phishing email detection", *Computer Networks* 277 (2026) 112061. Headline: 98.45% test
accuracy (balanced), 97.96% (imbalanced). The repo is a reimplementation plus extensions;
it is not the paper's own code.

---

## Phase 0 follow-up — corrections and changelog (2 December 2026)

The Phase 0 follow-up (approved by the owner, 2 Dec 2026) produced `TREE_RECONCILIATION.md`, `LEAKAGE_RECONCILIATION.md`, `REPRODUCIBILITY_BASELINE.md`, and `CORRECTION_LOG.md`. The following audit statements are corrected or superseded by that work; the rest of this document still describes the audit as performed on 2 Dec 2026.

- **Leakage-audit table (§11, UNVERIFIED) — CORRECTED to VERIFIED.** The underlying JSONs exist in this checkout at `experiments/modern_phishing_ood/results/leakage_audit_local.json` (tracked in git); the audit's "JSONs absent" referred only to the repo-root `results/leakage_audit*.json` paths, which do not exist. The markdown table spot-checks exactly against the JSON (Frontiers human 1 exact / 1 near-dup / 6 MinHash ≥0.9 / 54 ≥0.5 / 3 URLs; PhishFuzzer 1 body-only; all else 0). See `LEAKAGE_RECONCILIATION.md` §5 and the corrected bullet in §11 below.
- **TF-IDF+SVC / TF-IDF+LR values (§11, UNVERIFIED) — CORRECTED in the living documentation.** Recomputed 3-seed means from `results/baselines/baseline_results.json`: SVC F1 0.9854 (not 0.9856), R 0.9889, ROC-AUC 0.9992; LR P 0.9701 (not 0.9702), R 0.9831, F1 0.9766. All occurrences in RESULTS.md, README.md, decision.md, and docs were corrected; raw outputs untouched. See `CORRECTION_LOG.md` §1–2. The IEEE report and the class presentation PPTX still carry the old values and need regeneration with owner approval.
- **RoBERTa tuned batch size 8 (§11, UNVERIFIED) — RECOVERED, with qualification.** The Stage B tuning file (`stage_b/tuning/results.json`) exists in two out-of-repo staging copies (`~/workspace/kaggle_uploads/results_v8/...` and `~/workspace/kaggle_downloads/results_ds/...`): batch 8, lr 1e-5, epochs 3, best val F1 0.9807. Verified, but not re-derivable from the repo alone. See `CORRECTION_LOG.md` §3.
- **Local pytest counts (§11, UNVERIFIED) — SUPERSEDED by logged baselines.** Logged run 2026-12-02: 326 passed / 7 failed (333 collected), 0 skipped, 288.21 s, `.venv/bin/python -m pytest tests/ -q`, CPU-only; all 7 failures are environment mismatches. Final run after the finalization fixes (same command, 2026-12-02, 239.49 s): 334 passed / 7 failed / 2 skipped (343 collected) — the +10 are the new latency regression tests (8 passed, 2 CUDA tests skipped); the 7 failures are identical. The 309/7 and 322/7 figures remain unsubstantiated. See `REPRODUCIBILITY_BASELINE.md` and `results/reproducibility_baseline_pytest.log`; `CORRECTION_LOG.md` §4; `PHASE0_FINALIZATION.md` §5.
- **Final validation (Worker E, 2 Dec 2026) — see `RECONCILIATION_PREVIEW.md` and `CORRECTION_LOG.md` §10.** (a) The trial merge has **10 conflicts, not 0** (5 content + 5 add/add), all resolved with `--theirs`; Worker E verified line by line that the 20 discarded main-side lines are all superseded values/wording, so no correct main-side content is lost. (b) `PHASE0_FINALIZATION.md` §3.2 wording is imprecise for the remote `config.py` blob: its `os.getenv` default is a 56-character placeholder literal (plus a hardcoded Windows `PROJECT_ROOT` path), not "no hardcoded literal"; the local working copy (empty-string default, blob `94591e4d`) is clean and is what the merge keeps. (c) Remote-only files total **27** including the IEEE PDF (the "26" in §3.2 counts the re-tracking set only); all 27 are present in the trial merged tree. (d) CNN latency values (CPU 1.65 / GPU 1.33 ms) match the robustness-refit JSON, but the device switch for that timing could not be directly evidenced from repo files — flag open. (e) `README.md:16` and `results/RESULTS.md:195` still cite the baseline 326/333 count while the regenerated report states the final 334/343 — open inconsistency, fix proposed in the preview. (f) Final validation test run, same command, CPU-only: **334 passed / 7 failed / 2 skipped, 343 collected, 321.03 s**, same 7 environment failures; samples/data unchanged after the run.
- **Canonical leakage 288/3,727 (7.7%) (§11, UNVERIFIED) — CONFIRMED UNVERIFIED.** No script, JSON, log, or notebook in the repo computes it; it is now marked UNVERIFIED in the living documentation. See `LEAKAGE_RECONCILIATION.md`.
- **CPU latency bug — CONFIRMED live, FIX APPLIED 2 Dec 2026 (finalization).** `scripts/run_distilbert_final.py:164-182` timed "CPU" latency while the model was still on CUDA (smoking gun: all three seeds' `metrics.json` record CPU median ≈ GPU median ≈ 9.5 ms, vs the correctly measured 118.62 ms). Same class in `run_baselines.py:332-347` and `baselines.py:1940-1942`. The minimal fix is now applied (`baselines.py` `measure_latency` synchronizes CUDA around timed calls; new `baseline_device_type` / `assert_baseline_on_cpu` helpers; `evaluate_baseline` and both drivers move the model to CPU and assert before CPU timing and record the real device label) with 10 regression tests in `tests/test_latency_device.py` (8 passed, 2 CUDA tests skipped on this CPU-only machine; fail-on-old-code verified against HEAD). No corrected benchmark was executed — zero `.pt` checkpoints exist and this machine has no GPU — so no new latency numbers are claimed and the stored mislabelled values remain. See `PHASE0_FINALIZATION.md` §2.
- **Checkpoints — CONFIRMED: zero `.pt` files in the repo or its history; 10 scripts expect a missing checkpoint.** See `REPRODUCIBILITY_BASELINE.md` §4.
- **Canonical tree — RECOMMENDED: local HEAD `6a23709` plus the IEEE report PDF from main, reconciled onto main by a merge (never rebase or force-push).** 289 of 290 shared files are byte-identical across the three trees. See `TREE_RECONCILIATION.md`.
- **Test-run mutation of sample files — RESOLVED 2 Dec 2026 (finalization).** The Task 5 pytest run had mutated three tracked sample files (`samples/multimodal/sample4_text_pdf_invoice.eml`, `sample5_scanned_pdf.eml`, `sample6_clean_benign.eml`) — `tests/test_extract.py:20` called `generate_samples(SAMPLES_DIR)` at import time, regenerating the samples in place; only the embedded PDFs' random document IDs changed. The three files were restored from HEAD with `git checkout --` and the fixture now only asserts the 6 committed samples exist (fails fast if any is missing). The final full-suite run (334 passed / 7 failed / 2 skipped) left no tracked sample file modified. See `PHASE0_FINALIZATION.md` §1 and §5.
- **Phase 0 finalization (2 Dec 2026) — COMPLETED.** `PHASE0_FINALIZATION.md` records: the test-isolation fix and latency fix above; independent re-verification of all tree claims plus a classified list of the 26 remote-only files (2 dataset, 4 obsolete, 11 required source/config, 9 reproducible output, 0 documentation) and the finding that a plain merge deletes only `data/Phishing_Email.csv` from main; the `sample1_body.png` comparison (functionally identical, keep local); the `.eml` tracking finding (120 files already tracked locally, only the push is missing); the 13 local-only plots (only the multimodal ablation chart supports a paper figure, Fig. 9); and the exact IEEE report / PPTX values needing correction (leakage figure in 6 places in the report; "322 of 329" present, correcting `CORRECTION_LOG.md` §7.1). Nothing committed or pushed; no Phase 1 started.

---

## 1. Repository state

| Item | State |
|---|---|
| Local branch / HEAD | `feature/multimodal-baselines` / `6a23709` (20 Nov 2026), clean tree |
| Local tracked files | 424 (`git ls-tree -r HEAD`) |
| Remote main tip | `8925a58` (PR #3 merge, 21 Nov 2026) — 317 tracked files |
| Remote branch tip | `698eb12` (20 Nov 2026) — 316 tracked files |
| Local HEAD vs remote | **Local HEAD is NOT an ancestor of main or of the remote branch tip.** Merge-base of local HEAD vs `698eb12` is `5d86e95`. Main contains re-created content-equivalent commits (`94471b9`/`5f386bb`/`628541b`, same message as `6a23709`; `f637dc3`/`62aeaa3`, same message as `46785e9`). `git diff 6a23709 698eb12 --stat`: 161 files changed. |
| PR history on main | PR #1 merge `a77a3ab` (19 Nov), PR #2 merge `70998b9` (20 Nov), PR #3 merge `8925a58` (21 Nov) |
| Files only on remote (26) | `data/Phishing_Email.csv` + 25 OOD dataset/code/results files. These were removed from the local index by the 2026-11-20 cleanup (`git rm --cached`, `.gitignore` lines 76–86); they still exist on local disk but are untracked/ignored. |
| Files only locally (134) | The 122 eval-set files (120 `.eml` + `labels.csv` + `manifest.json`) + 9 OOD plots under `experiments/modern_phishing_ood/plots/` + 2 `results/multimodal_eval/*.png` + 2 `results/system_complexity_plots/*.png` |
| Eval set on remote/main | **Zero** of the 122 eval-set files are in remote tip `698eb12` or in main. |
| "10 binary files missing locally" | **CONTRADICTED.** All 10 DistilBERT binaries (6 × `.npy`, 28,088 B each; 4 × `.png`) are present locally and byte-identical (git hash match) to the remote tip. What is actually missing from remote/main are 4 other PNGs that exist only locally (`results/system_complexity_plots/multimodal_ablation.png`, `top_word_agreement.png`; `results/multimodal_eval/ablation_precision_recall_fpr.png`, `confusion_matrix_weighted.png`) plus the 9 OOD plots. |

**Implication (R-remote):** the local checkout, the remote branch, and main are three different
trees. Any Phase 1 work must first decide which tree is canonical and reconcile them; see
`IMPLEMENTATION_PLAN.md` Phase 0 follow-up.

## 2. Models and implementations

| Model | Implementation | Config / seeds | Checkpoint in repo? |
|---|---|---|---|
| RoBERTa (`roberta-base`) | `src/phishing_xai/model.py`, `train.py`, `scripts/run_train.py`, `scripts/run_tune.py` | Reported tuned: batch 8 / lr 1e-5 / epochs 3 — **batch 8 UNVERIFIED** (see B-4). `results/metrics.json` records lr 1e-5, epochs 3, best epoch 3; no batch size. Single seed 42 on test. | **No.** No `.pt` file anywhere in the repo (excluding `.venv`). `results/metrics.json` points to Kaggle path `/kaggle/working/checkpoints/best_model.pt`. |
| DistilBERT (`distilbert-base-uncased`) | `src/phishing_xai/baselines.py` (`DistilBertScorer`), `scripts/tune_distilbert.py`, `scripts/run_distilbert_final.py` | **VERIFIED:** batch 16 / lr 2e-5 / epochs 3 (`results/distilbert/summary.json`; per-seed `metrics.json`). 3 seeds (42, 1, 7). | **No.** `results/distilbert/seed_*/best_distilbert.pt` absent for all three seeds. |
| Tuned BiLSTM | `src/phishing_xai/baselines.py:620` (`BiLSTMClassifier`), `scripts/tune_bilstm.py` | Tuned config **VERIFIED** in `results/bilstm/tuning.json` (emb 200, hidden 64, layers 2, dropout 0.5, lr 0.002, max_len 128, batch 16; tuning epochs 3, seed 42). 3 seeds. | **No** in repo. `best_bilstm.pt` exists only in out-of-repo staging `~/workspace/kaggle_uploads/results_v8/results/bilstm/`. |
| CNN | `src/phishing_xai/baselines.py:664` (`CNNClassifier`) | 1 seed (42) only. | **No** (confirmed: "No saved CNN artefact exists", `results/distilbert/robustness/robustness_loaded.json`). |
| TF-IDF + Logistic Regression | `src/phishing_xai/baselines.py:973-990` (word 1–2-gram TF-IDF, sublinear, min_df 2; `LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=42)`) | 3 seeds. | N/A (sklearn, refit on the fly). |
| TF-IDF + Linear SVC | `src/phishing_xai/baselines.py:1001-1033` (char_wb 3–5-gram; `LinearSVC(C=1.0, random_state=42)`, `CalibratedClassifierCV(method="sigmoid", cv=3)` on train only) | 3 seeds. | N/A. |
| Dummy baseline | `src/phishing_xai/baselines.py` | Accuracy 0.6217 (test). | N/A. |
| Rule-based scorer (multimodal only) | `src/phishing_xai/multimodal.py`, `scripts/run_multimodal_eval.py` | Threshold fitted on validation only. | N/A. |

**Checkpoints in general: MISSING from the repo by design** (`*.pt` gitignored, `.gitignore:58,88`).
Checkpoints live only in private Kaggle datasets named in `README.md`
(`phishing-xai-checkpoint`, `phishing-xai-distilbert-checkpoint`) — not verifiable from this
checkout and not reproducible from the repo alone. Every checkpoint-dependent script defaults
to `results/best_model.pt`, which does not exist locally (see B-5).

**Seeds:** mostly fixed — `src/phishing_xai/utils.py:16-25` `set_seed` (random/numpy/torch/CUDA,
cuDNN deterministic, benchmark off); `DEFAULT_SEEDS = [42, 1, 7]`
(`src/phishing_xai/baselines.py:79`); `DataConfig`/`TrainConfig`/`XAIConfig` seed 42
(`src/phishing_xai/config.py`). Gaps: `scripts/run_system_complexity_report.py` has no
`set_seed` call (low risk — reads stored JSONs — but subsamples at `:1325`);
`src/phishing_xai/model.py:104-108` dataloader shuffle rests on the global torch RNG;
`utils.py:19` sets `PYTHONHASHSEED` at runtime, which cannot affect the running
interpreter. GPU nondeterminism is real and acknowledged in prose (`decision.md:570` —
identical params scored val F1 0.9796 vs 0.9661 across trials), so "seed 42" does not
guarantee bitwise reproduction on GPU.

## 3. Datasets — summary

Full manifest in `DATASET_PROVENANCE.md`. Headline facts:

- **Primary training set:** `data/Phishing_Email.csv`, 18,650 rows (11,322 Safe / 7,328 Phishing),
  present locally (52 MB), untracked, gitignored. Source: Kaggle `subhajournal/phishingemails`
  (2023-07-06); HF mirror `zefang-liu/phishing-email-dataset`. **Licence: not stated on Kaggle**
  (HF mirror LGPL-3.0). Underlying corpora are legacy (Enron/Ling/CEAS-08/Nazario/Nigerian/
  SpamAssassin/TREC, 1995–2022); no per-email dates, source-corpus IDs, or campaign IDs.
- **Splits (VERIFIED):** `results/splits.json` — raw 18,650; retained 17,513; train 11,215 /
  val 2,803 / test 3,495. Arithmetic reconciles exactly: 18,650 − 16 nulls − 3 empty-after-clean
  − 533 conflicting − 585 exact-dup = 17,513. Script: `scripts/make_splits.py` (seed 42).
  Augmentation +2,863 train-only **VERIFIED** (7,039 − 4,176 = 2,863; 11,215 + 2,863 = 14,078);
  augmented rows are materialised at train time, no augmented CSV exists on disk.
- **Multimodal eval set:** `data/multimodal_eval/`, exactly **120 `.eml`** (not 122 — 122 is the
  total file count including `manifest.json` + `labels.csv`), 60 phishing / 60 benign,
  24 val / 96 test, seed 42, generator `scripts/make_multimodal_eval_set.py`. Fully synthetic.
- **OOD sets:** PhishNChips v5.2 (2,000 rows; synthetic stimuli around real verified URLs, NOT
  real inbox mail); Frontiers human (5,000, 2007–2008 corpora, phishing-only, no legit class)
  and LLM (4,986, GPT-4.1/DeepSeek/Llama); BEC synthetic (4,211 + 4,211 poisoned, Gemini Flash
  2.5); PhishFuzzer Manual binary subset n=205 (of 3,300 seeds). **Legit class is the same
  shared 1,000 PhishNChips legit emails in 5 of 6 OOD sets** (verified: identical `email_id`
  sets) — FPR/legit-side metrics are not independent across those sets.
- **Rejected sets kept on disk:** ethancratchley (features only, no text), human–LLM Kaggle
  (mislabeled legit rows, malformed phishing CSV, licence unknown), RSB-1000 (SMS, wrong
  modality), Isuranga 100k (not in repo).
- **Licences:** no `LICENSE` file at repo root; `LICENSES.md` exists only under
  `experiments/modern_phishing_ood/datasets/`. Unknown: primary Kaggle set, human–LLM Kaggle set.

## 4. Preprocessing and splitting

- Cleaning: `src/phishing_xai/data.py` — `clean_text` (lowercase, HTML-strip, collapse
  whitespace); `deduplicate_data` drops all copies of cleaned text with conflicting labels
  (533 rows — all the literal word "empty") and exact duplicates on `clean_text` (585 rows).
- Splitting: `create_stratified_splits` groups by `compute_near_dup_hash` (MD5 of first 200
  alphanumeric chars) via `StratifiedGroupKFold` and **raises on any exact-text or
  near-dup-group overlap across train/val/test** (`data.py:282-307`). Zero leakage is therefore
  enforced by construction in the clean protocol — but **no group counts are ever logged**,
  so the enforcement itself is not evidenced in any output file.
- **Near-dup gap (M-1):** the only near-dup notion is the first-200-char MD5 hash. Template
  variants differing inside the first 200 chars, or only after it, are not grouped. There is
  no TF-IDF-cosine / MinHash / edit-distance check in the training pipeline and no
  cross-dataset decontamination helper. The old "796 near-dup groups" figure was unverified
  and removed — do not reuse it.
- **Duplicate accounting is inconsistent across docs (M-2):** provenance §0 says "1,112
  exact-duplicate texts" and "17,487 unique normalized hashes" of 18,650 rows, while
  `splits.json` implies 17,513 retained. The numbers come from different normalisations and
  are never reconciled in one place. The `splits.json` arithmetic itself reconciles exactly.
- **No group-aware or source-aware splitting was ever used for training.** All OOD sets are
  evaluation-only; no leave-one-source-out or generator-shift split exists.
- **Data-quality defect (M-3):** 533 rows are literally the word "empty" as the email text
  (335 phishing / 198 safe) — not real emails; they are dropped as conflicting-label
  duplicates, but the defect is not documented in `RESULTS.md`.

## 5. Evaluation metrics

Reported per experiment (see `EXPERIMENT_INVENTORY.md`): precision, recall, F1, accuracy,
ROC-AUC, PR-AUC, precision@recall-0.90, FPR, FNR (in OOD reports), ECE-10 calibration,
latency (median), explanation time, faithfulness (comprehensiveness/sufficiency), robustness
(F1 under perturbation). **VERIFIED** metric values are tabulated in §9; the two
untraceable values are in §9.2.

Text-test headline values (n=3,495), as stored in `results/baselines/baseline_results.json`
and `results/metrics.json` / `results/distilbert/summary.json`:

| Model | P | R | F1 | Status |
|---|---|---|---|---|
| RoBERTa (seed 42) | 0.9690 | 0.9932 | 0.9809 | VERIFIED (`results/metrics.json`) |
| DistilBERT (3-seed mean) | 0.9890 | 0.9476 | 0.9678 | VERIFIED (`results/distilbert/summary.json`: 0.988968/0.947554/0.967783) |
| TF-IDF+SVC (3-seed mean) | 0.9820 | 0.9889 | **0.9854** | **CONTRADICTED as written in RESULTS.md (0.9856)** — see §9.2 |
| TF-IDF+LR (3-seed mean) | **0.9701** | 0.9831 | **0.9766** | **CONTRADICTED as written in RESULTS.md (0.9702/0.9767)** — see §9.2 |
| Tuned BiLSTM (3-seed mean) | 0.9719 | 0.9428 | 0.9571 | VERIFIED |
| CNN (1 seed) | 0.9732 | 0.9614 | 0.9673 | VERIFIED |

Deployment pick by the ladder rule (highest precision, recall ≥ 0.85): **DistilBERT**
(P 0.9890 / R 0.9476). This follows from the verified values and is unaffected by the
SVC/LR discrepancies.

## 6. XAI methods

| Method | Implementation | Status |
|---|---|---|
| LIME | `src/phishing_xai/explain.py` (batched LIME) | In use; faithfulness measured n=97 |
| Transformers-Interpret (TI) / Integrated Gradients | `src/phishing_xai/explain.py` (Captum); BiLSTM uses Captum IG (`LITA-IG`) | In use; TI comp 0.0337 / suff 0.2058 (RoBERTa, k=5, n=97) |
| LITA (hybrid LIME+TI) | `src/phishing_xai/lita.py` | **VERIFIED fixed to paper Eq. 2:** `lita.py:68` `alpha * lime_norm + (1.0 - alpha) * ti_norm`; docstring `:56-64`; `config.py:78` `XAIConfig.alpha = 0.5`; test `tests/test_explain_and_lita.py:118-130` asserts α=0 → pure TI, α=1 → pure LIME. Caveat: no paper PDF/text is in the repo, so Eq. 2 was checked against the repo's own record + legacy notebook, not the published paper. |
| Faithfulness metrics | `src/phishing_xai/faithfulness.py` (do-not-modify; inspected only) | Comprehensiveness/sufficiency + random baseline. **Truncation mismatch (M-4):** `faithfulness.py:37` and `scripts/run_faithfulness.py:50` default `max_length=128`, while training/eval use 512 (`scripts/run_train.py:31`, `model.py` collator default 512, `explain.py:38` 512). Faithfulness is measured on 128-token-truncated text; not labelled as such in the script header. |
| Alpha ablation | `scripts/run_ablation.py` (α 0–1 × 2 variants) | α=0.5 best on **sufficiency and best balance**, not best on both individually: `results/alpha_ablation.json` magnitude α=0.5 comp 0.12963 / suff 0.06653; α=0.75 has higher comp (0.14239) but worse suff (0.11692). RESULTS.md's "best on both" wording is imprecise. |
| RoBERTa–BiLSTM top-5 agreement | `results/system_complexity_report.json` `agreement` | **VERIFIED corrected:** Jaccard 0.1004, Spearman −0.4974, n=10, per-email lists present. Old 1.0000 was a cross-load bug (BiLSTM vs itself), documented in `README.md` and `results/system_complexity_report.md:67`. |

**No explanation-stability evaluation under shift exists** (only prediction robustness under
truncation/URL/typo perturbation). No model-parameter or label-randomisation sanity checks
were found. **MISSING** for Phase 3 of the brief.

## 7. Experiment outputs — summary

Full inventory in `EXPERIMENT_INVENTORY.md`. Headline state:

- `results/RESULTS.md` (195 lines) is the live results record; `results/summary.json`
  (2026-10-20) is **stale** — still says `NOT RUN YET` for tuning/training while
  `results/metrics.json` exists.
- OOD table: **VERIFIED** — 270 cells (30 model-set pairs × 9 metrics), independently
  recomputed against the 30 per-set `*_metrics.json` files, **0 mismatches**;
  `experiments/modern_phishing_ood/results/ood_table_full.json` cross-check agrees.
- Primary OOD set (PhishNChips): TF-IDF+LR P 0.9788 / R 0.1850 / F1 0.3112; RoBERTa R 0.0280 /
  ROC-AUC 0.7787; DistilBERT ROC-AUC 0.8222 (best ranking), ECE 0.491 (worst).
  **VERIFIED** from per-set metrics JSONs.
- Threshold transfer is correctly labelled "target-domain recalibration (uses labelled OOD
  data) — NOT pure OOD" (`experiments/modern_phishing_ood/reports/threshold_transfer.md:3`,
  RESULTS.md §11.3). **VERIFIED.**
- Calibration ECE in-distribution: LR 0.032 / SVC 0.006 / DistilBERT 0.015
  (`experiments/modern_phishing_ood/results/calibration.json`). RoBERTa/BiLSTM in-dist ECE
  **NOT RUN** (both `ece_10bin` null; no RoBERTa/BiLSTM test probabilities in the repo — only
  the 6 DistilBERT `.npy` files). Note: BiLSTM test probabilities exist in out-of-repo v8
  staging (`bilstm_seed{1,42,7}_test_prob.npy`), so BiLSTM ECE could be computed from
  staging; RoBERTa test probabilities exist nowhere checked.
- Latency (median of 200, batch 1, T4): RoBERTa GPU 15.50 / CPU 242.50 ms; DistilBERT GPU
  9.07 / CPU 118.62 ms; BiLSTM GPU 8.37 / CPU 19.90 ms; TF-IDF+LR CPU 1.09 ms; TF-IDF+SVC
  CPU 8.47 ms. **VERIFIED** from `results/rerun_latency/latency_explain_time.json`,
  `results/distilbert/latency/latency_explain_time.json`,
  `results/robustness_rerun/baseline_results.json`. Caveat: the DistilBERT latency JSON also
  contains a second RoBERTa measurement (GPU 17.83 / CPU 234.58 ms); RESULTS.md uses the
  rerun values. Not a contradiction, but a second measurement exists.
- Explanation time: RoBERTa LITA 30.87 s/email, DistilBERT LITA 15.69 s/email, BiLSTM
  LITA-IG 1.87 s/email. **VERIFIED.**
- Multimodal (n=96 test): RoBERTa P 1.00 / R 0.9792; BiLSTM P 1.00 / R 1.00; DistilBERT
  P 1.00 / R 0.9375. Gain NOT significant (McNemar p=0.625 vs LR). **VERIFIED.**
  Minor inconsistency: `system_complexity_report.json` `multimodal_by_system.S1` lists
  `"n": 120` while its P/R/F1 (0.9412/1.0/0.9697) are the n=96 rerun values — the `n` field
  is wrong; the metrics are right.
- Tests: 321 `def test_` across 24 files (grep count). Kaggle pytest 315 passed / 1 failed
  **VERIFIED** from `experiments/modern_phishing_ood/logs/kaggle_pytest_report.md` (sole
  failure `test_environment_sanity`, Python 3.10 assertion). Local counts are **not**
  reconcilable: RESULTS.md/README/decision.md say 309/7 with no supporting log; the brief's
  322/7 appears only in `results/distilbert/PLAN.md:46` and contradicts both 309/7 and the
  321-function count (322+7=329 collected). Only saved local log (`.impl_logs/full_suite_6b5.log`,
  2026-11-19) shows 245 passed / 2 failed. **Local 322/7 is UNVERIFIED; local 309/7 is
  UNVERIFIED (no log).**
- Kaggle results dataset still v7; v8 staging exists at
  `~/workspace/kaggle_uploads/results_v8/` (139 MB, outside the repo) and was **not uploaded**.
- Retracted line: **fully absent.** Zero occurrences of "99.5%" in the working tree, in HEAD,
  or in any commit (`git log --all -S "99.5%"` empty). The only "clean rows" hit is
  `decision.md:10` ("17,513 clean rows remaining"), an unrelated dedup sentence.

---

## 8. Findings

### 8.1 Bugs (code defects with observable wrong behaviour)

| ID | Finding | Evidence | Severity |
|---|---|---|---|
| B-1 | **CPU-latency bug still live in the DistilBERT final-training script.** `run_distilbert_final.py:118` takes `device = get_device()` (= cuda when available); `:141-144` builds the wrapper on that device; `:168` times "CPU" latency with no `set_device(cpu)` first; `:175-176` the GPU branch calls `set_device(cuda)` (a no-op) and `:182` restores CPU only afterwards. This is exactly the "CPU 9.55 ms" mismeasurement that was withdrawn. The script was never fixed — the correct 118.62 ms came from the separate latency script. Any future run of this script re-emits a GPU time labelled CPU. | `scripts/run_distilbert_final.py:164-182` | **High** |
| B-2 | **Same mislabelling class in the baseline ladder.** `evaluate_baseline` stores `measure_latency(...)` as `latency_cpu_ms` with no device switch (`src/phishing_xai/baselines.py:1940-1942`); torch baselines are trained on cuda, so on Kaggle the stored "CPU" latency is GPU time. In `scripts/run_baselines.py` the BiLSTM/CNN GPU-timing block runs *after* `evaluate_baseline`, so it does not repair the label. Stored per-seed `latency_cpu_ms` for BiLSTM/CNN in `results/baselines/baseline_results.json` is therefore suspect when the run was on GPU (e.g. BiLSTM `latency_cpu_ms_median` 8.31 ms there vs the trusted 19.90 ms from the latency script). Mitigation: `measure_latency` itself is approximately valid — predict paths end in `.cpu().numpy()` (`baselines.py:868`, `:1403`), which synchronises implicitly; the *labels* are what is wrong. | `src/phishing_xai/baselines.py:1940-1942`; `scripts/run_baselines.py` | **High** |
| B-3 | **`torch.load(..., weights_only=False)` on checkpoint files** (`src/phishing_xai/baselines.py:1211, 1522, 1664`) — arbitrary-code-execution risk if a checkpoint file is ever untrusted. | `src/phishing_xai/baselines.py:1211,1522,1664` | Medium |
| B-4 | **RoBERTa tuned batch size not re-derivable.** Reported tuned config batch 8 / lr 1e-5 / epochs 3 appears only in prose (`decision.md:235,570`; `results/RESULTS.md:30`) citing `stage_b/tuning/results.json` in results-dataset v7 — that file is **not in this repo** (`results/tuning/` does not exist; `results/tuning/best_params.json` absent). `results/metrics.json` records no `batch_size`. Code defaults would not reproduce it (`scripts/run_train.py:25-28` defaults epochs 5 / batch 32 / lr 2e-5; `TrainConfig` batch 32 / lr 2e-5 / epochs 5). Same for DistilBERT: `results/distilbert/tuning/results.json` is absent (only `summary.json` survives), so a fresh run needs explicit flags. | `results/metrics.json`; `scripts/run_train.py:25-28`; `src/phishing_xai/config.py` | **High** |
| B-5 | **Checkpoint-dependent scripts cannot run from a fresh clone.** `run_baselines.py --checkpoint` (`:88-90`), `run_latency_explain_time.py` (`:107-111`), `run_multimodal_eval.py`, `run_multimodal_predict.py` all default to `results/best_model.pt`, which does not exist locally, and no script downloads the private Kaggle checkpoint datasets. | Multiple scripts; `find results -name "*.pt"` = empty | **High** |
| B-6 | **`tests/test_sanity.py:3` asserts Python == 3.10 exactly**, while `pyproject.toml` allows ≥3.10, the local venv is 3.12, and Kaggle runs 3.13.18. The sanity test is designed to fail in both current environments (it is the sole Kaggle failure: 315/1). | `tests/test_sanity.py:3` | Medium |
| B-7 | **Scorer interface inconsistency.** Only `BaselineModel.set_device` exists (`baselines.py:922`); `RobertaScorer` (`:2491`) and `DistilBertScorer` (`:2542`) have no `set_device`, so device switching works only via wrapper classes / separate loads. Related layering smell: library code imports a script — `baselines.py:2469-2490` `_load_predict_module` imports `scripts.run_multimodal_predict` (and mutates `sys.path`). | `src/phishing_xai/baselines.py:922,2469-2490,2491,2542` | Medium |
| B-8 | **Stale generated artifacts.** `results/summary.json` (2026-10-20) still says `NOT RUN YET` for tuning/training while `results/metrics.json` exists; README test count ("316 collected") vs 321 `def test_` counted on disk. Minor, but both are stale-number risks in a repo whose rule is "numbers only from executed artifacts." | `results/summary.json`; `README.md` | Low |

### 8.2 Methodological weaknesses

| ID | Finding | Evidence |
|---|---|---|
| M-1 | Near-dup detection is first-200-char MD5 only; no TF-IDF-cosine/MinHash/edit-distance check in the training pipeline; no cross-dataset decontamination helper. | §4; `src/phishing_xai/data.py` |
| M-2 | Duplicate accounting inconsistent across docs (1,112 exact-dup / 17,487 hashes vs 17,513 retained). | §4; `DATASET_PROVENANCE.md` §5 |
| M-3 | 533 "empty"-word rows; defect not documented in `RESULTS.md`. | §4 |
| M-4 | Faithfulness measured at 128-token truncation vs 512 at training/eval; not labelled as such. | §6 |
| M-5 | **No group-aware or source-aware training splits.** No leave-one-source-out, no generator-shift split, no temporal split (no timestamps anywhere). All OOD sets are evaluation-only. The brief's Phase 2 B/C/D do not exist yet. | `src/phishing_xai/data.py`; `EXPERIMENT_INVENTORY.md` |
| M-6 | **No explanation-stability evaluation.** Only prediction robustness (truncation/URL/typo) exists. No paraphrase, punctuation, synonym, restructuring, or character/Unicode stability tests; no top-k Jaccard/Spearman stability under shift; no model-parameter or label-randomisation sanity checks. The brief's Phase 3B does not exist yet. | `results/robustness_rerun/`; `scripts/run_robustness_loaded.py` |
| M-7 | **No uncertainty or selective-prediction work.** Only ECE calibration exists (and only for 3 of 5 models in-distribution). No maximum-softmax-probability / entropy / margin / ensemble-disagreement analysis, no coverage/risk/AURC, no abstention. The brief's Phase 4 does not exist yet. | `experiments/modern_phishing_ood/results/calibration.json` |
| M-8 | **Inconsistent model comparison protocols.** RoBERTa text result is a single seed/eval while most baselines are 3-seed means; CNN is 1 seed; DistilBERT's PhishNChips P=1.0000 is degenerate (14 TP / 0 FP at recall 0.014), not a usable gain; multimodal eval is n=96 synthetic and the gain is not significant (p=0.625); the primary OOD legit class is shared across 5 of 6 sets, so FPR is not independently measured. | §5; `EXPERIMENT_INVENTORY.md` |
| M-9 | **Runner defaults ≠ tuned configs.** `run_baselines.py:91-99` (BiLSTM/DistilBERT defaults: epochs 8, hidden 128, max_len 256, dropout 0.3, lr 1e-3, batch 32) and `run_train.py:25-28` + `TrainConfig` (RoBERTa defaults) do not match the reported tuned configs, and no script loads `results/bilstm/tuning.json` / `results/distilbert/tuning/results.json` / `results/tuning/best_params.json` automatically (only `run_train.py:143-149` honours `--params`, and `run_distilbert_final.py` requires `--config` or explicit flags). A naive fresh rerun silently trains different models. | §8.1 B-4; code audit |
| M-10 | **Requirements drift.** `requirements-colab.txt` omits `numpy`, `scipy`, `qrcode`, `opencv-python-headless`, `python-docx` (vs `requirements.txt`); `scipy` is needed by `mcnemar_test` (`baselines.py:364+`, `binomtest`) and `qrcode` by the eval-set generator, so the Colab file as written cannot run those paths. `requirements-kaggle.txt` omits `pytest` although the Kaggle pytest run is cited in README. All files use unpinned minimums (no lockfile); the transformers 4.x vs 5.x split already forces a Captum fallback in `explain.py`. | `requirements*.txt`; `pyproject.toml` |
| M-11 | **No one-command-per-experiment mapping.** Grep for "one command / single command / one-command" across README, docs, decision.md, scripts, src: 0 hits. README has a 9-step Quickstart and a 5-command multimodal sequence; most script headers carry usage examples. There is no table mapping each named experiment/result to one exact command, and several commands depend on files absent from the repo (B-4, B-5). | README.md; grep |
| M-12 | **Scale/maintainability.** `baselines.py` (2,932 lines) mixes models, training, statistics, latency, scorers, checkpoint I/O and explainability; `run_system_complexity_report.py` (1,659 lines) and `run_multimodal_eval.py` (1,106 lines) are similarly monolithic. No `TODO`/`FIXME` markers in `src/` or `scripts/` (grep: 0 hits). Kaggle-dependent defaults (`/kaggle` auto-redirect in `baselines.py:120-134`, `run_multimodal_eval.py:401-412`, `run_multimodal_predict.py:93-104`) are environment-sniffing but documented. | Code audit |

### 8.3 Statistical issues

| ID | Finding | Evidence |
|---|---|---|
| S-1 | **The verdict-generator "significant precision gain" rule conflates two different tests.** `_check_set` (`run_system_complexity_report.py:798-806`) and `build_verdict` (`run_complexity_report.py:150-164`) define "significant" as a *positive precision gap* AND *McNemar p < 0.05*. McNemar tests paired error counts, not precision — its p-value cannot establish that a precision gap is significant. A precision gain could be significant by bootstrap CI while McNemar is non-significant, or vice versa. The same rule is restated in `statistical_report.md:17`, `methodology.md:134-136`, `final_comparative_report.md` Q1. **No current generated verdict asserts a significant precision gain** (RoBERTa is below SVC by 1.30 pts; DistilBERT is +2.00 pts vs RoBERTa but p=0.0754), so no live claim is false — but the rule itself is wrong and must be replaced by the correct separation before Phase 5. | Code + reports (see left) |
| S-2 | **The correct rule exists but coexists unreconciled with S-1.** `paired_stats_vs_tfidf_lr.md:5` and `statistical_comparison_expanded.md:3` state the correct separation ("McNemar p < 0.05 for error counts; bootstrap 95% CI excluding 0 for a metric difference"; "McNemar is NOT a precision test" repeated in every pair block). The OOD expanded report itself never uses McNemar as a precision test. Two rules, one repo, no reconciliation note. | Reports (see left) |
| S-3 | **Holm correction is defined in exactly one place and applied inconsistently.** Defined and applied only in `compute_ood_stats_expanded.py:73-89` + `statistical_comparison_expanded.md` + `ood_stats_expanded.json` (within-set = 6 model pairs per set; global = all 36 pairs × sets as sensitivity check; global adj. p=0.323 for raw 0.0359 verified in JSON as 0.322988…). **Not applied at all** in `statistical_report.md` (no Holm mention), `paired_stats_vs_tfidf_lr.md`/`.json` (DistilBERT, 5 comparisons — zero Holm mentions), the text ladder (`RESULTS.md:46`, 7 comparisons, no family), or the verdict generators (raw p<0.05 only). **Partially applied** in the expanded per-pair blocks (only within-set Holm shown; global Holm lives only in the JSON despite the header promising it "as a sensitivity check"). `compute_ood_stats.py` uses local mirror formulas and has **no Holm**; `compute_task2_completeness.py:357-386` uses raw `mcnemar_test` only, no Holm. | Scripts + reports (see left) |
| S-4 | **Ambiguous "significant" labels.** (a) `statistical_report.md:40`: "Significant at 0.05 — BiLSTM makes fewer errors" (raw p=0.0359) with no Holm qualifier, while the same p is "borderline and not a firm finding" under global Holm in RESULTS.md:93, `final_comparative_report.md:70`, `methodology.md:122-123`. (b) RESULTS.md:93 and `final_comparative_report.md:91-93`: SVC vs BiLSTM "significantly fewer errors" (p=0.0107) in the same breath as "(within-set Holm 0.0214; global Holm 0.107, not significant)" — the word "significantly" is left ambiguous about which correction governs. (c) RESULTS.md:178 and `paired_stats_vs_tfidf_lr.md:61,74-75`: "DistilBERT makes significantly more paired errors (p=0.0310)" with no family defined; the claim is probably robust (under a hypothetical 5-pair Holm this p would survive, multiplier 1), but the correction was never applied or stated. (d) RESULTS.md:46: CNN p=0.0006, BiLSTM p=0.0002, bigger BiLSTM p=0.0009 "significantly better" — direction and p-values verified against `baseline_results.json`, but no Holm family is defined for the 7-comparison text ladder. Numerically all survive any correction; procedurally unadjusted. | Reports (see left) |
| S-5 | **No "significant" without p-value/CI found** in RESULTS.md or `experiments/modern_phishing_ood/reports/*.md` — every "significant" carries a p-value and/or CI. Two soft spots, not violations: `final_comparative_report.md:208` "a **significant gain** (positive gaps on every metric with paired CIs excluding 0 and McNemar p≈0)" — "p≈0" is approximate and the set ("synthetic track") is unnamed; verified only for Frontiers LLM, RoBERTa vs BiLSTM. `statistical_comparison_expanded.md` per-pair lines print raw p as "0.0000" (4-dp rounding); exact values exist only in `ood_stats_expanded.json` (e.g. 1.1e-69). | Reports (see left) |
| S-6 | **Cluster/campaign dependence is unaddressed.** No cluster-aware bootstrap anywhere, although duplicate groups and campaigns create dependencies (see DATASET_PROVENANCE.md §5). The brief's Phase 5 requires it; it does not exist yet. | Grep; `compute_ood_stats_expanded.py` |

### 8.4 Reproducibility problems (summary)

- **R-remote** (§1): local HEAD, remote branch tip, and main are three different trees; local
  HEAD is not an ancestor of either remote tip.
- **R-checkpoints:** no `.pt` in the repo; checkpoints only in private Kaggle datasets
  (existence/contents not verifiable from this checkout).
- **R-tuning:** RoBERTa and DistilBERT tuning result files absent from the repo (B-4).
- **R-defaults:** runner defaults differ from tuned configs (M-9).
- **R-deps:** unpinned minimums, no lockfile/container; Python version actively inconsistent
  (sanity test asserts 3.10; venv 3.12; Kaggle 3.13.18).
- **R-commands:** no one-command-per-experiment mapping (M-11).
- **R-notebooks:** root notebooks have 0 stored outputs (stale/cleaned); Kaggle/Colab runner
  notebooks have 0 outputs and were never executed in-repo.
- **R-docs:** no root `METHODOLOGY.md`, `EXPERIMENT_PROTOCOL.md`, or `REPRODUCIBILITY.md`
  (only `experiments/modern_phishing_ood/reports/methodology.md` for the OOD experiment).
- **R-evidence:** no saved local full-suite pytest log for the claimed 309/7; the 322/7 count
  is unsubstantiated; the only saved local log (`.impl_logs/full_suite_6b5.log`, 2026-11-19)
  shows 245 passed / 2 failed.
- **R-stale:** `results/summary.json` stale; README test count stale (B-8).

## 9. What contradicts previously reported results

| # | Previously reported | Audit finding | Impact |
|---|---|---|---|
| C-1 | TF-IDF+SVC F1 0.9856 / R 0.9892 / ROC-AUC 0.9993 (RESULTS.md §6) | File values: F1 0.9854 / R 0.9889 / ROC-AUC 0.9992 (`results/baselines/baseline_results.json`). The RESULTS.md values match neither the repo nor the v8 staging copy; presumed source is Kaggle results dataset v7, not present locally. | ≤0.0003; no conclusion changes. **Correct the 4-dp values to the file values or cite v7.** |
| C-2 | TF-IDF+LR P 0.9702 / R 0.9834 / F1 0.9767 (RESULTS.md §6) | File values: P 0.9701 / R 0.9831 / F1 0.9766. Same untraceable source as C-1. RESULTS.md is internally inconsistent here: its quoted `verdict_vs_tfidf_lr` uses LR 0.9701, matching the file. | ≤0.0003; no conclusion changes. Same correction as C-1. |
| C-3 | Local pytest "322 passed / 7 failed" (brief; `results/distilbert/PLAN.md:46`) | Only source is PLAN.md:46 ("coordinator's count"). Contradicts 309/7 reported the same day in RESULTS.md/README/decision.md, and cannot be reconciled with the 321 test functions on disk (322+7=329 collected). No log supports 322. **Treat 322 as unsubstantiated; do not cite it.** | Count only; no result changes. |
| C-4 | "122 eval-set .eml files" | Exactly 120 `.eml` on disk; 122 is the total file count including `manifest.json` + `labels.csv`. | Count only. |
| C-5 | "10 binary files missing locally" (remote branch tip has files local lacks) | **False as stated.** All 10 are present locally and byte-identical. The files actually missing from remote/main are 4 other PNGs + 9 OOD plots that exist only locally. | Repo-state record only. |
| C-6 | RoBERTa tuned config batch 8 / lr 1e-5 / epochs 3 | lr/epochs verified in `results/metrics.json`; **batch 8 unverifiable** — no tuning file in the repo. | Reproducibility: a fresh rerun cannot re-derive batch 8 from the repo. |
| C-7 | "α=0.5 best on both" (comprehensiveness and sufficiency) | α=0.5 is best on sufficiency and best *balance*; α=0.75 has higher comprehensiveness (0.14239 vs 0.12963). Wording is imprecise, not wrong in substance. | Wording only. |
| C-8 | `system_complexity_report.json` multimodal S1 `n: 120` | Metrics (0.9412/1.0/0.9697) are the n=96 rerun values; the `n` field is wrong. | Metadata only; metrics correct. |
| C-9 | Local pytest "309 passed / 7 failed" (RESULTS.md:195, README, decision.md) | Stated consistently in three docs, but **no saved local full-suite log** for a 309/7 run was found. Only saved local log shows 245/2 (older, 2026-11-19). Status: claimed, not evidenced. | Run the suite and save the log before citing. |
| C-10 | Canonical leakage 288/3,727 (7.7%) | **UNVERIFIED in-repo.** No script, JSON, or log in this checkout computes it; `leakage_audit.md` and `logs/inspection.md §9.2` state it is "brief-supplied and NOT verified in this repo". The 3,727 test size belongs to the *paper protocol* (val 2,982 / test 3,727), distinct from the clean protocol. Do not cite as established without its external source (Phase 3 replication log / Kaggle results dataset v7). | **High.** This is a headline number in the IEEE report (Fig. 1, §II) that cannot be traced to a repo file. |

## 10. Reusable components (verified as-is)

- **`src/phishing_xai/lita.py`, `faithfulness.py`, `config.py`, `data.py`, `url_risk.py`,
  `extract.py`, `multimodal.py`** — clean, well-tested, deterministic-seeded; the LITA formula
  and faithfulness metrics are verified correct as written.
- **Statistics primitives** — `baselines.py::mcnemar_test` (`:364`), `bootstrap_precision_ci`
  (`:433`), `measure_latency` (`:478`) are correct; only their *labelling/call sites* (B-1, B-2)
  are wrong.
- **Verdict generators** — `run_complexity_report.py::build_verdict` and
  `run_system_complexity_report.py::_check_set`/`build_system_verdict`/
  `build_best_baseline_verdict` implement the fixed rule correctly and are covered by
  `test_rerun_verdicts.py` / `test_system_complexity_report.py`. (The rule itself needs
  replacing per S-1; the implementation is faithful to the rule as written.)
- **`scripts/run_latency_explain_time.py`** — the correct latency methodology; the only script
  that switches device properly for all three transformer models.
- **Tuning drivers + canonical splits** — `tune_bilstm.py`, `tune_distilbert.py`, `tune.py`,
  `make_splits.py` + `results/splits.json` are reproducible; `run_train.py::resolve_splits`
  correctly prefers the canonical manifest.
- **Test suite structure** — 321 tests, mostly tiny-fixture/CPU-only, with explicit regression
  tests for the alpha fix, the verdict fix, and the DistilBERT kernel bugs; the strongest
  reproducibility asset in the repo.
- **Reporting hygiene** — the `NOT RUN YET` convention (no fabricated numbers) is applied
  consistently across `report.py`, the baseline/complexity scripts, and the latency script.
- **OOD evaluation machinery** — `experiments/modern_phishing_ood/` scripts, reports, and the
  30 per-set prediction CSVs + metrics JSONs; the 270-cell table recomputation is clean.
- **Security hygiene at HEAD** — credential handling is env-based (`generate_emails.py:9`
  `os.getenv("GEMINI_API_KEY")`; working-tree `zenodo_frontiers/code/config.py` env-based, no
  key value present; `.env.example` placeholders only). The leaked Azure key persists **only**
  in local git history at commit `8a78ed9` (84-char literal fallback at line 21, replaced by a
  placeholder-looking literal in `c86af02`, file deleted from tracking in `46785e9`). History
  rewrite was declined by the owner; she revokes the key herself. Do not reintroduce the value;
  never print it.

## 11. VERIFIED / UNVERIFIED / MISSING

### VERIFIED (material claims traced to files)
Splits arithmetic (18,650 → 17,513; 11,215/2,803/3,495); augmentation +2,863; RoBERTa
P/R/F1; DistilBERT 3-seed means; BiLSTM and CNN text metrics; faithfulness values (RoBERTa,
BiLSTM, DistilBERT); α=0.5 best-balance; agreement correction (Jaccard 0.1004, Spearman
−0.4974); OOD 270-cell table (0 mismatches, independently recomputed); PhishNChips primary
numbers; DistilBERT ROC-AUC 0.8222 / ECE 0.491; threshold-transfer labelling; in-dist ECE
LR/SVC/DistilBERT; RoBERTa/BiLSTM in-dist ECE NOT RUN (nulls in `calibration.json`); all
latency and explanation-time numbers; multimodal metrics (RoBERTa/BiLSTM/DistilBERT) and
McNemar p=0.625; multimodal eval-set counts (120 .eml, 60/60, 24/96); PhishNChips design and
shared-legit reuse (5 of 6 sets); BEC synthetic design; Frontiers human/LLM counts;
PhishFuzzer n=205; `.gitignore` coverage; working-tree key file sanitised;
`generate_emails.py` env-based; Kaggle pytest 315/1; retracted "≥99.5%" line absent from tree,
HEAD, and all history; LITA alpha fix in code; verdict-generator fix in code; seeds mostly
fixed at 42/[42,1,7].

### UNVERIFIED (claimed but not traceable in this checkout)
- TF-IDF+SVC F1 0.9856 / R 0.9892 / ROC-AUC 0.9993 (file: 0.9854/0.9889/0.9992) — C-1.
- TF-IDF+LR P 0.9702 / R 0.9834 / F1 0.9767 (file: 0.9701/0.9831/0.9766) — C-2.
- Canonical leakage 288/3,727 (7.7%) — C-10.
- RoBERTa tuned batch size 8 — C-6.
- RoBERTa tuning best val F1 0.9807 (RESULTS.md §3) — no RoBERTa tuning file in the repo
  (exists only in v8 staging, not opened in this audit).
- RoBERTa checkpoint "124,647,170 params, 201 tensors" (RESULTS.md §4) — no checkpoint exists
  locally to verify against.
- Local pytest 322/7 — C-3. Local pytest 309/7 — C-9 (claimed, no log).
- Leakage-audit table (`reports/leakage_audit.md`) — **CORRECTED 2026-12-02: VERIFIED.** The underlying JSONs exist in this checkout at `experiments/modern_phishing_ood/results/leakage_audit_local.json` (tracked in git); the audit's "absent" referred only to the repo-root `results/leakage_audit*.json` paths, which do not exist. The table spot-checks exactly against the JSON. See `LEAKAGE_RECONCILIATION.md` §5.
- "Synthetic track … positive gaps on every metric" (`final_comparative_report.md:208`) —
  verified only for Frontiers LLM, RoBERTa vs BiLSTM.
- Private Kaggle checkpoint datasets (`phishing-xai-checkpoint`,
  `phishing-xai-distilbert-checkpoint`) — named only in README.md; contents not checkable
  from this repo.
- The 25 remote-only OOD dataset files on local disk — not hash-compared against the remote
  copies (gitignored; out of scope).

### MISSING (required by the brief, does not exist)
- No model checkpoint of any kind in the repo; no RoBERTa/BiLSTM in-dist test predictions.
- No RoBERTa/DistilBERT tuning result files in the repo.
- No group-aware/source-aware training splits; no leave-one-source-out; no generator-shift
  split; no temporal split.
- No explanation-stability evaluation; no parameter/label randomisation sanity checks.
- No uncertainty estimation or selective prediction (only ECE calibration).
- No cluster-aware bootstrap.
- No one-command-per-experiment mapping; no pinned dependencies/lockfile/container.
- No root `METHODOLOGY.md`, `EXPERIMENT_PROTOCOL.md`, `REPRODUCIBILITY.md`, `LICENSE`,
  or root `LICENSES.md`.
- No saved local full-suite pytest log for the claimed counts.
- Multimodal McNemar DistilBERT vs RoBERTa not computed (protocol mismatch: floors 0.80 vs
  0.85; no stored per-email RoBERTa predictions from the rerun).
- Faithfulness on 3/100 emails failed (CUDA OOM) — not re-run.
- CNN beyond 1 seed not run; bigger BiLSTM beyond 1 seed not run; full-pipeline (OCR/PDF/QR)
  per-email latency not run; TF-IDF GPU latency not computable (sklearn CPU-only).

## 12. Audit limitations

- This audit inspected the local checkout only (plus `git ls-remote` and locally fetched
  objects for remote tips). No GitHub API/web-UI check was performed, so GitHub-side PR merge
  states are as reported by local git history.
- The Kaggle results datasets (v7 published, v8 staged at
  `~/workspace/kaggle_uploads/results_v8/`, 139 MB) were used only to confirm the SVC/LR
  aggregates match the repo (they do); their full contents were not audited.
- The paper PDF/text is not in the repo, so the LITA Eq. 2 check is against the repo's own
  record and the legacy notebook, not the published paper.
- The IEEE report (`~/workspace/your_files/Phishing_XAI_IEEE_Report.pdf`, 13 pp., on GitHub
  main) and the ANS literature review are documentation outputs, not code; their contents
  were not re-verified in this audit. Note: the IEEE report's Fig. 1 and §II cite the
  288/3,727 leakage figure, which this audit marks UNVERIFIED in-repo (C-10).
- Counts of verified vs unverified claims in this document: **VERIFIED 40+ material claims**
  (see §11); **UNVERIFIED 11 items**; **MISSING 12 items**; **CONTRADICTED 5 items** (C-1, C-2,
  C-3, C-4, C-5). The two most consequential findings are C-10 (leakage figure untraceable)
  and B-1/B-2 (live latency-labelling bugs), followed by S-1/S-3 (statistical rule defects).
