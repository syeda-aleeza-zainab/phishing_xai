# CORRECTION_LOG.md — Phase 0 Follow-up, Worker B (Tasks 2 and 3)

**Date:** 2 December 2026
**Worker:** B — Numerical Corrections and Leakage Investigation
**Repo:** `phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`
**Scope rule:** documentation only. No raw experiment output (JSON/CSV/NPY/log/`.pt`/dataset
file) was modified, no file was deleted, nothing was committed or pushed, no training was
run, Phase 1 was not started. Edits were made only to the living markdown files listed in
§1. `RESEARCH_AUDIT.md` and `IMPLEMENTATION_PLAN.md` were NOT edited (see §7 for changes
the coordinator should consider there).

**Evidence convention:** every corrected number was recomputed from its evidence file, not
copied from the audit. Recomputation method is stated per item.

---

## 1. Files modified by this worker

| File | What changed |
|---|---|
| `results/RESULTS.md` | SVC/LR values corrected (§6, two places); RoBERTa batch-8 source qualification added (§3); split-manifest zero-leakage caveat added (§2); local pytest count reworded to UNVERIFIED (§11.7) |
| `README.md` | SVC F1 corrected; both local pytest-count claims reworded to UNVERIFIED; paper-protocol leakage figure marked UNVERIFIED (leakage note) |
| `decision.md` | SVC/LR values corrected in four places (§Stage A, §Stage D, §Stage D recap, §DistilBERT round); both 309/7 claims reworded to UNVERIFIED |
| `docs/PROJECT_LOG.md` | SVC/LR values corrected (Kaggle execution round row); near-dup "0% leakage" row qualified to the first-200-char-hash definition |
| `docs/MULTIMODAL_NOTE.md` | Batch-8 claim qualified with its (out-of-repo) source |
| `results/distilbert/PLAN.md` | 322/7 claim reworded to UNVERIFIED |
| `EXPERIMENT_INVENTORY.md` | O-7 leakage-audit row corrected (JSONs exist — see §6); rows C and E annotated; §8 UNVERIFIED list updated |
| `DATASET_PROVENANCE.md` | §5 item 5 corrected (leakage-audit JSONs exist); §8 UNVERIFIED list updated |

Files created by this worker: this file and `LEAKAGE_RECONCILIATION.md` (same directory).

**Not modified by this worker (working-tree state at finish):** `git status` also shows
modifications to `samples/multimodal/sample4_text_pdf_invoice.eml`,
`sample5_scanned_pdf.eml`, `sample6_clean_benign.eml`, and untracked files
`TREE_RECONCILIATION.md` and `results/reproducibility_baseline_pytest.log`. Those are
**not mine** — they appeared while parallel workers were running in the same checkout
(the Task 5 pytest run was in progress). I did not touch them and did not rely on them.

---

## 2. TF-IDF+SVC and TF-IDF+LR — recomputation and corrections

**Evidence:** `results/baselines/baseline_results.json`, models `tfidf_svm` and `tfidf_lr`,
3 seeds each. I recomputed the arithmetic means from the per-seed entries and compared
them with the stored `aggregate` means; they agree exactly.

| Model | Metric | Per-seed values | Recomputed mean | 4-dp |
|---|---|---|---|---|
| TF-IDF+SVC | precision | 0.981941, 0.982720, 0.981259 (seeds 42, 1, 7) | 0.981973 | **0.9820** (unchanged) |
| TF-IDF+SVC | recall | 0.987141, 0.989410, 0.990166 | 0.988906 | **0.9889** (was 0.9892) |
| TF-IDF+SVC | F1 | 0.984534, 0.986054, 0.985693 | 0.985427 | **0.9854** (was 0.9856) |
| TF-IDF+SVC | ROC-AUC | 0.999260, 0.999283, 0.999190 | 0.999244 | **0.9992** (was 0.9993) |
| TF-IDF+SVC | accuracy | 0.988269, 0.989413, 0.989127 | 0.988937 | **0.9889** (was 0.9890) |
| TF-IDF+SVC | PR-AUC | 0.998696, 0.998759, 0.998577 | 0.998677 | **0.9987** (unchanged) |
| TF-IDF+LR | precision | 0.970194, 0.969494, 0.970743 (seeds 1, 7, 42) | 0.970143 | **0.9701** (was 0.9702) |
| TF-IDF+LR | recall | 0.984871, 0.985628, 0.978820 | 0.983106 | **0.9831** (was 0.9834) |
| TF-IDF+LR | F1 | 0.977477, 0.977494, 0.974765 | 0.976579 | **0.9766** (was 0.9767) |
| TF-IDF+LR | ROC-AUC | 0.998033, 0.998091, 0.998148 | 0.998091 | **0.9981** (unchanged) |
| TF-IDF+LR | accuracy | 0.982833, 0.982833, 0.980830 | 0.982165 | **0.9822** (was 0.9823) |
| TF-IDF+LR | PR-AUC | 0.995926, 0.996365, 0.996467 | 0.996253 | **0.9963** (unchanged) |

Also verified while recomputing (unchanged, correct as written): SVC FPR 0.0110
(mean 0.011045), LR FPR 0.0184 (mean 0.018408). No conclusion changes: the largest
correction is 0.0003; the deployment pick (DistilBERT by the ladder rule) is unaffected.

### 2.1 Individual corrections applied (32 values)

| # | File / location | Old | New |
|---|---|---|---|
| 1–6 | `results/RESULTS.md:46` (§6 ladder) | SVC R 0.9892, F1 0.9856, AUC 0.9993; LR P 0.9702, R 0.9834, F1 0.9767 | SVC R 0.9889, F1 0.9854, AUC 0.9992; LR P 0.9701, R 0.9831, F1 0.9766 |
| 7–8 | `results/RESULTS.md:48` (§6 generalised assessment) | SVC F1 0.9856, ROC-AUC 0.9993 | SVC F1 0.9854, ROC-AUC 0.9992 |
| 9 | `README.md:14` (Kaggle run results bullet) | SVC F1 0.9856 | SVC F1 0.9854 |
| 10–16 | `decision.md:255–256` (Stage A summary) | LR P 0.9702, R 0.9834, F1 0.9767, acc 0.9823; SVC R 0.9892, F1 0.9856, acc 0.9890 | LR P 0.9701, R 0.9831, F1 0.9766, acc 0.9822; SVC R 0.9889, F1 0.9854, acc 0.9889 |
| 17–21 | `decision.md:360–361` (Stage D ladder) | SVC R 0.9892, F1 0.9856; LR P 0.9702, R 0.9834, F1 0.9767 | SVC R 0.9889, F1 0.9854; LR P 0.9701, R 0.9831, F1 0.9766 (AUC 0.9992 / 0.9981 were already correct here) |
| 22–27 | `decision.md:416` (Stage D recap) | SVC R 0.9892, F1 0.9856, AUC 0.9993; LR P 0.9702, R 0.9834, F1 0.9767 | SVC R 0.9889, F1 0.9854, AUC 0.9992; LR P 0.9701, R 0.9831, F1 0.9766 |
| 28–29 | `decision.md:580` (DistilBERT round, generalised picture) | SVC F1 0.9856, ROC-AUC 0.9993 | SVC F1 0.9854, ROC-AUC 0.9992 |
| 30–32 | `docs/PROJECT_LOG.md:272` (Kaggle execution round row) | SVC F1 0.9856; LR 0.9702 / 0.9767 | SVC F1 0.9854; LR 0.9701 / 0.9766 |

### 2.2 Occurrences checked and found already correct (no change)

- `results/system_complexity_report.md:38,42,52,53,59,61` — already carries the file
  values (SVC 0.9820/0.9889/0.9854/0.9992; LR 0.9701/0.9831/0.9766/0.9981). No edit.
- `results/RESULTS.md:33`, `decision.md:234–235`, `docs/PROJECT_LOG.md:272`,
  `docs/MULTIMODAL_NOTE.md:125` — "val F1 0.9834" / "best_val_f1 0.9834" is **RoBERTa's**
  best validation F1, verified in `results/metrics.json`
  (`best_val_f1: 0.9834`, `history.val_f1: [0.9716, 0.9818, 0.9834]`). It is a different
  number from the LR recall and is correct; left unchanged.
- `README_SUBMISSION.md:19` — "0.9993" in the Phase 4 row is that run's ROC-AUC
  (paper hyperparameters, batch 32; acc 98.57%, F1 0.9804), not the SVC ROC-AUC.
  Left unchanged; file is outside the editable set in any case.
- `experiments/modern_phishing_ood/reports/statistical_report.md:109` — "0.9834" is the
  upper bound of a BiLSTM precision CI on the BEC set, not an LR value. Left unchanged.
- OOD-table "0.9823" values (`results/RESULTS.md:113`,
  `experiments/modern_phishing_ood/reports/ood_table_full.md:26`,
  `results/system_complexity_report.md:106`) are the Frontiers-human ROC-AUC for
  TF-IDF+LR, verified against the per-set metrics JSONs by the audit. Not the text-test
  LR accuracy; left unchanged.

### 2.3 Occurrences deliberately left unchanged (outside the editable set)

- `experiments/modern_phishing_ood/logs/inspection.md:418–419` — table still carries the
  old values (SVC 0.9892/0.9856/0.9993; LR 0.9702/0.9834/0.9767). This is a generated
  inspection log under `experiments/`, which is outside the editable file list for this
  task. Coordinator to decide whether to correct or annotate it.
- `RESEARCH_AUDIT.md` (§5 table, §9 C-1/C-2, §11) and `IMPLEMENTATION_PLAN.md:32` quote
  the old values as the *record of what was wrong* — that is their function; not edited
  per the task constraints. `EXPERIMENT_INVENTORY.md:114–115` likewise quotes them in its
  UNVERIFIED summary, now annotated "corrected 2026-12-02 in the living docs".

---

## 3. Multimodal eval-set size — verified, no correction needed in the living docs

**Evidence:** counted directly — `ls data/multimodal_eval/*.eml | wc -l` = **120**;
total files in the directory = 122 (120 `.eml` + `labels.csv` + `manifest.json`).

No living doc asserts "122 .eml files": `results/RESULTS.md:51`, `README.md:117,134`,
and `docs/MULTIMODAL_NOTE.md:20,32` all already say 120 emails / 120 `.eml`. The only
"122" hits in the living docs are the digit substring inside "0.0122" (DistilBERT recall
SD) and the correct total-file-count uses in the audit docs
(`DATASET_PROVENANCE.md:63`, `RESEARCH_AUDIT.md:34–35`, `IMPLEMENTATION_PLAN.md:52` —
"122 eval-set files (120 `.eml` + `labels.csv` + `manifest.json`)", which states the
distinction correctly). **Zero changes made for this item; the distinction (120 `.eml` +
manifest + labels = 122 files total) is recorded here for the coordinator.**

---

## 4. Local pytest counts — reworded to UNVERIFIED, then corrected from the Task 5 run (filled 2026-12-02)

**Finding:** neither local count has a saved log. The only saved local full-suite log is
`.impl_logs/full_suite_6b5.log` (2026-11-19), which shows **245 passed / 2 failed** — an
earlier, smaller run. The 309/7 count appears in three places with no log; the 322/7 count
appears only in `results/distilbert/PLAN.md:46` ("coordinator's count") and contradicts
both 309/7 and the 321 `def test_` functions on disk (322+7=329 collected). The Kaggle
count **315 passed / 1 failed (316 collected)** is verified from
`experiments/modern_phishing_ood/logs/kaggle_pytest_report.md` and was left untouched
everywhere it appears.

**Update (coordinator, 2026-12-02):** `results/REPRODUCIBILITY_BASELINE.md` now exists (created by Task 5) and the saved log `results/reproducibility_baseline_pytest.log` is complete (13,230 bytes; the 285-byte file seen during this task was a progress tail of the run in progress). The Task 5 run is recorded in §4.2 below, and the six reworded claims above were updated to cite it.

### 4.1 Rewordings applied (6 claims)

| # | File / location | Old wording (asserted as fact) | New wording |
|---|---|---|---|
| 1 | `README.md:16` (Test Suite bullet) | "Local run 2026-11-20: 309 passed / 7 failed (2 environment failures + 5 OCR/QR failures…)" | Count labelled **UNVERIFIED — no saved local log supports it — pending the Task 5 rerun**, to be recorded in `results/REPRODUCIBILITY_BASELINE.md` (to be created by Task 5; does not exist yet). Kaggle 315/1 kept. |
| 2 | `README.md:144` (Test failures section) | "Local run 2026-11-20: 309 passed / 7 failed — …" | "the previously reported count of 309 passed / 7 failed is **UNVERIFIED … pending the Task 5 rerun**"; the reported failure modes (sanity test, `transformers_interpret` missing, 5 OCR/QR tests) are kept as *reported* failure modes, not as a verified count. |
| 3 | `results/RESULTS.md:195` (§11.7) | "Local run the same day: 309 passed / 7 failed (same sanity failure, …)" | Count labelled **UNVERIFIED**, pending the Task 5 rerun, to be recorded in `results/REPRODUCIBILITY_BASELINE.md`; the only saved local log (245/2) is cited. Kaggle 315/1 kept. |
| 4 | `decision.md:576` (Corrections + OOD-baselines round) | "Full suite run 2026-11-20 (twice, same result): 309 passed, 7 failed — all 7 are environment failures…" | Reported count labelled **UNVERIFIED, no saved log supports that count, pending the Task 5 rerun**; failure-mode description kept as reported. |
| 5 | `decision.md:578` (OOD-completeness round) | "Local run the same day: 309 passed / 7 failed (2 env + 5 test_extract OCR/QR…)" | Same UNVERIFIED rewording; the trailing "covered by the local 309/7 run above" cross-reference was left as a historical pointer and is now qualified by the UNVERIFIED marking in the same sentence. |
| 6 | `results/distilbert/PLAN.md:46` | "322 passed / 7 failed, all 7 pre-existing env-only failures (incl. …)" | "322 passed / 7 failed — **UNVERIFIED: no saved local full-suite log supports this count (it also contradicts the 321 test functions on disk, 322+7=329 collected), pending the Task 5 rerun**; do not cite any local pass/fail count until the Task 5 run is recorded in `results/REPRODUCIBILITY_BASELINE.md`." |

### 4.2 Corrected local pytest count — filled from Task 5 run (coordinator, 2026-12-02)

**Logged baseline run, 2026-12-02, 13:39:52–13:44:45Z:** **326 passed / 7 failed, 0 skipped, 0 errored, 333 collected**, in 288.21 s. Command (from repo root): `.venv/bin/python -m pytest tests/ -q`. Environment: Python 3.12.3, pytest 9.2.0, torch 2.15.0+cpu, transformers 5.23.0, scikit-learn 1.9.1, CPU-only (`torch.cuda.is_available()` False, no `nvidia-smi`). All 7 failures are environment mismatches: `tests/test_sanity.py::test_environment_sanity` (asserts Python 3.10, env is 3.12); `tests/test_explain_and_resumability.py::test_captum_vs_transformers_interpret_tiny_model` (`transformers_interpret` not installed); 5× `tests/test_extract.py` OCR/QR tests (no tesseract binary, no libzbar). No GPU-dependent tests exist in the suite. Full details: `results/REPRODUCIBILITY_BASELINE.md`; complete raw log: `results/reproducibility_baseline_pytest.log` (13,230 bytes). The six reworded claims in §4.1 were updated to cite this run. The 309/7 and 322/7 figures remain unsubstantiated; the 245/2 log was an earlier, smaller run.

### 4.3 Pytest occurrences deliberately left unchanged

- `experiments/modern_phishing_ood/logs/kaggle_pytest_report.md:55` — "Local baseline was
  309 passed / 7 failed (2 env + 5 OCR/QR)." Outside the editable file list (a log under
  `experiments/`); coordinator to decide.
- `EXPERIMENT_INVENTORY.md:70` (T-1 row) — already states both counts are UNVERIFIED with
  the reasons; no change needed. Note: its text says 309/7 appears in "RESULTS.md:195,
  README, decision.md" — verified true (RESULTS.md:195, README.md:16/144,
  decision.md:576/578); decision.md has no *standalone* 309/7 line outside those two
  round summaries.
- The Kaggle 315/1 count is verified and was not altered anywhere.

**Coordinator decision (2026-12-02) on the two stale locations:** `experiments/modern_phishing_ood/logs/kaggle_pytest_report.md:55` and `experiments/modern_phishing_ood/logs/inspection.md:418-419` still carry the old SVC/LR values and the 309/7 count. They are left intentionally unedited: both are historical records of past runs (a log and an inspection note), not living documentation, and editing them would falsify the record of what was reported at the time. They are noted here so a reader is not misled; the corrected values live in §1–§2 above and in the living docs.

---

## 5. RoBERTa tuned batch size 8 — RECOVERED, not UNVERIFIED

**Verdict: the claim is TRUE, but its evidence file is not in the repo.**

Search performed (2 Dec 2026):
- `results/tuning/` does not exist; no `results/stage_b/`; no `results/tuning/best_params.json`.
- `results/metrics.json` records lr 1e-5, epochs 3, best epoch 3, best val F1 0.9834 — and
  contains no `batch` key at all.
- `scripts/run_train.py:25–28` defaults are epochs 5 / batch 32 / lr 2e-5; `TrainConfig`
  (`src/phishing_xai/config.py:32`) defaults batch 32 / lr 2e-5 / epochs 5. Code defaults
  would not reproduce batch 8.
- The legacy tuning notebooks (`RANDOM_SEARCH_HYPERPARAMETER_TUNING_(RoBERTa).ipynb`,
  root and `notebooks/legacy/`) contain only the search space
  (`train_batch_size: [8, 16, 32]`) and the best-params printing code; their stored
  outputs contain no "best" line, so they do not evidence which value won.
- **Recovered:** `stage_b/tuning/results.json` exists in TWO out-of-repo local copies:
  `~/workspace/kaggle_uploads/results_v8/results/stage_b/tuning/results.json` and
  `~/workspace/kaggle_downloads/results_ds/results/stage_b/tuning/results.json`
  (identical content). `optimal_parameters`: `train_batch_size 8, learning_rate 1e-05,
  epochs 3`; `best_f1_score: 0.9807`; 10 iterations; iteration 8 is the winner
  (batch 8 / lr 1e-5 / epochs 3, val F1 0.9807, val P 0.9722, val R 0.9893). The same
  file also corroborates the other §3 details (max_length 256, subsample_train 4000;
  iteration 3 vs iteration 6 at 16/1e-5/3 scoring 0.9796 vs 0.9661).

Because the file was recovered locally, the claim was **not** marked UNVERIFIED. Instead
its source was qualified in the living docs, so the in-repo gap stays visible:

| File / location | Change |
|---|---|
| `results/RESULTS.md:30` (§3) | Added: batch 8 re-verified 2026-12-02 against the out-of-repo v8 staging copy (iteration 8, val P 0.9722); the tuning file is NOT in this repo and `results/metrics.json` records no batch size, so batch 8 is not re-derivable from the repo alone. |
| `docs/MULTIMODAL_NOTE.md:95` | Added parenthetical with the same source qualification. |
| `EXPERIMENT_INVENTORY.md:21` (row C) | "batch 8 UNVERIFIED" replaced with the recovery note and the in-repo caveat. |
| `decision.md:235,570` | Left unchanged: both cite `stage_b/tuning/results.json` in results dataset v7 as their source, which the recovered file corroborates. Recorded here rather than reworded. |

**Consequence for the coordinator:** the value is right, but reproducibility from the repo
alone is still broken (audit B-4 stands in substance). The fix is to vendor the tuning
file into the repo (e.g. `results/stage_b/tuning/results.json`) or to cite the Kaggle
results dataset v7 as the canonical source — an owner decision, not taken here.

---

## 6. Leakage-audit table — correction to the audit record (not a value change)

While investigating Task 3 I found the audit's statement that the OOD leakage-audit JSONs
are "absent from this checkout" is inaccurate for the path where they actually live:

- `experiments/modern_phishing_ood/results/leakage_audit_local.json` **exists, is tracked
  in git** (`git ls-files` lists it), and `leakage_audit_kernel1.json` /
  `leakage_audit_kernel2.json` exist alongside it.
- What does **not** exist are the repo-root paths cited in
  `experiments/modern_phishing_ood/reports/leakage_audit.md:32`
  (`results/leakage_audit_local.json`, `results/leakage_audit.json`).
- I spot-checked the table against `leakage_audit_local.json`: it matches exactly
  (PhishNChips 0 on every check; PhishFuzzer 1 body-only; Frontiers human 1 exact /
  1 near-dup / 6 MinHash ≥0.9 / 54 MinHash ≥0.5 / 3 shared URLs; Frontiers LLM and BEC 0
  on every check; local train frame 18,634 texts / 17,486 unique hashes).

Corrections applied (audit docs are editable "where directly affected"; `RESEARCH_AUDIT.md`
itself was NOT edited — see §7):
- `DATASET_PROVENANCE.md:145–160` (§5 item 5): heading changed to "exists as a markdown
  table backed by JSONs"; added the correction with the spot-check numbers.
- `DATASET_PROVENANCE.md:214` (§8 UNVERIFIED list): removed "leakage-audit table (JSONs
  absent)" and added the correction note.
- `EXPERIMENT_INVENTORY.md:48` (O-7 row): status changed from "EXECUTED, UNVERIFIED
  (underlying JSONs … absent)" to "EXECUTED, VERIFIED" with the path explanation.
- `EXPERIMENT_INVENTORY.md:114–120` (§8 UNVERIFIED list): same correction note.
- `EXPERIMENT_INVENTORY.md:23` (row E): annotated "corrected 2026-12-02 (see
  CORRECTION_LOG.md)".

This does **not** change the 288/3,727 verdict: that figure is a different (paper-protocol)
claim and remains UNVERIFIED — see `LEAKAGE_RECONCILIATION.md`.

---

## 7. Downstream artifacts NOT corrected in this phase (need regeneration + owner approval)

Do not edit these files; they contain the wrong values and the unverified leakage figure
as verified findings. Regenerate them from the corrected living docs with the owner's
approval.

### 7.1 IEEE report — `~/workspace/your_files/Phishing_XAI_IEEE_Report.docx` / `.pdf` (13 pp.)

Verified by reading the PDF text (`pdftotext`, 2 Dec 2026). Wrong/unverified content:

| Location in PDF | Content needing correction |
|---|---|
| Abstract (p. 1) | "the paper's protocol leaks 288 of 3,727 test emails (7.7%) through canonical duplicates" — presented as a finding; figure is UNVERIFIED in-repo. |
| §II / Fig. 1 (pp. ~2–3) | "3,727 test emails, 288 (7.7%) are canonical duplicates of training emails"; Fig. 1 caption: "288 of 3,727 test emails (7.7%) are canonical duplicates of training emails." |
| Results table (p. 6) | TF-IDF+SVC 0.9820 / **0.9892 / 0.9856 / 0.9993**; TF-IDF+LR **0.9702 / 0.9834 / 0.9767** — correct to 0.9889 / 0.9854 / 0.9992 and 0.9701 / 0.9831 / 0.9766. |
| §V / discussion (p. 6) | "TF-IDF with a support vector classifier has the highest F1 (0.9856), accuracy (0.9889) and ROC-AUC (0.9993). TF-IDF with logistic regression reaches precision 0.9702 and F1 0.9767" — correct to 0.9854 / 0.9992 / 0.9701 / 0.9766. |
| §VI (p. 11) | "a leakage audit that finds 7.7% canonical duplication in the paper's protocol" — the 7.7% figure is UNVERIFIED in-repo. (Found in the 2 Dec 2026 finalization; not listed in the original §7.1.) |
| §VII / conclusion | "reported 98.45% under the same protocol, and found 7.7% [leakage]" and "a leakage audit that finds 7.7% canonical [duplicates]" — the 7.7% figure is UNVERIFIED in-repo. |
| §IV reproducibility (p. 6) | "Locally the same suite passes 322 of 329" — correct to **326 of 333** (326 passed / 7 failed, Task 5 baseline, 288.21 s). The Kaggle "315 of 316" in the same sentence is verified correct — leave it. (CORRECTION: an earlier version of this section wrongly stated no pytest-count claim was found in the PDF; corrected 2 Dec 2026 in the finalization.) |
| — | No "122 eval files" claim was found in the PDF. |

### 7.2 Class presentation — `~/workspace/goals/phishing-xai-research-paper-and-linkedin-post/files/phishing-xai-presentation/phishing-xai-presentation.pptx`

Verified by reading the slide XML (2 Dec 2026):

| Slide | Content needing correction |
|---|---|
| 6 ("Four gaps in the base paper") | "288 of 3,727 test emails (7.7%) are canonical duplicates of training emails: the model is scored on mail it has effectively seen." — presented as fact; UNVERIFIED in-repo. |
| 11 (model comparison) | "Other method for comparison (TF-IDF + SVC): highest F1, 0.9856." — correct to 0.9854. |
| 15 (Conclusion) | "with 7.7% leakage measured in the original split" — "measured" is the problem: it was not measured in this repo; UNVERIFIED. |

(Slides 5, 9, 10 matched "288"/"122" only as XML/coordinate substrings, not as claims;
slide 9's pipeline text — 18,650 → 17,513, splits 11,215/2,803/3,495 — is correct.)

### 7.3 Notes for the coordinator (changes NOT made, for synthesis)

- `RESEARCH_AUDIT.md` was not edited per the task constraints, but it now contains two
  statements this work qualifies: (a) §7/§11 "leakage-audit table UNVERIFIED (JSONs
  absent)" — the JSONs exist at `experiments/modern_phishing_ood/results/` (see §6
  above); (b) §9 C-6 / B-4 "batch 8 unverifiable" — the value is now verified against
  the out-of-repo staging copies, though still not in the repo (see §5).
- `IMPLEMENTATION_PLAN.md:32` (item 0.2) lists the SVC/LR corrections as to-do; they are
  now done in the living docs — the plan item can be marked complete in synthesis.
- `IMPLEMENTATION_PLAN.md:34` (item 0.4, leakage figure) and `:167` (item 7.8, IEEE
  report dependency) remain open: the 288/3,727 figure is still UNVERIFIED and the IEEE
  report still cites it (see §7.1).

---

## 8. Claims checked and found already correct (summary)

- Multimodal eval set: 120 `.eml` (60/60, 24 val / 96 test) — counted on disk; all living
  docs already say 120.
- RoBERTa best val F1 0.9834 — verified in `results/metrics.json`; not an LR value.
- SVC/LR FPRs (0.0110 / 0.0184), PR-AUCs (0.9987 / 0.9963), SVC precision 0.9820,
  LR ROC-AUC 0.9981 — all match the recomputed means.
- `results/system_complexity_report.md` ladder table and verdicts — already carry the
  corrected values.
- Kaggle pytest 315 passed / 1 failed (316 collected) — verified from
  `experiments/modern_phishing_ood/logs/kaggle_pytest_report.md`; untouched.
- OOD-vs-training leakage table (`reports/leakage_audit.md`) — spot-checked exactly
  against its JSON; see §6.
- Splits arithmetic (18,650 → 17,513; 11,215/2,803/3,495) — matches `results/splits.json`.

## 9. Totals

- **32** individual SVC/LR numeric values corrected across 8 locations in 4 files.
- **6** pytest-count claims reworded to UNVERIFIED (309/7 ×5, 322/7 ×1), with the
  corrected entry left as **TO BE FILLED FROM TASK 5 RUN** (§4.2).
- **3** leakage qualifications added to the living docs (README leakage note,
  RESULTS.md §2 split caveat, PROJECT_LOG near-dup row).
- **3** batch-8 source qualifications added (RESULTS.md §3, MULTIMODAL_NOTE.md,
  EXPERIMENT_INVENTORY.md row C); value confirmed, not changed.
- **0** raw experiment outputs modified; **0** files deleted; **0** commits/pushes.
- **2** downstream artifacts listed for regeneration with owner approval (§7).

## 10. Final validation findings (Worker E, 2 Dec 2026)

Recorded during the final validation and merge-preview pass. No living-doc values were
changed by this section except where stated; the items below are corrections to the
*record* and open flags for the owner. Full detail: `RECONCILIATION_PREVIEW.md`.

- **Trial merge has 10 conflicts, not 0.** An earlier record said the
  `feature/multimodal-baselines` → `main` merge had 0 conflicts. Both the trial merge
  (`/tmp/phase0_trial_merge`, merge commit `9f493cc`) and an independent re-run by
  Worker E produce the same 10: 5 content conflicts (`README.md`, `decision.md`,
  `docs/MULTIMODAL_NOTE.md`, `docs/PROJECT_LOG.md`, `results/RESULTS.md`) and 5 add/add
  conflicts (`results/distilbert/PLAN.md`, `scripts/run_baselines.py`,
  `scripts/run_distilbert_final.py`, `src/phishing_xai/baselines.py`, `config.py`).
  All 10 resolve with `--theirs` (feature version). Worker E verified line by line
  that the 20 main-side lines this discards are all superseded values/wording (old
  SVC/LR values, the unverified 309/7 count, the missing leakage qualification); no
  correct main-side content is lost.
- **`PHASE0_FINALIZATION.md` §3.2 wording — CORRECTED (imprecise, not a value error).**
  §3.2 says `config.py` contains "no hardcoded `api_key = "..."` literal, in both the
  remote blob and the local working copy". The local working copy (blob `94591e4d`) is
  clean — its `os.getenv("AZURE_API_KEY", ...)` default is the empty string `""`
  (verified by length/emptiness check only, no value read out). The remote blob on main
  (`a8edc773`) is **not** byte-identical: its `os.getenv` default is a 56-character
  placeholder string, and it also carries a hardcoded Windows `PROJECT_ROOT` path.
  That default is a placeholder literal, not a credential — but it is a hardcoded
  literal, so the §3.2 wording is imprecise for the remote blob. `PHASE0_FINALIZATION.md`
  itself was not edited (outside Worker E's file boundary); this entry is the correction.
  The merged tree keeps the local clean version.
- **Remote-only count is 27, not 26, when the IEEE PDF is included.** §3.2's "26"
  counts the re-tracking set only (2 datasets + 4 rejected + 11 code + 9 results) and
  treats the IEEE PDF separately. Files on main absent from local HEAD `6a23709` total
  27: those 26 plus `Phishing_XAI_IEEE_Report.pdf`. No file is missing from the merged
  tree; all 27 are present in the trial merge.
- **CNN latency provenance — FLAG, values kept.** CNN CPU 1.65 / GPU 1.33 ms match the
  seed-42 refit in `results/robustness_rerun/baseline_results.json` exactly, and the
  JSON carries both `latency_cpu_ms` and `latency_gpu_ms` for CNN. But the device
  switch for that timing could not be directly evidenced from repo files (the timing
  came from the robustness-rerun Kaggle kernel, whose invocation is not logged
  in-repo). The values stay as published in RESULTS.md §10 and the regenerated report;
  a device-switch audit is needed if the owner wants certainty. (The in-repo
  `measure_latency` does switch device properly — that does not prove the kernel
  called it that way for CNN.)
- **README.md:16 and results/RESULTS.md:195 still cite the baseline test count
  (326/333) — OPEN, not fixed here.** The final run is 334 passed / 7 failed /
  2 skipped (343 collected, 239.49 s; re-verified by Worker E's own run, 321.03 s, same
  7 failures). The regenerated IEEE report states 334/343; the two living docs still
  say 326/333. Exact replacement text is in `RECONCILIATION_PREVIEW.md` §8; the edit
  needs owner approval (README/RESULTS edits were outside Worker E's boundary, and the
  count itself is not a value error in the report).
- **Owner's "326/333, 7 failed, 2 skipped" does not add up** (326 + 7 + 2 = 335).
  Verified final count is 334/7/2/343. Flagged prominently in `RECONCILIATION_PREVIEW.md` §8.
- **Final test run (Worker E, 2 Dec 2026): 334 passed / 7 failed / 2 skipped,
  343 collected, 321.03 s**, command `.venv/bin/python -m pytest tests/ -q`, CPU-only
  (Python 3.12.3, pytest 9.2.0, torch 2.15.0+cpu, transformers 5.23.0, no CUDA). Same
  7 failures as the finalization log (environment only). `git status` after the run is
  unchanged (10 modified + 12 untracked); `samples/` and `data/` diffs empty.

## 11. Final scientific audit — paper, README, RESULTS and presentation corrected and rebuilt (Worker, 2 Dec 2026)

All seven audit files in `results/paper_audit/` applied (`bootstrap_precision_results.md`,
`leakage_wording.md`, `cleaning_arithmetic.md`, `alpha_ablation_audit.md`,
`cnn_latency_provenance_audit.md`, `deployment_audit.md`, `literature_audit.md`).
No model training, no Git operation, no experiment script re-run. Backups of the
pre-audit artifacts (new dated copies): `~/workspace/phishing_xai_ieee/backup/Phishing_XAI_IEEE_Report_20261202_pre_scientific_audit.docx/.pdf`,
`.../backup/build_report_20261202_pre_scientific_audit.py`,
`.../backup/make_figs_20261202_pre_scientific_audit.py`,
`.../backup/make_figs2_20261202_pre_scientific_audit.py`, and
`~/workspace/goals/phishing-xai-research-paper-and-linkedin-post/files/phishing-xai-presentation/backup/phishing-xai-presentation_20261202_pre_scientific_audit.pptx`.

### 11.1 Bootstrap / McNemar precision claims (Task 1)
- Every McNemar p-value removed from precision sentences and replaced with the
  seed-42 paired bootstrap CIs (10,000 resamples, seed 42): SVC−RoBERTa +1.29 pts
  [+0.44, +2.17], DistilBERT−RoBERTa +1.78 pts [+0.96, +2.64] (both exclude zero,
  significant at seed 42), LR−RoBERTa +0.17 pts [−0.73, +1.07] (not significant),
  BiLSTM +0.12 pts [−0.88, +1.13], CNN +0.42 pts [−0.52, +1.35], SVC−BiLSTM +1.17 pts
  [+0.30, +2.06]. The paper's "none of the three precision leads is significant" is
  REVERSED at seed 42 for SVC and DistilBERT. Every corrected statement carries the
  limit: headline precisions are 3-seed means, RoBERTa was run once, no paired CI on
  the 3-seed-mean difference exists. H3 restated in seed-42 terms (not supported for
  LR; SVC and DistilBERT leads significant at seed 42). Locations: Abstract, §IV-H
  significance rule, §V-B headline paragraph, quoted verdict, Finding 1, §V-E
  multimodal, §VII conclusion validity, §VIII conclusion.
- LR McNemar p: the corrected text uses the seed-42 pairing (p = 0.0771), not the
  seed-1 pairing (p = 0.3491) the paper previously quoted beside seed-42 comparisons.
- Quoted code-generated complexity verdict corrected to the bootstrap reading: the
  1.30-point SVC gap IS significant at seed 42, which strengthens the verdict's
  conclusion (RoBERTa's complexity is not justified by a precision gain) while
  invalidating its McNemar-based justification; no McNemar p-value sits next to a
  precision gap anywhere in the paper now. Same correction applied to the matching
  quoted verdict in `results/RESULTS.md` §6 and to the README.md quote.
- Legitimate McNemar uses retained verbatim (paired-error claims in §V-B, §V-D,
  §V-E; NOT RUN YET statements; reference [22]).

### 11.2 Leakage wording (Task 2) and cleaning arithmetic (Task 3)
- All 8 zero-leakage claims + 2 borderline wordings reworded to what the split code
  establishes (exact duplicates removed; first-200-character MD5 hash groups kept in
  one split by StratifiedGroupKFold with hard assertions; broader near-duplicate,
  campaign and source leakage NOT established; no group count logged). Locations:
  §I contributions, §II.E + Fig. 1 caption, §IV intro, §IV.C (both paragraphs),
  Table II caption, §V.B, §VI.E. §VII internal validity gained item (v) Leakage scope.
- Cleaning counts corrected everywhere: 18,650 − 16 nulls − 3 empty-after-clean −
  533 conflicting-label − 585 exact duplicates = 17,513 (§IV.C, Table II caption,
  `results/RESULTS.md` §1 list). `results/RESULTS.md` §1 heading corrected to the
  qualified heading. README.md:138 verified already correct, unchanged.

### 11.3 Alpha ablation (Task 4)
- H2 is now "not supported as stated". Every "α = 0.5 best balance on all three
  models" claim replaced with the per-model trade-off (RoBERTa: best sufficiency
  only, comprehensiveness peaks at α = 0.75; BiLSTM: best-on-both only under minmax,
  fails under magnitude; DistilBERT: best on both on point estimates only, not
  statistically established). Locations: Abstract, §V-C, Fig. 6 caption, Finding 2,
  §VI.E, Conclusion; `results/RESULTS.md` §5.2 line 40. Fig. 6 caption states no
  weight is best on both measures; the dashed-line emphasis at α = 0.5 was removed
  from `make_figs2.py` (figure data unchanged, verified correct).
- Open follow-up recorded: the ablation α = 0.5 values at k = 3 (RoBERTa comp 0.1296 /
  suff 0.0665, n = 49) do NOT match the k = 3 LITA-magnitude row of
  `results/faithfulness.json` (comp 0.0723 / suff 0.1254, n = 97); candidate causes
  are different sample (49 of 50 vs 97 of 100) and different LIME perturbation counts
  (200 vs 300). Whether the 49 ablation emails are a subset of the 97 benchmark
  emails cannot be verified: RoBERTa/BiLSTM per-email ablation records are not in
  the repo. The paper does not present the ablation as the same measurement as the
  benchmark.

### 11.4 CNN latency withdrawn (Task 5)
- CNN CPU 1.65 ms WITHDRAWN (proven mislabelled second GPU measurement: no
  `set_device(cpu)`, no assertion, no `torch.cuda.synchronize()` in the executed
  kernel; model stayed on CUDA). GPU 1.33 ms qualified UNVERIFIED (ran on GPU but
  without synchronisation). Locations: §V.E (three sentences corrected, including the
  false "Table X values come from the latency scripts that switch device properly"
  sentence and "Two earlier CPU figures" → "Three earlier CPU figures"), Table X
  (CNN row removed, footnote added), Fig. 10 caption, `make_figs.py` (CNN bar
  dropped). `results/RESULTS.md` §8 line 65, §10 line 77, §11.5 line 182 corrected
  with the WITHDRAWN wording. README.md verified to state no CNN numbers, unchanged.
- This resolves the open flag in §10 above ("device switch could not be directly
  evidenced"): the switch is now directly evidenced — it did not happen for the CPU
  timing. No valid CNN CPU latency was ever measured; no corrected value is offered.

### 11.5 Deployment conclusion (Task 6)
- Canonical six-way paragraph applied consistently in Abstract (condensed), §V.E,
  and Conclusion (DistilBERT highest precision 0.9890; RoBERTa highest recall
  0.9932; TF-IDF+SVC highest F1 0.9854; TF-IDF+LR lowest CPU latency 1.09 ms;
  TF-IDF+LR best primary OOD F1 0.3112; DistilBERT best primary OOD ranking
  ROC-AUC 0.8222), with the ladder rule and the seed-42 significance caveat.
  Every "the transformer is not justified" statement is now scoped to RoBERTa
  specifically. D5 fixed ("simple TF-IDF models beat the transformers on F1 and on
  precision" — false) and D6 fixed ("DistilBERT has the lowest recall of the five"
  — false; BiLSTM recall 0.9428 is lower; DistilBERT is second-lowest). Conclusion
  and §VI.D now give BOTH GPU (9.07 ms) and CPU (118.62 ms) for the deployment pick.

### 11.6 Literature and novelty claims (Task 7)
- Claim (a) narrowed to the sources actually searched (OOD dataset hunt
  2026-11-19/20: Hugging Face, Kaggle, GitHub, Zenodo; 14 candidates, 13 inspected;
  candidate #14 "Zero-Day Phishing Emails Corpus" never inspected; DataPhish
  companion dataset never located) in §IV.G and §VII, and in `results/RESULTS.md`
  §11 intro and §11.6 item 6 and README.md (OOD bullet and threats item).
- Claim (b) narrowed to "among the twenty studies surveyed" with the
  no-systematic-search caveat; the stray SBOM-literature sentence in §III deleted
  (and a second stray SBOM sentence in §V.A deleted); Table I extended with
  Replication/leakage, Alpha ablation and Ladder+verdict columns and a caption
  stating only the four closest studies are compared.
- "Closes" → "addresses"/"measures"/"partially addresses" per gap (§I, §II.D,
  §VI.E; gap 2 is partial). Search-strategy/limitations paragraph added to §VII.
  No citations invented.

### 11.7 Test counts (Task 8)
- README.md:16 and `results/RESULTS.md` §11.7 line 195 corrected to the verified
  final run: 334 passed, 7 failed, 2 skipped, 343 collected (321.03 s, CPU-only,
  Python 3.12.3). The earlier 326/333 run is retained only as a historical
  pre-latency-test baseline, clearly labelled. This closes the §10 open item.
- Duration note: the saved `results/finalization_pytest.log` records the same
  334/7/2/343 counts in 239.49 s; the 321.03 s figure is Worker E's independent
  re-run of the same suite (same 7 environment failures). The paper §IV.I keeps
  239.49 s because it cites `results/finalization_pytest.log` directly.

### 11.8 Presentation (Task 9)
- Inspected actual slide text and speaker notes first (python-pptx). Finding: an
  earlier phase had already corrected slides 6/15 to label 288/3,727 UNVERIFIED, so
  the leakage audit's note that slides 6/15 present it "as measured" is stale and
  no change was needed there. Fixed what remained: slide 9 "zero leakage by
  construction" (text + notes) and cleaning list (3 empty-after-clean rows added);
  slide 11 McNemar-based precision sentence (text + notes) → bootstrap wording;
  slide 12 "α = 0.5 is the best balance" (text + notes) → trade-off wording;
  slide 15 "The transformer is not justified" → RoBERTa-specific. Speaker-notes
  trim NOT applied (never approved). Verified after editing: 16 slides, 0 em-dashes,
  fonts unchanged (Calibri throughout), notes intact on all 16 slides except the
  corrected values.

### 11.9 Rebuild and verification (2 Dec 2026)
- Regenerated figures (`make_figs.py`, `make_figs2.py`), rebuilt DOCX from
  `build_report.py`, PDF via LibreOffice 24.2 headless (same method/producer as the
  previous PDF). DOCX 407,907 bytes; PDF 662,827 bytes, **15 pages** (was 13; the
  audit corrections add ~2,200 words, +21%, so the growth is content, not a
  conversion change — same LibreOffice 24.2 producer).
- Verification (python-docx + pdftotext on the rebuilt artifacts): 0.9854 ×9,
  0.9701 ×2, 334 passed ×1, 118.62 ×4, 0.9428 ×3 in the DOCX; "0.9856" absent (0);
  no McNemar p-value attached to a precision claim (15 McNemar hits in the PDF, all
  legitimate error-test / rule / NOT RUN YET / reference uses, each checked);
  no unqualified zero-leakage claim (0 hits for "zero leakage" in the PDF; the only
  "best balance" hits, ×3, are negated contexts); no CNN 1.65 ms presented as a
  valid CPU measurement (3 hits, all in withdrawn contexts); no "closes" overclaim
  (6 hits are all the word "closest"); Table X has no CNN row; Table I has the 3 new
  columns; Abstract/§V/§VI/Conclusion agree on the six-way distinction
  ("No single model wins everywhere" ×3).

### 11.10 Open follow-up items (NOT done — out of scope for this round)
1. **Verdict generator still uses McNemar p as a precision condition.** **[DONE in the Phase 1 closure, 2026-12-03 (defects D1–D7) — marked done 2026-12-10 during the consistency audit; original text below is the historical record.]**
   `scripts/run_system_complexity_report.py::build_system_verdict` (three conditions
   gap ≤ 1.0 pt, CI overlap, McNemar p > 0.05) must be changed to use the paired
   bootstrap CI instead of McNemar p for the precision leg, and
   `results/system_complexity_report.md/.json` must be regenerated. The paper quote,
   the README.md quote and the `results/RESULTS.md` §6 quote are corrected to the
   bootstrap reading in this round, but the generator and its output files still
   carry the McNemar-based wording. Recorded in the paper (§V-B), README.md and
   `results/RESULTS.md` §6 as notes.
   *Resolution (2026-12-03 closure): `build_verdict` rewritten on the `_check_set` pattern; significance only from paired bootstrap CI; BiLSTM tail now cites the bootstrap CI [+0.30, +2.06]; `results/system_complexity_report.md/.json` regenerated 2026-12-03 01:25 PKT (grep: "McNemar p = " count 0 in both). The README.md stale-generator note was corrected 2026-12-10.*
2. **Ablation-vs-faithfulness sample mismatch** (see §11.3 above): the k = 3
   ablation values do not match the k = 3 benchmark row, and RoBERTa/BiLSTM
   per-email ablation records are absent, so subset overlap cannot be verified.
3. **CNN latency re-measurement**: no valid CNN CPU latency exists and the GPU
   figure is unverified; a re-run of the fixed code on GPU would be needed for a
   corrected value (not run here).
4. **Test-duration discrepancy** (see §11.7): finalization log 239.49 s vs Worker E
   re-run 321.03 s for the same 334/7/2/343 counts; both runs agree on counts.

---

## 12. Wave 1 batched paper update (Worker D — paper regeneration, 2 Dec 2026 evening)

**Worker:** D — paper regeneration. **Scope rule:** documentation/build-inputs only.
No model training, no raw dataset/prediction/result file modified, no file deleted,
no commit/push/merge or any other Git operation (read-only `git log`/`git status`/
`git diff --stat` only). The live DOCX/PDF were backed up before regenerating (see §12.1).
All edits were made in the build inputs (`~/workspace/phishing_xai_ieee/build_report.py`,
`make_figs2.py`) so the build stays reproducible; the DOCX/PDF were then rebuilt from them.

### 12.1 Backup (before any edit)

Dated copies under `~/workspace/phishing_xai_ieee/backup/`:

| File | sha256 |
|---|---|
| `Phishing_XAI_IEEE_Report_20261202_pre_wave1.docx` (407,907 bytes) | `d6f225b45deea632f5ba2fd33fa1e3d1dbddae58fe06f389b8af7395b8d524bc` |
| `Phishing_XAI_IEEE_Report_20261202_pre_wave1.pdf` (662,827 bytes, 15 pp.) | `c92e7e1917a08e90d1ca503434cecb12a30cf95b5c7592c85d49abe7595aa0ac` |
| `build_report_20261202_pre_wave1.py` | `e3ea91ca5a9dfcb89cf61739c584a9f8fd662fde3355f31521fa65b93979c332` |
| `make_figs2_20261202_pre_wave1.py` | `a1b49c0a568635ebdb77888df94c75b9cfff661b5acc8b9cceb79ce1358c94bb` |

Also copied: `alpha_tradeoff_by_model_20261202.png` (the new Fig. 6 source, unchanged).
Pre-wave1 PDF confirmed 15 pages by `pdfinfo` before the rebuild.

### 12.2 Edits applied (all in `build_report.py` unless stated)

1. **§III "leakage measurement" → "leakage control"** (§III six-element list,
   `build_report.py:333`). The paper enforces a leakage control; it does not measure
   leakage. Old: "a replication with leakage measurement, …". New: "a replication with
   leakage control, …".
2. **§V-B verdict-quote framing** (`build_report.py:400`). The quoted verdict text
   itself is unchanged, including the BiLSTM-tail bootstrap quote [+0.30, +2.06].
   Old opening: "The code-generated complexity verdict, produced by the fixed verdict
   generator from the measured numbers, reads as follows." New opening: "…produced by
   the fixed verdict generator (paired bootstrap confidence intervals; the earlier
   McNemar-based justification was invalid and has been replaced) from the measured
   numbers, reads as follows." Old closing: "The quoted verdict's McNemar-based
   justification is invalid, since McNemar tests paired errors and not precision, but
   its conclusion is strengthened by the paired bootstrap: the seed-42 SVC and
   DistilBERT precision gaps over RoBERTa both exclude zero." New closing: "The verdict
   now rests on the seed-42 paired bootstrap 95% CI [+0.44, +2.17] points (SVC minus
   RoBERTa), which excludes zero; the earlier McNemar-based justification was invalid,
   since McNemar tests paired errors and not precision, and has been replaced. The
   seed-42 DistilBERT precision gap over RoBERTa likewise excludes zero (paired
   bootstrap 95% CI [+0.96, +2.64] points)." Basis: Worker A fixed
   `scripts/run_system_complexity_report.py` to paired bootstrap CIs and regenerated
   `results/system_complexity_report.md/.json`; conclusions unchanged.
3. **§VII new limitation — faithfulness/ablation mismatch** (new paragraph
   "Faithfulness and ablation." after Internal validity, `build_report.py` §VII).
   Wording as specified in the Wave 1 brief: the ablation (n = 49, k = 3) is a
   trade-off, not a confirmation of one weight; no selection criterion preregistered,
   no confidence interval stored, per-email ablation records for a paired test exist
   only for DistilBERT; separate smaller run (200 vs 300 LIME perturbations), so its
   α = 0.5 values do not match the benchmark's k = 3 values even on the same emails;
   H2 as stated ("α = 0.5 is the best balance on all three models") therefore not
   supported. Plus the nesting note: both runs draw a seeded random sample
   (`random_state` 42) from the same test split (`run_ablation.py:101`,
   `run_faithfulness.py:109`), so the 50 ablation emails sit inside the 100
   faithfulness emails; nesting verified in-file for DistilBERT (all 49 ablation
   record IDs in `results/distilbert/evals/ablation_records.jsonl` occur in
   `faithfulness_records.jsonl`, 49/49 — checked by Worker D, not taken on trust);
   RoBERTa/BiLSTM have no per-email ablation records in the repo
   (`results/alpha_ablation.json`, `results/bilstm/alpha_ablation.json` are
   summary-only), so their nesting is not file-verifiable. The ablation is a
   separate, differently-parameterised run, not the same measurement as the benchmark.
   (Wording note: the brief said "the first 50 of the 100"; the scripts use a seeded
   random sample, not a positional first-50, so the paper states the mechanism
   exactly. A pandas check confirmed `.sample(n=50, random_state=42)` is a subset of
   `.sample(n=100, random_state=42)` on the same frame.)
4. **Fig. 6 swap** (`build_report.py:414-415` and §V-C text at `:403`).
   Old figure `figs/fig4_alpha.png` (RoBERTa-only, dashed α = 0.5 line already removed
   2 Dec) replaced by `figs/alpha_tradeoff_by_model.png` — two-panel, all three
   models, magnitude-preserving variant, n = 49, k = 3, seed 42, auditor-computed
   95% CI bars (mean ± 1.96·SD/√49; no CI stored in-repo), built by
   `results/paper_audit/make_alpha_tradeoff_fig.py` from the three stored
   `alpha_ablation.json` summaries (`results/paper_audit/alpha_tradeoff_data.json`).
   §V-C text now reads "Fig. 6 shows the alpha ablation for all three models
   (n = 49, k = 3, magnitude-preserving variant). For RoBERTa, …" (RoBERTa values
   unchanged). New caption states the variant, n/k/seed, that error bars are
   auditor-computed, that all intervals overlap across weights, and that no selection
   criterion was preregistered. `make_figs2.py` Fig 4 block retired (commented, not
   deleted): `fig4_alpha.png` is left on disk as historical evidence and is no longer
   generated or referenced. DOCX now embeds 10 figures; `fig4_alpha` occurs 0× in
   the DOCX text.
5. **LITA variant stated in §V-C** (`build_report.py:403`). Added sentence: "The
   numbers in this subsection quote the magnitude-preserving LITA variant." (The
   benchmark already used that variant — see `alpha_ablation_audit.md` §6.2 and the
   "under the magnitude variant used in the benchmark" phrase for BiLSTM; this edit
   only makes it explicit for the whole subsection, including the RoBERTa numbers.)
6. **text_only_verdict check — NO paper change needed.** The paper does not cite
   `results/system_complexity_report.json::text_only_verdict` anywhere (0 hits for
   "text_only" in the rebuilt DOCX). Its −2.00-point DistilBERT figure (§V-B) already
   rests on the seed-42 paired bootstrap 95% CI [+0.96, +2.64], not on the stale
   "McNemar p = 0.0754" wording in that JSON field. The only p = 0.0754 in the paper
   (§V-B, Table IV paragraph) is a correctly qualified paired-errors statement
   ("do not differ significantly … on classification errors — but a McNemar p value
   tests paired errors, not precision"). `scripts/run_complexity_report.py` was NOT
   touched (separate follow-up, out of scope); its stale McNemar-based
   `text_only_verdict` remains in `results/system_complexity_report.json:683` and
   `results/system_complexity_report.md` for the follow-up to fix.

### 12.3 Rebuild and verification (2 Dec 2026 evening)

- Rebuilt DOCX from `build_report.py` (`python3 build_report.py`); PDF via
  LibreOffice 24.2 headless (same method/producer as the previous PDF).
  DOCX 560,574 bytes (was 407,907 — growth is the new Fig. 6 PNG, 211,907 bytes vs
  41,017, plus ~350 words of new text); PDF 721,201 bytes, **15 pages** (unchanged).
  DOCX sha256 `a0ba9cd4c100c7acc21da980f23656f8d8ad5c3bb14fc9da2580edde65509f32`;
  PDF sha256 `6a5e50510d0d7420fb8d52f3d24b98ec4b697f8281e90ff3f6818a62a48fbe16`.
- Verification (pdftotext on the rebuilt PDF, whitespace-normalised; python-docx on
  the DOCX; page renders at 150/110 dpi):
  - All 6 edits present in the PDF text: "leakage control" ×3, "leakage measurement"
    ×0; §V-B new wording ×1 each ("produced by the fixed verdict generator (paired
    bootstrap…", "The verdict now rests on the seed-42 paired bootstrap 95% CI
    [+0.44, +2.17]"); §V-C variant sentence ×1; Fig. 6 caption ×1
    ("Fig. 6. LITA alpha trade-off by model"); §VII "Faithfulness and ablation." ×1,
    "200 vs 300 LIME perturbations" ×1, "nested by construction" ×1, "not supported
    as stated" ×2; "auditor-computed 95% confidence intervals" ×1.
  - Item-7 regression checks: "0.9856" ×0; "zero leakage" ×0; "best balance" ×4,
    all in negated contexts (Abstract "no single weight is claimed as the best
    balance"; §V-C "H2 … is not supported" ×2 incl. new §VII para; §VI "not confirmed
    as the best balance"); CNN "1.65" ×3, all in withdrawn contexts (latency
    paragraph ×2, Table X footnote ×1); six-way deployment comparison consistent —
    "No single model wins everywhere" ×3 (Abstract, §V-E, §VI), and each of the six
    claims present 2–4× across Abstract/§V/§VI/Conclusion.
  - McNemar audit: 16 hits in the PDF, each checked — rule definition, paired-error
    p-values, the two "invalid and has been replaced" notes, NOT RUN YET items, and
    the reference entry. No McNemar p-value is attached to a precision-significance
    claim. "0.9854" ×9.
  - Page renders checked: Fig. 6 on PDF p. 9, new §VII paragraph on PDF p. 13;
    layout intact, no overflow.
- **Known limitation (not fixed in this round): Fig. 6 legibility at column width.**
  The auditor's graph was designed at 11.5 in wide (fonts 8–11 pt); at the paper's
  3.4 in column width its in-figure text renders at ~3 pt and is hard to read in
  print (verified on the p. 9 render). The caption restates every key value
  (RoBERTa peak α = 0.75, sufficiency lowest at α = 0.5 on all three models, CIs
  overlap, no criterion preregistered), so no content is lost in text. A stacked
  (two-rows) re-render of the same audited data would fix legibility but would alter
  the auditor's deliverable; left for the owner/coordinator to decide — do not
  silently re-render. (Pre-existing Fig. 7 legend overlap on p. 9 is untouched;
  out of scope.)

### 12.4 Status of §11.10 open items after this round

1. Verdict generator: **paper side closed** — `run_system_complexity_report.py`
   now uses paired bootstrap CIs (Worker A) and the paper (§V-B) now rests on them.
   `run_complexity_report.py::build_verdict` and its stale `text_only_verdict` output
   are still unfixed (see §12.2 item 6) — remains a follow-up.
2. Ablation-vs-faithfulness mismatch: **now documented in the paper** (§VII, see
   §12.2 item 3). The underlying missing per-email records (RoBERTa/BiLSTM) and the
   unrun paired test remain open.
3. CNN latency re-measurement: unchanged, still open.
4. Test-duration discrepancy: unchanged, still open.

## 13. Final QA findings (2 December 2026, urgent presentation preparation)

Coordinator-independent verification of the final build (paper 15 pp., new 18-slide deck, defence pack).

1. All headline numbers re-verified from source files: 3-seed means recomputed from
   `results/baselines/baseline_results.json` per-seed entries (SVC 0.9820/0.9889/0.9854/0.9992;
   LR 0.9701/0.9831/0.9766; BiLSTM 0.9719/0.9428/0.9571; CNN 0.9732/0.9614/0.9673);
   DistilBERT aggregate from `results/distilbert/summary.json` (0.9890/0.9476/0.9678);
   RoBERTa seed-42 from `roberta.final_test_metrics` (0.9690/0.9932/0.9809).
   Bootstrap CIs re-run byte-identical; OOD rows checked against `ood_table_full.md`;
   latencies checked against both latency JSONs; faithfulness checked against
   `results/faithfulness.json` and `results/distilbert/evals/faithfulness.json`.
2. Alternate latency values pinned: RoBERTa GPU 17.83 ms and BiLSTM CPU 18.18 ms are in
   `results/distilbert/latency/latency_explain_time.json` (17.8335 / 18.1831). The paper
   and deck use 15.50 ms and 19.90 ms from the rerun latency kernel. Both files are
   device-labelled, median-of-200, Tesla T4; the difference between runs is unexplained.
   Do not quote the alternate figures.
3. Spoken script: 1,054 words, 422 s at 150 wpm (7 min 2 s), 452 s at 140 wpm. The 7-minute
   talk fits only at a normal-to-brisk pace; rehearse at pace. Safest cut if slow: one
   sentence from the scripts on slides 6 and 16 (69 and 70 words).
4. Fig. 6 legibility: the two-panel alpha graph renders with ~3 pt in-figure text at the
   paper's 3.4 in column width (confirmed on the p. 9 render). The caption restates every
   key value, so no content is lost. A stacked two-row re-render of the same audited data
   would fix it; left for after the presentation. Fig. 7 legend overlap (pre-existing)
   remains untouched.
5. Deck verified: 18 slides (PPTX and PDF), 0 em-dashes, minimum body font 15 pt,
   "1.65" / "0.9856" / "zero leakage" absent as established facts, old 16-slide deck untouched.
6. Paper verified: 15 pp., "0.9856" x0, "zero leakage" x0, "1.65" x3 all withdrawn contexts,
   "best balance" x4 all negated, all six Wave 1 edits present.
7. Rubric score: 93/100 (see `~/workspace/your_files/Phishing_XAI_Defence_Pack/Presentation_QA_and_Score.docx`).
