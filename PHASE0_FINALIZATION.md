# Phase 0 Finalization and Cleanup — 2 December 2026

Approved limited actions only (owner approval, 2 Dec 2026, 18:56 PKT). This document
covers the five approved tasks and the five acceptance conditions for Phase 0.
**Nothing was committed, pushed, merged, rebased, reset, or force-pushed. No Phase 1
work started. No model training ran. The IEEE report and the class presentation were
not regenerated.**

Related documents: `RESEARCH_AUDIT.md` (Phase 0 audit), `TREE_RECONCILIATION.md`,
`LEAKAGE_RECONCILIATION.md`, `REPRODUCIBILITY_BASELINE.md`, `CORRECTION_LOG.md`.

## Acceptance conditions — status

| # | Condition | Status |
|---|---|---|
| 1 | The test suite must not mutate tracked input files. | **Met.** Verified by the final full-suite run (§5): `git status` after the run shows no tracked sample or data file modified; the three previously mutated `.eml` files stay restored. |
| 2 | The CPU timing bug must be corrected and regression-tested. | **Met.** Fix applied to three files and regression-tested (§2): 10 new tests, 8 passed, 2 CUDA tests skipped cleanly on this CPU-only machine; 142 existing tests that import the touched modules pass. Caveat: the corrected benchmark itself was **not** executed — no checkpoint exists and this machine has no GPU — so no new latency numbers are claimed and the stored mislabelled values remain. |
| 3 | The canonical repository tree must be clearly documented. | **Met.** `TREE_RECONCILIATION.md` plus the independent re-verification and the classified 26-file list in §3. |
| 4 | Outstanding artifact decisions must be listed. | **Met.** §6. |
| 5 | All changes must be reported with exact file paths. | **Met.** §7. |

## 1. Restore test-mutated files + test-isolation fix

### 1.1 Diff inspection

The three files mutated by the 2 Dec 2026 baseline pytest run differed from audited
HEAD (`6a23709`) **only** in the embedded PDFs' random document IDs: 2 changed lines
per file, 6 lines total, all inside the base64-encoded PDF trailer
(`/ID[<hex><hex>]`). No email headers, body text, attachments, or any other content
changed.

Cause, confirmed in code: `scripts/make_multimodal_samples.py:96`
`generate_samples()` rewrites all sample files in place, and PyMuPDF assigns fresh
random `/ID` values on every PDF build. The trigger was the module-scoped autouse
fixture in `tests/test_extract.py` (lines 20–24), which called
`generate_samples(SAMPLES_DIR)` on the committed `samples/multimodal/` directory
every time the module's tests ran.

### 1.2 Restoration

Ran `git checkout --` on **only** the three files:

- `samples/multimodal/sample4_text_pdf_invoice.eml`
- `samples/multimodal/sample5_scanned_pdf.eml`
- `samples/multimodal/sample6_clean_benign.eml`

Post-restore `git status --short` showed the three `.eml` files clean and the six
approved corrected files (`README.md`, `decision.md`, `docs/MULTIMODAL_NOTE.md`,
`docs/PROJECT_LOG.md`, `results/RESULTS.md`, `results/distilbert/PLAN.md`) still
modified. No other files touched.

### 1.3 Test-isolation fix — `tests/test_extract.py` only

The regenerating fixture was replaced with a non-mutating existence check, keeping
the same fixture name and scope so the rest of the suite is untouched:

- Removed `generate_samples` from the `scripts.make_multimodal_samples` import
  (now imports only `SAMPLES_DIR`).
- Added a `SAMPLE_FILENAMES` tuple listing the 6 committed sample files.
- `ensure_multimodal_samples` (module-scoped, autouse) now asserts all 6 committed
  files exist and fails fast with a list of any missing ones, instead of
  regenerating them. A comment in the fixture records why regeneration must never
  happen in place.
- No new files, no new fixture or helper, no other test touched.

### 1.4 Verification

Command (repo root): `.venv/bin/python -m pytest tests/test_extract.py -q`
(Python 3.12.3, pytest 9.2.0). Result: **15 passed, 5 failed, in 29.53 s.** The 5
failures are exactly the expected pre-existing environmental ones (no tesseract
binary, no libzbar in this environment): `test_sample1_image_only_ocr_and_boxes`,
`test_sample2_text_and_inline_button_ocr`, `test_sample3_qr_code_decode`,
`test_sample5_scanned_pdf_ocr_fallback`, `test_draw_lita_boxes_on_sample1_image`.

After the run, `git status --short` showed only the six approved corrected files
plus `tests/test_extract.py` as modified, and `git diff --stat -- samples/` was
empty: **no tracked sample files (or any other tracked input file) were modified
by the run.** The fix was re-confirmed by the final full-suite run (§5).

## 2. CPU latency correction

### 2.1 Files changed

Exactly **3 modified files + 1 new test file** (diff: 82 insertions, 3 deletions).
No stored results JSON was modified; no latency number was changed anywhere.

| File | Change |
|---|---|
| `src/phishing_xai/baselines.py` (+51) | (1) `measure_latency`: added explicit `torch.cuda.synchronize()` before/after each timed call when CUDA is available (guarded, no-op on CPU-only). The old code relied on the predict path ending in `.cpu().numpy()` for implicit sync; the timer no longer depends on that. Protocol unchanged (median of 200, batch 1, warmup excluded). (2) New helpers `baseline_device_type(model)` (reads the real device from the torch module's parameters; `"cpu"` for sklearn, which has no torch module) and `assert_baseline_on_cpu(model)` (fails loudly unless the torch module is on CPU; no-op for sklearn). (3) `evaluate_baseline`: before its `latency_cpu_ms` timing it now calls `model.set_device(torch.device("cpu"))`, asserts with `assert_baseline_on_cpu`, and records `"device": baseline_device_type(model)` instead of no label. `set_device` is a verified no-op for sklearn wrappers. |
| `scripts/run_distilbert_final.py` (+14) | In `run_seed`: the CPU block now does `wrapper.set_device(torch.device("cpu"))` + `assert_baseline_on_cpu(wrapper)` **before** `measure_latency`, and the label is `baseline_device_type(wrapper)` (was hardcoded `"cpu"`). The GPU branch now asserts the device is `"cuda"` before timing and labels from the real device (was hardcoded `"cuda"`). A comment records the bug and the smoking gun. |
| `scripts/run_baselines.py` (+20) | Same fix in `_fit_distilbert` (CPU block + GPU branch, real-device labels). BiLSTM/CNN branch: `model.set_device(cpu)` + assertion **before** `evaluate_baseline` (`evaluate_baseline` repeats it defensively). Its GPU block now asserts `"cuda"` and labels from the real device. |
| `tests/test_latency_device.py` (new, 265 lines) | Regression tests (see §2.2). |

The fix satisfies the approved requirements: CPU benchmarks actually run on CPU;
model and input tensors are on the same device (the wrapper moves both);
CUDA synchronization is applied for GPU timing; warm-up iterations are excluded
(unchanged protocol); repeated measurements and summary statistics are recorded
(unchanged: median/mean/`n_timed`); device labels reflect the actual execution
device (read from the module, never hardcoded).

### 2.2 Regression tests — `tests/test_latency_device.py` (10 tests)

- **Static guards** (fail on old code, pass on new, any hardware):
  `test_run_distilbert_final_cpu_timing_moves_wrapper_to_cpu`,
  `test_run_baselines_distilbert_cpu_timing_moves_wrapper_to_cpu`,
  `test_evaluate_baseline_moves_model_to_cpu_before_latency`,
  `test_no_hardcoded_cpu_label_in_latency_blocks`.
- **Behavioural, CPU-only**:
  `test_evaluate_baseline_cpu_latency_label_is_real_device` (fails on old code —
  no `"device"` key), `test_evaluate_baseline_latency_calls_run_on_cpu` (records
  device at every single-text latency call),
  `test_distilbert_wrapper_cpu_latency_label` (tiny random-init
  `DistilBertForSequenceClassification` + stub tokenizer, no checkpoint download),
  `test_measure_latency_protocol_unchanged` (warmup + n calls, median/mean/`n_timed`).
- **CUDA-gated** (`pytest.mark.skipif(not torch.cuda.is_available())`):
  `test_cpu_latency_runs_on_cpu_when_model_starts_on_cuda` (fails on old code,
  where latency calls record `"cuda"`), `test_gpu_latency_timing_runs_on_cuda`.

Fail-on-old-code was verified, not assumed: the static-guard assertions were run
against the HEAD versions via `git show HEAD:<path>` — all three guards fail on
HEAD code (missing `set_device(cpu)` + assertion), and HEAD's `evaluate_baseline`
sets no `"device"` key, so the behavioural label tests would raise `KeyError` on
old code.

### 2.3 Test results for the fix

| Command | Result |
|---|---|
| `.venv/bin/python -m pytest tests/test_latency_device.py -q` | **8 passed, 2 skipped** (the 2 CUDA tests skip cleanly), 18.71 s |
| `.venv/bin/python -m pytest tests/test_baselines.py tests/test_baseline_save_load.py tests/test_distilbert_checkpoint.py tests/test_distilbert_kernel_fixes.py tests/test_scorer_adapter.py tests/test_6b_prep.py -q` | **97 passed**, 177.62 s |
| `.venv/bin/python -m pytest tests/test_ig_cudnn_eval.py tests/test_ood_eval.py tests/test_rerun_verdicts.py tests/test_tfidf_svm_scorer.py -q` | **45 passed**, 36.10 s |

142 existing tests that import the touched modules pass, 0 failures. Both scripts
pass `py_compile` and import cleanly.

### 2.4 No corrected benchmark executed — why, and what remains mislabelled

- `find . -path ./.venv -prune -o -name "*.pt" -print` → **zero `.pt` files**.
- `git log --all --oneline -- "*.pt"` → empty. **No `.pt` was ever committed.**
- `torch.cuda.is_available()` → **False**; `nvidia-smi` not found — CPU-only machine.
- All three checkpoint paths the latency benchmark needs are absent:
  `results/best_model.pt`, `results/bilstm/best_bilstm.pt`,
  `results/distilbert/seed_42/best_distilbert.pt` ("No such file or directory").

So `scripts/run_latency_explain_time.py` (and the full latency paths of the two
fixed drivers) cannot run locally as written. **No corrected benchmark was executed
and no new latency numbers are claimed.** The stored mislabelled values remain
mislabelled until a GPU-hardware re-run of the fixed scripts: DistilBERT "CPU"
median ≈ 9.5 ms in all three seeds' `metrics.json` (seed 42: 9.5624 vs GPU 9.5473)
and the BiLSTM 8.31 ms value are second GPU times, not CPU times. The correctly
measured figures (GPU 9.07 ms / CPU 118.62 ms for DistilBERT; BiLSTM CPU 19.90 ms)
are unchanged and were not re-derived.

## 3. Canonical tree verification

All prior claims were re-verified independently (local `git ls-tree` / `diff` /
`log` / `merge-base` plus live GitHub MCP reads of the remote trees).

| Claim | Verification | Verdict |
|---|---|---|
| Local HEAD `6a23709` = 424 tracked files | `git ls-tree -r --name-only 6a23709 \| wc -l` → 424 | Confirmed |
| Remote branch tip `698eb12` = 316 files | Same count → 316; MCP live: `698eb120b6ebdce13f57534261b682b2f4482314`, 2026-11-20T16:42:33Z | Confirmed |
| Main tip `8925a58` = 317 files | Same count → 317; MCP live: `8925a58e8e4d5e19884e0f481dafe1716b281f96`, 2026-11-21T12:35:04Z | Confirmed |
| Local vs branch differ in 161 files (26 remote-only + 134 local-only + 1 modified) | `git diff --name-only` → 161; `--name-status`: 26 A / 134 D / 1 M; shortstat +183,796 / −199,077 | Confirmed |
| Local vs main differ in 162; branch vs main in exactly 1 | 162; 1 (`A Phishing_XAI_IEEE_Report.pdf`) | Confirmed |
| Merge-base is `5d86e95` | `git merge-base 6a23709 698eb12` and vs `8925a58` → `5d86e95d0484e528f357aa89239a66c4a913449e` | Confirmed |
| `698eb12` is an ancestor of `8925a58`; `6a23709` is not | `merge-base --is-ancestor` → exit 0 / exit 1 | Confirmed |
| 289/290 shared files byte-identical; only `sample1_body.png` differs | Blob-SHA comparison of full trees (local vs branch and local vs main); branch vs main 316/316 identical | Confirmed |

**Recommendation (unchanged): local HEAD `6a23709` plus the IEEE report PDF from
main (`Phishing_XAI_IEEE_Report.pdf`, as added by `b0a8de9`), reconciled onto main
by a merge (never rebase or force-push).** The merge itself was **not** performed.

### 3.1 Refinement to the prior recommendation (found in this finalization)

A trial merge was run in a throwaway clone in `/tmp/mergetest` (since deleted):
0 conflicts; merged index = 450 files. It **brings in** all 134 local-only files
(120 `.eml` + `labels.csv` + 13 plots) and updates
`samples/multimodal/sample1_body.png` to the local blob `760005a7`; the IEEE PDF
stays (already on main); it **does not change** any of the 289 byte-identical
shared files. But it **deletes only 1 of the 26 remote-only files** from main —
`data/Phishing_Email.csv` — because it is the only one present in the merge-base
tree `5d86e95` (deleted locally by `46785e9`). The other 25 are absent from the
merge-base tree, so three-way merge treats them as "added on main's side,
untouched locally" and **keeps them tracked on main**. The split-brain state for
those 25 is therefore *not* resolved by the merge itself; it needs the explicit
owner decision (§6, decision 2). This refinement has been added to
`TREE_RECONCILIATION.md` §5. `data/Phishing_Email.csv` is recoverable: it remains
on local disk untracked under `.gitignore`.

### 3.2 The 26 remote-only files, classified

Sizes are blob bytes in `698eb12`. None of the 26 is documentation.

**Dataset / experimental artifact — 2 files**

| File | Size | Note |
|---|---|---|
| `data/Phishing_Email.csv` | 52,015,953 | Primary training set; deliberately untracked locally 20 Nov 2026 (`.gitignore:70`, licence unstated); still on local disk. |
| `experiments/modern_phishing_ood/datasets/phishnchips_core_emails.csv` | 1,560,717 | Input data for the primary OOD set (PhishNChips v5.2, n=2,000) behind Table VII / `ood_table_full.md`. |

**Unnecessary / obsolete — 4 files** (rejected OOD tracks, documented as unsuitable)

| File | Size |
|---|---|
| `experiments/modern_phishing_ood/datasets/human_llm_kaggle/human-generated/phishing.csv` | 1,337,693 |
| `experiments/modern_phishing_ood/datasets/human_llm_kaggle/llm-generated/legit.csv` | 648,934 |
| `experiments/modern_phishing_ood/datasets/human_llm_kaggle/llm-generated/phishing.csv` | 661,439 |
| `experiments/modern_phishing_ood/datasets/rsb-1000.jsonl` | 589,871 |

**Required source or configuration — 11 files** (vendored third-party code that
built the Frontiers human/LLM OOD datasets used in the 6-set table)

| File | Size | Note |
|---|---|---|
| `experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/01_unify_datasets.py` | 4,617 | Dataset-unification step. |
| `experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/02_inspect_corpus.py` | 1,993 | Corpus inspection step. |
| `experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/03_sample_corpus.py` | 3,515 | Corpus sampling step. |
| `experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/04_merge_llm_corpus.py` | 3,669 | LLM-corpus merge step. |
| `experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/05_extract_features.py` | 11,824 | Feature extraction step. |
| `experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/06_train_evaluate.py` | 20,038 | Upstream train/evaluate script. |
| `experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/07_make_figures.py` | 10,715 | Upstream figure script. |
| `experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/config.py` | 1,564 | Azure OpenAI configuration for the generator; secret-scan check: contains 1 `os.getenv` use and **no** hardcoded `api_key = "..."` literal, in both the remote blob and the local working copy (boolean check only, no values read out). |
| `experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/generate.py` | 6,195 | LLM dataset-generation script. |
| `experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/prompts.py` | 6,157 | Prompts for the generator. |
| `experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/requirements.txt` | 19 | Dependency list for the above. |

**Reproducible output — 9 files** (upstream Frontiers experiment result tables, not
repo-generated)

| File | Size |
|---|---|
| `experiments/modern_phishing_ood/datasets/zenodo_frontiers/results/feature_importance.csv` | 2,417 |
| `experiments/modern_phishing_ood/datasets/zenodo_frontiers/results/task_a_intra_model.csv` | 1,506 |
| `experiments/modern_phishing_ood/datasets/zenodo_frontiers/results/task_b_cross_model_full.csv` | 647 |
| `experiments/modern_phishing_ood/datasets/zenodo_frontiers/results/task_b_cross_model_matrix.csv` | 147 |
| `experiments/modern_phishing_ood/datasets/zenodo_frontiers/results/task_b_recalibrated_full.csv` | 643 |
| `experiments/modern_phishing_ood/datasets/zenodo_frontiers/results/task_b_recalibrated_matrix.csv` | 145 |
| `experiments/modern_phishing_ood/datasets/zenodo_frontiers/results/task_b_summary.json` | 199 |
| `experiments/modern_phishing_ood/datasets/zenodo_frontiers/results/task_c_cross_dataset_human.csv` | 1,404 |
| `experiments/modern_phishing_ood/datasets/zenodo_frontiers/results/task_d_aggregated.csv` | 205 |

## 4. Artifact and report review

### 4.1 `samples/multimodal/sample1_body.png` — local vs remote/main

- **Remote** (fetched from `raw.githubusercontent.com/.../main/...`, hash verified
  against the remote tree blob via MCP): sha256
  `8b6b0c502ce3f8429d1b517fd09947b80841239e5e3b14f4064a76a580016840`, blob
  `5ceaf1ddf2971256d9237cbefe503d2e20f4f581`, 12,064 bytes. Byte-identical to the
  merge-base `5d86e95` copy — the remote version is the older one.
- **Local:** blob `760005a796103d190ac4523060efbedec8c29e4b`, 12,452 bytes, sha256
  `2fa017f9473c37237f6e7bbb28f1f5336a4241ffd0e0777fef787c1c05d20f63`, changed by
  local commit `1ab597e` (19 Nov).
- **Dimensions:** both 1000×260, RGB, PNG, no embedded text metadata.
- **Visual comparison** (both images read directly, plus 2× crops and a pixel
  diff): identical content — same two lines, same position, same font: "Your
  account will be closed." / "Verify now at http://secure-login-example.com". No
  difference in content, cropping, or annotations. Pixel diff: 10,918 of 260,000
  pixels differ (4.2%), all inside the text-glyph bounding box (x 40–685,
  y 45–123); the local render has slightly softer anti-aliasing (2,553 mid-grey
  pixels vs 2,087 remote; remote has marginally more fully-dark pixels, 5,131 vs
  5,044). It is a re-render with a different rasterization, not a different image.
- **Verdict:** functionally identical; the local copy is the newer re-render
  (presumably regenerated by `scripts/make_multimodal_samples.py` in `1ab597e`),
  the remote copy is the merge-base original. Neither is better in any meaningful
  way; **keep the local version** since it matches the current generator. No result
  number is affected — it is a sample illustration, referenced by
  `scripts/make_multimodal_samples.py` and `tests/test_extract.py`.

### 4.2 Should the 120 synthetic `.eml` files in `data/multimodal_eval/` be tracked?

**Correction to the earlier premise:** they are not "untracked" — they are
**already tracked locally** (`git ls-files data/multimodal_eval/` = 122 files:
120 `.eml` + `labels.csv` + `manifest.json`; `git status` clean for that
directory; `git check-ignore` returns nothing for `.eml`, i.e. they are **not
ignored**). Total size 15,176,308 bytes (~15 MB). The gap is only that they were
never pushed: the remote directory (verified live via MCP) contains **only
`manifest.json`** (blob `710f7433…`, identical to local) — the manifest without
the 120 emails and `labels.csv` it describes.

**Recommendation: yes, push them.** Reasons: (1) they are synthetic test inputs
generated by the repo's own `scripts/make_multimodal_eval_set.py` — no privacy,
licensing, or secret risk; (2) ~15 MB total, ~126 KB average per file, far below
GitHub's 100 MB per-file limit; (3) a fresh clone currently cannot reproduce the
multimodal evaluation at all (RESULTS.md §7, n=96 test) because the manifest's
data is missing; (4) no `.gitignore` change is needed, since `.eml` is not
ignored — the fix is a push from the local tree, not a re-upload (per the standing
rule, never file-by-file through the web UI). The only counter-consideration is
repo size, which is minor at 15 MB against the 52 MB training CSV already tracked
on main.

### 4.3 The 13 local-only plots — paper necessity per plot

Verified against the local tree (breakdown of the 134: 121 in
`data/multimodal_eval/` + 9 OOD plots + 2 + 2). Cross-checked against the IEEE
report's Fig. 1–10 and Table VII / `results/RESULTS.md` §11 /
`ood_table_full.md` (5 models × 6 sets, 270 cells, 0 mismatches). Important
context: **none of the 10 figures embedded in the DOCX hash-matches any repo PNG**
— all were re-rendered for the report — so "necessary" below means the plot's
content/data underlies a paper figure or table, not literal embedding. Fig. 1–3
are diagrams; Fig. 5's source (`faithfulness_at_5.png`) is in *both* trees, not
local-only.

| # | Plot | Necessary for the paper? |
|---|---|---|
| 1 | `experiments/modern_phishing_ood/plots/ci_plot.png` — PhishNChips bootstrap 95% CIs (1,000 resamples) | **No.** No CI figure in the paper; CIs appear only as text intervals in §V. Supplementary only. |
| 2 | `experiments/modern_phishing_ood/plots/confusion_matrices.png` — confusion matrices at threshold 0.5 | **No.** No confusion-matrix figure; the same information is in Table VII / the OOD table. |
| 3 | `experiments/modern_phishing_ood/plots/human_vs_ai.png` — human-vs-AI phishing recall, synthetic track only | **No.** No such figure; Frontiers human/LLM numbers live in the OOD table only. |
| 4 | `experiments/modern_phishing_ood/plots/latency_comparison.png` — "Inference latency (this OOD run, T4 GPU)", median ms/email, log scale | **No.** Topically related to Fig. 10, but Fig. 10 is CPU latency (median of 200, all 5 models, Table X) — a different measurement. Not Fig. 10's source. |
| 5 | `experiments/modern_phishing_ood/plots/per_category_phishnchips.png` — recall per phishing URL category + FPR per legit category | **No.** No per-category figure or table in the paper. |
| 6 | `experiments/modern_phishing_ood/plots/performance_comparison.png` — grouped P/R/F1/ROC bars per set, **RoBERTa vs BiLSTM only** | **No.** Fig. 7 (in-distribution vs primary-OOD F1 for all 5 models) and Fig. 8 (recall across six sets, 5 models) were made fresh for the report; this early 2-model plot is superseded. Its data is in `ood_table_full.md`. |
| 7 | `experiments/modern_phishing_ood/plots/pr_curves.png` — precision–recall curves, OOD sets | **No.** No PR-curve figure; PR-AUC values are in the OOD table. |
| 8 | `experiments/modern_phishing_ood/plots/robustness_degradation.png` — robustness degradation on **PhishNChips** | **No.** Table VI reports robustness on the clean test set, not PhishNChips; no robustness figure in the paper. |
| 9 | `experiments/modern_phishing_ood/plots/roc_curves.png` — ROC curves, OOD sets | **No.** No ROC-curve figure; ROC-AUC values are in Tables IV/VII and the OOD table. |
| 10 | `results/multimodal_eval/ablation_precision_recall_fpr.png` — 4-ablation P/R/FPR bars | **Supporting — yes, effectively Fig. 9's source.** The embedded Fig. 9 is the same (a) body / (b) +OCR / (c) +QR+PDF / (d) fusion P/R/F1 bar chart with values matching RESULTS.md §7 (RoBERTa: 0.8605/0.7708/0.8132 → 1.00/0.9792/0.9895). Re-rendered for the report, but this is the chart's data and form. |
| 11 | `results/multimodal_eval/confusion_matrix_weighted.png` — weighted-fusion confusion matrix (n=96) | **No.** No multimodal confusion-matrix figure; the same numbers are in Table IX. |
| 12 | `results/system_complexity_plots/multimodal_ablation.png` — multimodal ablation chart from the complexity report | **Supporting — same data as #10**, alternate rendering by `scripts/run_system_complexity_report.py`. Underlies Fig. 9's data alongside #10; either one suffices, both are regenerable from stored metrics. |
| 13 | `results/system_complexity_plots/top_word_agreement.png` — RoBERTa vs BiLSTM top-word agreement | **No as a figure.** Its numbers *are* in the paper text (Jaccard 0.1004, Spearman −0.4974, abstract and §V) but there is no agreement figure; the plot itself is not needed. |

Net: only #10 (and its duplicate rendering #12) support a paper figure; the other
11 are supplementary/regenerable from stored results (`make_ood_plots.py`,
`run_multimodal_eval.py`, `run_system_complexity_report.py` all remain tracked).
None of the 13 carries a number that appears nowhere else — the OOD table and
RESULTS.md hold the data.

### 4.4 Exact IEEE report / presentation values needing correction

All verified against the actual files (DOCX via python-docx, PDF via pdftotext per
page, PPTX via slide XML). Correct values are the `CORRECTION_LOG.md` §2
recomputed means and the Task 5 baseline (326 passed / 7 failed, 333 collected).
Neither document was regenerated.

**IEEE report — `~/workspace/your_files/Phishing_XAI_IEEE_Report.docx` / `.pdf`
(13 pp., 10 tables, 10 figures)**

| Location | Wrong / unverified (as printed) | Correct |
|---|---|---|
| Abstract, PDF p. 1 (DOCX P3) | "the paper's protocol leaks 288 of 3,727 test emails (7.7%)" — presented as a finding | **UNVERIFIED in-repo** — reword/qualify, do not state as a finding |
| Abstract, PDF p. 1 (DOCX P3) | "TF-IDF with a support vector classifier has the highest F1 (0.9856)" | **0.9854** |
| §II, PDF p. 2 (DOCX P27) | "Of 3,727 test emails, 288 (7.7%) are canonical duplicates of training emails" | **UNVERIFIED** |
| Fig. 1 caption, PDF p. 2 (DOCX P29) | "288 of 3,727 test emails (7.7%) are canonical duplicates of training emails" | **UNVERIFIED** |
| §IV methods, PDF p. 4 (DOCX P48) | "288 of 3,727 test emails (7.7%) are canonical duplicates of training emails" | **UNVERIFIED** |
| §IV reproducibility, PDF p. 6 (DOCX P63) | "Locally the same suite passes 322 of 329" | **326 of 333** (326 passed / 7 failed, Task 5 baseline, 288.21 s). The Kaggle "315 of 316" in the same sentence is verified correct — leave it. |
| Table IV, PDF p. 6 (DOCX table 3) | TF-IDF+SVC row: R **0.9892**, F1 **0.9856**, ROC-AUC **0.9993** | R **0.9889**, F1 **0.9854**, ROC-AUC **0.9992** (P 0.9820 and FPR 0.0110 already correct) |
| Table IV, PDF p. 6 (DOCX table 3) | TF-IDF+LR row: P **0.9702**, R **0.9834**, F1 **0.9767** | P **0.9701**, R **0.9831**, F1 **0.9766** |
| §V discussion, PDF p. 6 (DOCX P70) | "highest F1 (0.9856), accuracy (0.9889) and ROC-AUC (0.9993)" | F1 **0.9854**, ROC-AUC **0.9992** (accuracy 0.9889 is already correct — it coincides with the corrected recall value) |
| §V discussion, PDF p. 6 (DOCX P70) | "reaches precision 0.9702 and F1 0.9767" | precision **0.9701**, F1 **0.9766** |
| §VI discussion, PDF p. 10 (DOCX P116) | "difference between models on clean text (F1 0.9571 to 0.9856)" | upper end **0.9854** |
| §VI, PDF p. 11 (DOCX P116) | "a leakage audit that finds 7.7% canonical duplication in the paper's protocol" | **UNVERIFIED** (not listed in `CORRECTION_LOG.md` §7.1; found here — see §8) |
| §VII conclusion, PDF p. 12 (DOCX P123) | "found 7.7% canonical leakage in the paper's protocol" | **UNVERIFIED** |

The leakage figure appears in the report in **6 places**: Abstract (p. 1), §II text
(p. 2), Fig. 1 caption (p. 2), §IV methods (p. 4), §VI (p. 11), §VII conclusion
(p. 12). No "122 eval files" claim and no 309/7 claim were found in either the DOCX
or the PDF.

**Presentation — `~/workspace/goals/phishing-xai-research-paper-and-linkedin-post/files/phishing-xai-presentation/phishing-xai-presentation.pptx`
(16 slides)**

| Slide | Wrong / unverified (as printed) | Correct |
|---|---|---|
| 6 ("Four gaps in the base paper") | "288 of 3,727 test emails (7.7%) are canonical duplicates of training emails: the model is scored on mail it has effectively seen." | **UNVERIFIED** |
| 7 ("Goal: test the claims…") | "measure the leakage in the original split" and "a replication with leakage measured" | Dependent framing of the same unverified figure — reword if the figure is qualified |
| 11 (model comparison) | "Other method for comparison (TF-IDF + SVC): highest F1, 0.9856." | **0.9854** |
| 15 (Conclusion) | "with 7.7% leakage measured in the original split" | **UNVERIFIED** ("measured" is the problem — it was not measured in this repo) |

**Verified correct in the PPTX, no change:** slide 9 splits (18,650 → 17,513;
11,215/2,803/3,495); slide 13 best OOD F1 0.3112; slide 14 latencies (DistilBERT
118.62 ms CPU, RoBERTa 242.5 ms CPU, LITA 30.87 s/email) and multimodal F1s
(RoBERTa 0.9895, BiLSTM 1.00, DistilBERT 0.9677); slides 4–5 literature numbers
are other papers' published figures, not repo values. A full numeric sweep of all
slide XMLs found no other 0.9x repo value needing correction.

## 5. Final reproducibility check

After the test-isolation correction (§1) and the latency correction (§2), the full
suite was run once from the repo root.

- **Command:** `.venv/bin/python -m pytest tests/ -q`
- **Environment:** Python 3.12.3, pytest 9.2.0, torch 2.15.0+cpu, transformers
  5.23.0, scikit-learn 1.9.1, numpy 2.5.5; CPU-only (`torch.cuda.is_available()`
  False, no `nvidia-smi`); tesseract binary, libzbar, and `transformers_interpret`
  all absent. HEAD `6a23709`, branch `feature/multimodal-baselines`.
- **Run:** 2026-12-02, 239.49 s. **343 collected, 334 passed, 7 failed, 2 skipped**,
  5 warnings. Raw log: `results/finalization_pytest.log`.
- **Delta vs the Task 5 baseline** (326 passed / 7 failed, 333 collected, 0 skipped,
  288.21 s): +10 new latency regression tests — 8 passed, 2 skipped (the CUDA
  tests). The 7 failures are **identical** to the baseline run, all environment
  mismatches, not code:
  - `tests/test_sanity.py::test_environment_sanity` (asserts Python 3.10, env is 3.12)
  - `tests/test_explain_and_resumability.py::test_captum_vs_transformers_interpret_tiny_model`
    (`transformers_interpret` not installed)
  - 5× `tests/test_extract.py` OCR/QR tests (no tesseract binary, no libzbar)
- **No GPU-dependent tests exist in the suite** beyond the 2 new CUDA-gated tests,
  which skipped cleanly; none were attempted on GPU.
- **Tracked files unchanged after the run:** `git status --short` after the run
  shows exactly the intended modifications (§7); `git diff --stat -- samples/
  data/` is empty — the three restored `.eml` files were **not** mutated again,
  and no tracked input file was modified.
- **Missing checkpoints — confirmed, unchanged:** zero `.pt` files anywhere in
  the repo, none ever committed. The 10 scripts identified in
  `REPRODUCIBILITY_BASELINE.md` §4 still cannot run their primary paths as
  written. No checkpoint was downloaded, regenerated, or trained.

## 6. Outstanding decisions requiring the owner's approval

1. **Confirm the canonical tree** (local HEAD `6a23709` + IEEE PDF from main) and
   approve the merge into main (with pre-merge checks shown first, as before).
2. **Fate of the 26 remote-only files** (§3.2): re-track the wanted ones, delete
   them from GitHub, or leave as-is. Note the refinement: a merge alone resolves
   this for only `data/Phishing_Email.csv`; the other 25 need an explicit choice.
   Re-check `zenodo_frontiers/code/config.py` for secrets before any re-add; no
   history rewrite (leaked-key history at `8a78ed9`).
3. **`sample1_body.png`:** keep the local version (recommended; functionally
   identical to remote, §4.1).
4. **Push the 120 `.eml` files + `labels.csv`** (recommended: yes, §4.2) or keep
   them local-only.
5. **Push the 13 local-only plots** or treat them as regenerable artifacts (only
   #10/#12 support a paper figure, §4.3).
6. **Remote feature branch fate** after reconciliation, and whether the stale
   local `main` pointer may be moved afterward.
7. **Re-run the corrected latency benchmark on GPU hardware** with a checkpoint
   (needs Kaggle GPU + access to the checkpoint dataset) before any new latency
   claims. Until then the stored "CPU" 9.5 ms (DistilBERT) and 8.31 ms (BiLSTM)
   values remain mislabelled GPU times.
8. **Regenerate the IEEE report and the class presentation PPTX** with the
   corrected values (§4.4).
9. **Approve or reject proceeding to Phase 1.** No Phase 1 work has started.

## 7. Exact list of files changed

**Modified tracked files — this finalization:**

| File | Change |
|---|---|
| `scripts/run_baselines.py` | CPU latency fix (+20) |
| `scripts/run_distilbert_final.py` | CPU latency fix (+14) |
| `src/phishing_xai/baselines.py` | CPU latency fix + `baseline_device_type` / `assert_baseline_on_cpu` helpers (+51) |
| `tests/test_extract.py` | Test-isolation fix (+23 / −, fixture no longer regenerates samples) |

**Modified tracked files — prior approved corrections (unchanged by this phase):**
`README.md`, `decision.md`, `docs/MULTIMODAL_NOTE.md`, `docs/PROJECT_LOG.md`,
`results/RESULTS.md`, `results/distilbert/PLAN.md`.

**Restored (now clean, verified after the final full-suite run):**
`samples/multimodal/sample4_text_pdf_invoice.eml`,
`samples/multimodal/sample5_scanned_pdf.eml`,
`samples/multimodal/sample6_clean_benign.eml`.

**Created (untracked, new):** `PHASE0_FINALIZATION.md` (this file),
`tests/test_latency_device.py` (265 lines, 10 regression tests),
`results/finalization_pytest.log` (raw final full-suite output).

**Updated where new evidence justified it:** `CORRECTION_LOG.md` (§7.1 corrected —
see §8), `TREE_RECONCILIATION.md` (§5 merge refinement — see §8),
`RESEARCH_AUDIT.md` (changelog entry — see §8).

**Not modified:** no raw experiment output (JSON/CSV/NPY/log), no dataset, no
notebook, no stored results JSON, no IEEE report or presentation file, no code
file outside the four listed above. Nothing committed, pushed, merged, rebased,
reset, or force-pushed. No destructive Git operation was performed. The trial
merge in §3.1 ran in a throwaway clone in `/tmp/mergetest` (since deleted) and
was aborted there; local HEAD is still `6a23709`.

## 8. Corrections to earlier documents made in this finalization

1. **`CORRECTION_LOG.md` §7.1 was wrong about the pytest count.** Its line "No
   '122 eval files' or pytest-count claim was found in the PDF" is incorrect: the
   "322 of 329" local-suite claim **is** present in both the DOCX (P63) and the
   PDF (p. 6), and the correct value is **326 of 333**. The "no 122 files" half
   was correct. §7.1 has been corrected, and a sixth leakage mention (§VI, PDF
   p. 11) found in this finalization has been added to the list.
2. **`TREE_RECONCILIATION.md` §5 refined.** A plain merge deletes only
   `data/Phishing_Email.csv` from main; the other 25 remote-only files are kept
   by the merge (absent from the merge-base), so the 26-file question needs an
   explicit owner decision beyond the merge.
3. **`RESEARCH_AUDIT.md` changelog updated.** The CPU-latency bullet now records
   the fix as applied and regression-tested (previously "proposed as text only"),
   the `.eml` mutation is recorded as restored with the test-isolation fix
   applied, and the local pytest baseline now cites the final run (334 passed /
   7 failed / 2 skipped, 343 collected).
