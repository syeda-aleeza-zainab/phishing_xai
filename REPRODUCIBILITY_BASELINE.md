# REPRODUCIBILITY_BASELINE.md — Phase 0 Follow-up, Tasks 4–6

**Date of this baseline:** 2026-12-02
**Repo:** `phishing_xai_impl` (GitHub: `syeda-aleeza-zainab/phishing_xai`)
**Branch / HEAD:** `feature/multimodal-baselines` / `6a237096b72d9a3f92f421328f2f7b88be35e543`
**Author role:** Worker C — Tasks 4 (latency bug), 5 (reproducibility testing), 6 (checkpoint investigation)
**Sources read first:** `RESEARCH_AUDIT.md`, `results/RESULTS.md` (§10 latency, §11.7 testing)

**Scope discipline for this document.** No code was modified, no patch was applied,
no benchmark was re-run in corrected form, no checkpoint was downloaded, regenerated
or trained, nothing was committed or pushed, and Phase 1 was not started. The latency
fix in §2 and the regression test in §2.4 are **proposals in text only**. The only two
files created by this work are this document and the single saved test log
`results/reproducibility_baseline_pytest.log`. No new latency numbers are claimed
anywhere in this document; the only latency figures quoted are values already stored
in repo files, cited as such.

---

## 1. Environment record (Task 5, part 1)

Recorded 2026-12-02 on this VM, before the test run in §3.

| Item | Value |
|---|---|
| OS | Linux `htch-runtime 7.0.0-44-generic #1 SMP PREEMPT_DYNAMIC` x86_64 (GNU/Linux) |
| Python (system `python3`, and `.venv`) | 3.12.3 (`3.12.3 (main, Aug 31 2026, 10:18:26) [GCC 13.3.0]`) |
| pytest | 9.2.0 (`.venv/bin/python -m pytest`; system `python3` has **no** pytest installed, so the venv is required) |
| torch | 2.15.0+cpu (**CPU-only build**) |
| transformers | 5.23.0 |
| scikit-learn | 1.9.1 |
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| pandas | 3.1.1 |
| lime | 0.2.0.1 |
| captum | 0.9.0 |
| pillow | 13.0.0 |
| pytesseract (Python package) | 0.3.13 installed — but the **tesseract binary is NOT installed** (`which tesseract`: not found) |
| pyzbar (Python package) | 0.1.9 installed — but **libzbar is NOT installed** (no `libzbar*` under `/usr/lib/x86_64-linux-gnu/`) |
| transformers_interpret | **NOT installed** (`ModuleNotFoundError: No module named 'transformers_interpret'`) |
| CUDA / GPU | `torch.cuda.is_available()` → **False**; `nvidia-smi` not found — no GPU in this environment |
| git HEAD | `6a237096b72d9a3f92f421328f2f7b88be35e543` |
| git branch | `feature/multimodal-baselines` |
| Working tree at start | Clean except the four pre-existing untracked Phase 0 audit files (`RESEARCH_AUDIT.md`, `EXPERIMENT_INVENTORY.md`, `DATASET_PROVENANCE.md`, `IMPLEMENTATION_PLAN.md`); this work added only this document and the test log named in §3 |

**Environment differences vs the earlier reported runs.** The Kaggle run cited in
`results/RESULTS.md` §1/§11.7 used torch 2.11, transformers 5.20.2, Python 3.13.18, a
Tesla T4 GPU, and tesseract 5.3.4 + libzbar0 installed. This baseline runs on a CPU-only
torch 2.15.0+cpu, transformers 5.23.0, Python 3.12.3, with no tesseract binary, no
libzbar, and no `transformers_interpret`. Those differences explain the failure set in
§3.3; they are environment differences, not code changes.

---

## 2. Task 4 — CPU latency bug investigation (document only)

### 2.1 Verdict: CONFIRMED

The audit's claim is correct, verified from the code itself (not taken on the audit's
word). `scripts/run_distilbert_final.py` times "CPU" latency while the model and its
inputs are still on CUDA, so the recorded "CPU" figure is a second GPU measurement.
The same mislabelling class is present in `scripts/run_baselines.py` and in
`src/phishing_xai/baselines.py::evaluate_baseline`.

### 2.2 Code evidence — `scripts/run_distilbert_final.py`

The latency block is at lines 164–182 (function `run_seed`, lines 102–232). The
device path leading into it:

1. **Line 118 — device is CUDA whenever one exists.**
   `device = get_device()`, and `get_device()` (`src/phishing_xai/utils.py:29-31`) is
   `torch.device("cuda" if torch.cuda.is_available() else "cpu")`. On the Kaggle T4
   runs this is `cuda`.
2. **Lines 125–139 — training runs on that device.**
   `train_distilbert(..., device=device, ...)` trains the model on CUDA.
3. **Lines 141–144 — the wrapper is built on that device.**
   `build_distilbert_wrapper(model, tokenizer, device=device, ...)`.
   `build_distilbert_wrapper` (`src/phishing_xai/baselines.py:1409-1449`) stores the
   device in a mutable holder (`device_holder = {"device": device_obj}`, line 1433),
   closes the wrapper's `predict_proba` lambda over `device_holder["device"]`
   (lines 1438–1441), and keeps the model itself in `extra["_model"]` (line 1447).
4. **Lines 164–168 — the "CPU" timing, with no device switch before it.**
   ```python
   latency["cpu"] = measure_latency(wrapper.predict_proba, test_texts, n=200)
   latency["cpu"]["device"] = "cpu"
   ```
   There is no `wrapper.set_device(torch.device("cpu"))` (or any other device move)
   between the wrapper's construction and this call. The `"device": "cpu"` entry is
   a hardcoded string written *after* the timing; it asserts a device, it never
   verifies one.
5. **Lines 175–182 — the GPU branch, and only afterwards a move to CPU.**
   The GPU branch calls `wrapper.set_device(torch.device("cuda"))` (line 176) —
   a no-op, since the wrapper was already on CUDA — and the `finally` at line 182
   (`wrapper.set_device(torch.device("cpu"))`) is the **first** time the wrapper is
   ever moved to CPU, i.e. after both timings have already happened.
6. **Why the timing follows the holder, not the label.**
   `measure_latency` (`src/phishing_xai/baselines.py:478-503`) has no device logic
   at all: it just calls the supplied `predict_proba` function and times it. The
   call goes to `distilbert_predict_proba` (`baselines.py:1378-1406`), which does
   `model.to(device)` (line 1389) and moves the inputs with `.to(device)` (lines
   1402–1403) using the device it is handed — which is `device_holder["device"]`,
   still `cuda` at the "CPU" step. `BaselineModel.set_device`
   (`baselines.py:922-934`) is the only thing that changes the holder
   (`holder["device"] = device`, line 931) and moves the model (`model.to(device)`,
   line 934); it is never called before the CPU timing.

**Stored smoking-gun evidence.** All three per-seed `metrics.json` files written by
this script record a "CPU" median that is, to within noise, identical to the "GPU"
median from the same run — which is what a double GPU measurement looks like, and is
not what a real CPU measurement looks like (the correctly measured CPU figure is
118.62 ms, see §2.3):

| Seed | `latency_ms_per_email.cpu` median (ms) | `latency_ms_per_email.gpu` median (ms) | File |
|---|---|---|---|
| 42 | 9.5624 | 9.5473 | `results/distilbert/seed_42/metrics.json` |
| 1 | 9.5886 | 9.5368 | `results/distilbert/seed_1/metrics.json` |
| 7 | 9.4896 | 9.6185 | `results/distilbert/seed_7/metrics.json` |

The CPU/GPU medians differ by 0.02–0.13 ms (0.2–1.3%) in all three seeds. A genuine
CPU-vs-GPU gap for this model is ~12x (see §2.3).

### 2.3 Where the correct numbers came from

The trusted DistilBERT CPU figure, 118.62 ms/email (median of 200, batch 1), is in
`results/distilbert/latency/latency_explain_time.json`, produced by
`scripts/run_latency_explain_time.py`, which is the one script that switches device
properly: it loops `(("gpu", "cuda"), ("cpu", "cpu"))` and calls
`distilbert.set_device(torch.device(device))` before each timing (lines 209–233;
same pattern for RoBERTa at lines 154–176 and BiLSTM at lines 178–201). That file
also contains a second RoBERTa measurement (GPU 17.83 / CPU 234.58 ms) alongside the
rerun values used in `results/RESULTS.md` §10 (RoBERTa GPU 15.50 / CPU 242.50 ms).
No new latency number is measured or claimed in this document; 118.62 ms is quoted
only as an already-stored value, for the scale comparison (118.62 / 9.56 ≈ 12.4x —
the size of the error the bug introduces).

### 2.4 Same mislabelling class elsewhere

**`src/phishing_xai/baselines.py:1940-1942` (`evaluate_baseline`).** The function
stores `measure_latency(model.predict_proba, texts, n=latency_n)` under the key
`latency_cpu_ms` with no device switch before the call. Torch baselines are trained
on CUDA, so on a GPU run the stored "CPU" latency is GPU time. The callers in
`scripts/run_baselines.py` confirm the ordering: `evaluate_baseline` is called at
lines 467 (sklearn) and 489 (BiLSTM/CNN), and the GPU-timing block at lines 498–505
(`model.set_device(torch.device("cuda"))`, time, `finally: set_device(cpu)`) runs
*after* `evaluate_baseline`, so it cannot repair the label. Stored consequence:
`results/baselines/baseline_results.json` records a BiLSTM `latency_cpu_ms_median`
of 8.31 ms, against the trusted 19.90 ms from the latency script — the same class of
error, in the same direction. Mitigation noted in the audit and confirmed here:
`measure_latency` itself is approximately valid as a timer (the predict paths end in
`.cpu().numpy()`, e.g. `baselines.py:868`, `:1403`, which synchronises implicitly);
it is the *labels* that are wrong, not the timing primitive.

**`scripts/run_baselines.py:332-347` (DistilBERT block).** The identical bug, in the
other DistilBERT driver: `result["latency_cpu_ms"] = measure_latency(
wrapper.predict_proba, test_texts, n=200)` (line 336) is measured on the wrapper
built with `device=device` (line 311, where `device` is CUDA on Kaggle), and only
afterwards does the GPU branch call `wrapper.set_device(torch.device("cuda"))`
(line 342, again a no-op) with a `finally: set_device(cpu)` (line 347). Any future
run of `run_baselines.py --models distilbert` re-emits a GPU time labelled CPU, just
as `run_distilbert_final.py` does.

**Scope note.** `RobertaScorer` (`baselines.py:2491`) and `DistilBertScorer`
(`baselines.py:2542`) have no `set_device` method at all (audit B-7); device
switching for those scorers works only via the `BaselineModel` wrappers or separate
loads. That is a related gap, not part of the minimal fix below.

### 2.5 Minimal-fix proposal (text only — NOT applied)

The smallest change that makes CPU timing actually run on CPU, for
`scripts/run_distilbert_final.py`, function `run_seed`, lines 164–168: insert one
device switch plus one device assertion immediately before the CPU timing, i.e.
change

```python
latency["cpu"] = measure_latency(wrapper.predict_proba, test_texts, n=200)
latency["cpu"]["device"] = "cpu"
```

to (proposed text only)

```python
wrapper.set_device(torch.device("cpu"))
assert next(model.parameters()).device.type == "cpu"  # fail loudly, never mislabel
latency["cpu"] = measure_latency(wrapper.predict_proba, test_texts, n=200)
latency["cpu"]["device"] = "cpu"
```

`model` is already in scope in `run_seed` (returned by `train_distilbert` and popped
at line ~140). The GPU branch (lines 175–182) then needs no change: it already calls
`set_device(cuda)` before timing and restores CPU in its `finally`. The same
one-line insertion (`wrapper.set_device(torch.device("cpu"))` before the CPU
`measure_latency` call, plus the same assertion) is the minimal fix for the
identical block in `scripts/run_baselines.py:332-347`. For
`evaluate_baseline` (`baselines.py:1940-1942`), the minimal honest change is
either (a) have each caller set the device to CPU and assert it before calling
`evaluate_baseline`, or (b) rename the stored key to the device-agnostic
`latency_ms` unless the caller can prove the device — option (a) is preferred
because it preserves the existing key and fixes the measurement rather than the
label. Concretely, in `run_baselines.py` the BiLSTM/CNN path should call
`model.set_device(torch.device("cpu"))` (with the same parameter-device assertion)
before line 489's `evaluate_baseline` call; sklearn models are CPU-only, so their
`latency_cpu_ms` label is already correct and needs no change.

What this proposal deliberately does **not** include: no rewrite of the benchmarking
pipeline, no change to `measure_latency` itself (it is correct as a timer), no
re-timing of any model, and no new latency claims. After the fix is applied, the
affected numbers must be re-measured by re-running the scripts on GPU hardware;
the stored 9.5x ms "CPU" values in the three `seed_*/metrics.json` files and the
8.31 ms BiLSTM value in `baseline_results.json` must be treated as mislabelled GPU
times until then (the trusted replacements already exist in the latency JSONs cited
in §2.3, not in this document's measurements).

### 2.6 Regression-test proposal (text only — NOT written or run)

A test that **fails on the current code and passes with the fix in §2.5**.
Preferred form (device assertion, robust and environment-independent in its logic,
GPU-gated in execution):

- New test, e.g. `tests/test_latency_device.py::test_cpu_latency_runs_on_cpu`,
  marked to skip when CUDA is unavailable (`pytest.mark.skipif(not
  torch.cuda.is_available())`).
- It builds a small DistilBERT wrapper on CUDA exactly as `run_seed` does
  (`build_distilbert_wrapper` with `device=torch.device("cuda")`), then executes
  the same two steps the script performs for its "CPU" timing — i.e. it calls the
  wrapper's `predict_proba` through `measure_latency` — but wraps `predict_proba`
  so it records `next(model.parameters()).device.type` at call time.
- It asserts the recorded device during the CPU-timing call is `"cpu"`.
- On the current code the assertion fails (recorded device is `"cuda"`, because no
  `set_device(cpu)` precedes the call); with the §2.5 fix it passes.

A weaker, supplementary assertion that may accompany it: on CUDA hardware, the
CPU-timed median for a transformer should be several times the GPU-timed median
(e.g. CPU ≥ 3× GPU); on current code the two medians are ~equal (~9.5 ms vs
~9.5 ms), so this also fails now and passes after the fix. This ratio check is
environment-sensitive and should be a secondary assertion only, never the sole
gate — the device assertion is the deterministic one. A purely static guard (assert
that the source of `run_distilbert_final.py` contains a `set_device(... "cpu")`
before the CPU `measure_latency` call) is also possible but is a weaker substitute
for the behavioural test above, not a replacement for it.

---

## 3. Task 5 — Reproducibility and testing (full suite run once)

### 3.1 Test command

Documented command, from `README.md:16` and `README.md:144`:

```bash
cd /home/hatch/workspace/phishing_xai_impl
.venv/bin/python -m pytest tests/ -q
```

Run from the repo root, exactly as documented. The system `python3` cannot run it
(no pytest installed there), so the `.venv` interpreter is part of the command.
No flags were added and no test was deselected. No code was changed to make tests
pass.

### 3.2 Result

| Item | Value |
|---|---|
| Run started (UTC) | 2026-12-02 13:39:52Z |
| Run ended (UTC) | 2026-12-02 13:44:45Z |
| pytest time | 288.21 s (4 min 48 s) |
| Wall-clock time (whole command) | 4 min 53 s |
| Collected | **333** (321 `def test_` functions on disk across 24 files; +12 from parametrisation) |
| **Passed** | **326** |
| **Failed** | **7** |
| Skipped | 0 |
| Errored | 0 |
| Warnings | 5 |
| Exit code | 1 (failures present) |
| Raw log | `results/reproducibility_baseline_pytest.log` (187 lines, complete output) |

**GPU-dependent tests:** none were skipped and none were attempted on GPU, because
there are none to skip — no test in the suite is gated on CUDA (no `skipif` /
`pytest.mark.skip` CUDA markers anywhere under `tests/`; the only `cuda` mentions
are incidental string/device values in `test_data_and_augment.py:221`,
`test_report.py:83` and `test_system_complexity_report.py:46`). The whole suite ran
on CPU in this environment, including `tests/test_ig_cudnn_eval.py`. A GPU run of
the suite has therefore **not** been baselined here; that remains unmeasured.

**Network / Kaggle access:** no test failed for network reasons, no test is
documented as needing Kaggle access, and the suite ran to completion locally. No
claim is made about whether any individual test touched the network.

**Warnings (5):** a `FutureWarning` for the deprecated `fitz` API
(`import pymupdf` instead), and sklearn `UndefinedMetricWarning` /
`UserWarning` (single-class `y_true` in ROC-AUC / recall) from the OOD smoke tests
in `tests/test_ood_eval.py`. None is a failure.

### 3.3 Failure list (all 7)

Every failure is an environment mismatch, not a code failure. Each was already
predicted by the environment record in §1.

| # | Test | Short error | Cause (verified) |
|---|---|---|---|
| 1 | `tests/test_sanity.py::test_environment_sanity` | `AssertionError: Python version must be 3.10`; `assert (3, 12) == (3, 10)` | Test asserts Python == 3.10 exactly (`tests/test_sanity.py:3`); this env runs 3.12.3. Same failure as the Kaggle run (Python 3.13.18 there). Audit B-6. |
| 2 | `tests/test_explain_and_resumability.py::test_captum_vs_transformers_interpret_tiny_model` | `AssertionError: Primary transformers-interpret explainer should be initialized`; `TransformerExplainer.ti_explainer is None` | `transformers_interpret` is not installed in this env, so the TI explainer cannot initialise and the Captum fallback path is exercised instead. |
| 3 | `tests/test_extract.py::test_sample1_image_only_ocr_and_boxes` | `AssertionError: assert 'account' in ''` — OCR text is empty | Tesseract binary not installed; log shows `Tesseract OCR binary not found ... skipping OCR for this image` (`extract.py:302`). |
| 4 | `tests/test_extract.py::test_sample2_text_and_inline_button_ocr` | `AssertionError: assert 'verify' in ''` — OCR text is empty | Same tesseract cause as #3. |
| 5 | `tests/test_extract.py::test_sample3_qr_code_decode` | `assert 0 == 1` — zero QR codes decoded | libzbar not installed; log shows `pyzbar unavailable (Unable to find zbar shared library); skipping pyzbar QR decode` (`extract.py:348`). |
| 6 | `tests/test_extract.py::test_sample5_scanned_pdf_ocr_fallback` | `AssertionError: assert ('urgent' in '' or 'transfer' in '')` — OCR text is empty | Same tesseract cause as #3. |
| 7 | `tests/test_extract.py::test_draw_lita_boxes_on_sample1_image` | `assert 0 > 50` — zero non-white pixels in the drawn-boxes image | Downstream of #3: with no OCR boxes, nothing is drawn. |

No other test failed. In particular, all DistilBERT checkpoint save/load tests, the
LITA alpha tests, the verdict-generator tests and the multimodal fusion tests pass
on CPU in this environment.

### 3.4 Prior counts: 322/7 and 309/7 are unsubstantiated

Stated plainly, as required: the previously reported local counts — **322 passed /
7 failed** (brief; `results/distilbert/PLAN.md:46`) and **309 passed / 7 failed**
(`results/RESULTS.md:195`, `README.md`, `decision.md`) — have **no saved log
supporting them** and must not be cited as established. This is the audit's finding
(C-3, C-9) and it stands: the only saved local log before this baseline was
`.impl_logs/full_suite_6b5.log` (2026-11-19, 245 passed / 2 failed, an older
partial run), and 322 + 7 = 329 cannot be reconciled with the 321 test functions
on disk (nor with the 333 collected here, which includes parametrisation). The
Kaggle count, 315 passed / 1 failed (316 collected), **is** evidenced, by
`experiments/modern_phishing_ood/logs/kaggle_pytest_report.md`. This run —
**326 passed / 7 failed, 333 collected, log saved at
`results/reproducibility_baseline_pytest.log`** — is the first saved-log local
full-suite result. Note the collection totals differ across runs (316 on Kaggle
2026-11-20 vs 333 here), so the counts are not directly comparable as "more/fewer
passing"; the comparable fact is the failure *set*, which is identical in kind in
all three runs (sanity + `transformers_interpret` + 5 OCR/QR, all environmental).

---

## 4. Task 6 — Checkpoint and artifact investigation

### 4.1 Ground facts (checked, not assumed)

- `find . -path ./.venv -prune -o -name "*.pt" -print` → **zero `.pt` files anywhere
  in the repo** (working tree, excluding the venv).
- `git log --all --oneline -- "*.pt"` → **no `.pt` file was ever committed in any
  branch of this repo's history**. The same holds per path:
  `git log --all -- results/best_model.pt`,
  `results/bilstm/best_bilstm.pt`, and each
  `results/distilbert/seed_*/best_distilbert.pt` all return empty, and
  `git ls-tree -r HEAD` lists no `.pt` file.
- This is by design: `*.pt` is gitignored (`.gitignore:58`), and
  `results/best_model.pt` is listed explicitly (`.gitignore:88-89`).
- What *does* exist locally in the checkpoint directories: `results/distilbert/seed_42/`,
  `seed_1/`, `seed_7/` each contain only `metrics.json`, `test_pred.npy` and
  `test_prob.npy` (no checkpoint, no `tokenizer/`, no `config.json`).
  `results/bilstm/` contains `tuning.json`, `alpha_ablation.json`,
  `faithfulness.json`, `multimodal_eval.json` and `explanations/` — no
  `best_bilstm.pt`. `results/` contains no `best_model.pt`.
- Documented off-repo locations (README.md:14, `results/RESULTS.md` §1/§4): the
  RoBERTa checkpoint lives in the **private Kaggle dataset
  `syedaaleezazainab/phishing-xai-checkpoint`** (v1) and the DistilBERT
  checkpoints in the **private Kaggle dataset
  `syedaaleezazainab/phishing-xai-distilbert-checkpoint`**. Neither dataset's
  existence or contents is verifiable from this checkout, and neither was
  downloaded in this task.
- Out-of-repo staging, observed by listing only (not downloaded, not copied):
  `~/workspace/kaggle_uploads/results_v8/results/bilstm/best_bilstm.pt` **exists**
  (alongside `bilstm_seed{1,42,7}_test_prob.npy` / `test_pred.npy`). No
  `best_model.pt` was seen at the top level of that staging tree; its full
  contents were not exhaustively searched in this task.

### 4.2 Checkpoint table — scripts that expect a checkpoint

"Exists locally" means the default path exists in this checkout right now.
"In Git history" means `git log --all -- <path>` returns any commit (all rows: no).
"Reproducible from available files" means: can the script's primary experiment be
re-run from what is in this checkout, without downloading anything?

| # | Script | Expected checkpoint path(s) (default) | Exists locally? | In Git history? | Other artifact location | Reproducible from available files? |
|---|---|---|---|---|---|---|
| 1 | `scripts/run_ablation.py` | `results/best_model.pt` (`--model_path`; for `--model distilbert`, a `best_distilbert.pt` artefact) | No | No | Kaggle `phishing-xai-checkpoint` (RoBERTa) / `phishing-xai-distilbert-checkpoint` (DistilBERT), private, not verified here | **No, as a detection experiment.** Missing checkpoint does **not** stop the script: its own `load_model_and_tokenizer` (`:57-70`) silently falls back to untrained `roberta-base` and logs only an info line. Any numbers it then produces are pipeline-demonstration output, not detection evidence. |
| 2 | `scripts/run_faithfulness.py` | `results/best_model.pt` (`--model_path`; same DistilBERT variant as #1) | No | No | Same Kaggle datasets as #1 | **No.** Same silent untrained-base fallback as #1 (`:59-72`). |
| 3 | `scripts/run_explain.py` | `--checkpoint_path` (default `None` → `load_scorer("roberta")` → `resolve_default_checkpoint()` → `results/best_model.pt`) | No | No | Same Kaggle datasets as #1 | **Partly.** RoBERTa path raises `FileNotFoundError` via `load_trained_roberta` (no fallback unless explicitly allowed). TF-IDF/BiLSTM paths need no checkpoint — they fit on the real train split. |
| 4 | `scripts/run_multimodal_predict.py` | `results/best_model.pt` (Kaggle: first `/kaggle/input/*/best_model.pt`, else `/kaggle/working/results/best_model.pt`); `--checkpoint` override | No | No | Kaggle `phishing-xai-checkpoint`, private, not verified here | **No, for the RoBERTa path.** Raises `FileNotFoundError` unless `--allow_pretrained_fallback` is passed, in which case it runs on untrained base `roberta-base` with a loud warning (not detection evidence). TF-IDF/BiLSTM/rule-based paths need no checkpoint. |
| 5 | `scripts/run_multimodal_eval.py` | Same default resolution as #4 (`results/best_model.pt` locally) | No | No | Same as #4 | **No, for the RoBERTa path.** Exits with code 2 unless `--allow_pretrained_fallback` (then untrained base, labelled not evidence). TF-IDF/BiLSTM/rule-based paths need no checkpoint; DistilBERT path raises on a missing artefact (never refits, never falls back). |
| 6 | `scripts/run_multimodal_faithfulness.py` | `results/best_model.pt` (`--checkpoint`, default `REPO_ROOT / "results" / "best_model.pt"`) | No | No | Same as #4 | **No, for the RoBERTa path.** Exits with code 2 unless `--allow_pretrained_fallback` (then untrained base). |
| 7 | `scripts/run_baselines.py` | `results/best_model.pt` (`--checkpoint`, only for `--models roberta_eval`); also *produces* `best_bilstm.pt` / `best_cnn.pt` / `best_tfidf_*.pt` and per-seed `best_distilbert.pt` | No | No | Same as #4 for RoBERTa; BiLSTM artefact exists only in out-of-repo v8 staging (`~/workspace/kaggle_uploads/results_v8/results/bilstm/best_bilstm.pt`) | **Partly.** `roberta_eval` cannot run without the checkpoint. All other models train/refit from the data in-repo (subject to the tuning-config caveat: runner defaults differ from the reported tuned configs, audit B-4/M-9). |
| 8 | `scripts/run_latency_explain_time.py` | Three defaults: `results/best_model.pt` (RoBERTa), `results/bilstm/best_bilstm.pt` (BiLSTM), `results/distilbert/seed_42/best_distilbert.pt` (DistilBERT) | No (all three) | No (all three) | RoBERTa/DistilBERT: Kaggle datasets as #1. BiLSTM: v8 staging copy only (see §4.1). | **No.** Every block loads a checkpoint; none can run from this checkout. This is the script that produced the trusted latency numbers (§2.3) — it cannot be re-run here. |
| 9 | `scripts/run_robustness_loaded.py` | Same three defaults as #8 | No (all three) | No (all three) | Same as #8 | **No, for the loaded-checkpoint models.** RoBERTa/DistilBERT/BiLSTM loaded evaluation cannot run; TF-IDF models refit on the train split instead. |
| 10 | `experiments/modern_phishing_ood/scripts/run_ood_eval.py` | Same three defaults as #8 (`--roberta_checkpoint`, `--distilbert_checkpoint`, `--bilstm_checkpoint`) | No (all three) | No (all three) | Same as #8 | **No, for the checkpoint models.** The OOD evaluation of RoBERTa/DistilBERT/BiLSTM cannot be re-run from this checkout; only the analysis of the already-saved per-email prediction CSVs can. |
| 11 | `scripts/run_distilbert_final.py` | *Produces* `results/distilbert/seed_<n>/best_distilbert.pt` (+ `tokenizer/`, `config.json`, per-epoch `latest_checkpoint.pt`); `--resume` expects `latest_checkpoint.pt` | No — none of the three `best_distilbert.pt` files, and no `latest_checkpoint.pt`, exists locally | No | DistilBERT checkpoints: Kaggle `phishing-xai-distilbert-checkpoint`, private, not verified here | **Yes, by retraining** (it is a training driver, not a checkpoint consumer). It needs the tuning config (`results/distilbert/tuning/results.json`, itself absent from the repo — audit B-4) or explicit `--batch_size/--lr/--epochs`. Whether `--resume` with a missing `latest_checkpoint.pt` fails or restarts fresh was **not verified** in this task. |
| 12 | `scripts/run_train.py` | *Produces* `results/best_model.pt` (default `--output_dir results`); `--resume` expects `latest_checkpoint.pt` | No `best_model.pt`; no `latest_checkpoint.pt` | No | RoBERTa checkpoint: Kaggle `phishing-xai-checkpoint`, private, not verified here | **Yes, by retraining** (training driver). Same `--resume` behaviour caveat as #11 (not verified). Runner defaults (epochs 5 / batch 32 / lr 2e-5) do not match the reported tuned config (batch 8 / lr 1e-5 / epochs 3), so a naive rerun trains a different model (audit M-9). |

**Count: 10 scripts expect a missing checkpoint to run their primary path**
(#1–#10 above). Two further scripts (#11, #12) produce checkpoints and expect one
only when `--resume` is passed. `tune_distilbert.py` and `tune_bilstm.py` are not
in the table: they do not load checkpoints (trial checkpoints are explicitly not
saved). `src/phishing_xai/baselines.py` is library code, not a script: its
`load_scorer` / `load_distilbert_model` / `load_baseline_model` are the loading
entry points the table's scripts call, with the guard behaviour documented in the
table (DistilBERT raises on a missing/wrong-kind checkpoint and is never refit or
run from base weights; RoBERTa raises unless fallback is explicitly allowed;
TF-IDF/BiLSTM fit on the train split when no artefact is given).
`tests/test_distilbert_checkpoint.py` is also not in the table: it creates its own
temporary checkpoints under `tmp_path` and does not expect any repo checkpoint.

**Headline checkpoint findings.**

- `results/best_model.pt` (RoBERTa) is the default checkpoint for **7 scripts**
  (#1–#6 and #8–#10 via the shared default, plus #7 for `roberta_eval`) and exists
  nowhere in this checkout or in git history. Every RoBERTa loaded-checkpoint
  experiment is therefore not reproducible from the repo alone.
- `results/distilbert/seed_*/best_distilbert.pt` (all three seeds) is expected by
  #8, #9, #10 and is produced by #11 — absent for all three seeds, never
  committed. The DistilBERT loaded-checkpoint experiments are not reproducible
  from the repo alone.
- `results/bilstm/best_bilstm.pt` is expected by #8, #9, #10 and produced by #7 —
  absent from the repo and from git history; the only copy found is the out-of-repo
  v8 staging file. The BiLSTM loaded-checkpoint experiments are not reproducible
  from the repo alone.
- No CNN artefact exists anywhere (audit §2; `run_robustness_loaded.py:28` says
  so explicitly), so there is no CNN checkpoint path to tabulate.
- The two silent-fallback scripts (#1, #2) are the sharpest reproducibility risk
  in the table: unlike #4–#6, which fail loudly or warn loudly, they proceed on
  untrained `roberta-base` behind a single info-level log line. Any future
  ablation/faithfulness run from a fresh checkout would silently produce
  non-evidence numbers.

---

## 5. What this baseline does and does not establish

**It does establish:**

- The CPU-latency bug in `run_distilbert_final.py` is real and still live in the
  code at HEAD, with the mechanism traced to the device holder and the stored
  per-seed metrics as corroboration (§2). The same class is live in
  `run_baselines.py` and `evaluate_baseline`.
- A minimal fix and a regression test, as text proposals only (§2.5, §2.6). Neither
  has been applied, written, or run.
- A saved-log local full-suite result for this exact checkout and environment:
  **326 passed / 7 failed / 0 skipped / 0 errored, 333 collected, 288.21 s**,
  with all 7 failures traced to environment gaps (§3). The log is at
  `results/reproducibility_baseline_pytest.log`.
- That the earlier local counts 322/7 and 309/7 are unsubstantiated (no log), and
  that this run is the first logged local full-suite result (§3.4).
- That **no model checkpoint of any kind exists in the repo or in its git
  history**, that 10 scripts expect a missing checkpoint for their primary path,
  and exactly which experiments can and cannot be re-run from the checkout (§4).

**It does not establish:**

- Any new latency figure. The 9.5x ms "CPU" values are mislabelled GPU times;
  the trusted replacements (DistilBERT CPU 118.62 ms, etc.) are quoted only as
  already-stored values from the latency JSONs, not as measurements made here.
- That the test suite passes on GPU, or on any other Python/torch/transformers
  combination. The suite was run once, on CPU, on the versions in §1. The 7
  failures would disappear on an environment with Python 3.10 (or a fixed sanity
  test), `transformers_interpret`, tesseract and libzbar installed — that is a
  prediction, not a result; it has not been run.
- That the Kaggle checkpoint datasets contain the checkpoints they are said to
  contain, or that any checkpoint-dependent experiment reproduces from them. They
  were not accessed.
- That `--resume` in `run_train.py` / `run_distilbert_final.py` fails or restarts
  fresh when `latest_checkpoint.pt` is missing (not verified).
- Anything about Phase 1 work. No Phase 1 work was started.

---

## Appendix — exact commands run in this task (read-only except the two created files)

```bash
cd /home/hatch/workspace/phishing_xai_impl
git rev-parse HEAD; git branch --show-current; git status --short
python3 --version
.venv/bin/python -c "import torch, transformers, sklearn, numpy; ..."
.venv/bin/python -m pytest tests/ -q > results/reproducibility_baseline_pytest.log 2>&1
grep -rn --include="*.py" -E "\.pt|best_model|checkpoint" scripts/ src/
find . -path ./.venv -prune -o -name "*.pt" -print
git log --all --oneline -- "*.pt"
git log --all --oneline -- results/best_model.pt results/bilstm/best_bilstm.pt results/distilbert/seed_42/best_distilbert.pt
```

Files created: `REPRODUCIBILITY_BASELINE.md` (this file, repo root) and
`results/reproducibility_baseline_pytest.log` (single saved test log). No other
file was created, modified, or deleted.
