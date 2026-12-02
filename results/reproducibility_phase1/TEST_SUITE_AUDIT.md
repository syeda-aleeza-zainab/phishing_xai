# Stage E — Test Suite and Software Integrity Audit

Phase 1 (Reproducibility and Computational Complexity Audit), Stage E.
Repo: `/home/hatch/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`.
Date: 2026-12-03 (runs 19:06–19:24 PKT; times below are UTC as logged by pytest).
Auditor: Stage E worker. No training, no Kaggle/GPU work, no Git operations, no
changes to the presentation, defence pack, or IEEE report were made in this stage.

## 1. Runs and environment

Command (both runs, from the repo root):

```
.venv/bin/python -m pytest tests/ -q
```

Raw log of the certification run: `results/reproducibility_phase1/phase1_pytest.log`.

Environment (same for both runs; CPU-only machine):

| Item | Value |
|---|---|
| Python | 3.12.3 (GCC 13.3.0) |
| pytest | 9.2.0 |
| torch | 2.15.0+cpu, `torch.cuda.is_available()` is `False` |
| transformers | 5.23.0 |
| scikit-learn | 1.9.1 |
| numpy | 2.5.5 |
| pandas | 3.1.1 |
| scipy | 1.18.1 |
| captum | 0.9.0 |
| lime | 0.2.0.1 |
| transformers-interpret | **absent in run 1; 0.10.0 installed before run 2** (see §3.1) |
| tesseract (system binary) | 5.3.4 at `/usr/bin/tesseract` |
| libzbar (system library) | `libzbar.so.0` present |
| Checkpoints (`.pt`) in repo (excluding `.venv`) | **0 files** — `find . -name "*.pt" -not -path "./.venv/*"` returns nothing |

### 1.1 Results vs historical

| Run | Collected | Passed | Failed | Skipped | Duration |
|---|---|---|---|---|---|
| Historical, as stated in the Stage E brief | 343 | 334 | 7 | 2 | 321.03 s |
| Historical, `results/finalization_pytest.log` (2 Dec 2026, 14:09) | 343 | 334 | 7 | 2 | 239.49 s |
| Older, `results/reproducibility_baseline_pytest.log` (2 Dec 2026, 13:44) | 333 | 326 | 7 | 0 | 288.21 s |
| **Run 1, this stage, pre-fix (2 Dec 19:06 UTC)** | **345** | **341** | **2** | **2** | **506.15 s** |
| **Run 2, this stage, post-fix certification (2 Dec 19:20 UTC)** | **353** | **351** | **0** | **2** | **241.16 s** |

Notes on the comparison:

- The brief's "321.03 s" does not match either log on disk (239.49 s in the
  finalization log, 288.21 s in the baseline log). The 334/7/2/343 counts do
  match the finalization log exactly, so the counts are treated as the
  historical reference and the 321.03 s figure as unverifiable.
- Run 1 already improved on history before any fix: 7 failures → 2. The 5
  extract failures from the historical run do not reproduce in the current
  environment (see §3.2). Run 1 collected 345 tests vs the historical 343
  (+2). The finalization log records no per-file collection, so the exact
  +2 source cannot be proven retroactively. The plausible source is
  `tests/test_system_complexity_report.py`, which was edited after the
  finalization run (mtime 17:30 vs log 14:09) and now contains 18 tests; the
  per-file collection for the current tree is recorded in §5.
- Run 1 took 506.15 s vs ~240 s for the other runs because this worker ran
  parallel probes (OCR/QR checks, pip, curl) on the same 1.5 shared CPUs
  while the suite ran. Run 2, with no parallel work, took 241.16 s, in line
  with the historical 239.49 s. Duration differences are contention, not a
  suite change.
- Run 2 collected 353 tests: 345 + 8 new regression tests added in §4.
  **Final certified result: 351 passed, 0 failed, 2 skipped.**

## 2. Test-isolation verification

### 2.1 The `test_extract.py` fixture fix is present and effective

`tests/test_extract.py`, module-scoped autouse fixture
`ensure_multimodal_samples` (lines 21–31): it only checks that the six
committed `.eml` samples exist in `SAMPLES_DIR` and fails fast if any is
missing. It no longer imports or calls `generate_samples`. The old
behaviour (calling `generate_samples(SAMPLES_DIR)` at import time) rewrote
the embedded PDFs with fresh random document IDs on every run, mutating
tracked files. Verified by reading the file and by `git diff`
(`tests/test_extract.py` vs HEAD shows exactly this change, uncommitted
from an earlier stage, still in the working tree).

### 2.2 `git status` before vs after — the suite modifies nothing

- Baseline captured before run 1:
  `results/reproducibility_phase1/git_status_before.txt`.
- Captured after run 2:
  `results/reproducibility_phase1/git_status_after.txt`.
- `diff` of the two files shows exactly five lines, all of which are this
  stage's own changes (see §4): `M scripts/run_ablation.py`,
  `M scripts/run_explain.py`, `M scripts/run_faithfulness.py`,
  `M tests/test_sanity.py`, `?? tests/test_checkpoint_fallback_warning.py`.
  No other tracked file changed.
- `git status --porcelain -- samples/multimodal/ data/` is empty after the
  runs: no sample or dataset file was modified. `data/` is untracked
  (gitignored) and also unchanged.
- All other `M` entries in `git status` (e.g. `README.md`,
  `results/RESULTS.md`, `tests/test_system_complexity_report.py`) were
  already present in the before-snapshot; they are pre-existing working-tree
  changes from earlier stages, not effects of the test runs.

### 2.3 Named fixtures verified present and passing

- Latency regression tests, `tests/test_latency_device.py`: 10 tests
  collected; targeted run
  `pytest tests/test_latency_device.py tests/test_system_complexity_report.py -q`
  gives 8 passed + 2 skipped in that file (see below).
- Verdict-generator fix tests, `tests/test_system_complexity_report.py`:
  **18 tests collected, all 18 passed.** The Stage E brief states "28 tests"
  for this file; the file actually contains 18 `def test` functions
  (verified by grep and by `--collect-only`). The "28" figure in the brief
  is wrong; nothing is missing — 18/18 pass.
- The 2 skipped tests in the full suite are the only `skipif` markers in
  `tests/`: `tests/test_latency_device.py:62`,
  `pytest.mark.skipif(not CUDA_AVAILABLE, ...)` — both CUDA-gated latency
  tests, correctly skipped on this CPU-only machine. They are not failures.

## 3. Per-failure classification

Historical run (finalization log): 7 failures. This stage's run 1: 2 failures.
Each was investigated individually; none was labelled "environment" without
evidence.

### 3.1 `test_captum_vs_transformers_interpret_tiny_model` — missing dependency (FIXED)

- Location: `tests/test_explain_and_resumability.py:60`.
- Failure: `assert explainer.ti_explainer is not None` — the
  `TransformerExplainer` fell back to Captum because
  `transformers_interpret` was not importable. Log line:
  `Could not initialize transformers-interpret (No module named
  'transformers_interpret'); using Captum fallback.`
- Evidence: `transformers-interpret>=0.10.0` is a declared direct dependency
  (`pyproject.toml:17`, `requirements.txt`) and the package `phishing-xai`
  0.1.0 is installed in the venv, but `pip show transformers-interpret`
  reported "Package(s) not found". `pip check` still passed because the
  missing package left no metadata to check — i.e. the venv was built
  without a declared dependency and nothing flagged it.
- Compatibility check before installing: downloaded the
  `transformers-interpret==0.10.0` wheel (latest release; the project is
  unmaintained since ~2022) to `/tmp` and imported it against the installed
  transformers 5.23.0 — it imports cleanly (one `SyntaxWarning` only).
  Its declared `transformers>=3.0.0` has no upper bound.
- Fix: installed `transformers-interpret==0.10.0` into `.venv` with
  `--no-deps`, so no other package was touched. Verified: the single test
  then passes (`1 passed in 12.04s`), and the explain-related files still
  pass in full (`test_explain_and_resumability.py`,
  `test_explain_and_lita.py`, `test_faithfulness_and_ablation.py`:
  20 passed). Note the TI-vs-Captum parity assertion (Spearman > 0.9)
  passing means installing TI also re-enabled the primary-explainer code
  path in those tests with no regression.
- Residual (open, §6.1): TI's declared `ipython` requirement is unmet
  (`pip check` now reports it). `ipython` was never installed in this venv
  and TI imports and runs without it on the paths used here.

### 3.2 Five `test_extract.py` failures in the historical run — environment incompatibility at that time, resolved now (NOT code defects)

Historical failures (finalization log, all with the same signature):

| Test | Historical failure |
|---|---|
| `test_sample1_image_only_ocr_and_boxes` | `assert 'account' in ''` — OCR text empty |
| `test_sample2_text_and_inline_button_ocr` | `assert 'verify' in ''` — OCR text empty |
| `test_sample3_qr_code_decode` | `assert 0 == 1` — no QR part decoded |
| `test_sample5_scanned_pdf_ocr_fallback` | `assert ('urgent' in '' or 'transfer' in '')` — OCR text empty |
| `test_draw_lita_boxes_on_sample1_image` | `assert 0 > 50` — no red box pixels (consequence of empty OCR boxes) |

- Classification: environment incompatibility (system OCR/QR binaries
  unavailable or unconfigured when that run executed), not implementation
  defects. Evidence:
  - The failure mode is exactly the code's documented no-binary graceful
    degradation: `ocr_image` returns `{"text": "", "boxes": []}` when no
    tesseract binary is found (see the `test_b7_missing_tesseract_graceful_skip`
    test in the same file, which asserts that behaviour), and all five
    failures are downstream consequences of empty OCR output (the QR test
    fails the same way when no QR decoder backend yields a result).
  - The current environment has the binaries: tesseract 5.3.4 at
    `/usr/bin/tesseract`, `libzbar.so.0` present, `pyzbar`/`pytesseract`
    importable.
  - Direct probes run during this stage (independent of pytest) confirm the
    pipeline works now: `ocr_image` on
    `samples/multimodal/sample1_body.png` returns
    `"Your account will be closed. Verify now at
    http://secure-login-example.com"` with 9 boxes, and `extract_eml` on
    `sample3_qr_phish.eml` returns a `qr` part with
    `http://secure-login-example.com/qr-verify`.
  - All five tests pass in both run 1 and run 2 of this stage.
- Caveat: which binary was missing (or misconfigured) during the historical
  run cannot be proven retroactively from the log; no system change was
  made by this stage. The classification rests on the failure signature
  matching the no-binary path plus the currently working toolchain. If the
  failures recur, the first check is `which tesseract` and
  `ldconfig -p | grep zbar` before touching code.

### 3.3 `test_environment_sanity` — invalid / outdated test expectation (FIXED)

- Location: `tests/test_sanity.py:3`.
- Failure: `assert sys.version_info[:2] == (3, 10)` — the venv is Python
  3.12.3, so `(3, 12) == (3, 10)` fails.
- Classification: outdated test expectation, not an implementation defect
  and not an environment defect. The whole project — venv, all results in
  `results/`, all 341 other tests — runs on Python 3.12. The 3.10 pin
  predates the current venv.
- Fix: updated the pin to `(3, 12)` (§4.4). The pin stays exact on purpose:
  any other minor version still fails loudly. This is an update of a stale
  expectation to the interpreter actually in use, not a weakening of the
  assertion (nothing that passed before now passes more easily; the test
  still rejects every version except the project's own).

### 3.4 Failure summary table

| # | Test | Historical | Run 1 (this stage) | Classification | Outcome |
|---|---|---|---|---|---|
| 1 | `test_explain_and_resumability.py::test_captum_vs_transformers_interpret_tiny_model` | FAIL | FAIL | Missing dependency (`transformers-interpret` not installed) | Fixed: installed 0.10.0 (`--no-deps`); passes |
| 2 | `test_extract.py::test_sample1_image_only_ocr_and_boxes` | FAIL | PASS | Environment incompatibility at that time (no OCR output) | Resolved; no code change |
| 3 | `test_extract.py::test_sample2_text_and_inline_button_ocr` | FAIL | PASS | Same as #2 | Resolved; no code change |
| 4 | `test_extract.py::test_sample3_qr_code_decode` | FAIL | PASS | Same as #2 (no QR backend result) | Resolved; no code change |
| 5 | `test_extract.py::test_sample5_scanned_pdf_ocr_fallback` | FAIL | PASS | Same as #2 | Resolved; no code change |
| 6 | `test_extract.py::test_draw_lita_boxes_on_sample1_image` | FAIL | PASS | Consequence of #2 (empty OCR boxes → no red pixels) | Resolved; no code change |
| 7 | `test_sanity.py::test_environment_sanity` | FAIL | FAIL | Invalid/outdated test expectation (Python 3.10 pin vs 3.12 venv) | Fixed: pin updated to 3.12; passes |

No failure was classified as a genuine implementation defect, a GPU/CUDA
limitation, or a test-isolation problem. The two genuine defects found in
this stage (silent checkpoint fallbacks, §4.1–4.3) were not caught by any
failing test — they were found by code inspection, which is why regression
tests were added for them.

## 4. Code changes made (small, auditable)

No change alters model behaviour or experiment results. All changes are
warning-level logging, a test-expectation update, or a pure code-motion
refactor (identical load logic, new helper). No model, data, metric, or
historical file was modified. `git diff --stat` for these four files:
47 insertions, 8 deletions.

### 4.1 `scripts/run_ablation.py`, lines 69–77 (else-branch of `load_model_and_tokenizer`)

Was: missing checkpoint logged at INFO —
`logger.info(f"Using pretrained {model_name} (checkpoint {p} not found).")`.
Now: `logger.warning` with explicit `UNTRAINED MODEL - no checkpoint found
at {p}: using pretrained roberta-base weights. Results are NOT detection
evidence.` Justification: with zero `.pt` checkpoints in the repo this
fallback is the path that actually executes; an INFO line is easy to miss
in logs, and any ablation numbers produced on untrained weights are not
detection evidence. Same loud-warning convention as the multimodal
scripts' `--allow_untrained` warnings. No-raise behaviour preserved.

### 4.2 `scripts/run_faithfulness.py`, lines 69–77 (else-branch of `load_model_and_tokenizer`)

Identical change to §4.1 (same function, same wording). Justification: same
— faithfulness numbers on untrained roberta-base must be visibly marked
as not detection evidence.

### 4.3 `scripts/run_explain.py`, helper lines 27–48, call site line 170

Was: the RoBERTa path loaded checkpoint weights only `if
args.checkpoint_path and Path(args.checkpoint_path).exists()` and otherwise
proceeded on base weights with **no message at all** (lines 146–151).
Now: the block is extracted verbatim into module-level
`load_checkpoint_weights(model, checkpoint_path, device) -> bool`
(lines 27–48), which returns True when weights load and otherwise logs a
`logger.warning` (`UNTRAINED MODEL - no checkpoint found... Explanations
are NOT detection evidence.`) and returns False. The call site (line 170)
is a single call to the helper; the load logic (`torch.load`, `get
("model_state_dict", chk)`, `load_state_dict`) is unchanged.
Justification: this was the worst of the three silent fallbacks (no log
line whatsoever). Extraction is pure code motion so the behaviour can be
unit-tested without running the full explain pipeline.

### 4.4 `tests/test_sanity.py`, lines 1–8

Python pin `(3, 10)` → `(3, 12)` with an explanatory comment (§3.3).
Still an exact pin.

### 4.5 Environment change (not a repo change)

Installed `transformers-interpret==0.10.0` into `.venv` with `--no-deps`
(§3.1). Recorded here because it changes the test environment, not the
repository. No other package was added, removed, or upgraded.

### 4.6 Regression tests added

New file `tests/test_checkpoint_fallback_warning.py` — 8 tests, all passing
(verified standalone: 9 passed together with `test_sanity.py`). Hermetic:
the HF loader is monkeypatched away and checkpoints are tiny temp files,
so no download, GPU, dataset, or real checkpoint is needed. Log capture
attaches a collecting `logging.Handler` directly to each module logger
(the loggers use `propagate=False`, so `caplog` would not see them).

| Test (line) | Covers |
|---|---|
| `test_missing_checkpoint_warns_untrained` (:82, ×2 via parametrize over `run_ablation` / `run_faithfulness`) | Missing checkpoint → UNTRAINED + "NOT detection evidence" warning, no raise, `load_state_dict` not called |
| `test_existing_checkpoint_loads_without_untrained_warning` (:99, ×2) | Existing checkpoint → state dict loaded, no UNTRAINED warning |
| `test_explain_missing_checkpoint_warns_and_returns_false` (:118) | `run_explain.load_checkpoint_weights`, missing path → False + warning |
| `test_explain_no_checkpoint_path_warns_and_returns_false` (:130) | `run_explain.load_checkpoint_weights`, `None` path → False + warning |
| `test_explain_existing_checkpoint_loads_and_returns_true` (:141) | Existing checkpoint → True, state dict loaded, no warning |
| `test_explain_plain_checkpoint_dict_without_wrapper_key` (:155) | Bare state-dict checkpoint (no `model_state_dict` wrapper) still loads, as before |

## 5. Software-integrity findings

### 5.1 Silent checkpoint fallbacks (confirmed, fixed in §4)

- `scripts/run_ablation.py:57–76` and `scripts/run_faithfulness.py:59–77`:
  `load_model_and_tokenizer` silently (INFO-level) fell back to untrained
  `roberta-base` when `results/best_model.pt` (default `--model_path`) was
  absent. Fixed to WARNING (§4.1–4.2).
- `scripts/run_explain.py` (was lines 146–151): same fallback with no log
  line at all. Fixed via extracted helper (§4.3).
- `scripts/run_multimodal_predict.py`, `run_multimodal_eval.py`,
  `run_multimodal_faithfulness.py`: already loud — explicit
  `WARNING: UNTRAINED MODEL` prints plus a required `--allow_untrained`
  flag. No change needed; these are the convention the §4 fixes follow.
- `src/phishing_xai/baselines.py:load_scorer` (DistilBERT path): a missing
  checkpoint, a RoBERTa `.pt`, or a baseline artefact **raises** — DistilBERT
  is never silently refit and never falls back to base weights. Verified by
  reading the loader docstring/code; no change needed. This is the correct
  pattern; the RoBERTa paths in §4 deliberately keep their historical
  no-raise behaviour (changing them to raise would be a behaviour change
  for other stages to decide — see §6.4).
- Missing model files: zero `.pt` files exist anywhere in the repo. Any
  RoBERTa-path script run today therefore executes on untrained base
  weights — now loudly warned, not silently. The absence of
  `results/best_model.pt` itself is out of scope for Stage E (no training
  allowed).

### 5.2 Determinism and seeds

- `src/phishing_xai/utils.py:16–26`, `set_seed`: seeds `random`, `numpy`,
  `torch` (CPU and CUDA) and sets `PYTHONHASHSEED`; on CUDA also
  `cudnn.deterministic = True`, `cudnn.benchmark = False`. All script entry
  points call `set_seed(args.seed)` (default 42).
- Spot-checked sampling sites: all use seeded RNGs or `random_state` —
  `faithfulness.py:151` (`RandomState(base_seed + seed_idx)`),
  `baselines.py:413,450,2855` (seeded `RandomState`), `tune.py:147`
  (`default_rng(seed)`), `augment.py:48` (seeded `rng.sample`),
  `test_df.sample(..., random_state=args.seed)` in the run scripts.
- No unseeded `random.*`, `np.random.*`, or `.sample(` call without a seed
  was found in `src/` or `scripts/` (grep; `random_state` uses excluded).
- Non-determinism note: generated PDFs embed fresh random document IDs —
  this is exactly why the old `test_extract.py` fixture mutated tracked
  files (§2.1). Nothing else in the pipeline generates unseeded randomness
  on the tested paths.

### 5.3 Hardcoded paths

- No absolute `/home/...` paths in `src/` or `scripts/`. The only
  Windows-style literals are `src/phishing_xai/extract.py:183–184`
  (`C:\Program Files\Tesseract-OCR\...`), which are legitimate platform
  fallbacks for locating the tesseract binary on Windows and are inert on
  Linux. No other hardcoded paths found.

### 5.4 Error handling (spot-checked, no defects found)

- `extract.py`: missing tesseract degrades to empty OCR, never raises (B7);
  oversize attachments are skipped with a reason (B5); QR decode tries
  pyzbar variants then OpenCV; `.docx`/nested-message/zip/SVG paths are
  covered by hermetic Section B tests, all passing.
- `baselines.py:1245–1253,1564,1706`: `torch.load(..., weights_only=False)`
  for project-generated artefacts (see §6.2).
- `run_ablation.py` / `run_faithfulness.py`: missing `splits.json` falls
  back to regenerating splits from the data with the run seed (logged in
  the faithfulness case).

### 5.5 Dependency conflicts

- `pip check` before the TI install: "No broken requirements found."
- After installing `transformers-interpret==0.10.0 --no-deps`, `pip check`
  reports only `transformers-interpret 0.10.0 requires ipython, which is
  not installed` (see §6.1). No version conflicts among installed packages.
- Observation (not fixed): `requirements.txt` / `pyproject.toml` pin
  minimums only (`>=`), with no lockfile, so a fresh install can drift
  (this venv already has transformers 5.23.0, torch 2.15.0, numpy 2.5.5,
  pandas 3.1.1 — far above the floors). Recording a lockfile is a
  reproducibility improvement for a later stage, not a Stage E fix.

### 5.6 Per-file collection (current tree, `--collect-only`)

345 tests before the §4.6 additions (353 after). Counts:
`test_url_risk.py` 39, `test_baselines.py` 39, `test_multimodal_fusion.py`
37, `test_ood_eval.py` 25, `test_scorer_adapter.py` 20,
`test_multimodal_eval.py` 20, `test_extract.py` 20,
`test_system_complexity_report.py` 18, `test_ood_stats.py` 13,
`test_distilbert_checkpoint.py` 13, `test_data_and_augment.py` 12,
`test_baseline_save_load.py` 12, `test_rerun_verdicts.py` 10,
`test_latency_device.py` 10, `test_tfidf_svm_scorer.py` 9,
`test_6b_prep.py` 9, `test_explain_and_resumability.py` 8,
`test_explain_and_lita.py` 7, `test_report.py` 5,
`test_faithfulness_and_ablation.py` 5, `test_run_train_splits.py` 4,
`test_model_and_train.py` 4, `test_distilbert_kernel_fixes.py` 4,
`test_sanity.py` 1, `test_ig_cudnn_eval.py` 1.

### 5.7 Warnings (5, same in both runs)

One `FutureWarning` (`fitz` API deprecated, use `import pymupdf`), plus
`UndefinedMetricWarning` / `UserWarning` from sklearn in
`test_evaluate_set_smoke_with_tfidf_lr` (single-class `y_true` in a smoke
test — ROC AUC undefined there). All pre-existing, none a failure, none
changed by this stage.

## 6. Open defects deliberately not fixed (with reasons)

1. **`transformers-interpret`'s unmet `ipython` requirement.** TI 0.10.0
   declares `ipython>=7.31.1,<8.0.0`, which is not installed; `pip check`
   flags it. Not fixed because `ipython` 7.x does not support Python 3.12
   and installing ipython 8+ would violate TI's own pin, while TI imports
   and runs without it on every path used here (verified: import test and
   the passing TI/Captum parity test). If a future code path needs
   `IPython.display`, install a compatible ipython then.
2. **`torch.load(..., weights_only=False)` in `src/phishing_xai/baselines.py:1253,1564,1706`.**
   Loading with `weights_only=False` on untrusted files is unsafe, but
   these call sites load the project's own artefacts, some of which are
   pickled sklearn objects that `weights_only=True` cannot load — flipping
   the flag would break artefact loading. Not changed; the standing rule
   should be to never `torch.load` a `.pt` from an untrusted source.
   (The `torch.load` calls in `run_ablation.py`, `run_faithfulness.py`,
   `run_explain.py`, and `train.py` use the torch 2.15 default
   `weights_only=True`.)
3. **No lockfile; minimum-only version pins (§5.5).** A fresh install can
   drift from this venv. Recording `pip freeze` output as a lockfile is a
   later-stage reproducibility task, not a Stage E code fix.
4. **RoBERTa paths still fall back instead of raising on a missing
   checkpoint.** The §4 fixes make the fallback loud; they deliberately
   preserve the historical no-raise behaviour. Making
   `run_ablation.py` / `run_faithfulness.py` / `run_explain.py` fail fast
   (like the DistilBERT loader does) is a behaviour decision for the parent
   / a later stage.
5. **No `results/best_model.pt` checkpoint exists.** Any RoBERTa-path run
   today executes on untrained base weights (now warned). Restoring a
   checkpoint requires training or retrieving the Kaggle artefact — both
   out of scope for Stage E.
6. **`transformers-interpret` 0.10.0 is unmaintained** (latest release,
   ~2022) and pins `ipython<8`. It works under transformers 5.23.0 today
   (verified by import and by the passing parity test), but it is a future
   upgrade risk: if transformers 6 removes something TI imports, the
   primary explainer breaks and the suite will show it via
   `test_captum_vs_transformers_interpret_tiny_model`.
7. **Historical extract failures' exact trigger is unprovable
   retroactively** (§3.2 caveat): the failure signature matches the
   no-OCR-binary path, but the log does not record which binary was absent.
   No action needed unless the failures recur.

## 7. Verification performed after the fixes

- New regression tests + sanity test: `9 passed` (standalone run).
- Explain-related files after TI install:
  `test_explain_and_resumability.py`, `test_explain_and_lita.py`,
  `test_faithfulness_and_ablation.py`: `20 passed`.
- Latency + complexity files: `26 passed, 2 skipped` (the 2 skips are the
  CUDA-gated tests).
- Full suite, post-fix certification run (2 Dec 19:20 UTC):
  **351 passed, 2 skipped, 0 failed, 5 warnings in 241.16 s** — raw log in
  `results/reproducibility_phase1/phase1_pytest.log`.
- `git status` after the certification run differs from the before-snapshot
  only by this stage's own changes (§2.2); `samples/multimodal/` and
  `data/` are unchanged.
