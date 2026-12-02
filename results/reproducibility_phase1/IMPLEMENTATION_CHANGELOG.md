# Implementation Changelog — Phase 1 (Reproducibility and Computational Complexity Audit)

**Repo:** `/home/hatch/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`. **Date:** 3 December 2026.

Every change made during Phase 1, explicitly distinguished from pre-existing working-tree state. No commit, push, merge, rebase, or branch switch was performed in this phase. No model training, no Kaggle/GPU work. No raw dataset, prediction, metric JSON, or historical record was modified. The presentation, defence pack, and IEEE report were not touched.

## 1. Pre-existing working-tree state (NOT Phase 1 changes)

At Phase 1 start the working tree already carried 14 modified tracked files and 17 untracked entries (snapshot: `results/reproducibility_phase1/git_status_before.txt`). These are Phase 0 work and earlier fixes, listed here so they are not mistaken for Phase 1 changes:

**Modified before Phase 1:** `README.md`, `decision.md`, `docs/MULTIMODAL_NOTE.md`, `docs/PROJECT_LOG.md`, `results/RESULTS.md`, `results/distilbert/PLAN.md`, `results/system_complexity_report.json`, `results/system_complexity_report.md`, `scripts/run_baselines.py`, `scripts/run_distilbert_final.py`, `scripts/run_system_complexity_report.py`, `src/phishing_xai/baselines.py`, `tests/test_extract.py` (module-scoped fixture fix: no longer calls `generate_samples` at import time, so tracked sample files are no longer rewritten on every run), `tests/test_system_complexity_report.py` (verdict-generator fix tests; net +2 tests vs HEAD — 5 added, 3 removed/renamed).

**Untracked before Phase 1:** the Phase 0 audit docs (`PAPER_SCIENTIFIC_AUDIT.md`, `PAPER_CORRECTIONS.md`, `CORRECTION_LOG.md`, `RECONCILIATION_PREVIEW.md`, `REPRODUCIBILITY_BASELINE.md`, `RESEARCH_AUDIT.md`, `TREE_RECONCILIATION.md`, `DATASET_PROVENANCE.md`, `LEAKAGE_RECONCILIATION.md`, `EXPERIMENT_INVENTORY.md`, `IMPLEMENTATION_PLAN.md`, `PHASE0_FINALIZATION.md`), `results/finalization_pytest.log`, `results/reproducibility_baseline_pytest.log`, `results/paper_audit/`, `tests/test_latency_device.py` (10 latency regression tests).

Stage A's header says "13 modified tracked files"; the snapshot file itself lists 14. The snapshot governs.

## 2. Phase 1 code changes (Stage E only; no other stage modified code)

Verified by diffing `git_status_before.txt` against `git_status_after.txt`: the difference is exactly five entries — the four modified files below plus the one new test file. `git diff --stat` for these files: 47 insertions, 8 deletions (excluding the new test file). No change alters model behaviour or experiment results. All changes are warning-level logging, a test-expectation update, or a pure code-motion refactor.

### 2.1 `scripts/run_ablation.py`, lines 69–77 (else-branch of `load_model_and_tokenizer`)

Was: missing checkpoint logged at INFO — `logger.info(f"Using pretrained {model_name} (checkpoint {p} not found).")`.
Now: `logger.warning` with explicit text: "UNTRAINED MODEL - no checkpoint found at {p}: using pretrained {model_name} weights. Results are NOT detection evidence."
Justification: with zero `.pt` checkpoints in the repo, this fallback is the path that actually executes; an INFO line is easy to miss in logs, and any ablation numbers produced on untrained weights are not detection evidence. Same loud-warning convention as the multimodal scripts' `--allow_untrained` warnings. No-raise behaviour preserved deliberately (changing it to raise would be a behaviour change for a later stage to decide).

### 2.2 `scripts/run_faithfulness.py`, lines 69–77 (else-branch of `load_model_and_tokenizer`)

Identical change to §2.1 (same function, same wording). Justification: same — faithfulness numbers on untrained `roberta-base` must be visibly marked as not detection evidence.

### 2.3 `scripts/run_explain.py`, new helper lines 27–48, call site line 170

Was: the RoBERTa path loaded checkpoint weights only `if args.checkpoint_path and Path(args.checkpoint_path).exists()` and otherwise proceeded on base weights with **no message at all** (old lines 146–151). This was the worst of the three silent fallbacks.
Now: the block is extracted verbatim into module-level `load_checkpoint_weights(model, checkpoint_path, device) -> bool` (lines 27–48), which returns True when weights load and otherwise logs a `logger.warning` ("UNTRAINED MODEL - no checkpoint found... Explanations are NOT detection evidence.") and returns False. The call site (line 170) is a single call to the helper; the load logic (`torch.load`, `get("model_state_dict", chk)`, `load_state_dict`) is unchanged. Extraction is pure code motion so the behaviour can be unit-tested without running the full explain pipeline. No-raise behaviour preserved, as in §2.1.

### 2.4 `tests/test_sanity.py`, lines 1–8

Python pin `(3, 10)` → `(3, 12)` with an explanatory comment. Justification: the pin was an outdated test expectation, not an implementation defect — the whole project (venv, all results in `results/`, all other tests) runs on Python 3.12.3, and the 3.10 pin predates the current venv. The pin stays exact on purpose: any other minor version still fails loudly. This is an update of a stale expectation to the interpreter actually in use, not a weakening of the assertion.

### 2.5 `tests/test_checkpoint_fallback_warning.py` (new file)

8 regression tests for the §2.1–2.3 warning upgrades (6 `def test` functions; two are parametrized over `run_ablation` / `run_faithfulness`, so pytest collects 8 items — verified by `--collect-only`). Hermetic: the HF loader is monkeypatched away and checkpoints are tiny temp files, so no download, GPU, dataset, or real checkpoint is needed. Log capture attaches a collecting `logging.Handler` directly to each module logger (the loggers use `propagate=False`, so `caplog` would not see them). Tests: missing checkpoint warns UNTRAINED + "NOT detection evidence" with no raise and no `load_state_dict` call (×2 modules); existing checkpoint loads without the warning (×2); `run_explain.load_checkpoint_weights` missing path → False + warning; `None` path → False + warning; existing checkpoint → True, state dict loaded, no warning; bare state-dict checkpoint without the `model_state_dict` wrapper still loads, as before. All 8 pass (verified standalone: 9 passed together with `test_sanity.py`).

### 2.6 Environment change (not a repo change)

Installed `transformers-interpret==0.10.0` into `.venv` with `--no-deps`, so no other package was touched. Justification: it is a declared direct dependency (`pyproject.toml:17`, `requirements.txt`) that the venv had been built without; the missing package left no metadata, so `pip check` passed silently. Compatibility was checked first (wheel imported cleanly against transformers 5.23.0). Verified: `test_captum_vs_transformers_interpret_tiny_model` then passes (1 passed in 12.04 s), and the explain-related files pass in full (20 passed). Residual: TI's declared `ipython` requirement is unmet (`pip check` now reports it); `ipython` 7.x does not support Python 3.12 and TI imports and runs without it on every path used here, so it was deliberately not installed.

## 3. Registry changes (synthesis)

- `results/reproducibility_phase1/experiment_registry_stageA.json` — new file: byte-identical copy of the Stage A registry, preserved before reconciliation (verified with `cmp`).
- `results/reproducibility_phase1/experiment_registry.json` — updated in place:
  - One status change: E49 `partially_reproduced` → `reproduced` (Stage E re-executed the test suite end-to-end; see the audit §3.1 for the qualification).
  - Status counts updated: 1 reproduced, 34 partially reproduced, 14 unverified, 1 failed (was 0 / 35 / 14 / 1).
  - A `phase1_verification` field added to all 50 experiments, recording what Stage B/C/D (or the synthesis ECE verification) established for each.
  - A top-level `reconciliation` block added: status definitions, the single status change with its evidence, and the note that metric recomputation from stored predictions never promotes an experiment to Reproduced.
  - Nothing else in the file changed: all Stage A fields (inventory, inconsistencies I1–I23, missing checkpoints, silent-fallback scripts, blockers) are preserved as written.

## 4. New files created in Phase 1

All under `results/reproducibility_phase1/` unless noted.

| File | Stage | Purpose |
|---|---|---|
| `EXPERIMENT_INVENTORY.md` | A | 50-experiment inventory; I1–I23; missing checkpoints; silent-fallback scripts. |
| `experiment_registry.json` | A, reconciled in synthesis | Machine-readable registry (see §3). |
| `experiment_registry_stageA.json` | Synthesis | Byte-identical preservation of the Stage A registry. |
| `METRIC_RECOMPUTATION.md` | B | 910-record recomputation verdict and tables. |
| `reproduction_results.json` | B | 910 machine-readable records (903 exact, 5 within rounding, 2 invalid aggregate). |
| `recompute_metrics.py` | B | Independent recomputation script (manual counts; sklearn only for ROC-AUC / PR-AUC). |
| `recompute_log.txt` | B | Run log. |
| `STATISTICAL_VERIFICATION.md` | C | Independent bootstrap re-implementation; 8 comparisons; verdict-generator verification; paper McNemar audit. |
| `statistical_verification.json` | C | Machine-readable records of all 8 comparisons. |
| `statistical_verification.py` | C | Independent verification script (no code imported from `bootstrap_precision.py`). |
| `statistical_verification.log` | C | Execution log. |
| `COMPUTATIONAL_COMPLEXITY.md` | D | Complexity benchmark: params, memory, latency, training, explanation; FLOP section. |
| `complexity_benchmark_results.json` | D | Machine-readable benchmark record. |
| `csv/model_complexity.csv`, `csv/latency_verification.csv`, `csv/explanation_latency.csv`, `csv/training_complexity.csv`, `csv/memory.csv` | D | CSV tables for the benchmark. |
| `logs_param_counts.txt`, `logs_probe.txt`, `logs_verify.txt` | D | Execution logs. |
| `probe_results.json` | D | Artefact probe results (zero checkpoints; loader errors). |
| `stage_d_probe.py` | D | Probe script (strict loaders only; deliberately did not execute `run_latency_explain_time.py` as-is because its explanation section silently refits a BiLSTM when the checkpoint is missing). |
| `verify_benchmark.py` | D | Verification script (re-reads every source JSON, asserts headline values; passed). |
| `TEST_SUITE_AUDIT.md` | E | Test-suite audit; per-failure classification; code changes §2.1–2.6. |
| `phase1_pytest.log` | E | Post-fix certification run: 351 passed, 0 failed, 2 skipped, 353 collected, 241.16 s. |
| `git_status_before.txt`, `git_status_after.txt` | E | Working-tree snapshots before run 1 and after run 2 (diff: exactly the §2 changes). |
| `ece_verification.py` | Synthesis | Independent ECE recomputation (binary ECE-10); validates against the three published ECEs, then computes RoBERTa 0.0108 / BiLSTM 0.0201 / CNN 0.0189. |
| `REPRODUCIBILITY_AUDIT.md` | Synthesis | Consolidated audit (this phase's master record). |
| `REPRODUCTION_GAPS.md` | Synthesis | Every gap, paper error, and unresolved competing value. |
| `IMPLEMENTATION_CHANGELOG.md` | Synthesis | This file. |
| `PHASE1_EXECUTIVE_SUMMARY.md` | Synthesis | Phase 1 summary for the owner, including the Phase 2 plan section. |
| `PHASE2_PLAN.md` | Synthesis | Standalone prioritised plan for Phase 2. |

## 5. What Phase 1 deliberately did NOT change

- No model, data, metric, or historical file was modified. No training ran. No Kaggle/GPU work ran.
- The paper, presentation, and defence pack were not touched. The new paper errors (I2, I3, I6, I7, I13–I15, I17–I22) are documented in `REPRODUCTION_GAPS.md` §4 for a future correction round, not fixed.
- The verdict-generator residuals (BiLSTM McNemar clause at `scripts/run_system_complexity_report.py:1241–1244`; stale `text_only_verdict` in `results/system_complexity_report.json`; `scripts/run_complexity_report.py` still carrying the old rule) were not fixed — flagged as deferred follow-up.
- The RoBERTa paths still fall back instead of raising on a missing checkpoint. The Phase 1 fixes make the fallback loud; making them fail fast is a behaviour decision for the owner / a later stage.
- `README.md:16` and `results/RESULTS.md` §11.7 still carry the 321.03 s misattribution. The correction needs owner approval (README/RESULTS edits were outside the earlier workers' boundary); the correct statement is in `REPRODUCIBILITY_AUDIT.md` §4.1(c).
- `results/summary.json` (stale skeleton), `results/robustness_rerun/baseline_results.json` (internally contradictory), `results/distilbert/summary.json` (CPU 9.55 ms), `results/rerun_mm/verdicts.json` (old verdict text), and the triplicated RoBERTa entries in `results/baselines/baseline_results.json` were not edited or removed. They are listed in `REPRODUCTION_GAPS.md` §6 as artifacts that must not be cited.
