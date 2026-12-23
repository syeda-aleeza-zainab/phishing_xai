# Phase 1 Validation Report — Consistency Audit (10 December 2026)

**Repo:** `/home/hatch/workspace/phishing_xai_impl`, HEAD `6a23709`. **Date:** 10 December 2026.
**Rule:** this report distinguishes what was fixed, what was discovered but not fixed, what cannot be verified, what was tested, what was not tested, and what was preserved. No claim here exceeds its evidence.

## 1. Fixes completed

| # | Fix | Evidence of completion |
|---|---|---|
| 1 | Canonical registry built (`results/canonical_results.json`, 482 records) | Builder `build_canonical_results.py` run; `json.tool` VALID; spot-checks pass (OOD F1s, DistilBERT means, ECE values, latencies, multimodal fusion, checkpoints). |
| 2 | ECE "NOT RUN YET" corrected in `RESULTS.md` §11.2 | Verified values + method + provenance gap now in the text; `ece_verification.py` re-run 2026-12-10, exit 0, exact reproduction. |
| 3 | `RESULTS.md` §11.6 "DistilBERT 1 seed" corrected to 3 seeds | Post-edit search: no remaining "DistilBERT 1 seed" claim outside the correction note. |
| 4 | 321.03 s misattribution corrected in `README.md` + `RESULTS.md` | Both now cite 239.49 s for the logged finalization run; remaining 321.03 s mentions are correct historical attributions. |
| 5 | `README.md` "production-grade" removed | Post-edit search: appears only in the changelog's record of removal and the backup copy. |
| 6 | README stale verdict-generator note updated | Note now states the generator was fixed in the closure (D1–D7) and the report regenerated. |
| 7 | `CORRECTION_LOG.md:527` verdict-generator item marked DONE | Dated resolution note added; original text preserved. |
| 8 | Checkpoint manifest + SHA256SUMS amended (BiLSTM verified) | `diff` vs backup shows only the BiLSTM entry + `manifest_updates`; `sha256sum -c` 5/5 OK; manifest JSON validates. |
| 9 | Consistency addenda added to 4 Phase 1 docs + top-level inventory pointer | Addenda verified present; bodies untouched. |
| 10 | `RESULTS.md` §3 summary.json citation annotated | States the file was deleted locally 2026-12-03 with the evidence location. |

## 2. Issues discovered but not fixed (documented, with reasons)

| # | Issue | Why not fixed here |
|---|---|---|
| 1 | Paper errors (DistilBERT "1.34 GPU hours"; validation P 0.9879/R 0.8661; BiLSTM 1.87 s/email; paper §VII ECE "NOT RUN YET") | Paper frozen in this phase by the brief; correction batch needs owner approval. Recorded as UNVERIFIED registry records + D-16. |
| 2 | Stored RoBERTa duplicate 3-seed aggregate (`baseline_results.json`, `system_complexity_report.json`) | Historical result artifacts; modifying them would rewrite the stored record. Documented (D-09); registry records seed 42 only. |
| 3 | Stored DistilBERT 9.55 ms withdrawn latency (`distilbert/summary.json`) | Same reason as (2). Documented (D-12); registry cites the verified 118.62 ms file. |
| 4 | `robustness_rerun/baseline_results.json` internal contradiction; `rerun_mm/verdicts.json` old verdict | Historical artifacts. Documented (D-14, D-15). |
| 5 | "Leakage-Free" / "zero leakage" headings and code comments (`PROJECT_LOG.md`, `run_train.py`, `data.py`, `report.py`) | Deliberate prior retention decision for historical log entries; scope is the hash definition only. Documented (D-11). |
| 6 | Generator hazard: `report.py` / `make_report.py` would recreate `summary.json` and overwrite `RESULTS.md` | Needs an owner decision (guard the generator vs leave as-is). Documented (D-01). |
| 7 | Second latency run differs from the 2026-11-19 rerun (D-13) | Neither run declared canonical; needs an owner decision on which to cite. Both recorded in the registry. |

## 3. Issues that cannot be verified (UNVERIFIED / NOT RUN YET)

| # | Item | Status | What is missing |
|---|---|---|---|
| 1 | Leakage 288/3,727 (7.7%) | UNVERIFIED | No script, JSON, log, or notebook computes the count. Needs the paper-protocol split or withdrawal. |
| 2 | Closure test claim 376 passed / 2 skipped | UNVERIFIED (consistent with inventory) | No saved log. Needs a fresh full-suite run. |
| 3 | Paper validation P 0.9879 / R 0.8661 | UNVERIFIED | No in-repo tuning file; prose only. |
| 4 | Paper BiLSTM 1.87 s/email as a tuned-model measurement | UNVERIFIED | Stored entry has no checkpoint field; cannot prove tuned vs refit. |
| 5 | Paper "1.34 GPU hours" | UNVERIFIED (proven wrong by arithmetic) | Paper value contradicts its own source (0.324 h computed). |
| 6 | RoBERTa ECE checkpoint link | PARTIALLY VERIFIED | No checkpoint path in `baseline_results.json`; needs a fresh GPU re-scoring or a recovered run link. |
| 7 | RoBERTa seeds 1/7 (text) | NOT RUN YET | Only seed 42 ever ran; the stored "seeds 1/7" are byte-identical copies. Needs GPU runs (P2-02, owner go-ahead + quota check). |
| 8 | BiLSTM seeds 1/7 checkpoints | NOT RUN YET (missing) | No copies found; E51 retrain plan exists, launch needs owner go-ahead. |

## 4. Tests actually executed (this audit)

| Test run | Command / scope | Result |
|---|---|---|
| ECE verification re-run | `.venv/bin/python results/reproducibility_phase1/ece_verification.py` (CPU-only, stdout only) | Exit 0; RoBERTa 0.0108, BiLSTM 0.0201, CNN 0.0189 reproduce exactly; method validation passes. |
| Targeted unit tests (investigation) | `.venv/bin/python -m pytest tests/test_checkpoint_fallback_warning.py tests/test_require_checkpoint.py tests/test_system_complexity_report.py tests/test_baselines.py -q` | 88 passed, 0 failed, 0 skipped, 38.59 s, CPU-only. |
| Targeted unit tests (QA re-run) | Same command | 88 passed, 0 failed, 0 skipped, 90.61 s, CPU-only. (Duration differs by machine contention.) |
| Test inventory count | `.venv/bin/python -m pytest tests/ --collect-only -q` | 378 collected (matches 376+2 arithmetic). |
| Checkpoint re-hash (before + after edits) | `sha256sum` on all 5 `.pt` files; `sha256sum -c SHA256SUMS` | All 5 hashes identical before/after; `sha256sum -c` 5/5 OK. |
| BiLSTM checkpoint load (read-only) | `torch.load(..., weights_only=True)`, param count | 19 tensors, 6,236,034 params (match). |
| JSON validation | `python3 -m json.tool` on `canonical_results.json`, `checkpoint_manifest.json` | Both VALID. |
| Builder compile check | `py_compile build_canonical_results.py` | OK. |
| Post-edit claim searches | grep for production-grade, "DistilBERT 1 seed", 321.03, ECE NOT RUN YET | All live claims fixed; remaining hits are correct historical attributions, the changelog record, or backups. |

Environment for the runs above: Python 3.12.3, pytest 9.2.0, torch 2.15.0+cpu, transformers 5.23.0, scikit-learn 1.9.1, CPU-only (`torch.cuda.is_available()` False), main `.venv`; branch `feature/multimodal-baselines`, HEAD `6a23709`.

## 5. Tests NOT executed

- **Full test suite** (~20 min, 378 tests): deliberately not run, per the brief (targeted subsets only). This is why the 376 claim remains NOT log-verified.
- **Any GPU test** (CUDA-gated latency tests skip on CPU by design; 2 skips in the historical full runs).
- **Any training, tuning, or Phase 2 experiment**: none, per the brief.
- **Report-generation scripts** (`scripts/make_report.py`, `src/phishing_xai/report.py`): not run, because they would recreate `summary.json` and overwrite the hand-maintained `RESULTS.md` (see D-01).
- **Kaggle / network verification**: none; all verification is from in-repo artifacts and local files.

## 6. Existing results preserved

- **No result, log, prediction, checkpoint, manifest, or report was deleted.** The only deletion in the working tree (`results/summary.json`) predates this audit (closure, 2026-12-03) and its backup survives.
- **No prediction or checkpoint file changed:** all 5 checkpoint SHA-256 hashes are identical before and after this audit (see §4).
- **No metric JSON was edited** except the checkpoint manifest + SHA256SUMS amendment (BiLSTM, evidence-backed).
- **Historical documents preserved:** Phase 1 doc bodies were not rewritten; corrections were made by dated addenda/notes, with original text retained. `CORRECTION_LOG.md:527` original wording retained below its DONE marker.
- **Backups:** all 12 files edited in this audit are copied in `results/reproducibility_phase1/backup_consistency_20261210/` (plus the pre-existing closure backup of `summary.json`).
- **Git:** no commit, push, merge, reset, rebase, or history rewrite. Working-tree state at audit end: the pre-existing closure changes plus this audit's files (4 new root docs, 1 registry, 1 builder, 1 backup dir, and the surgical edits listed in `PHASE1_CHANGELOG.md`).
