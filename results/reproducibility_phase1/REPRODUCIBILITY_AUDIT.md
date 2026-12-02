# Reproducibility Audit — Phase 1 (Consolidated)

**Project:** Phishing Email Detection with XAI (replication of Uddin et al. 2026).
**Repo:** `/home/hatch/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`.
**Audit date:** 3 December 2026. **Machine:** CPU-only (Python 3.12.3, torch 2.15.0+cpu, transformers 5.23.0, scikit-learn 1.9.1); `torch.cuda.is_available()` is False. **Zero `.pt` checkpoints exist in the repo** (the one `.pt` under `.venv` is a Torch test fixture, not a model).

This document consolidates the five Phase 1 stage audits and reconciles them. The stage outputs take precedence over the Phase 0 audit docs (`PAPER_SCIENTIFIC_AUDIT.md`, `PAPER_CORRECTIONS.md`, `CORRECTION_LOG.md`) where they disagree; disagreements are called out explicitly below. Nothing in this phase ran model training, Kaggle/GPU work, or any Git operation. No raw dataset, prediction, metric JSON, or historical record was modified. The presentation, defence pack, and IEEE report were not touched (frozen for the 3 December presentation).

Stage outputs (all in `results/reproducibility_phase1/`):

- Stage A — `EXPERIMENT_INVENTORY.md`, `experiment_registry.json` (50 experiments inventoried; 23 paper-vs-source inconsistencies I1–I23).
- Stage B — `METRIC_RECOMPUTATION.md`, `reproduction_results.json` (910 records), `recompute_metrics.py`.
- Stage C — `STATISTICAL_VERIFICATION.md`, `statistical_verification.json` (8 paired comparisons), `statistical_verification.py`.
- Stage D — `COMPUTATIONAL_COMPLEXITY.md`, `complexity_benchmark_results.json`, `csv/` (5 CSVs).
- Stage E — `TEST_SUITE_AUDIT.md`, `phase1_pytest.log` (post-fix: 353 collected, 351 passed, 0 failed, 2 skipped, 241.16 s).
- Synthesis (this phase) — `ece_verification.py` (independent ECE recomputation), this file, `REPRODUCTION_GAPS.md`, `IMPLEMENTATION_CHANGELOG.md`, `PHASE1_EXECUTIVE_SUMMARY.md`, `PHASE2_PLAN.md`.

## 1. Inspection baseline

The audit inspected the repo as found at HEAD `6a23709` plus the working tree. At Phase 1 start the working tree already carried 14 modified tracked files and 17 untracked entries (per `git_status_before.txt`; Stage A's header says 13 modified, but the snapshot file itself lists 14 — the snapshot is correct). Those pre-existing changes are Phase 0 work (verdict-generator fix, test-fixture fix, audit docs), not Phase 1 work; the distinction is recorded in `IMPLEMENTATION_CHANGELOG.md`.

What was inspected: all 50 experiments in the registry; every stored prediction set (embedded `y_pred`/`y_prob` in `results/baselines/baseline_results.json`, DistilBERT `.npy` files, 30 OOD prediction CSVs, multimodal per-row scores); the statistical scripts and their outputs; the latency/complexity JSONs; the full test suite (run twice); the verdict generator code and its stored outputs; the frozen 15-page IEEE report PDF (read-only) against the source files.

What could not be inspected or re-run here: anything needing a GPU or a checkpoint. No transformer/RNN inference, training, latency, or explanation measurement can be re-executed on this machine, because there is no CUDA and no checkpoint file exists locally. Every GPU-dependent claim in this audit is therefore a verification of a prior run's stored artefact, not a fresh measurement, and is labelled as such.

## 2. Status vocabulary (reconciliation definitions)

These definitions govern the reconciled registry. They are Stage A's definitions, tightened in one place: metric recomputation from stored predictions is explicitly not end-to-end reproduction.

- **Reproduced.** The experiment was re-executed end-to-end in this phase from the repo as it stands, and its recorded outcome was obtained again. Metric recomputation from stored predictions alone never qualifies.
- **Partially reproduced.** Stored predictions, metrics, or configs exist and were cross-checked against at least one independent source in this phase (metric recomputation from stored predictions, cross-file agreement, or an independent statistical re-implementation), but the model was not re-scored from a checkpoint and training was not re-run.
- **Unverified.** No stored predictions, config, or log in the repo lets the number be checked, or the only source is prose.
- **Failed.** Withdrawn by the project itself.

## 3. Reconciled verification status

Final registry counts after reconciliation: **1 reproduced, 34 partially reproduced, 14 unverified, 1 failed** (50 total). Stage A's counts were 0 / 35 / 14 / 1. The single status change is E49 (test suite), promoted because Stage E re-executed it end-to-end twice; see §3.1. The reconciled registry is `experiment_registry.json`; Stage A's version is preserved byte-identical as `experiment_registry_stageA.json`. Every experiment carries a `phase1_verification` field recording what this phase established for it.

### 3.1 The one promotion: E49 (test suite)

Stage A marked E49 partially reproduced because it had only read the saved logs. Stage E ran the suite twice on this machine: run 1 (pre-fix) 345 collected, 341 passed, 2 failed, 506.15 s; run 2 (post-fix certification) 353 collected, 351 passed, 0 failed, 2 skipped, 241.16 s (`phase1_pytest.log`). That is end-to-end re-execution, so E49 is Reproduced, with one qualification that must travel with the status: the collection is the current 353-test tree (343 historical, plus a net +2 in `tests/test_system_complexity_report.py` added after the finalization run, plus 8 new Phase 1 regression tests), not a byte-identical rerun of the historical 343-test collection. The historical run stands on its own log (`results/finalization_pytest.log`, 334 passed / 7 failed / 2 skipped, 239.49 s). The 2 skips are CUDA-gated latency tests, correctly skipped on this CPU-only machine.

### 3.2 Partially reproduced (34): what Stage B/C/D verified

Stage B recomputed 910 metric records from stored predictions: 903 exact (recomputed minus stored = 0 to within 1e-9), 5 within rounding (all five are RoBERTa against the 4-decimal `results/metrics.json`), 2 invalid aggregate (both the RoBERTa triplication), 0 differs. By area: headline text metrics (E04–E11, per-seed and 3-seed aggregates, sample-std ddof=1 convention verified), OOD all 6 sets × 5 models (E30–E34, 300/300 exact from the 30 prediction CSVs), multimodal fusions (E39–E41, 275/275 exact from per-row scores). Splits and cleaning arithmetic were re-derived live (18,650 − 16 nulls − 3 empty-after-cleaning − 533 conflicting − 585 exact dups = 17,513; label distributions match; zero split overlap). Stage C re-implemented the paired bootstrap independently and reproduced all 7 audit-file comparisons exactly (<1e-9), plus computed the missing DistilBERT-vs-SVC comparison (+0.49 pts, 95% CI [−0.19, +1.18], not significant). Stage D re-verified the valid latency/complexity values against their source JSONs and re-measured parameter counts from configs (DistilBERT, BiLSTM, CNN exact; RoBERTa 768 params apart, 0.0006%).

None of this is end-to-end reproduction. No model was re-scored from a checkpoint (none exists), no training was re-run, and the predictions themselves are taken as given. That is why all 34 stay partially reproduced. The verification is real and valuable — it proves the arithmetic from predictions to published metrics is correct — but it cannot prove the predictions came from the models claimed. That distinction is the single most important thing to carry out of this phase.

### 3.3 Unverified (14): E01, E02, E03, E12, E14, E16, E17, E20, E21, E22, E23, E24, E26, E42

No stage produced predictions, configs, or logs for these. The three prose-only replication numbers (E01–E03, including the 97.80% ± 0.07% headline the paper is built around), RoBERTa tuning (E12, results file absent from the repo; the config was re-verified only from an out-of-repo staging copy), DistilBERT tuning (E14, script exists, no results file), the RoBERTa/BiLSTM faithfulness and ablation summaries (E16/E17/E20/E21, summaries only, no per-email records, produced by silent-fallback scripts), TF-IDF+LR faithfulness (E22, one summary block), the 10-email explanations (E23/E24, files exist but record no checkpoint, seed, date, or run), multimodal faithfulness (E26, prose only), and multimodal predict (E42, PNGs only, no scores JSON). Full detail is in `REPRODUCTION_GAPS.md`.

### 3.4 Failed (1): E45 (CNN latency)

Withdrawn by the project. CPU 1.65 ms was timed on CUDA; GPU 1.33 ms was measured without `torch.cuda.synchronize()`. No valid CNN latency exists at all.

## 4. Cross-stage discrepancy resolutions

### 4.1 Test counts and durations (Stage E runs vs history)

Four runs and three durations circulate in the repo. Each belongs to a different run, and the confusion comes from attaching the wrong duration to the wrong run.

| Run | Collected | Passed | Failed | Skipped | Duration | Source |
|---|---|---|---|---|---|---|
| Baseline (2 Dec 13:44) | 333 | 326 | 7 | 0 | 288.21 s | `results/reproducibility_baseline_pytest.log` |
| Finalization (2 Dec 14:09) | 343 | 334 | 7 | 2 | 239.49 s | `results/finalization_pytest.log` |
| Worker E validation re-run (2 Dec, no log saved) | 343 | 334 | 7 | 2 | 321.03 s | `CORRECTION_LOG.md:366` only |
| Stage E run 1, pre-fix (3 Dec) | 345 | 341 | 2 | 2 | 506.15 s | Stage E |
| Stage E run 2, post-fix (3 Dec) | 353 | 351 | 0 | 2 | 241.16 s | `results/reproducibility_phase1/phase1_pytest.log` |

**(a) Run 1's +2 collected vs the historical 343.** `tests/test_system_complexity_report.py` was edited after the finalization run (file mtime 17:30 vs log 14:09, both 2 Dec). HEAD has 16 `def test` functions in that file; the working tree has 18 — a net +2 (5 added, 3 removed/renamed in the verdict-generator fix diff). That is the +2. Stage E's "plausible source" is confirmed by the diff, not just the mtime.

**(b) Run 2's +10 collected vs 343.** +2 from the complexity-report file (above) + 8 new regression tests in `tests/test_checkpoint_fallback_warning.py`. The file has 6 `def test` functions, but two are parametrized over two modules each (`run_ablation` / `run_faithfulness`), so pytest collects 8 items — verified by `--collect-only` (8 tests collected). The other 2 of the +10 are the (a) tests.

**(c) The three durations.** 239.49 s is the finalization log's own tail ("7 failed, 334 passed, 2 skipped … in 239.49s") and is the figure the paper §IV-I quotes — correct. 288.21 s is the earlier baseline log's tail (333 collected, before the 10 latency regression tests were added: 333 + 10 = 343). 321.03 s matches no saved log file on disk, but it is not invented: `CORRECTION_LOG.md:366` records it as Worker E's own validation re-run of the same suite with identical counts (334/7/2/343). The error is attribution, not fabrication: `README.md:16` and `results/RESULTS.md` §11.7 attach 321.03 s to the finalization-log run, which the log itself contradicts. A re-run of the same suite taking 321 s instead of 239 s is unremarkable on this shared 1.5-CPU machine — Stage E's own run 1 took 506.15 s under parallel-work contention and run 2 took 241.16 s with no parallel work. Duration differences here are contention, not suite changes. Correct statement: finalization run 239.49 s (log-backed); Worker E's unlogged re-run 321.03 s (recorded in CORRECTION_LOG only); baseline 288.21 s (log-backed). README/RESULTS need the 321.03 s attribution corrected; that edit needs owner approval and was not made in this phase.

**(d) Is the suite genuinely green now?** Yes, on this machine, for the current tree: 351 passed, 0 failed, 2 skipped. What changed to make it so: (1) `transformers-interpret==0.10.0` was installed into `.venv` (`--no-deps`) — a declared dependency (`pyproject.toml:17`, `requirements.txt`) that the venv had been built without; the missing package left no metadata, so `pip check` had passed silently. That fixed `test_captum_vs_transformers_interpret_tiny_model`. (2) The Python pin in `tests/test_sanity.py` was updated 3.10 → 3.12, matching the interpreter the whole project runs on; the 3.10 pin predated the current venv. (3) The 5 historical `test_extract.py` OCR/QR failures no longer reproduce because tesseract 5.3.4 and libzbar are present in the current environment; their failure signature matches the code's documented no-binary graceful degradation, and direct probes confirm OCR/QR work now. No failure was a genuine implementation defect, and no implementation code was changed to make the suite pass — only a test expectation, warning-level logging, and the environment. Caveats: the TI install is an environment change, not a repo change (a fresh venv built from the repo would still lack it unless installed); the suite has not been re-run on Kaggle since these fixes; and the Kaggle run (315 passed / 1 failed, 316 collected) predates them.

### 4.2 The "28 tests" figure

Wrong. `tests/test_system_complexity_report.py` contains 18 `def test` functions, and pytest collects 18 items, all passing (verified by grep, `--collect-only`, and a targeted run: 18 passed in 45.2 s). HEAD had 16; the working tree has 18. The "28" figure appears nowhere in any repo file: a repo-wide grep finds it only in the two Phase 1 stage reports that correct it (Stage C §6/§9, Stage E §2.3), where it is attributed to the task brief. Correct count: 18. The brief figure should not be cited anywhere further.

### 4.3 Verdict generator: partial fix, not complete

Stage C verified the core fix and flagged the residuals; both are confirmed here from the code and the stored JSON.

**What is fixed.** `_check_set` and `build_system_verdict` in `scripts/run_system_complexity_report.py` are bootstrap-CI-only: a precision claim is significant only when the paired bootstrap CI on the difference excludes zero, and McNemar p is carried in the result dict for error reporting only, never entering a precision condition. The headline verdict (RoBERTa vs SVC) rests on the paired bootstrap CI [+0.44, +2.17] only. All 18 tests in `tests/test_system_complexity_report.py` pass, including the fix-specific tests (small McNemar p with a CI including zero is not significant; missing CI is never significant). The paper's McNemar audit (Stage C §5) found no remaining misuse in the frozen PDF: every McNemar p in the paper is used only for a paired classification-error comparison, and every precision-significance claim rests on a paired bootstrap CI.

**What still carries the old rule.** (1) The best-baseline verdict's BiLSTM tail clause, `scripts/run_system_complexity_report.py:1241–1244`, still emits a McNemar sentence inside the same parenthetical as a precision gap: "BiLSTM is also below SVC, by 1.00 precision points (0.9719 vs 0.9820; paired seed-42 McNemar p = 3.64e-08 — SVC is significantly better than BiLSTM on test errors)". The wording is explicitly scoped to test errors, so it is not a precision-significance claim — but the juxtaposition is the same pattern the audit previously flagged, and a skimming reader can misread it. (2) `results/system_complexity_report.json` still persists a stale `text_only_verdict` field containing old-rule output verbatim from `run_complexity_report.build_verdict`: "Transformer is below the best simple baseline by 2.00 precision points (RoBERTa 0.9690 vs distilbert 0.9890; McNemar p = 0.0754) … at unknown latency". It is not rendered in the `.md` and the paper does not quote it, but the conflated text is persisted in a current output file. It also mislabels DistilBERT as the "best simple baseline". (3) The paper's §V-B verdict quotation is edited, not verbatim, in exactly that BiLSTM clause: the paper quotes "seed-42 paired bootstrap 95% CI on the SVC minus BiLSTM precision difference [+0.30, +2.06] points, which excludes zero" where the generator actually emits the McNemar clause above. The substituted numbers are verified correct (Stage C §3), but the paper presents the verdict as a direct quotation ("reads as follows") of generator output that does not say that in that clause.

**Consequences for prior audit docs.** `PAPER_CORRECTIONS.md:145` (§10, item 1: "`build_system_verdict` still uses McNemar p as a precision condition") is now stale and wrong for that function; the live defect is confined to the BiLSTM sentence in `build_best_baseline_verdict` plus the stale `text_only_verdict`. `CORRECTION_LOG.md` §11 carries the same stale statement. `scripts/run_complexity_report.py` still carries the old McNemar rule (lines ~139, ~167); the paper never cites it, and its output survives only as the `text_only_verdict` field. This is a deferred follow-up, not fixed in this phase: the generator needs the BiLSTM clause rewritten to the bootstrap CI, the stale field regenerated or removed, and `run_complexity_report.py` retired or fixed.

**What the paper actually quotes.** The paper substitutes the verified bootstrap CI in the BiLSTM clause. That substitution is numerically correct and is the right conclusion; the defect is presentational (a quotation that is not verbatim), not numerical.

### 4.4 ECE finding (Stage A I5): independently verified — the paper's "NOT RUN YET" is false

The paper (§VII, "Missing measurements") and `RESULTS.md` §11.2 claim: "RoBERTa/BiLSTM in-distribution ECE: NOT RUN YET — no saved per-email in-distribution test probabilities exist locally for either model." That is false. `results/baselines/baseline_results.json` embeds `y_prob` (n=3,495) for `roberta_eval` (all three seeds, identical) and `bilstm` (three distinct seeds), and DistilBERT `test_prob.npy` exists per seed. The computation was never run, but the inputs were always present.

This synthesis verified it independently with a fresh script (`results/reproducibility_phase1/ece_verification.py`), using the project's own ECE convention — binary ECE-10, 10 equal bins over P(phishing), `[lo, hi)` with the last bin inclusive, per-bin |frac_phishing − mean_prob| weighted by bin size — the same convention as `experiments/modern_phishing_ood/results/calibration.json`. The method was validated first against the three published in-distribution ECEs before any new value was trusted:

| Model (seed 42) | Recomputed | Published | Match |
|---|---|---|---|
| TF-IDF+LR | 0.0316 | 0.032 | yes (3-dp rounding) |
| TF-IDF+SVC | 0.0060 | 0.006 | yes |
| DistilBERT | 0.0151 | 0.015 | yes (also 0.0151 from standalone `test_prob.npy`) |

New values, all from stored `y_prob` (test n=3,495, labels rebuilt via `load_splits`, 1,322 phishing / 2,173 safe):

| Model | ECE-10 |
|---|---|
| RoBERTa (seed 42; the only real seed) | **0.0108** |
| BiLSTM seed 42 | **0.0201** |
| BiLSTM seed 1 | 0.0273 |
| BiLSTM seed 7 | 0.0216 |
| CNN seed 42 | 0.0189 |
| DistilBERT seed 1 / seed 7 (from `.npy`) | 0.0197 / 0.0244 |

Every value matches Stage A's recomputation exactly. I5 holds. Two things to record with the numbers. First, ECE is convention-sensitive: a max-confidence ECE computed as a check gives different numbers (RoBERTa 0.0088, BiLSTM seed 42 0.0191), so any ECE quoted from this project must state the binary convention. Second, Stage C §9 repeats the paper's false "NOT RUN YET" line for RoBERTa/BiLSTM calibration; that statement is superseded by this verification (Stage C's scope was statistical verification of the bootstrap, and it did not recompute ECE). Consequence: all five models are well calibrated in-distribution (ECE 0.006–0.032), so the OOD miscalibration (ECE 0.30–0.49 on PhishNChips) is shift-induced for all five, not a property of two unmeasured models. The paper's §VII missing-measurement entry for RoBERTa/BiLSTM in-distribution ECE should be corrected to these values in the next paper revision.

### 4.5 RoBERTa "3-seed aggregate" is invalid

Stages A and B agree, and this synthesis confirmed it directly: the three per-seed entries in `baseline_results.json` `models.roberta_eval` have byte-identical `y_pred` and `y_prob` (verified with `np.array_equal` across seeds 42/1/7; identical metrics; `train_seconds: null` on all three). The aggregate reports n_seeds=3 with std 0.0 over one run. Effective evidence is one seed-42 evaluation. The paper correctly treats RoBERTa as single-seed everywhere; the stored JSON does not, and the complexity-report system table prints "0.9690 ± 0.0000" as if it were a mean over seeds. Recorded in Stage B as 2 `invalid_aggregate` records — the only two non-clean records in the 910. The stored aggregate must not be cited as a 3-seed mean, and the single seed-42 value must not be averaged with future seeds 1/7 as if all three had run under the same protocol until they have.

### 4.6 Cross-stage corrections to the stage outputs themselves

- Stage C §9 ("RoBERTa/BiLSTM in-distribution calibration: still NOT RUN YET") is wrong; superseded by §4.4 above. Stage C did not recompute ECE.
- Stage A header ("13 modified tracked files") miscounts; `git_status_before.txt` lists 14. Minor; the snapshot governs.
- Stage E §1.1 calls the +2 source "plausible" (test_system_complexity_report.py edited after the finalization run); the diff confirms it (net +2: 5 added, 3 removed/renamed). Confirmed, no longer merely plausible.
- Stage A I1 and Stage E §1.1 both treat 321.03 s as unverifiable; `CORRECTION_LOG.md:366` identifies it as Worker E's own unlogged re-run. It is real-but-unlogged and misattributed, not unverifiable-in-principle. See §4.1(c).

## 5. What was already correct

- **All headline metrics reproduce from stored predictions.** 903/910 exact, 5 within rounding, 0 differs. Every headline model has stored test predictions; every OOD set has prediction CSVs; every multimodal fusion has per-row scores.
- **The statistical fix is real and verified.** All 7 audit-file bootstrap CIs reproduce exactly under an independent reimplementation and an independent RNG; the paper's quoted CIs match to rounding. The headline conclusions stand: at seed 42, the SVC (+1.29 pts, [+0.44, +2.17]) and DistilBERT (+1.78 pts, [+0.96, +2.64]) precision leads over RoBERTa are significant; the LR, BiLSTM, and CNN leads are not. The new DistilBERT-vs-SVC comparison (+0.49 pts, [−0.19, +1.18]) is not significant — the two best-precision models are not significantly separated at seed 42.
- **The dataset arithmetic is right.** 18,650 − 16 − 3 − 533 − 585 = 17,513, confirmed by running the repo's own loader; splits rebuild exactly with zero overlap.
- **The OOD table is complete and consistent.** 270 cells (not 216), max abs diff 0.0, zero mismatches; all 30 prediction CSVs present.
- **The latency values the paper uses are the valid ones.** RoBERTa GPU 15.50 / CPU 242.50 ms, BiLSTM GPU 8.37 / CPU 19.90 ms, DistilBERT GPU 9.07 / CPU 118.62 ms, TF-IDF+LR CPU 1.09 ms, TF-IDF+SVC CPU 8.47 ms. The withdrawn figures (CNN CPU 1.65 ms, DistilBERT CPU 9.55 ms, BiLSTM ladder CPU 8.31 ms) are correctly withdrawn.
- **The paper's McNemar usage is clean in the frozen version.** No remaining conflation of McNemar p with precision significance (Stage C §5 audit of all 10 occurrences).
- **The test suite is green on this machine** (351 passed, 0 failed, 2 skipped), for the reasons in §4.1(d).

## 6. What was scientifically incorrect (corrected in this phase or documented for correction)

- The paper's "NOT RUN YET — no saved probabilities exist" for RoBERTa/BiLSTM in-distribution ECE (§4.4). Corrected values: RoBERTa 0.0108, BiLSTM seed 42 0.0201.
- The stored RoBERTa "3-seed aggregate" (§4.5). Invalid; effective evidence is one seed.
- The verdict generator's BiLSTM McNemar clause and the stale `text_only_verdict` (§4.3). Partial fix; residuals documented.
- The "321.03 s" attribution in README/RESULTS (§4.1(c)). The paper's 239.49 s is correct.
- The "28 tests" figure for `test_system_complexity_report.py` (§4.2). Correct: 18.
- The "216 cells" OOD figure in older notes. Correct: 270 (Stage A I16).
- The "DistilBERT has the lowest recall" error and the "none of the three precision leads is significant" claim were already corrected in Phase 0 and re-confirmed here.
- The new paper errors I2, I3, I6, I7, I13–I15, I17–I22 (DistilBERT GPU-hours 1.34 vs 0.32; unsourced DistilBERT validation precision/recall; omitted Table IV/IX values; binary-file count 10 vs 26; stale README counts and the Python 3.10 pin; two BiLSTM validation profiles; robustness no-op anomalies; §V-A overclaims; token-window claims; stale `results/summary.json`; contradictory robustness baseline JSON; notebook-vs-artifact mismatches) are documented with severity and evidence in `REPRODUCTION_GAPS.md`. They are not fixed in this phase: the paper is frozen for today's presentation.

## 7. Checkpoint status

No checkpoint hash is recorded anywhere in the repo. Absent from the checkout: RoBERTa fine-tuned (only known copy: private Kaggle dataset `syedaaleezazainab/phishing-xai-checkpoint` v1); DistilBERT seed 42/1/7 (only known copy: private Kaggle dataset `syedaaleezazainab/phishing-xai-distilbert-checkpoint` v2); BiLSTM tuned artefact (no known published copy at all — re-scoring is impossible, only refitting); CNN artefact (never saved); TF-IDF fitted artefacts (never saved; deterministic refit is the only recovery path); RoBERTa tuning outputs (out-of-repo staging copy only); DistilBERT tuning outputs (none); RoBERTa/BiLSTM per-email XAI records (none; only DistilBERT has them). The BiLSTM checkpoint is the most serious loss: every BiLSTM result that depends on the fitted model (E08, E20, E21, E27-BiLSTM, E31) can never be re-scored.

## 8. Latency validity (summary)

Valid (verified prior, re-checked against source JSONs): RoBERTa GPU 15.50 / CPU 242.50 ms; BiLSTM GPU 8.37 / CPU 19.90 ms; DistilBERT GPU 9.07 / CPU 118.62 ms; TF-IDF+LR CPU 1.09 ms; TF-IDF+SVC CPU 8.47 ms. Explanation time (median of 10 emails, LIME 1,000 samples): RoBERTa LITA 30.87 s, DistilBERT LITA 15.69 s, BiLSTM LITA-IG 1.87 s. One RoBERTa LITA explanation costs ~2,000× one RoBERTa GPU inference; explanation dominates any deployed pipeline. Withdrawn: CNN CPU 1.65 ms (timed on CUDA). Unverified: CNN GPU 1.33 ms (no synchronisation). No valid CNN latency exists. Competing values (RoBERTa GPU 15.50 vs 17.83 ms; DistilBERT GPU 9.07 vs 9.57 ms; BiLSTM CPU 19.90 vs 18.18 ms) are independent measurements of the same checkpoint on shared Kaggle hardware, 2–15% run-to-run variation; the canonical value is the one the system report and paper use. A comparison that depends on a gap smaller than that (e.g. DistilBERT 9.07 vs BiLSTM 8.37 ms on GPU) is within noise and should not be presented as a firm ranking. Never measured: P90/P95 for any model, any batch size other than 1, end-to-end pipeline latency, LIME-only or TI-only times, FLOP counts (deliberately not estimated), GPU/CPU utilisation, RoBERTa training time (unknown, unrecoverable without retraining), total tuning wall-clock for any model.

## 9. Reproducibility guide (from a fresh environment)

This is what another researcher needs, and what is still missing, to reproduce the results from a fresh environment.

**Prerequisites that exist.** The repo at HEAD `6a23709` on branch `feature/multimodal-baselines`; the dataset `data/Phishing_Email.csv` (52 MB, git-ignored — obtain it from the Kaggle dataset or the owner; the splits manifest `results/splits.json` is frozen and the loader validates against it); Python 3.12 (the suite pins 3.12 exactly in `tests/test_sanity.py`); the declared dependencies including `transformers-interpret==0.10.0` (note: the repo venv was built without it — install it explicitly); tesseract 5.3.4 and libzbar for the OCR/QR tests.

**What reproduces without a GPU or a checkpoint.** Metric recomputation from stored predictions: run `results/reproducibility_phase1/recompute_metrics.py` (reproduces all 910 records) and `statistical_verification.py` (reproduces all 8 paired comparisons); run the test suite (`.venv/bin/python -m pytest tests/ -q` — expect 351 passed, 2 skipped on CPU). Dataset rebuild: `src/phishing_xai/data.py` `load_data` + `load_splits` re-derives the cleaning arithmetic and the splits. Parameter counts: config-only instantiation (Stage D §2) needs no weights. ECE: `results/reproducibility_phase1/ece_verification.py`.

**What needs a GPU and checkpoints.** Any re-scoring, re-training, latency, or explanation measurement. Steps: (1) download the two private Kaggle checkpoint datasets (RoBERTa v1, DistilBERT v2) and verify their contents against the recorded parameter counts (124,647,170 / 66,955,010) — no hashes are recorded, so this check is the only integrity check available; record sha256 on receipt. (2) BiLSTM must be retrained from the tuned config (emb 200, hidden 64, 2 layers, dropout 0.5, lr 0.002, max_len 128, batch 16, patience 3) — its checkpoint has no known copy. CNN must likewise be retrained (emb 200, 128 filters, kernels 3/4/5, max_len 256, batch 32, lr 0.001, 8 epochs) with the fixed latency code. (3) Run on a Tesla T4 (or a stated GPU) with a Kaggle quota check and the owner's explicit go-ahead first. (4) For RoBERTa seeds 1/7: copy the tuning `best_params.json` from the out-of-repo staging copy (`~/workspace/kaggle_uploads/results_v8/results/stage_b/tuning/results.json`) into the run inputs first — batch 8 is not re-derivable from the repo alone — and record the max_length decision (tuning used 256, the final run defaults to 512) and whether seeds vary the augmentation sample. (5) Use the fixed latency code (device switch + assertions + `torch.cuda.synchronize()`), extend `measure_latency` to P90/P95 and batch sizes 1/8/32 before the run, and record `nvidia-smi` output and the host CPU model in every output JSON. (6) Do not run `scripts/run_latency_explain_time.py` as-is without a checkpoint: its explanation section silently refits a BiLSTM when the checkpoint is missing. (7) Do not run `run_ablation.py` / `run_faithfulness.py` / `run_explain.py` without a checkpoint and treat the output as detection evidence: they fall back to untrained `roberta-base` (now loudly warned, still not raising).

**What cannot be reproduced at all from the repo.** The paper-protocol replication numbers (E01–E03), RoBERTa tuning (E12, staging copy only), DistilBERT tuning (E14), and the RoBERTa/BiLSTM faithfulness and ablation summaries (E16/E17/E20/E21) — no predictions, configs, or per-email records exist for them. These need re-running, not re-checking.

**Environment pinning.** There is no lockfile and no pinned environment: the Kaggle runs used torch 2.11.0+cu130 / transformers 5.20.2 / Python 3.13.16, this machine uses torch 2.15.0+cpu / transformers 5.23.0 / Python 3.12.3, and `README_SUBMISSION.md` cites transformers 4.57.0. A fresh install from the unpinned minimums will drift. Record a `pip freeze` lockfile before any Phase 2 GPU run, and record the kernel/notebook identity with it.
