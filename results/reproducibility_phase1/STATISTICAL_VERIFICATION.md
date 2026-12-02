# Stage C (Phase 1) — Statistical Verification

**Project:** Phishing Email Detection with XAI (replication of Uddin et al. 2026).
**Repo:** `/home/hatch/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`.
**Run:** 3 December 2026, CPU-only (no GPU on this machine; `torch` is not installed in the system Python; all work used the repo `.venv`).
**Outputs in this directory:** `statistical_verification.py` (independent verification script), `statistical_verification.json` (machine-readable records), `statistical_verification.log` (execution log).

**Scope note.** This stage is read-only analysis. No code, dataset, prediction, metric JSON, or historical record was modified; no training ran; no Git operation was performed. Note for the record: the working tree already had uncommitted modifications when this stage started (from the preceding verdict-generator fix task, e.g. `scripts/run_system_complexity_report.py`, `results/system_complexity_report.*`); this stage read the working-tree files as found and changed nothing.

## 1. Method

The question under audit: the paper used to attach McNemar p-values to precision-difference claims. McNemar tests paired classification **errors** only; a precision difference must be tested with a **paired bootstrap confidence interval** on that difference (same test examples resampled for both models, precision recomputed for each, difference recorded).

This stage did **not** re-run the audit script and trust it. It wrote an independent reimplementation (`statistical_verification.py`, no code imported from `bootstrap_precision.py`) that:

1. Rebuilt the test labels a second way — directly from `results/splits.json` `test_indices` plus the deduplicated frame from `phishing_xai.data` — and cross-checked them against the canonical `baselines.load_splits` rebuild. Both give n = 3,495 (1,322 phishing / 2,173 safe), identical arrays.
2. Verified every `y_pred` used reproduces its stored precision/recall/F1 to < 1e-9 before any bootstrap (a mismatch would abort that comparison). All 7 prediction arrays pass. The standalone `results/distilbert/seed_42/test_pred.npy` also equals the embedded DistilBERT seed-42 `y_pred`.
3. Re-ran the paired bootstrap with the **same** resampling scheme as the audit (`numpy RandomState(42).randint`, fresh stream per comparison, 10,000 resamples, same indices for both models) and compared CIs with `results/paper_audit/bootstrap_precision_results.json` to < 1e-9 (exact-reproduction check).
4. Re-ran the same comparisons with an **independent RNG stream** (`numpy default_rng(42).integers`) as a Monte-Carlo stability check (agreement required within 0.20 points).
5. Recomputed McNemar b/c/p independently (chi-square with continuity correction; exact two-sided binomial when b+c < 25) and compared with the audit file and with the values stored in `baseline_results.json`.
6. Computed the missing direct DistilBERT-vs-SVC comparison from the stored seed-42 predictions.
7. Compared the paper's quoted CIs (transcribed from the frozen 15-page IEEE PDF, `~/workspace/your_files/Phishing_XAI_IEEE_Report.pdf`, generated 2 Dec 2026 17:36 UTC) with the recomputed CIs.

**Definitions verified in code.** Positive class: label 1 = "Phishing Email" (`src/phishing_xai/data.py`, `LABEL_MAP`: `{"Phishing Email": 1, "Safe Email": 0}`). Precision is phishing-class precision throughout. Direction is always **comparator minus reference**, stated per comparison. Seed 42, 10,000 resamples, 95% percentile CI [2.5%, 97.5%].

## 2. Code review of the existing bootstrap script

`results/paper_audit/bootstrap_precision.py` was read in full before re-running. Findings:

- **Correct:** paired resampling (same indices for both models); positive class (label 1); comparator-minus-reference direction; seed 42; 10,000 resamples; 95% percentile CI; degenerate-resample guard (0 degenerate resamples in every comparison); `frac_diff_le_0` labelled descriptive only, never used as a p-value; McNemar recomputed for inventory only.
- **Correct, and worth restating:** the script refuses to treat a seed-42 CI as a CI on a 3-seed-mean difference (RoBERTa ran once; the comparators' headline precisions are 3-seed means). The caveat is in the script, the JSON, and the paper.
- **Two provenance quirks, both already documented in the script and confirmed here:**
  1. The LR McNemar p stored in `baseline_results.json` (0.3491, b=32, c=41) pairs RoBERTa seed 42 with LR **seed 1** (`reference_seed` 1; the computing script took the first per-seed entry and `tfidf_lr.per_seed` is ordered [1, 7, 42]). The seed-42 pairing gives p = 0.0771 (b=28, c=44). Neither value tests precision. The paper now quotes the seed-42 value (0.0771) for the error comparison.
  2. Two McNemar variants are mixed without disclosure in the paper: the vs-RoBERTa p-values come from the repo's chi-square-with-continuity-correction test, while SVC-vs-BiLSTM (3.64e-08) and SVC-vs-LR (0.00041) come from the exact-binomial test in `results/paired_mcnemar_seed42.json`. My independent chi-square recomputation gives 9.64e-08 and 0.00053 for the same b/c (16/65 and 13/39). Same conclusion in both cases (highly significant); the paper should state one method. The stored b/c for DistilBERT-vs-RoBERTa in `baseline_results.json` are flipped relative to the audit's convention (49/32 vs 32/49); p is unaffected (symmetric).

## 3. Reproduction results — every comparison

All CIs are in **percentage points**, comparator minus reference, seed 42, n = 3,495, 10,000 resamples. "Reported" = the audit file `bootstrap_precision_results.json` (and, where the paper quotes it, the paper). "Recomputed (exact)" = my independent run with the audit's RNG scheme. "Recomputed (indep. RNG)" = my independent run with `default_rng(42)`.

| Comparison | Observed diff (pts) | Reported 95% CI | Recomputed exact 95% CI | Recomputed indep-RNG 95% CI | Max \|diff\| vs reported | Significant? |
|---|---|---|---|---|---|---|
| SVC − RoBERTa | +1.29 | [+0.44, +2.17] | [+0.44, +2.17] | [+0.49, +2.16] | 0.0000 (exact) | **Yes — excludes 0** |
| LR (seed 42) − RoBERTa | +0.17 | [−0.73, +1.07] | [−0.73, +1.07] | [−0.72, +1.06] | 0.0000 (exact) | No — includes 0 |
| DistilBERT − RoBERTa | +1.78 | [+0.96, +2.64] | [+0.96, +2.64] | [+0.97, +2.66] | 0.0000 (exact) | **Yes — excludes 0** |
| BiLSTM − RoBERTa | +0.12 | [−0.88, +1.13] | [−0.88, +1.13] | [−0.89, +1.16] | 0.0000 (exact) | No — includes 0 |
| CNN − RoBERTa | +0.42 | [−0.52, +1.35] | [−0.52, +1.35] | [−0.52, +1.36] | 0.0000 (exact) | No — includes 0 |
| SVC − BiLSTM | +1.17 | [+0.30, +2.06] | [+0.30, +2.06] | [+0.28, +2.06] | 0.0000 (exact) | **Yes — excludes 0** |
| LR (seed 1) − RoBERTa | +0.12 | [−0.82, +1.05] | [−0.82, +1.05] | [−0.81, +1.05] | 0.0000 (exact) | No — includes 0 |
| **DistilBERT − SVC (NEW, §4)** | **+0.49** | — (not in audit file) | **[−0.19, +1.18]** | **[−0.19, +1.18]** | — | **No — includes 0** |

Exact values (proportions): SVC−RoBERTa [+0.004365, +0.021688]; LR42−RoBERTa [−0.007309, +0.010674]; DistilBERT−RoBERTa [+0.009622, +0.026360]; BiLSTM−RoBERTa [−0.008806, +0.011252]; CNN−RoBERTa [−0.005239, +0.013451]; SVC−BiLSTM [+0.002965, +0.020604]; LR1−RoBERTa [−0.008203, +0.010524]; DistilBERT−SVC [−0.001874, +0.011787].

**Verdict: all 7 comparisons in the audit file reproduce exactly** (CI endpoints and observed differences agree to < 1e-9 with the independent reimplementation), and all agree with the independent-RNG run within 0.05 points. All 4 CIs the paper quotes — SVC [+0.44, +2.17], LR seed-42 [−0.73, +1.07], DistilBERT [+0.96, +2.64], SVC−BiLSTM [+0.30, +2.06] — match the recomputed CIs to rounding. The paper's headline conclusions stand: at seed 42, the SVC and DistilBERT precision leads over RoBERTa are significant; the LR, BiLSTM, and CNN leads are not.

McNemar recomputation (errors only, for the inventory): SVC−RoBERTa p = 0.2530 (b=36, c=26); LR42−RoBERTa p = 0.0771 (b=28, c=44); DistilBERT−RoBERTa p = 0.0754 (b=32, c=49); BiLSTM−RoBERTa p = 0.000181 (b=32, c=71); CNN−RoBERTa p = 0.000556 (b=31, c=66); SVC−BiLSTM p = 9.64e-08 chi-square (b=65, c=16; paper quotes exact-binomial 3.64e-08); LR1−RoBERTa p = 0.3491 (b=32, c=41). All match the audit file exactly. **None of these p-values is evidence about precision** — note BiLSTM and CNN: highly significant McNemar p-values (fewer/more paired errors) alongside precision CIs that include zero. That is the whole point of the fix.

Spot check beyond the paired CIs: the paper's quoted single-model precision intervals (SVC [0.9746, 0.9889], LR [0.9607, 0.9793], BiLSTM [0.9613, 0.9789], DistilBERT [0.9799, 0.9930]; 1,000 resamples) match the stored `bootstrap_precision_ci` values in `baseline_results.json` exactly.

## 4. DistilBERT-vs-SVC: the missing direct comparison — COMPUTED

**The paired predictions exist, so the comparison was computed, not left missing.** Both seed-42 `y_pred` arrays are in `results/baselines/baseline_results.json` (`models.distilbert.per_seed[seed=42]` and `models.tfidf_svm.per_seed[seed=42]`), on the same 3,495 test examples; both reproduce their stored seed-42 metrics (DistilBERT P 0.9868, SVC P 0.9819).

- **DistilBERT minus SVC, seed 42, n = 3,495, 10,000 resamples: observed difference +0.49 points; paired bootstrap 95% CI [−0.19, +1.18] points (exact scheme) and [−0.19, +1.18] points (independent RNG). The interval includes zero: the DistilBERT precision lead over SVC is NOT significant at seed 42.**
- Reverse direction (SVC minus DistilBERT): −0.49 points, CI [−1.18, +0.19].
- McNemar on paired errors only: b = 26 (SVC wrong / DistilBERT right), c = 53 (SVC right / DistilBERT wrong), p = 0.0034 — DistilBERT makes significantly fewer paired errors than SVC, while its precision lead is not significant. This pair is the clearest illustration in the study of why the two tests must not be conflated.
- Caveat (same as all comparisons here): seed-42 only. DistilBERT's headline precision (0.9890) and SVC's (0.9820) are 3-seed means; no paired CI on the 3-seed-mean difference exists because RoBERTa ran once — and the same limitation applies to this pair (no paired CI on 3-seed-mean DistilBERT-vs-SVC precision exists either, for the same reason: a paired CI needs paired per-example predictions, and only seed-42 predictions are paired across these two models in the repo).

## 5. McNemar audit of the current 15-page IEEE paper

Every McNemar occurrence in the frozen PDF (`pdftotext` extraction, 15 pages) was read in context and classified. **Outcome: no remaining misuse.** Every McNemar p-value in the current paper is used only for a paired classification-error comparison, and every precision-significance claim rests on a paired bootstrap CI. (The 2 Dec paper audit found 8 conflated uses in the *previous* version; all 8 are gone in this version.)

| # | Location | Use | Classification |
|---|---|---|---|
| 1 | §IV-H Methods | Rule stated correctly: errors significant only when McNemar p < 0.05; precision significant only when its paired bootstrap 95% CI excludes zero | Legitimate (correct rule) |
| 2 | §V-B | SVC makes significantly fewer errors than BiLSTM (p = 3.64e-08, b = 16, c = 65) and than LR (p = 0.00041, b = 13, c = 39) | Legitimate (error claims; b/c verified against `results/paired_mcnemar_seed42.json`; p is the exact-binomial variant, §2) |
| 3 | §V-B | SVC (p = 0.253), LR seed-42 (p = 0.0771), DistilBERT (p = 0.0754) do not differ significantly from RoBERTa *on classification errors*; text explicitly says McNemar tests errors, not precision; precision decided by bootstrap CIs | Legitimate (error claims; values recomputed here, §3) |
| 4 | §V-B | RoBERTa makes significantly fewer paired errors than CNN (p = 0.0006) and BiLSTM (p = 0.0002) | Legitimate (error claims; recomputed 0.000556 / 0.000181, §3) |
| 5 | §V-B verdict quote | Precision claims cite bootstrap CIs ([+0.44, +2.17], [+0.96, +2.64], [+0.30, +2.06]); McNemar mentioned only to say the earlier argument was invalid and has been replaced | Legitimate |
| 6 | §V-D OOD (PhishNChips, n = 2,000) | LR makes significantly fewer paired errors than RoBERTa (p = 9.6e-28, b = 177, c = 22), BiLSTM (p = 1.9e-22), SVC (p = 8.9e-19); DistilBERT makes significantly more paired errors (p = 0.0310); the RoBERTa–LR precision difference is "not significant (confidence interval includes 0)" — CI-based, not McNemar-based | Legitimate (error claims; values traced to stored files, §5.1) |
| 7 | §V-E Multimodal (n = 96) | Paired McNemar p = 1.0 (BiLSTM), 0.625 (LR), 0.0703 (SVC) vs RoBERTa: "no model makes significantly fewer paired errors than RoBERTa on this set. That is a statement about errors, not about precision" | Legitimate (error claims; values match `results/rerun_mm/verdicts.json`, floor 0.80) |
| 8 | §VII Internal validity | Multimodal McNemar for DistilBERT vs RoBERTa is NOT RUN YET (stored RoBERTa predictions from a different recall floor) | Legitimate (missing-measurement statement) |
| 9 | §VII Conclusion validity | "McNemar tests paired errors only, so no precision claim in this paper rests on a McNemar p value: precision claims rest on paired bootstrap intervals" | Legitimate — and now **true** of this version (it was contradicted in the previous version) |
| 10 | §VIII / References | Future-work item (matched-floor multimodal McNemar); citation [22] McNemar 1947 | Legitimate |
| — | Abstract | No McNemar occurrence (the previous version's conflated abstract sentence is gone) | Clean |

### 5.1 OOD McNemar values traced to stored files

- LR vs RoBERTa: b = 177, c = 22, p = 9.584e-28 → paper 9.6e-28 ✓ (`experiments/modern_phishing_ood/reports/ood_stats_expanded.json`, phishnchips).
- LR vs BiLSTM: b = 162, c = 27, p = 1.899e-22 → paper 1.9e-22 ✓ (same file).
- LR vs SVC: b = 129, c = 20, p = 8.934e-19 → paper 8.9e-19 ✓ (same file).
- SVC vs RoBERTa: p = 1.238e-05 → RESULTS.md 1.2e-05 ✓ (same file).
- RoBERTa vs BiLSTM: b = 51, c = 31, p = 0.0359 ✓ (same file).
- DistilBERT vs RoBERTa: b = 19, c = 7, p = 0.0310 ✓ (`experiments/modern_phishing_ood/reports/paired_stats_vs_tfidf_lr.md:61`; note this pair is absent from `ood_stats_expanded.json`'s phishnchips pairs, which covers only 6 pairs — the value itself is stored in that report file).
- The paired precision difference RoBERTa − LR on PhishNChips is −0.0455, CI [−0.1446, +0.0326] (same file), which includes zero — consistent with the paper's "not significant (confidence interval includes 0)".

## 6. Verdict-generator verification

`scripts/run_system_complexity_report.py` (the fixed generator) was read in full; `tests/test_system_complexity_report.py` was run.

- **Fix confirmed in code.** `_check_set` (the precision-significance rule): `passes` requires gap ≤ 1.0 pt AND overlapping single-model bootstrap CI AND the paired bootstrap CI on the difference including zero; `significant` requires a positive gap AND the paired bootstrap CI excluding zero above. The McNemar p-value is carried in the result dict (`"mcnemar_p"`) for error reporting only and **never** enters either condition. Docstring records the fix date (2026-12-02) and the old rule it replaced. `build_system_verdict` branches on those CI-based conditions only, and states "unmeasured" rather than claiming significance when the paired CI is absent. `build_best_baseline_verdict`'s headline (RoBERTa vs SVC) rests on the paired bootstrap CI [+0.44, +2.17] only. `_paired_diff_ci_points` reads the audit JSON and returns None (never a McNemar substitute) when the comparison is absent.
- **Tests: 18 test functions, 18 passed in 45.2 s** (`.venv/bin/python -m pytest tests/test_system_complexity_report.py -q`). **Correction to the task brief: the brief said 28 tests; the file contains 18 test functions and pytest collects 18 items.** The fix-specific tests all pass, including `test_check_set_significant_needs_positive_gap_and_excluding_ci` (small McNemar p with a CI including zero is not significant; missing CI is never significant), `test_check_set_passes_needs_diff_ci_including_zero` (McNemar p > 0.05 no longer substitutes for the CI), `test_system_verdict_diff_ci_including_zero_is_neutral`, and `test_best_baseline_verdict_without_diff_ci_is_unmeasured`.
- **Generated output matches the fix.** The current `results/system_complexity_report.md` headline verdict cites the paired bootstrap CI; its "Earlier verdict (vs TF-IDF+LR)" section is `build_system_verdict` output and cites the paired bootstrap CI [−1.07, +0.73] (RoBERTa minus LR — the inversion of the audit's LR seed-42 CI, correct).
- **Two residuals to flag (not blockers for the paper, but live in the generator/report):**
  1. The best-baseline verdict's BiLSTM tail clause still emits a McNemar p-value inside the same parenthetical as a precision gap: "BiLSTM is also below SVC, by 1.00 precision points (0.9719 vs 0.9820; paired seed-42 McNemar p = 3.64e-08 — SVC is significantly better than BiLSTM on test errors)". The wording is explicitly scoped to "test errors", so it is not a precision-significance claim — but the juxtaposition is the same pattern the audit previously flagged, and a reader skimming the parenthetical can misread it.
  2. `results/system_complexity_report.json` still carries a `text_only_verdict` field containing the **old-rule output verbatim** from `run_complexity_report.build_verdict`: "Transformer is below the best simple baseline by 2.00 precision points (RoBERTa 0.9690 vs distilbert 0.9890; McNemar p = 0.0754)…". It is not rendered in the `.md` and the paper does not quote it, but the conflated text is persisted in a current output file. (It also mislabels DistilBERT as the "best simple baseline".)
  3. Related: the paper's quotation of the verdict is **edited, not verbatim**, in exactly that BiLSTM clause — the paper quotes "seed-42 paired bootstrap 95% CI on the SVC minus BiLSTM precision difference [+0.30, +2.06] points, which excludes zero" where the generator actually emits the McNemar clause above. The substituted numbers are verified correct (§3), but the paper presents the verdict as a direct quotation ("reads as follows") of generator output that does not say that in that clause.

## 7. Deferred follow-up confirmed: `scripts/run_complexity_report.py`

Confirmed still carrying the old McNemar rule (read, not run): the no-difference branch requires `p_value > 0.05` (line ~139), and the significant-gain branch requires a positive gap **and** `p_value < 0.05` (line ~167), with verdict text attributing precision significance to McNemar ("Transformer gives a significant precision gain of X points …; McNemar p = …"). The paper never cites this script: no `run_complexity` string occurs in the PDF text; the paper refers only to "the fixed verdict generator" (`run_system_complexity_report.py`). The old script's output survives only as the `text_only_verdict` field noted in §6. No action taken here (deferred follow-up, as briefed).

## 8. Seed-42-only vs multi-seed labelling

| Comparison | Evidence basis | Label |
|---|---|---|
| SVC − RoBERTa | Seed-42 paired predictions, both models | **Seed-42 only** |
| LR (seed 42) − RoBERTa | Seed-42 paired predictions | **Seed-42 only** |
| DistilBERT − RoBERTa | Seed-42 paired predictions | **Seed-42 only** |
| BiLSTM − RoBERTa | Seed-42 paired predictions | **Seed-42 only** |
| CNN − RoBERTa | Seed-42 paired predictions (CNN ran one seed) | **Seed-42 only** (single-seed model) |
| SVC − BiLSTM | Seed-42 paired predictions | **Seed-42 only** |
| LR (seed 1) − RoBERTa | Seed-1 LR vs seed-42 RoBERTa (sensitivity check for the paper's quoted p) | **Seed-42 only** (mixed-seed sensitivity) |
| DistilBERT − SVC | Seed-42 paired predictions | **Seed-42 only** |
| Any 3-seed-mean precision difference | — | **Does not exist.** RoBERTa ran once, so no paired CI on a 3-seed-mean difference can be computed. The paper states this; this stage confirms it. |

The paper's headline precisions are 3-seed means for DistilBERT (0.9890), SVC (0.9820), LR (0.9701), BiLSTM (0.9719), single-seed for RoBERTa (0.9690) and CNN (0.9732). Every CI in §3 is a seed-42 paired comparison and must not be quoted as a CI on the 3-seed-mean difference. Note the headline gaps differ from the seed-42 gaps the CIs test: e.g. the headline DistilBERT lead is 2.00 points (0.9890 − 0.9690) while the seed-42 lead the CI tests is 1.78 points; the headline SVC lead is 1.30 points while the seed-42 lead is 1.29 points.

## 9. What could not be verified (and why)

- **No paired CI on 3-seed-mean precision differences.** Impossible from stored data: RoBERTa has a single seed (its `y_pred` is identical across seed entries 42/1/7 — one evaluation copied). Stated in the paper; confirmed, not a gap in this stage's work.
- **Multimodal McNemar for DistilBERT vs RoBERTa.** Still NOT RUN YET (paper §VII): the stored RoBERTa multimodal predictions come from a different recall floor, so no protocol-matched paired test is possible from stored data. Unchanged from the paper's own statement.
- **RoBERTa/BiLSTM in-distribution calibration.** Still NOT RUN YET (paper §VII): no saved per-email in-distribution test probabilities exist for either model. Unchanged from the paper's own statement.
- **Test-count figure in the task brief.** The brief said 28 tests in `tests/test_system_complexity_report.py`; the file has 18 test functions and pytest collects 18, all passing. The "28" figure could not be verified and appears wrong; the correct count is 18.
- **Faithfulness/ablation set-size mismatch (n=49 vs n=97) and CNN latency provenance** were flagged in the earlier audit and are outside this stage's statistical scope; not re-examined here.
- **Paper-quoted verdict vs generator output.** The paper's BiLSTM clause (§6, residual 3) is an edited quotation; the numbers in it are verified, but the generator does not emit that wording. Flagged, not resolved (the paper is frozen for today's presentation).

## 10. Files produced

- `results/reproducibility_phase1/statistical_verification.py` — independent verification script (reads only; writes only into this directory).
- `results/reproducibility_phase1/statistical_verification.json` — machine-readable records of all 8 comparisons (models, direction, n, resamples, seed, observed diff, CI low/high for both RNG schemes, excludes-zero, McNemar b/c/p, status, source prediction files).
- `results/reproducibility_phase1/statistical_verification.log` — execution log of the verification script.
- `results/reproducibility_phase1/STATISTICAL_VERIFICATION.md` — this report.
