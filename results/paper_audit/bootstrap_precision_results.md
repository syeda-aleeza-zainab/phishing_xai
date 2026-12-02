# Paper audit, Task 1 — McNemar / precision

Date: 2026-12-02. Repo HEAD 6a23709. Scope: Task 1 only (McNemar and precision
claims). No model training, no Git operations, no existing file modified.
All new files are in `results/paper_audit/`.

## Headline result

The paper's central precision claim is wrong on its own stated evidence, and
the correct paired evidence points the other way at seed 42:

- The paper says no precision lead over RoBERTa is significant, citing paired
  McNemar p = 0.253 (SVC), 0.349 (LR), 0.0754 (DistilBERT). McNemar tests
  paired classification **errors**, not precision. It cannot support that
  sentence at all.
- The correct test — a paired bootstrap CI on the precision difference,
  computed here from the saved per-example predictions (10,000 resamples,
  seed 42, n = 3,495) — shows the TF-IDF+SVC lead (+1.29 points,
  95% CI [+0.44, +2.17]) and the DistilBERT lead (+1.78 points,
  95% CI [+0.96, +2.64]) both **exclude zero** at seed 42, i.e. they are
  significant on the paired evidence. Only the TF-IDF+LR lead (+0.17 points,
  95% CI [−0.73, +1.07]) does not exclude zero.
- Consequence for the paper: the McNemar argument for "H3 is not supported
  on precision" is invalid, and on the only paired evidence available the
  SVC and DistilBERT precision leads are significant at seed 42. The
  direction of Finding 1 ("the transformer does not beat the best simple
  baseline on precision") survives — it is in fact strengthened — but the
  "not significant" wording and every McNemar p attached to a precision
  claim must go. See §7 for exact rewordings.
- Standing caveat (applies to every CI below): the paper's headline
  precisions for DistilBERT (0.9890), TF-IDF+SVC (0.9820), TF-IDF+LR
  (0.9701) and BiLSTM (0.9719) are **three-seed means**, while RoBERTa
  (0.9690) is single-seed 42. Every CI below is a **seed-42 paired
  comparison only**. It is NOT a CI on the three-seed-mean difference and
  must never be quoted as one. No paired CI on the three-seed-mean
  difference exists, because RoBERTa was run once.

## 1. Method

- Labels: canonical test split rebuilt with the repo's own
  `phishing_xai.baselines.load_splits` (`data/Phishing_Email.csv` +
  `results/splits.json`). n = 3,495 (1,322 phishing / 2,173 safe).
- Predictions: per-example `y_pred` embedded in
  `results/baselines/baseline_results.json`,
  `models.<model>.per_seed[seed].y_pred`. Seed 42 throughout (RoBERTa is
  single-seed 42). Before bootstrapping, every `y_pred` was verified to
  reproduce its stored per-seed precision/recall/F1 to < 1e-9; all passed
  (see `bootstrap_precision_results.json`, `verification` block).
- Bootstrap: 10,000 resamples with replacement, seed 42, same scheme as
  the repo's own bootstrap functions (`RandomState(42).randint`). The SAME
  resample indices are used for both models (paired). Precision is
  phishing-class precision; a resample with no predicted positives would
  score 0.0 (zero such resamples occurred in any comparison).
- McNemar values were recomputed with the repo's own `mcnemar_test`
  (chi-square with continuity correction; exact binomial when b + c < 25)
  for the inventory only. They are never used here as evidence about
  precision.

## 2. Prediction-file inventory (text test set, n = 3,495)

All five required seed-42 comparisons ARE computable. No comparison in
§6 is inconclusive.

| Model | Per-example test predictions | Location used | Verified? |
|---|---|---|---|
| RoBERTa (seed 42) | EXISTS — `y_pred` embedded in JSON | `results/baselines/baseline_results.json`, `models.roberta_eval.per_seed[seed=42].y_pred` | Reproduces P 0.9690 / R 0.9932 / F1 0.9809 exactly. The same array is copied to the seed-1 and seed-7 entries (single evaluation). No standalone RoBERTa `test_pred.npy` exists anywhere in the repo or in `kaggle_downloads`. |
| TF-IDF+SVC (seed 42) | EXISTS — embedded in JSON | Same file, `models.tfidf_svm.per_seed[seed=42].y_pred` | Reproduces P 0.9819 / R 0.9871 / F1 0.9845. Identical to `kaggle_downloads/stage_d/results/baselines/tfidf_svm_seed42_test_pred.npy` and to `kaggle_downloads/results_v7/results/stage_a/tfidf_svm_seed42_test_pred.npy`. |
| TF-IDF+LR (seeds 42 and 1) | EXISTS — embedded in JSON | Same file, `models.tfidf_lr.per_seed[seed=42].y_pred` and `[seed=1].y_pred` | Seed 42 reproduces P 0.9707 / R 0.9788 / F1 0.9748; seed 1 reproduces P 0.9702 / R 0.9849 / F1 0.9775. Seed-42 array identical to the stage_d and results_v7 `.npy` files. |
| DistilBERT (seed 42) | EXISTS — embedded in JSON **and** standalone file | JSON `models.distilbert.per_seed[seed=42].y_pred`; also `results/distilbert/seed_42/test_pred.npy` (+ seeds 1, 7) | Reproduces P 0.9868 / R 0.9614 / F1 0.9739. The `.npy` and the embedded array are identical. |
| BiLSTM tuned (seed 42) | EXISTS — embedded in JSON | Same file, `models.bilstm.per_seed[seed=42].y_pred` | Reproduces P 0.9702 / R 0.9614 / F1 0.9658. Identical to `kaggle_downloads/results_v7/results/bilstm/bilstm_seed42_test_pred.npy`. **Differs in 75 positions** from `kaggle_downloads/stage_d/results/baselines/bilstm_seed42_test_pred.npy` (which gives P 0.9682 / R 0.9675 / F1 0.9678 and does NOT reproduce the stored metrics). The in-repo array is the one the paper's numbers were computed from, so it is the one used here. |
| CNN (seed 42) | EXISTS — embedded in JSON | Same file, `models.cnn.per_seed[seed=42].y_pred` | Reproduces P 0.9732 / R 0.9614 / F1 0.9673. Identical to `kaggle_downloads/stage_d/results/baselines/cnn_seed42_test_pred.npy`. |
| BiLSTM-big (seed 42) | EXISTS — embedded in JSON | Same file, `models.bilstm_big.per_seed[seed=42].y_pred` | Reproduces P 0.9711 / R 0.9652 / F1 0.9681. Not quoted in the paper; not bootstrapped. |

Notes on the file layout, for the record:

- `results/paired_mcnemar_seed42.json` contains **only b/c disagreement
  counts and p-values** (SVC vs BiLSTM b = 16, c = 65; SVC vs LR b = 13,
  c = 39). It contains **no per-example predictions**. Its `sources`
  point at `results_v7/...` paths that exist only under
  `~/workspace/kaggle_downloads/results_v7/`, not in the repo.
- No standalone RoBERTa, TF-IDF, BiLSTM or CNN test-prediction `.npy`
  exists inside the repo; the only in-repo `.npy` predictions are
  DistilBERT's three seeds. The embedded `y_pred` arrays in
  `results/baselines/baseline_results.json` are the authoritative
  per-example source, and they are what the paper's McNemar and bootstrap
  numbers were computed from (provenance: `comparisons_provenance`,
  "Computed locally 2026-11-19 from the executed Kaggle Stage D
  predictions (per-seed y_pred, n=3495)").
- `results/baselines/`, `results/bilstm/` and `results/robustness_rerun/`
  contain no per-example test predictions at all (only JSON aggregates).
- OOD per-example predictions exist separately
  (`experiments/modern_phishing_ood/predictions/`, one CSV per model per
  set) and were used only to spot-check the §V-D claims (§5).

## 3. Full inventory of McNemar uses in the paper

Source: `~/workspace/phishing_xai_ieee/build_report.py` (12 lines contain
"McNemar"). Verified against the regenerated DOCX
(`~/workspace/your_files/Phishing_XAI_IEEE_Report.docx`, python-docx) and
PDF (pdftotext): the same occurrences appear in both, at Abstract / §IV-H /
§V-B (×3) / §V-D / §V-E / §VII (×2) / §VIII (×2) / References. Table IV
itself (build_report.py line 389) has **no** McNemar column. §VI
(Discussion, lines 472–483) contains **no** McNemar occurrence — verified,
nothing to reword there.

Classification rule: LEGITIMATE = the p-value is used only as a test of
paired classification errors ("fewer/more paired errors"). CONFLATED = a
McNemar p-value is attached to a precision-difference claim (a precision
lead being "significant" / "not significant", or a verdict on a precision
gap).

| # | Location (build_report.py line; DOCX para) | Use | Classification |
|---|---|---|---|
| 1 | Abstract, line 273 (DOCX para 3) | "no precision lead over RoBERTa is significant under a paired McNemar test" | **CONFLATED** |
| 2 | §IV-H Metrics and statistics, line 371 (DOCX para 61) | Significance rule: "A difference is called significant only when the difference is positive and the paired McNemar p value is below 0.05" — in the same sentence as "McNemar tests paired classification errors only, never precision superiority directly" | **CONFLATED** (the rule itself; it contradicts its own caveat) |
| 3 | §V-B, line 388 (DOCX para 70) | "TF-IDF+SVC gives McNemar p = 0.253, TF-IDF+LR gives p = 0.349 and DistilBERT gives p = 0.0754, so none of the three precision leads is a significant paired difference, and H3 is not supported on precision" | **CONFLATED** |
| 4 | §V-B, line 388 (same para) | "RoBERTa does make significantly fewer paired errors than the CNN (p = 0.0006) and the tuned BiLSTM (p = 0.0002), and TF-IDF+SVC makes significantly fewer errors than BiLSTM (p = 3.64e-08, b = 16, c = 65) and than TF-IDF+LR (p = 0.00041, b = 13, c = 39)" | **LEGITIMATE** (error claims; b/c and p verified — see §5) |
| 5 | §V-B, line 388 (same para) | "only DistilBERT's interval [0.9799, 0.9930] sits entirely above it, and even there the paired McNemar test is not significant, which is a reminder that a higher point estimate is not a proven gain" | **CONFLATED** (the "even there" clause re-applies McNemar to a precision interval) |
| 6 | §V-B, line 399 (DOCX para 74) | Quoted code-generated verdict: "(RoBERTa 0.9690 vs SVC 0.9820; McNemar p = 0.2530)" next to a 1.30-point precision gap; "BiLSTM is also below SVC, by 1.00 precision points (0.9719 vs 0.9820; paired seed-42 McNemar p = 3.64e-08)"; "the verdict is −2.00 points (p = 0.0754)" vs DistilBERT | **CONFLATED** (all three p-values sit next to precision gaps) |
| 7 | §V-B Finding 1, line 400 (DOCX para 75) | "TF-IDF+SVC reaches 0.9820 against RoBERTa's 0.9690 with McNemar p = 0.2530, and DistilBERT's precision lead (0.9890, p = 0.0754) is also not significant under a paired test" | **CONFLATED** |
| 8 | §V-D OOD, line 426 (DOCX para 87) | "TF-IDF+LR makes significantly fewer paired errors than RoBERTa (McNemar p = 9.6e-28, b = 177, c = 22), than BiLSTM (p = 1.9e-22) and than TF-IDF+SVC (p = 8.9e-19)"; "DistilBERT makes significantly more paired errors (p = 0.0310)"; "the paired precision difference between RoBERTa and LR is not significant (confidence interval includes 0)" | **LEGITIMATE** (all error claims; the precision sentence is already CI-based, not McNemar-based — verified, see §5) |
| 9 | §V-E multimodal, line 448 (DOCX para 97) | "The paired McNemar tests on the multimodal set give p = 1.0 for BiLSTM, p = 0.625 for TF-IDF+LR and p = 0.0703 for TF-IDF+SVC against RoBERTa, so no multimodal gain over RoBERTa is significant" | **CONFLATED** (wording: "gain" is a precision/F1 notion; the p-values are error tests. The underlying p-values are legitimate error tests; the sentence misuses them) |
| 10 | §VII Internal validity, line 487 (DOCX para 119) | "the multimodal McNemar for DistilBERT against RoBERTa is NOT RUN YET because the stored RoBERTa predictions come from a different recall floor" | **LEGITIMATE** (missing-measurement statement, not a claim) |
| 11 | §VII Conclusion validity, line 489 (DOCX para 121) | "McNemar tests paired errors only, so no precision claim in this paper rests on a McNemar p value; precision claims rest on bootstrap intervals" | **CONTRADICTED — see §4.** The first clause is correct; the second is false as a description of this paper. |
| 12 | §VIII Conclusion, line 492 (DOCX para 123) | "TF-IDF with a support vector classifier reaches 0.9820 against RoBERTa's 0.9690 (McNemar p = 0.2530), and DistilBERT's precision lead (0.9890, p = 0.0754) is also not significant under a paired test" | **CONFLATED** |
| 13 | §VIII Future work, line 493 (DOCX para 124) | "completing the missing measurements … (… the multimodal McNemar for DistilBERT against RoBERTa at a matched recall floor …)" | **LEGITIMATE** (future-work item) |
| 14 | References, line 522 (DOCX para 151) | "[22] Q. McNemar, 'Note on the sampling error…', Psychometrika, 1947" | **LEGITIMATE** (citation) |

Count: 8 conflated uses across 7 paragraphs (items 1, 2, 3, 5, 6, 7, 9,
12), 5 legitimate uses (items 4, 8, 10, 13, 14) plus the correct caveat
clause inside item 2, 1 internal contradiction (item 11), 1 section
verified absent (§VI).

## 4. Internal contradiction (recorded)

- §VII Conclusion validity (line 489) states: "no precision claim in this
  paper rests on a McNemar p value; precision claims rest on bootstrap
  intervals."
- The Abstract (line 273), §V-B (lines 388, 399, 400) and the Conclusion
  (line 492) all rest precision claims ("not significant", "no precision
  lead … is significant") directly on McNemar p-values 0.2530, 0.349 and
  0.0754.
- Both cannot be true. Line 489 is correct about what McNemar *is* and
  false about what this paper *does*. The fix is to make the paper match
  line 489 (rewordings in §7), not to delete line 489.
- Secondary weakness in line 489's second half: the "bootstrap intervals"
  the paper actually quotes in §V-B are **single-model** precision
  intervals (SVC [0.9746, 0.9889], LR [0.9607, 0.9793], BiLSTM
  [0.9613, 0.9789], DistilBERT [0.9799, 0.9930]; 1,000 resamples), not
  paired-difference intervals. Noting that a single-model interval
  contains RoBERTa's point estimate is not a paired test of the
  difference. The paired-difference intervals in §6 are the correct
  evidence and did not exist in the paper before this audit.

## 5. Verification of the quoted McNemar values (recomputed 2026-12-02)

All recomputations use the repo's own `mcnemar_test` on the in-repo
`y_pred` arrays above (b = first model wrong / second right).

| Pair (A vs B) | Recomputed b / c / p | Paper's quoted value | Match? |
|---|---|---|---|
| SVC vs RoBERTa | b = 36, c = 26, p = 0.253038 | p = 0.253 / 0.2530 | Yes |
| LR (seed 1) vs RoBERTa | b = 32, c = 41, p = 0.349104 | p = 0.349 / 0.3491 | Yes — **but note: seed 1, not seed 42** (see below) |
| LR (seed 42) vs RoBERTa | b = 28, c = 44, p = 0.0771 | — (paper quotes the seed-1 value) | The paper's 0.3491 is the seed-1 pairing; the seed-42 pairing gives 0.0771. Both are error tests, neither tests precision. |
| DistilBERT vs RoBERTa | b = 32, c = 49, p = 0.075440 | p = 0.0754 | Yes for p. Stored b/c in `baseline_results.json` are flipped (49 / 32: that entry was computed with A = DistilBERT, B = RoBERTa); p is unaffected (symmetric). |
| BiLSTM vs RoBERTa | b = 32, c = 71, p = 0.000181 | p = 0.0002 | Yes |
| CNN vs RoBERTa | b = 31, c = 66, p = 0.000556 | p = 0.0006 | Yes |
| BiLSTM-big vs RoBERTa | b = 30, c = 63, p = 0.000906 | p = 0.0009 (RESULTS.md only, not the paper) | Yes |
| SVC vs BiLSTM (seed 42) | b = 16, c = 65, chi-square p = 9.64e-08 | p = 3.64e-08 | b/c match; p differs by **method**: the paper's 3.64e-08 is the exact-binomial p from `results/paired_mcnemar_seed42.json`, while the repo's `mcnemar_test` gives the chi-square-with-continuity-correction p = 9.64e-08 for the same b/c. Same conclusion (highly significant). |
| SVC vs LR (seed 42) | b = 13, c = 39, chi-square p = 0.000527 | p = 0.00041 | Same method note as above: 0.00041 is the exact-binomial p from `paired_mcnemar_seed42.json`. Same conclusion. |

Provenance findings:

1. **LR p = 0.3491 is a seed-1 pairing.** `baseline_results.json`
   `comparisons_vs_roberta.tfidf_lr.reference_seed` is 1, because the
   computing script took the first per-seed entry with a `y_pred` and
   `tfidf_lr.per_seed` is ordered [1, 7, 42]. The paper never says this;
   it presents 0.349 beside seed-42 comparisons. The seed-42 LR pairing
   gives p = 0.0771. (Neither value tests precision.)
2. **Two McNemar variants are mixed without disclosure.** The
   vs-RoBERTa p-values (0.253, 0.349, 0.0754, 0.0002, 0.0006) come from
   the repo's chi-square-with-continuity-correction test; the SVC-vs-
   BiLSTM (3.64e-08) and SVC-vs-LR (0.00041) p-values come from the
   exact-binomial test in `paired_mcnemar_seed42.json`. Conclusions are
   unchanged in every case, but the paper should state one method.
3. **OOD spot-check (recomputed, threshold 0.5, PhishNChips n = 2,000):**
   LR vs RoBERTa b = 177, c = 22, p = 9.58e-28 (paper: 9.6e-28 ✓);
   SVC vs RoBERTa p = 1.24e-05 (✓); BiLSTM vs RoBERTa b = 51, c = 31,
   p = 0.0359 (✓); DistilBERT vs RoBERTa b = 7, c = 19, p = 0.031 (✓).
   Paired precision difference LR − RoBERTa = +0.0455, 95% CI
   [−0.0276, +0.1529] (1,000 resamples, seed 42) — includes 0, confirming
   line 426's "not significant (confidence interval includes 0)".
   (RESULTS.md quotes the same difference as −0.046 [−0.145, +0.033] for
   RoBERTa − LR; endpoints differ slightly from this recomputation,
   likely a different resampling run — conclusion unchanged.)
4. **Multimodal spot-check (`results/rerun_mm/verdicts.json`,
   floor 0.80, n = 96):** BiLSTM p = 1.0 (b = 1, c = 0), LR p = 0.625
   (b = 1, c = 3), SVC p = 0.0703125 (b = 1, c = 7) — all match line 448.
   These are legitimate paired-error tests; only the sentence's word
   "gain" is wrong.

## 6. Paired bootstrap results (the correct precision evidence)

Script: `bootstrap_precision.py` in this directory (10,000 resamples,
seed 42). Full numbers in `bootstrap_precision_results.json`.
"Diff" = comparator precision minus RoBERTa precision (seed 42), in
proportion points; multiply by 100 for percentage points. "Excludes 0"
means the 95% CI lies entirely above (or below) zero.

| Comparison | n | P (comparator, seed 42) | P (RoBERTa) | Observed diff | Bootstrap 95% CI | CI excludes 0? | Prediction files used | Conclusive? |
|---|---|---|---|---|---|---|---|---|
| TF-IDF+SVC − RoBERTa | 3,495 | 0.9819 (paper headline 0.9820 = 3-seed mean) | 0.9690 | +0.0129 (+1.29 pts) | [+0.0044, +0.0217] ([+0.44, +2.17] pts) | **Yes — significant** | `results/baselines/baseline_results.json` `models.tfidf_svm.per_seed[seed=42].y_pred` + `models.roberta_eval.per_seed[seed=42].y_pred` | **Conclusive (seed 42 only).** Paired predictions exist for both models on the same 3,495 examples. NOT a CI on the 3-seed-mean difference. |
| TF-IDF+LR (seed 42) − RoBERTa | 3,495 | 0.9707 (headline 0.9701 = 3-seed mean) | 0.9690 | +0.0017 (+0.17 pts) | [−0.0073, +0.0107] ([−0.73, +1.07] pts) | No | `models.tfidf_lr.per_seed[seed=42].y_pred` + RoBERTa as above | **Conclusive (seed 42 only).** Same basis as above. |
| DistilBERT (seed 42) − RoBERTa | 3,495 | 0.9868 (headline 0.9890 = 3-seed mean) | 0.9690 | +0.0178 (+1.78 pts) | [+0.0096, +0.0264] ([+0.96, +2.64] pts) | **Yes — significant** | `models.distilbert.per_seed[seed=42].y_pred` (identical to `results/distilbert/seed_42/test_pred.npy`) + RoBERTa as above | **Conclusive (seed 42 only).** Same basis as above. |
| BiLSTM (tuned) − RoBERTa | 3,495 | 0.9702 (headline 0.9719 = 3-seed mean) | 0.9690 | +0.0012 (+0.12 pts) | [−0.0088, +0.0113] ([−0.88, +1.13] pts) | No | `models.bilstm.per_seed[seed=42].y_pred` + RoBERTa as above | **Conclusive (seed 42 only).** Same basis as above. Note the contrast: BiLSTM's precision is a hair *above* RoBERTa's while RoBERTa makes significantly *fewer errors* (McNemar p = 0.00018) — possible because BiLSTM's errors are mostly missed phishing (recall 0.9614 vs 0.9932), not false positives. This is the cleanest demonstration that McNemar does not test precision. |
| CNN − RoBERTa | 3,495 | 0.9732 (single seed) | 0.9690 | +0.0042 (+0.42 pts) | [−0.0052, +0.0135] ([−0.52, +1.35] pts) | No | `models.cnn.per_seed[seed=42].y_pred` + RoBERTa as above | **Conclusive (seed 42 only).** Same basis as above. Same contrast as BiLSTM: CNN precision slightly above RoBERTa's, yet RoBERTa makes significantly fewer errors (p = 0.00056). |
| TF-IDF+SVC − BiLSTM | 3,495 | 0.9819 | 0.9702 | +0.0117 (+1.17 pts) | [+0.0030, +0.0206] ([+0.30, +2.06] pts) | **Yes — significant** | `models.tfidf_svm.per_seed[seed=42].y_pred` + `models.bilstm.per_seed[seed=42].y_pred` | **Conclusive (seed 42 only).** Added because the verdict (line 399) attaches McNemar p = 3.64e-08 to this 1.00-point precision gap; the bootstrap is the correct evidence and it agrees in direction. |
| TF-IDF+LR (seed 1) − RoBERTa — sensitivity | 3,495 | 0.9702 | 0.9690 | +0.0012 (+0.12 pts) | [−0.0082, +0.0105] ([−0.82, +1.05] pts) | No | `models.tfidf_lr.per_seed[seed=1].y_pred` + RoBERTa as above | **Conclusive (seed 1 vs seed 42 pairing).** This is the pairing behind the paper's quoted McNemar p = 0.3491. Included so the synthesis step can see that the LR conclusion ("not significant") survives on bootstrap evidence under either seed pairing. |

No comparison is inconclusive: paired per-example predictions exist for
every model on the text test set. The only limit is the seed caveat —
every CI above is a seed-42 comparison, and the paper's headline
differences are three-seed-mean differences (SVC +1.30 pts, DistilBERT
+2.00 pts, LR +0.11 pts, BiLSTM +0.29 pts against RoBERTa's 0.9690),
which have no paired interval because RoBERTa was run once.

Descriptive bootstrap detail (from the JSON, not a p-value): fraction of
resamples in which the comparator's precision was not above RoBERTa's —
SVC 0.0014, LR seed 42 0.3519, DistilBERT 0.0000, BiLSTM 0.4147,
CNN 0.1951, SVC vs BiLSTM 0.0048, LR seed 1 0.4117. Zero degenerate
resamples in all comparisons.

## 7. Exact rewordings for every conflated passage

General rule applied: delete the McNemar p-value from every precision
sentence; replace it with the paired bootstrap CI on the precision
difference (seed 42, §6); keep the McNemar p-value only where the sentence
is about paired errors. Where the paper's headline number is a three-seed
mean, the rewording says so and does not present the seed-42 CI as a CI
on the mean difference.

### R1 — Abstract (line 273; DOCX para 3)

Original: "no precision lead over RoBERTa is significant under a paired
McNemar test."

Corrected: "on the seed-42 paired predictions, the precision leads of
TF-IDF+SVC (+1.29 points, paired bootstrap 95% CI [+0.44, +2.17] points)
and DistilBERT (+1.78 points, 95% CI [+0.96, +2.64] points) exclude zero,
while the TF-IDF+LR lead (+0.17 points, 95% CI [−0.73, +1.07] points)
does not; no paired interval on the three-seed-mean leads exists because
RoBERTa was run once."

### R2 — §IV-H, significance rule (line 371; DOCX para 61)

Original: "A difference is called significant only when the difference is
positive and the paired McNemar p value is below 0.05; McNemar tests
paired classification errors only, never precision superiority directly,
and the test statistic, p value, test size and disagreement counts are
reported beside every significance claim."

Corrected: "A difference in paired classification errors is called
significant only when the paired McNemar p value is below 0.05, and the
test statistic, p value, test size and disagreement counts are reported
beside every such claim. McNemar tests paired classification errors only,
never precision superiority directly: a difference in precision is called
significant only when its paired bootstrap 95% confidence interval
excludes zero. Bootstrap 95% confidence intervals use 1,000 resamples
with seed 42 for single-model precision, and 10,000 resamples with seed
42 for paired precision differences."

### R3 — §V-B, headline paragraph (line 388; DOCX para 70)

Original: "The paired tests decide the headline: against RoBERTa,
TF-IDF+SVC gives McNemar p = 0.253, TF-IDF+LR gives p = 0.349 and
DistilBERT gives p = 0.0754, so none of the three precision leads is a
significant paired difference, and H3 is not supported on precision."

Corrected: "The paired tests decide the headline. On classification
errors, TF-IDF+SVC (McNemar p = 0.253), TF-IDF+LR (p = 0.349, seed-1
predictions) and DistilBERT (p = 0.0754) do not differ significantly from
RoBERTa — but a McNemar p value tests paired errors, not precision. On
precision itself, the seed-42 paired bootstrap 95% intervals are
[+0.44, +2.17] points for TF-IDF+SVC, [−0.73, +1.07] points for TF-IDF+LR
(seed 42) and [+0.96, +2.64] points for DistilBERT, so the TF-IDF+SVC
and DistilBERT precision leads exclude zero at seed 42 while the
TF-IDF+LR lead does not. The McNemar argument for H3 not being supported
on precision is therefore invalid: on the only paired evidence available,
H3 is not supported for TF-IDF+LR, but the TF-IDF+SVC and DistilBERT
leads are significant at seed 42. No paired interval on the
three-seed-mean leads exists because RoBERTa was run once."

Original (same paragraph): "only DistilBERT's interval [0.9799, 0.9930]
sits entirely above it, and even there the paired McNemar test is not
significant, which is a reminder that a higher point estimate is not a
proven gain."

Corrected: "only DistilBERT's interval [0.9799, 0.9930] sits entirely
above it. The paired bootstrap interval for the DistilBERT minus RoBERTa
precision difference at seed 42 is [+0.96, +2.64] points, which excludes
zero, so the DistilBERT precision lead is significant on the paired
seed-42 evidence; a higher point estimate alone is still not a proven
gain, and the three-seed-mean lead has no paired interval because RoBERTa
was run once."

No change to the legitimate half of this paragraph: "RoBERTa does make
significantly fewer paired errors than the CNN (p = 0.0006) and the tuned
BiLSTM (p = 0.0002), and TF-IDF+SVC makes significantly fewer errors than
BiLSTM (p = 3.64e-08, b = 16, c = 65) and than TF-IDF+LR (p = 0.00041,
b = 13, c = 39)." Retain verbatim (optionally note the last two p-values
are exact-binomial).

### R4 — §V-B, quoted complexity verdict (line 399; DOCX para 74)

Original (quoted verdict): "RoBERTa is below the best simple baseline by
1.30 precision points on the text test set (RoBERTa 0.9690 vs SVC 0.9820;
McNemar p = 0.2530) at 28.6x CPU latency and 31.4x parameters. … BiLSTM
is also below SVC, by 1.00 precision points (0.9719 vs 0.9820; paired
seed-42 McNemar p = 3.64e-08), at 2.35x CPU latency and 1.57x
parameters." And: "Against DistilBERT as the highest-precision baseline
the verdict is −2.00 points (p = 0.0754)".

Corrected: "RoBERTa is below the best simple baseline by 1.30 precision
points on the text test set (RoBERTa 0.9690 vs SVC 0.9820; seed-42 paired
bootstrap 95% CI on the difference [+0.44, +2.17] points, which excludes
zero) at 28.6x CPU latency and 31.4x parameters. … BiLSTM is also below
SVC, by 1.00 precision points (0.9719 vs 0.9820; seed-42 paired bootstrap
95% CI on the SVC minus BiLSTM precision difference [+0.30, +2.06]
points, which excludes zero), at 2.35x CPU latency and 1.57x parameters."
And: "Against DistilBERT as the highest-precision baseline the verdict is
−2.00 points (seed-42 paired bootstrap 95% CI on the DistilBERT minus
RoBERTa precision difference [+0.96, +2.64] points, which excludes
zero)".

Note for the synthesis step: the verdict string itself is code-generated
(`results/system_complexity_report.json` `verdict`,
`verdict_vs_tfidf_lr`, `text_only_verdict`, generated by
`scripts/run_system_complexity_report.py::build_system_verdict`), and the
verdict rule's three conditions (gap ≤ 1.0 pt, CI overlap, McNemar
p > 0.05) use McNemar p as a precision condition. The paper quote cannot
be fixed honestly without fixing the generator to use the paired
bootstrap CI instead of McNemar p for the precision leg, and regenerating
`results/system_complexity_report.md/.json`. The sentence after the quote
("No simple system passed all three verdict conditions on both sets, so
the 'transformer is not statistically justified' verdict did not
trigger; the verdict is that the transformer is not justified by a
precision gain") also needs revisiting once the generator is fixed: the
"not justified by a precision gain" conclusion is, if anything,
strengthened by the bootstrap (the baselines beat RoBERTa on precision
significantly at seed 42), but its stated statistical basis (the three
conditions including McNemar p > 0.05) is invalid.

### R5 — §V-B, Finding 1 (line 400; DOCX para 75)

Original: "On the held-out test set the transformer does not beat the
best simple baseline on precision: TF-IDF+SVC reaches 0.9820 against
RoBERTa's 0.9690 with McNemar p = 0.2530, and DistilBERT's precision lead
(0.9890, p = 0.0754) is also not significant under a paired test."

Corrected: "On the held-out test set the transformer trails the best
simple baseline on precision in point terms: TF-IDF+SVC reaches 0.9820
against RoBERTa's 0.9690, and DistilBERT reaches 0.9890. On the seed-42
paired predictions both leads are significant under a paired bootstrap:
TF-IDF+SVC by +1.29 points (95% CI [+0.44, +2.17] points) and DistilBERT
by +1.78 points (95% CI [+0.96, +2.64] points). No paired interval on the
three-seed-mean leads exists because RoBERTa was run once."

No change to the rest of Finding 1 ("RoBERTa's advantage is recall
(0.9932), and its complexity is not justified by a precision gain on this
dataset"): that conclusion is strengthened, not weakened, by the
bootstrap, but it now rests on the bootstrap CIs rather than on McNemar.

### R6 — §V-E, multimodal (line 448; DOCX para 97)

Original: "The paired McNemar tests on the multimodal set give p = 1.0
for BiLSTM, p = 0.625 for TF-IDF+LR and p = 0.0703 for TF-IDF+SVC against
RoBERTa, so no multimodal gain over RoBERTa is significant, …"

Corrected: "The paired McNemar tests on the multimodal set give p = 1.0
for BiLSTM, p = 0.625 for TF-IDF+LR and p = 0.0703 for TF-IDF+SVC
against RoBERTa, so no model makes significantly fewer paired errors than
RoBERTa on this set. That is a statement about errors, not about
precision: on precision, BiLSTM ties RoBERTa at 1.00, while TF-IDF+LR
(0.9412) and TF-IDF+SVC (0.9556) score below RoBERTa (1.00), so there is
no positive precision gain for a paired test to assess in the first
place."

No change to the rest of the paragraph, including the DistilBERT
multimodal McNemar NOT RUN YET sentence.

### R7 — §VII, Conclusion validity (line 489; DOCX para 121)

Original: "McNemar tests paired errors only, so no precision claim in
this paper rests on a McNemar p value; precision claims rest on bootstrap
intervals."

Corrected: "McNemar tests paired errors only, so no precision claim in
this paper rests on a McNemar p value: precision claims rest on paired
bootstrap intervals on the precision difference (10,000 resamples,
seed 42)."

This sentence is only true once R1–R6 are applied; do not apply it
alone.

### R8 — §VIII, Conclusion (line 492; DOCX para 123)

Original: "On a cleaned test set of 3,495 emails the transformer does not
beat the best simple baseline on precision: TF-IDF with a support vector
classifier reaches 0.9820 against RoBERTa's 0.9690 (McNemar p = 0.2530),
and DistilBERT's precision lead (0.9890, p = 0.0754) is also not
significant under a paired test, while RoBERTa keeps the highest recall
(0.9932)."

Corrected: "On a cleaned test set of 3,495 emails the transformer trails
the best simple baseline on precision in point terms: TF-IDF with a
support vector classifier reaches 0.9820 against RoBERTa's 0.9690, and
DistilBERT reaches 0.9890. On the seed-42 paired predictions both leads
are significant under a paired bootstrap (TF-IDF+SVC +1.29 points, 95% CI
[+0.44, +2.17] points; DistilBERT +1.78 points, 95% CI [+0.96, +2.64]
points), while RoBERTa keeps the highest recall (0.9932). No paired
interval on the three-seed-mean leads exists because RoBERTa was run
once."

## 8. Legitimate McNemar uses — retain verbatim

- §V-B line 388, error half: "RoBERTa does make significantly fewer
  paired errors than the CNN (p = 0.0006) and the tuned BiLSTM
  (p = 0.0002), and TF-IDF+SVC makes significantly fewer errors than
  BiLSTM (p = 3.64e-08, b = 16, c = 65) and than TF-IDF+LR (p = 0.00041,
  b = 13, c = 39)."
- §V-D line 426, all McNemar clauses (LR fewer errors p = 9.6e-28,
  b = 177, c = 22; vs BiLSTM p = 1.9e-22; vs SVC p = 8.9e-19;
  DistilBERT more errors p = 0.0310) plus the CI-based precision sentence.
- §V-E line 448, the p-values themselves (1.0 / 0.625 / 0.0703) as error
  tests — only the word "gain" in the sentence goes (R6).
- §VII line 487 and §VIII line 493, the multimodal-McNemar NOT RUN YET
  statements.
- References line 522, McNemar (1947) citation.
- §IV-H line 371, the caveat clause "McNemar tests paired classification
  errors only, never precision superiority directly" — retain, and make
  the rule around it match it (R2).

## 9. Out of scope / flags for the synthesis step (not done here)

- The verdict generator (`scripts/run_system_complexity_report.py`)
  must stop using McNemar p as a precision condition, and
  `results/system_complexity_report.md/.json` must be regenerated; the
  same conflation also sits in `results/RESULTS.md` line 46, which
  repeats the paper's McNemar-based precision sentences. Task 1 does not
  modify code or docs, so these are flagged, not fixed.
- H3's status: the paper says "H3 is not supported on precision" on the
  basis of the McNemar argument. That basis is invalid. At seed 42 the
  paired bootstrap supports the SVC and DistilBERT precision leads and
  does not support the LR lead. Whether H3 is "supported" depends on what
  H3 claims (see §IV-A) and on a three-seed paired analysis that cannot
  be run from stored data because RoBERTa has one seed. The synthesis
  step should restate H3's precision verdict in seed-42 terms rather
  than keep the current sentence.
- The LR McNemar p = 0.3491 is a seed-1 pairing presented beside seed-42
  comparisons; the two McNemar variants (chi-square with continuity
  correction vs exact binomial) are mixed without disclosure. Both are
  minor next to the main conflation, but the methods section should
  state one variant and one seed rule.

## 10. Files written (all under `results/paper_audit/`)

- `bootstrap_precision.py` — the paired-bootstrap script (10,000
  resamples, seed 42; verification of every `y_pred` against stored
  metrics; McNemar recomputation for the inventory).
- `bootstrap_precision_results.json` — machine-readable results:
  verification block, all 7 comparisons with observed diffs, bootstrap
  CIs, recomputed McNemar b/c/p, prediction files used, seed caveat.
- `bootstrap_precision_results.md` — this file.

No other file was created, modified or deleted. No model was trained. No
Git operation was run. No script that writes experiment files was re-run.
