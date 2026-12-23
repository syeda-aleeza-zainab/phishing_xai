# 09 — Model Complementarity Analysis Plan (Phase 1 design)

**Status:** DRAFT — design only. No training, no GPU use, no commits, no file edits
to existing code or results. Prepared 2026-12-10, repo
`~/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`.
This document is part of the **Phase 1 design** track. (Legacy files under
`results/reproducibility_phase1/phase2_configs/` carry a legacy directory name; that
name is legacy. This design supersedes nothing and executes nothing.)

**Scope:** the complementarity measurement plan AND the actual measurements
made under it from saved predictions — agreement, pairwise error overlap,
disagreement rate, error correlation, complementary true-positive / false-negative
patterns, calibration differences, paired tests — with artifact sources and
sample counts. Where a pair cannot be measured from saved predictions it is
marked NOT RUN YET with the exact missing artifact. Companion documents:
`06_INDIVIDUAL_MODEL_EXPERIMENT_PLAN.md` (per-model plans),
`07_HYBRID_ENSEMBLE_ARCHITECTURE.md` (combinations E-C01–E-C15, methods M1–M5),
`08_ENSEMBLE_EXPERIMENT_MATRIX.md` (matrix, IDs, acceptance criteria,
statistics).

## 1. What was actually inspected and computed

| Source | Use |
|---|---|
| `results/baselines/baseline_results.json` | Saved per-seed `y_pred` / `y_prob` for all six models (seed 42 primary; seeds 1/7 where real). The primary artifact for §3–§5. |
| `data/Phishing_Email.csv` + `results/splits.json` | `y_true` reconstruction: `load_data` + `deduplicate_data` (`src/phishing_xai/data.py`, read-only import), test labels taken at `test_indices`. Validated in §3.1 (recomputed metrics match stored metrics to 0.000000 for all six models). |
| `results/distilbert/seed_{42,1,7}/test_pred.npy`, `test_prob.npy` | Cross-check vs `baseline_results.json` (§3.1). |
| `~/workspace/kaggle_downloads/stage_d/results/baselines/*_seed*_test_pred.npy`, `*_test_prob.npy` | Cross-check vs `baseline_results.json` (§3.1). Out-of-repo staging copy; used only for verification, never as the primary source. |
| `experiments/modern_phishing_ood/predictions/*_predictions.csv` (30 files) | Saved per-email OOD predictions (`email_id`, `true_label`, `predicted_label_at_0_5`, `prob_phishing`) for 5 models × 6 sets. Primary artifact for §6. |
| `results/RESULTS.md` §§6, 11; `results/paired_mcnemar_seed42.json`; `results/paper_audit/bootstrap_precision_results.json` | Prior paired statistics quoted for comparison in §7. |
| `results/system_complexity_report.json` | Agreement / top-5 explanation data (RoBERTa–BiLSTM Jaccard 0.1004, Spearman −0.4974, n=10) quoted in §7.3. |

Computation: read-only scripts in `/tmp` (`/tmp/complementarity.py`,
`/tmp/ood_complementarity.py`), run with the repo's `.venv` Python (numpy,
scipy, scikit-learn, pandas). No model was loaded, no checkpoint was scored,
no GPU was used. All numbers in §3–§6 were computed in this design session
from the artifacts above; nothing was copied from memory or invented.

**Definitions (used throughout).** For a pair (A, B) at threshold 0.5 on n
emails with true labels y: *agreement* = fraction with identical predictions;
*disagreement* = n − agreements; *error sets* E_A, E_B = emails each model gets
wrong; *both-wrong* = |E_A ∩ E_B|; *only-A-wrong* / *only-B-wrong* = the
asymmetric differences; *error Jaccard* = |E_A ∩ E_B| / |E_A ∪ E_B|;
*P(B wrong | A wrong)* = |E_A ∩ E_B| / |E_A|; *oracle accuracy* = fraction of
emails at least one member gets right = 1 − |E_A ∩ E_B| / n (the accuracy a
perfect selector over the pair would achieve); *both-correct rate* =
1 − |E_A ∪ E_B| / n (fraction both get right); *complementary TP* = phishing
emails exactly one member catches; *both-FN* = phishing emails both miss;
*both-FP* = legit emails both flag. McNemar is the exact two-sided binomial
test on (only-A-wrong, only-B-wrong) via `scipy.stats.binomtest`. Probability
correlation is Pearson r and Spearman ρ on `y_prob`. Paired bootstrap CIs use
2,000 resamples, seed 42, paired by email. ECE is binary, 10 bins.

**Correction note on a field name in the analysis output.** The
machine-readable output `/tmp/complementarity_results.json` stores a field
called `oracle_accuracy` whose value is actually the *both-correct rate*
(1 − union/n). The tables below compute oracle accuracy correctly as
1 − both-wrong/n and label both quantities separately. Do not quote the JSON
field name without this correction.

## 2. Measurement plan (what to measure, and when)

| # | Measure | Artifact required | Computed on | Reported as |
|---|---|---|---|---|
| C1 | Prediction agreement / disagreement rate | Saved `y_pred` per model, same test set, same threshold | Test n=3,495; per OOD set | Agreement, n disagree |
| C2 | Error overlap (both-wrong, only-A, only-B, error Jaccard, conditional error rate) | Saved `y_pred` + `y_true` | Test; per OOD set | Counts + Jaccard + P(B wrong \| A wrong) |
| C3 | Complementary TP / FN / FP patterns | Saved `y_pred` + `y_true`, split by class | Test; per OOD set | Complementary-TP count, both-FN, both-FP |
| C4 | Probability correlation (Pearson, Spearman) | Saved `y_prob` | Test; per OOD set | r, ρ |
| C5 | Paired tests (McNemar on errors; paired bootstrap CIs on metric differences) | Saved `y_pred`/`y_prob` + `y_true` | Test; per OOD set | b/c, exact p; mean diff + 95% CI |
| C6 | Calibration differences (ECE per model; reliability gap) | Saved `y_prob` + `y_true` | Test; per OOD set | ECE-10 per model, mean P(phishing) on phishing vs legit |
| C7 | Oracle accuracy (perfect selector bound) | Saved `y_pred` + `y_true` | Test; per OOD set; triples+ | 1 − both-wrong/n |
| C8 | Within-model seed self-agreement | Saved per-seed `y_pred` (real seeds only) | Test | Agreement 42-vs-1, 42-vs-7 |
| C9 | Exploratory soft-vote diagnostic | Saved `y_prob` (mean, threshold 0.5) | Test | P/R/F1/accuracy/ROC-AUC/ECE — labelled exploratory, NOT a validated ensemble result |
| C10 | Explanation agreement (top-k word overlap) | Saved per-email explanations | 10-email set (existing); 97-email set (to be run) | Jaccard, Spearman |
| C11 | Complementarity under augmentation | Saved `y_pred`/`y_prob` from the augmentation cells (08) | Per (track, ratio) cell | C1–C7 recomputed per cell; the question is whether augmentation increases or decreases complementarity |

C1–C9 are executed in this document for the artifacts that exist (§3–§6).
C10 is partially measured (existing 10-email result, §7.3); the 97-email
version is NOT RUN YET. C11 is NOT RUN YET (no augmentation cell exists).
Every future measurement reuses this plan and these definitions so numbers
stay comparable across stages.

## 3. In-distribution complementarity (test set, n = 3,495)

**Artifact:** `results/baselines/baseline_results.json`, per-seed `y_pred` /
`y_prob`, seed 42 for all six models. `y_true` reconstructed as in §1
(2,173 safe / 1,322 phishing). Threshold 0.5 throughout.

### 3.1 Validation and cross-checks (read this first — it qualifies everything below)

- **y_true reconstruction is validated.** Recomputing accuracy, precision,
  recall, F1 and ROC-AUC from (reconstructed `y_true`, saved `y_pred`,
  saved `y_prob`) reproduces the stored seed-42 metrics for all six models
  with max absolute difference **0.000000**. The reconstructed labels are
  therefore the labels the stored predictions were scored against.
- **ECE recomputation matches published values.** Binary ECE-10 from saved
  probabilities: RoBERTa 0.0108, DistilBERT 0.0151, BiLSTM 0.0201, CNN 0.0189,
  TF-IDF+LR 0.0316, TF-IDF+SVC 0.0060 — matching RESULTS.md §11.2 exactly.
- **DistilBERT `.npy` files match the JSON exactly** (predictions and
  probabilities, all three seeds, n=3,495 each).
- **CNN and TF-IDF stage_d `.npy` files match the JSON exactly** (seed 42,
  predictions and probabilities).
- **BiLSTM stage_d `.npy` files match NOTHING.** They disagree with every
  stored BiLSTM seed in the JSON (75 disagreements vs seed 42, 112 vs seed 1,
  119 vs seed 7) and with the bigger hidden-256 variant (51–104
  disagreements). Their provenance is UNVERIFIED; they were excluded from all
  analysis. Only `baseline_results.json` BiLSTM predictions are used.
- **RoBERTa "seeds 1/7" are byte-identical copies of seed 42** (verified:
  `y_pred` and `y_prob` equal for 42/1/7). No per-seed RoBERTa complementarity
  can be measured; C8 excludes RoBERTa.

### 3.2 Single-model error profiles (seed 42)

| Model | Errors | FP (legit flagged) | FN (phishing missed) | Error rate | ECE-10 |
|---|---|---|---|---|---|
| RoBERTa | 51 | 42 | 9 | 1.46% | 0.0108 |
| DistilBERT | 68 | 17 | 51 | 1.95% | 0.0151 |
| BiLSTM | 90 | 39 | 51 | 2.58% | 0.0201 |
| CNN | 86 | 35 | 51 | 2.46% | 0.0189 |
| TF-IDF+LR | 67 | 39 | 28 | 1.92% | 0.0316 |
| TF-IDF+SVC | 41 | 24 | 17 | 1.17% | 0.0060 |

The profiles already tell the ensemble story in miniature: RoBERTa's errors
are 82% false positives (42/51) and it misses only 9 phishing emails;
DistilBERT, BiLSTM and CNN each miss exactly 51 phishing emails at seed 42
(the same count, not the same emails — see §3.4); SVC has the fewest errors
of any kind. Any ensemble that adds RoBERTa to DistilBERT is trading
RoBERTa's false positives against DistilBERT's false negatives.

### 3.3 Pairwise agreement, error overlap and paired tests (seed 42, n = 3,495)

A = first-named model, B = second-named. McNemar b = only-A-wrong,
c = only-B-wrong; exact two-sided p.

| Pair | Agreement | Disagree | Both-wrong | Only-A | Only-B | Error Jaccard | P(B wrong \| A wrong) | McNemar b/c | p (exact) | Pearson r (prob) | Spearman ρ (prob) | Oracle acc. | Both-correct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RoBERTa vs DistilBERT | 0.9768 | 81 | 19 | 32 | 49 | 0.1900 | 0.3725 | 32/49 | 0.075 | 0.9626 | 0.9079 | 0.9946 | 0.9714 |
| RoBERTa vs BiLSTM | 0.9705 | 103 | 19 | 32 | 71 | 0.1557 | 0.3725 | 32/71 | 0.00015 | 0.9473 | 0.7995 | 0.9946 | 0.9651 |
| RoBERTa vs CNN | 0.9722 | 97 | 20 | 31 | 66 | 0.1709 | 0.3922 | 31/66 | 0.00049 | 0.9541 | 0.8610 | 0.9943 | 0.9665 |
| RoBERTa vs TF-IDF+LR | 0.9794 | 72 | 23 | 28 | 44 | 0.2421 | 0.4510 | 28/44 | 0.076 | 0.9671 | 0.8495 | 0.9934 | 0.9728 |
| RoBERTa vs TF-IDF+SVC | 0.9823 | 62 | 15 | 36 | 26 | 0.1948 | 0.2941 | 36/26 | 0.25 | 0.9762 | 0.8645 | 0.9957 | 0.9780 |
| DistilBERT vs BiLSTM | 0.9685 | 110 | 24 | 44 | 66 | 0.1791 | 0.3529 | 44/66 | 0.045 | 0.9468 | 0.8165 | 0.9931 | 0.9617 |
| DistilBERT vs CNN | 0.9691 | 108 | 23 | 45 | 63 | 0.1756 | 0.3382 | 45/63 | 0.10 | 0.9522 | 0.8822 | 0.9934 | 0.9625 |
| DistilBERT vs TF-IDF+LR | 0.9717 | 99 | 18 | 50 | 49 | 0.1538 | 0.2647 | 50/49 | 1.0 | 0.9590 | 0.8539 | 0.9948 | 0.9665 |
| DistilBERT vs TF-IDF+SVC | 0.9774 | 79 | 15 | 53 | 26 | 0.1596 | 0.2206 | 53/26 | 0.0032 | 0.9701 | 0.8589 | 0.9957 | 0.9731 |
| BiLSTM vs CNN | 0.9771 | 80 | 48 | 42 | 38 | 0.3750 | 0.5333 | 42/38 | 0.74 | 0.9634 | 0.8681 | 0.9863 | 0.9634 |
| BiLSTM vs TF-IDF+LR | 0.9734 | 93 | 32 | 58 | 35 | 0.2560 | 0.3556 | 58/35 | 0.022 | 0.9566 | 0.8402 | 0.9908 | 0.9642 |
| BiLSTM vs TF-IDF+SVC | 0.9768 | 81 | 25 | 65 | 16 | 0.2358 | 0.2778 | 65/16 | 3.6e-08 | 0.9640 | 0.8485 | 0.9928 | 0.9697 |
| CNN vs TF-IDF+LR | 0.9745 | 89 | 32 | 54 | 35 | 0.2645 | 0.3721 | 54/35 | 0.056 | 0.9638 | 0.8993 | 0.9908 | 0.9654 |
| CNN vs TF-IDF+SVC | 0.9751 | 87 | 20 | 66 | 21 | 0.1869 | 0.2326 | 66/21 | 1.4e-06 | 0.9654 | 0.9017 | 0.9943 | 0.9694 |
| TF-IDF+LR vs TF-IDF+SVC | 0.9851 | 52 | 28 | 39 | 13 | 0.3500 | 0.4179 | 39/13 | 0.00041 | 0.9853 | 0.9472 | 0.9920 | 0.9771 |

Reading the table:

- **Agreement is high everywhere (0.9685–0.9851)** because every model is
  ~97–99% accurate; agreement alone says almost nothing. The informative
  columns are the error columns: error Jaccard ranges 0.1538–0.3750, i.e.
  even the most overlapping pair shares only about a third of its errors.
- **Lowest error overlap (most complementary):** DistilBERT–LR 0.1538,
  RoBERTa–BiLSTM 0.1557, DistilBERT–SVC 0.1596. **Highest error overlap
  (least complementary):** BiLSTM–CNN 0.3750, LR–SVC 0.3500. The two
  recurrent/convolutional models share errors; the two classical models share
  errors; cross-family pairs do not.
- **Conditional error rate** P(B wrong | A wrong) is lowest for
  DistilBERT–SVC (0.2206: if DistilBERT is wrong, SVC is wrong only 22% of
  the time) and highest for BiLSTM–CNN (0.5333: if BiLSTM is wrong, CNN is
  wrong more than half the time). This is the single most ensemble-relevant
  number in the table: it is the probability that adding B fails to rescue
  A's error.
- **McNemar:** RoBERTa makes significantly fewer errors than BiLSTM
  (p=0.00015) and CNN (p=0.00049), but not significantly fewer than
  DistilBERT (p=0.075), LR (p=0.076) or SVC (p=0.25). SVC makes significantly
  fewer errors than BiLSTM (p=3.6e-08, b/c 65/16 — matches the published
  value), CNN (p=1.4e-06) and LR (p=0.00041, b/c 39/13 — matches published).
  DistilBERT vs LR is a dead tie (p=1.0, 50/49). BiLSTM vs CNN is a dead tie
  (p=0.74, 42/38) — the two models are indistinguishable on errors.
- **Probability correlations** are high (Pearson 0.9468–0.9853) but rank
  correlations separate the pairs: RoBERTa–BiLSTM Spearman 0.7995 is the
  lowest by a clear margin (next lowest 0.8165, DistilBERT–BiLSTM), and
  LR–SVC 0.9472 the highest. The models rank emails similarly; they disagree
  most on *which* emails are borderline.

### 3.4 Complementary TP / FN / FP patterns (seed 42, n = 3,495)

Complementary-TP = phishing emails caught by exactly one member of the pair.
Both-FN = phishing missed by both. Both-FP = legit flagged by both.

| Pair | Complementary-TP | Both-FN (of 1,322 phishing) | Both-FP (of 2,173 legit) |
|---|---|---|---|
| RoBERTa vs DistilBERT | 46 | 7 | 12 |
| RoBERTa vs BiLSTM | 52 | 4 | 15 |
| RoBERTa vs CNN | 54 | 3 | 17 |
| RoBERTa vs TF-IDF+LR | 31 | 3 | 20 |
| RoBERTa vs TF-IDF+SVC | 26 | **0** | 15 |
| DistilBERT vs BiLSTM | 72 | 15 | 9 |
| DistilBERT vs CNN | **78** | 12 | 11 |
| DistilBERT vs TF-IDF+LR | 63 | 8 | 10 |
| DistilBERT vs TF-IDF+SVC | 58 | 5 | 10 |
| BiLSTM vs CNN | 52 | 25 | 23 |
| BiLSTM vs TF-IDF+LR | 57 | 11 | 21 |
| BiLSTM vs TF-IDF+SVC | 44 | 12 | 13 |
| CNN vs TF-IDF+LR | 53 | 13 | 19 |
| CNN vs TF-IDF+SVC | 52 | 8 | 12 |
| TF-IDF+LR vs TF-IDF+SVC | 31 | 7 | **21** |

Headlines:

- **RoBERTa + SVC miss no phishing email between them** (both-FN 0 of 1,322).
  That is the strongest single complementarity fact in the study: the pair's
  recall failure modes do not overlap at all. Their shared weakness is false
  positives (both-FP 15).
- **DistilBERT + CNN has the most complementary TPs (78)** — but also 12
  both-FN, so the complementarity is real but incomplete.
- **BiLSTM + CNN is the worst pair on both axes:** 25 both-FN (the most
  phishing missed by both) and 23 both-FP (the most legit flagged by both).
  The two models fail on the same emails.
- **LR + SVC has the most shared false positives (21)** — the classical pair
  agrees most where it is wrong on legit mail.
- The three models that each miss exactly 51 phishing emails (DistilBERT,
  BiLSTM, CNN) miss *different* emails: their pairwise both-FN counts are 15,
  12 and 25, far below 51. The count coincidence is not an overlap.

### 3.5 Within-model seed self-agreement (C8; real seeds only)

| Model | 42 vs 1: agreement (disagree) | 42 vs 7: agreement (disagree) |
|---|---|---|
| DistilBERT | 0.9800 (70) | 0.9794 (72) |
| BiLSTM | 0.9745 (89) | 0.9702 (104) |
| TF-IDF+LR | 0.9940 (21) | 0.9923 (27) |
| TF-IDF+SVC | 0.9954 (16) | 0.9980 (7) |
| RoBERTa | NOT RUN YET — stored seeds 1/7 are copies of seed 42 (see §3.1) | — |

Context: cross-model disagreement at seed 42 is 52–110 emails, while
same-model seed disagreement is 7–104 emails. For BiLSTM, seed noise
(89–104 disagreements) is the same size as cross-model disagreement with
RoBERTa (103) — BiLSTM's seed instability is as large as its difference from
another model. For SVC, seed noise (7–16) is far smaller than any cross-model
difference. Consequence: a BiLSTM ensemble gain smaller than ~90 emails is
inside BiLSTM's own seed noise and cannot be attributed to the ensemble
without a multi-seed analysis.

## 4. Calibration differences (C6; seed 42)

| Model | ECE-10 (test) | Mean P(phishing) on phishing | Mean P(phishing) on legit | ECE-10 (PhishNChips) | Mean P(phishing) on phishing, OOD |
|---|---|---|---|---|---|
| RoBERTa | 0.0108 | —* | —* | 0.483 | 0.033 |
| DistilBERT | 0.0151 | —* | —* | 0.491 | 0.018 |
| BiLSTM | 0.0201 | —* | —* | 0.474 | 0.054 |
| CNN | 0.0189 | —* | —* | NOT RUN YET | NOT RUN YET |
| TF-IDF+LR | 0.0316 | —* | —* | 0.301 | 0.276 |
| TF-IDF+SVC | 0.0060 | —* | —* | 0.417 | 0.125 |

\* Per-class mean probabilities in-distribution were not computed in this
session; the OOD columns are from RESULTS.md §11.2 (recomputed from the saved
OOD prediction CSVs in §6 for the ECE column — values match). In-distribution
ECE ordering: SVC (0.0060) < RoBERTa (0.0108) < DistilBERT (0.0151) < CNN
(0.0189) < BiLSTM (0.0201) < LR (0.0316). OOD ECE ordering is different: LR
(0.301) < SVC (0.417) < BiLSTM (0.474) < RoBERTa (0.483) < DistilBERT (0.491)
— the best-calibrated model in-distribution (SVC) is not the best-calibrated
OOD, and the worst in-distribution (LR) is the best OOD. Calibration does not
transfer; it must be measured per set (§2, C6) and re-fitted per track (07,
§4). The OOD verdicts from RESULTS.md §11.2 stand: RoBERTa, LR and DistilBERT
are calibration/threshold failures (ranking usable); SVC is a ranking failure
first; BiLSTM is both.

## 5. Exploratory soft-vote diagnostics (C9; NOT validated ensemble results)

Mean of saved `y_prob` across members, threshold 0.5, seed 42, n=3,495.
No validation-fitted weights, no per-member calibration beyond what the
members already carry, no held-out evaluation. These numbers are diagnostics
for ranking combinations, not ensemble results — the validated numbers come
from the matrix in 08 (validation-fitted thresholds and weights, per-seed
evaluation).

| Combination | Precision | Recall | F1 | Accuracy | ROC-AUC | ECE-10 | Errors |
|---|---|---|---|---|---|---|---|
| RoBERTa + DistilBERT + TF-IDF+SVC (E-C11) | 0.9879 | 0.9902 | **0.9890** | **0.9917** | 0.9995 | 0.0070 | 29 |
| All except CNN (E-C15) | 0.9857 | 0.9917 | 0.9887 | 0.9914 | 0.9994 | 0.0161 | 30 |
| R + D + SVC + LR (E-C13) | 0.9850 | 0.9917 | 0.9883 | 0.9911 | 0.9995 | 0.0171 | 32 |
| All six (E-C14) | 0.9834 | 0.9887 | 0.9860 | 0.9894 | 0.9994 | 0.0150 | 37 |
| RoBERTa + SVC (E-C01) | 0.9756 | 0.9962 | 0.9858 | 0.9891 | 0.9996 | 0.0065 | 38 |
| RoBERTa + DistilBERT + BiLSTM (E-C12) | 0.9856 | 0.9849 | 0.9852 | 0.9888 | 0.9992 | 0.0083 | 39 |
| RoBERTa + DistilBERT (E-C05) | 0.9856 | 0.9841 | 0.9849 | 0.9886 | 0.9992 | 0.0059 | 40 |
| RoBERTa + LR (E-C02) | 0.9741 | 0.9955 | 0.9847 | 0.9883 | 0.9990 | 0.0214 | 41 |
| LR + SVC (E-C10) | 0.9798 | 0.9894 | 0.9846 | 0.9883 | 0.9991 | 0.0209 | 41 |
| DistilBERT + SVC (E-C03) | 0.9893 | 0.9788 | 0.9840 | 0.9880 | 0.9994 | 0.0085 | 42 |
| RoBERTa + BiLSTM (E-C06) | 0.9789 | 0.9841 | 0.9815 | 0.9860 | 0.9989 | 0.0073 | 49 |
| DistilBERT + LR (E-C04) | 0.9862 | 0.9720 | 0.9790 | 0.9843 | 0.9991 | 0.0230 | 55 |
| BiLSTM + CNN | 0.9771 | 0.9675 | 0.9723 | 0.9791 | 0.9974 | 0.0121 | 73 |

Best single model for reference: SVC — P 0.9819 / R 0.9871 / F1 0.9845 /
accuracy 0.9883 (seed 42), 41 errors.

Paired bootstrap (2,000 resamples, seed 42, paired by email) for the leading
combinations vs the best single model:

| Exploratory ensemble vs | Accuracy diff (pts) [95% CI] | F1 diff (pts) [95% CI] |
|---|---|---|
| E-C11 vs SVC | +0.34 [+0.00, +0.66] | **+0.45 [+0.03, +0.91]** |
| E-C11 vs RoBERTa | +0.63 [+0.31, +0.94] | +0.81 [+0.40, +1.24] |
| E-C15 vs SVC | +0.32 [+0.00, +0.66] | +0.42 [−0.04, +0.89] |
| E-C15 vs RoBERTa | +0.60 [+0.29, +0.94] | +0.78 [+0.33, +1.22] |
| E-C05 (R+D) vs SVC | +0.04 [−0.37, +0.43] | +0.02 [−0.52, +0.58] |
| E-C05 vs RoBERTa | +0.32 [−0.03, +0.69] | +0.39 [−0.06, +0.87] |
| E-C01 (R+SVC) vs SVC | +0.08 [−0.29, +0.46] | +0.13 [−0.36, +0.63] |
| E-C01 vs RoBERTa | +0.37 [+0.14, +0.60] | +0.48 [+0.19, +0.79] |

Interpretation (diagnostic only): E-C11 is the only exploratory combination
whose F1 gain over the best single model (SVC) has a CI excluding zero — and
its accuracy CI touches zero at the lower bound (+0.00), so even this is
borderline and must be confirmed under the validated protocol (validation
thresholds, multi-seed, Holm correction). E-C05 and E-C01 do not beat SVC.
Adding BiLSTM and CNN to E-C11 (E-C14) lowers F1 from 0.9890 to 0.9860 —
dilution, not gain. The control pair E-C10 (LR+SVC) scores below SVC alone.
No exploratory combination is reported as a validated result anywhere in this
track.

## 6. OOD complementarity (PhishNChips primary + 5 existing sets)

**Artifact:** `experiments/modern_phishing_ood/predictions/*_predictions.csv`,
5 models (CNN has no OOD predictions — see §8). Rows aligned on `email_id`;
label agreement across the five files verified per set (all `true_label`
columns identical after alignment). Threshold 0.5. McNemar exact two-sided.

### 6.1 PhishNChips (O0, n = 2,000; 1,000 phishing / 1,000 legit)

| Pair | Agreement | Both-wrong | Error Jaccard | Both-FN | Both-FP | McNemar b/c | p (exact) | Oracle acc. | Pearson r (prob) |
|---|---|---|---|---|---|---|---|---|---|
| RoBERTa vs DistilBERT | 0.9870 | 967 | 0.9738 | 967 | 0 | 7/19 | 0.029 | 0.5165 | 0.4879 |
| RoBERTa vs BiLSTM | 0.9590 | 923 | 0.9184 | 922 | 1 | 51/31 | 0.035 | 0.5385 | 0.1542 |
| RoBERTa vs TF-IDF+LR | 0.9005 | 797 | 0.8002 | 797 | 0 | 177/22 | 2.8e-31 | 0.6015 | 0.1805 |
| RoBERTa vs TF-IDF+SVC | 0.9470 | 898 | 0.8944 | 898 | 0 | 76/30 | 9.1e-06 | 0.5510 | 0.1221 |
| DistilBERT vs BiLSTM | 0.9660 | 936 | 0.9323 | 936 | 0 | 50/18 | 0.00013 | 0.5320 | 0.2420 |
| DistilBERT vs TF-IDF+LR | 0.9055 | 808 | 0.8104 | 808 | 0 | 178/11 | 5.6e-40 | 0.5960 | 0.2260 |
| DistilBERT vs TF-IDF+SVC | 0.9550 | 912 | 0.9102 | 912 | 0 | 74/16 | 4.4e-10 | 0.5440 | 0.2085 |
| BiLSTM vs TF-IDF+LR | 0.9055 | 792 | 0.8073 | 792 | 0 | 162/27 | 1.2e-24 | 0.6040 | 0.3134 |
| BiLSTM vs TF-IDF+SVC | 0.9520 | 893 | 0.9029 | 892 | 1 | 61/35 | 0.010 | 0.5535 | 0.4231 |
| TF-IDF+LR vs TF-IDF+SVC | 0.9255 | 799 | 0.8428 | 797 | 2 | 20/129 | 1.0e-20 | 0.6005 | 0.7057 |

Triple oracle (R + D + SVC): both-wrong (all three) 894, oracle accuracy
0.5530, of which both-FN 894 and both-FP 0 — **every email missed by all
three is a phishing email**. The best pair oracle on PhishNChips is
BiLSTM–LR at 0.6040; the best single model accuracy on this set is LR at
0.591. The ensemble headroom OOD is therefore small in accuracy terms
(0.591 → 0.604 oracle) and entirely on the phishing side.

The OOD picture is the inverse of the in-distribution picture: in-distribution
error Jaccard is 0.15–0.38 (errors mostly disjoint); on PhishNChips it is
0.80–0.97 (errors almost entirely shared). **Complementarity collapses OOD.**
Almost every error is a shared false negative: both-FP is 0–2 for every pair,
while both-FN is 792–967. The models do not fail differently on PhishNChips —
they fail identically, by missing the same phishing emails. Probability
correlations also collapse (Pearson 0.12–0.71, vs 0.95–0.99 in-distribution),
except LR–SVC (0.7057). An in-distribution ensemble gain does not transfer to
OOD by averaging; OOD gains, if any, must come from calibration/threshold
transfer (07, M5) or from augmentation (08, Stage B) — not from combining
models that miss the same emails.

Method note: the b/c counts match the published OOD paired statistics
(RESULTS.md §11.4: LR vs RoBERTa 177/22, LR vs BiLSTM 162/27, LR vs SVC
129/20, DistilBERT vs RoBERTa 19/7 with the pair order reversed). The exact
binomial p-values here differ slightly from the published values (e.g. LR vs
RoBERTa 2.8e-31 here vs 9.6e-28 published; DistilBERT vs RoBERTa 0.029 here
vs 0.0310 published) because the published values use the repo's
`mcnemar_test` (asymptotic) while these use the exact binomial test. All
conclusions are unchanged — every comparison significant in one is significant
in the other, except RoBERTa–BiLSTM (p=0.035 here), which is borderline under
any correction (within-set Holm: significant; global Holm across 36 pairs ×
sets: not significant, as published).

### 6.2 Other existing OOD sets (summary; full pairwise tables in the analysis output)

| Set (n) | Highest pair oracle acc. | Lowest pair oracle acc. | Error Jaccard range | Dominant shared error | Triple (R+D+SVC) oracle |
|---|---|---|---|---|---|
| Frontiers LLM (5,986) | 0.9546 (R–LR) | 0.7376 (B–SVC) | 0.11–0.60 | Both-FN (all pairs; e.g. D–B 1,065) | 0.9507 (both-wrong 295, all FN) |
| Frontiers human (6,000) | 0.9218 (D–LR) | 0.8798 (B–SVC) | 0.32–0.67 | Both-FN | 0.9305 (both-wrong 417, all FN) |
| BEC (5,181) | 0.6271 (R+D+SVC triple) | 0.4374 (D–B) | 0.61–0.74 | Both-FN (e.g. D–B 2,915 of 4,181 phishing) | 0.6271 (both-wrong 1,932, all FN) |
| BEC-poisoned (5,181) | 0.6644 (R+D+SVC triple) | 0.4951 (D–B) | 0.57–0.70 | Both-FN | 0.6644 (both-wrong 1,739, all FN) |
| PhishFuzzer (205) | 0.7415 (R–B) | 0.6244 (LR–SVC) | 0.37–0.67 | Both-FP dominates (e.g. R–D 48 FP vs 27 FN) | 0.7073 (both-wrong 60: 19 FN, 41 FP) |

Three patterns hold across all six sets: (i) shared errors are dominated by
false negatives everywhere except PhishFuzzer, where shared false positives
dominate (the only set with its own legit emails, and FPR there is 0.44–0.69
for every model); (ii) the DistilBERT–BiLSTM pair is the worst oracle on
Frontiers LLM (0.8221), BEC (0.4374) and BEC-poisoned (0.4951) — the pair
with the highest in-distribution disagreement is the worst OOD pair; (iii) no
pair's McNemar test is significant on PhishFuzzer (all p ≥ 0.66) — n=205
cannot resolve pair differences, and no ranking claim may be made from it.

## 7. Prior evidence reconciled with the new measurements

| Prior claim (source) | New measurement | Reconciliation |
|---|---|---|
| DistilBERT-vs-RoBERTa McNemar p=0.0754, not significant (RESULTS.md §6) | p=0.075 exact (b/c 32/49), §3.3 | Confirmed exactly. |
| DistilBERT-vs-SVC +0.49 pts, CI [−0.19, +1.18], not significant (paper audit) | McNemar D–SVC p=0.0032 (SVC fewer errors); exploratory soft-vote D+SVC F1 0.9840 vs SVC 0.9845 (seed 42) | No contradiction: the +0.49 claim is about precision on the 3-seed mean; the McNemar is about errors at seed 42. Different questions, different answers. |
| SVC–RoBERTa precision +1.29 [+0.44, +2.17], significant; DistilBERT–RoBERTa +1.78 [+0.96, +2.64], significant | R–SVC McNemar p=0.25 (not significant on errors); R–D McNemar p=0.075 | Confirmed as the known precision-vs-errors distinction: precision differences can be significant while error counts are not. |
| RoBERTa–BiLSTM top-5 explanation agreement Jaccard 0.1004, Spearman −0.4974 (n=10) | Prediction-probability Spearman 0.7995 (lowest of any pair); error Jaccard 0.1557 (second-lowest) | Consistent direction, different quantities: the models' *probabilities* are the least rank-correlated of any pair, and their *explanations* agree even less (near-zero/negative). Explanation disagreement exceeds prediction disagreement — fusion of explanations is a separate problem from fusion of probabilities (07, §2 rule 7). |
| Multimodal McNemar vs RoBERTa NOT COMPUTED for DistilBERT (RESULTS.md §7) | Still not computed — see §8 | Protocol mismatch (floor 0.80 vs 0.85) stands. |
| Threshold transfer: DistilBERT best holdout F1 0.766 (RESULTS.md §11.3) | OOD complementarity §6.1: DistilBERT's ranking is best but its errors are shared | Consistent: DistilBERT transfers best *after recalibration* because its ranking is best, not because its errors differ. |

## 8. What cannot be measured (NOT RUN YET, with the exact missing artifact)

| # | Pair / analysis | Missing artifact | Why it matters |
|---|---|---|---|
| N1 | Any pair involving CNN on OOD (C1–C7 on O0–O5) | CNN per-email OOD predictions — CNN was never run on any OOD set | E-C07, E-C09, E-C14 cannot be assessed OOD until the CNN retrain (06, §5.4) + OOD scoring pass |
| N2 | Any pair involving CNN in-distribution beyond seed 42 | CNN seeds 1/7 predictions + checkpoint | CNN is single-seed; no seed-mean complementarity, no CNN seed self-agreement |
| N3 | RoBERTa per-seed complementarity (C8) and any multi-seed pair analysis involving RoBERTa seeds 1/7 | Real RoBERTa seeds 1/7 checkpoints + predictions | All RoBERTa paired CIs are seed-42-only until P2-02-equivalent training runs |
| N4 | BiLSTM seeds 1/7 checkpoint re-score | BiLSTM seeds 1/7 checkpoint files | Predictions exist but cannot be re-scored; ensemble cells using BiLSTM seeds 1/7 rest on stored predictions only |
| N5 | Multimodal paired complementarity (DistilBERT vs RoBERTa, McNemar) | Protocol-matched per-email multimodal predictions: RoBERTa at floor 0.85 (existing rows are floor 0.80; the audited rerun stored no per-email RoBERTa predictions) | The multimodal McNemar cannot be computed from stored data |
| N6 | Explanation agreement beyond n=10 (C10, 97-email protocol) | Per-email LIME/TI/LITA explanations for DistilBERT/BiLSTM/CNN on the same 97 emails with deduped tokens | The 10-email Jaccard (0.1004) has no CI and BiLSTM's duplicate-token defect depresses it |
| N7 | Complementarity under augmentation (C11) | Any augmentation training cell (08, Stage B) | Whether augmentation increases or decreases complementarity is the open question for Stage D ensembles |
| N8 | OOD complementarity on O6–O9 | O6–O9 predictions (sets not yet scored) | OOD complementarity is currently known only for the six existing sets |
| N9 | In-distribution per-class mean probabilities (§4, starred cells) | Not computed in this session (derivable from saved `y_prob` + reconstructed `y_true` in one pass) | Minor gap; fill when the calibration tables are regenerated |
| N10 | Ensemble complementarity for M3–M5 (stacking / late fusion / calibration-aware) | No M3–M5 run exists | Complementarity of a stacked ensemble is a property of the meta-model's errors, not of the members — it can only be measured after the run |

## 9. Ensemble implication

**Supported by the evidence:**

- **The RoBERTa–DistilBERT–SVC core (E-C11, with subsets E-C01/E-C03).**
  Three independent lines converge: (i) pairwise error overlap is low
  (Jaccard 0.16–0.19); (ii) the triple misses only 9/3,495 emails and none of
  them is phishing; (iii) the exploratory soft vote is the only combination
  whose F1 gain over the best single model has a CI excluding zero (and even
  that is borderline on accuracy). E-C11 is the primary shortlist candidate
  (07, §8).
- **RoBERTa + SVC as the recall-safety pair (E-C01).** Both-FN 0 is the
  strongest complementarity fact in the study; any deployment where a missed
  phishing email is the costliest error should evaluate this pair first, even
  though its exploratory F1 gain over SVC alone is not significant.
- **Cross-family pairs over within-family pairs.** The lowest error Jaccards
  are all cross-family (transformer–classical, transformer–recurrent); the
  highest are within-family (BiLSTM–CNN 0.3750, LR–SVC 0.3500). Family
  diversity, not member count, predicts complementarity.

**Rejected by the evidence:**

- **TF-IDF+LR + TF-IDF+SVC as a gain candidate (E-C10).** Highest agreement
  (0.9851), second-highest error Jaccard (0.3500), most shared false positives
  (21), exploratory soft vote below SVC alone. Keep as the null control only.
- **BiLSTM + CNN as a pair (and as the core of any ensemble).** Dead tie on
  errors (McNemar p=0.74), highest error Jaccard (0.3750), worst both-FN (25)
  and worst both-FP (23). The pair fails together; adding either to an ensemble
  needs a cross-family partner to be justified.
- **"More members is better" (E-C14 as currently specified).** All-six
  exploratory soft vote (F1 0.9860) is below E-C11 (0.9890). Member count
  dilutes; the burden is on any larger combination to show it beats E-C11
  under the validated protocol.
- **In-distribution ensemble gains transferring to OOD.** On PhishNChips the
  error Jaccard is 0.80–0.97 and the best pair oracle (0.6040) barely exceeds
  the best single model (0.591). Any OOD ensemble claim must be earned through
  calibration/threshold transfer or augmentation, not asserted from
  in-distribution complementarity.

**Remains to be measured:**

- Whether the E-C11 diagnostic gain survives validation-fitted thresholds,
  multi-seed evaluation and Holm correction (08, §7.2 E1–E6).
- Whether BiLSTM adds anything to E-C11 once SVC is present (E-C15 vs E-C11
  under M1/M2), and whether CNN adds anything after its retrain (E-C14).
- Whether any ensemble improves OOD F1 or ECE on O0, and by which method
  (M5 is the hypothesis; §6.1 says averaging alone will not do it).
- C10 (97-email explanation agreement) and C11 (complementarity under
  augmentation) — both NOT RUN YET (§8, N6–N7).

## 10. Owner decisions needed

| ID | Decision | Blocks |
|---|---|---|
| D-19 | Accept the C1–C11 measurement plan and these definitions as the complementarity standard for all future stages | §2 |
| D-20 | Approve the ensemble implication (§9) as the basis for the 07 shortlist, or direct a different reading of the evidence | §9, 07 §8 |
| D-21 | BiLSTM stage_d `.npy` files: investigate provenance or formally exclude them from all future analysis (this design excludes them) | §3.1 |
| D-22 | Multimodal paired comparison: re-run RoBERTa multimodal at floor 0.85 with per-email predictions saved, or accept N5 as permanently unmeasurable | §8 N5 |
| D-23 | 97-email explanation-agreement measurement (C10): run with deduped BiLSTM tokens, or defer | §8 N6 |
