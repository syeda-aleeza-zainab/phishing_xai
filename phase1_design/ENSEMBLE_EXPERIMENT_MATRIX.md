# 08 — Ensemble Experiment Matrix (Phase 1 design)

**Status:** DRAFT — design only. No training, no GPU use, no commits, no file edits
to existing code or results. Prepared 2026-12-10, repo
`~/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`.
This document is part of the **Phase 1 design** track. (Legacy files under
`results/reproducibility_phase1/phase2_configs/` carry a legacy directory name; that
name is legacy. This design supersedes nothing and executes nothing.)

**Scope:** the full experiment matrix — models × tracks × augmentation ratios
10 / 25 / 50 / 100% × seeds — as tables, with experiment IDs, inputs, outputs,
pre-defined acceptance criteria, and the statistical plan. Augmentation tracks
A0–A4 (§2), OOD tracks O0–O9 (§3), robustness perturbations (§4). Companion
documents: `06_INDIVIDUAL_MODEL_EXPERIMENT_PLAN.md` (per-model plans),
`07_HYBRID_ENSEMBLE_ARCHITECTURE.md` (combinations E-C01–E-C15 and fusion
methods M1–M5), `09_MODEL_COMPLEMENTARITY_ANALYSIS_PLAN.md` (measured
complementarity evidence).

## 1. What was actually inspected

Same sources as 06 §1 and 07 §1: `src/phishing_xai/baselines.py`
(builders, `fit_threshold_for_recall`, `mcnemar_test`,
`bootstrap_precision_ci` / `bootstrap_f1_ci`, `measure_latency`),
`scripts/run_baselines.py`, `results/RESULTS.md` §§6–11,
`results/baselines/baseline_results.json`, `results/canonical_results.json`,
legacy configs P2-02/P2-03/P2-04/P2-06 (DO NOT EXECUTE; names legacy),
`experiments/modern_phishing_ood/` (existing OOD sets, predictions, reports).
No OOD track numbering existed in the repo: **the O0–O9 numbering in §3 is
defined in this document**, not inherited. No experiment in this matrix has
been run.

## 2. Augmentation tracks (A0–A4)

Shared with 06 §7. Ratios are the fraction of the balanced-train size
(14,078) added as synthetic rows. Synthetic rows are added to, never
substituted for, the original training data. Augmentation never touches
validation or test.

| Track | Name | Construction | Generator decision status |
|---|---|---|---|
| A0 | Original only | Balanced train as now (11,215 real + 2,863 WordNet synonym) | — (control; already exists for all models at seed 42, and for 3 seeds except RoBERTa/CNN) |
| A1 | LLM-only | LLM-generated phishing + legit emails, labelled by construction, decontaminated (exact + near-duplicate + URL overlap vs the 17,487 unique training hashes) | NOT CHOSEN — which LLM, prompt, temperature, seed is owner decision D-06 |
| A2 | CTGAN/TVAE-only | Tabular synthetic rows from the training distribution, rendered back to email text before any member scores them | NOT CHOSEN — which CTGAN/TVAE version + hyperparameters is owner decision D-06 |
| A3 | Combined | A1 + A2 at the same ratio each (i.e. ratio r means r/2 LLM + r/2 tabular) | Depends on D-06 |
| A4 | Controlled NLP | WordNet synonym (existing) + controlled typo / paraphrase variants at fixed, recorded rates | Rates to be fixed before the run (typo rate, paraphrase rate); the existing `synonym_replacement` (replace_ratio 0.2) is the base |

Pre-registration rules for every synthetic batch: (i) 200-row manual audit per
generator before its track trains (label correctness, template diversity,
near-duplicate rate inside the batch); (ii) leakage audit before training —
any synthetic row overlapping train/val/test (exact, near-duplicate, or URL) is
dropped and the count recorded; (iii) a synthetic batch that fails the audit is
regenerated, not used with a warning; (iv) the generator, prompt/version,
seed and rendering procedure are recorded in the run JSON — a track whose
generator is not recorded is NOT RUN YET, not "LLM augmentation".

## 3. OOD tracks (O0–O9; numbering defined here)

| Track | Set | n | Status | Role | Notes |
|---|---|---|---|---|---|
| O0 | PhishNChips v5.2 (HF AreLit) | 2,000 (1,000 phishing / 1,000 legit) | EXISTS | Primary OOD | Synthetic stimuli around real verified URLs, NOT inbox mail. The primary endpoint for all OOD claims. |
| O1 | Frontiers LLM | 5,986 | EXISTS | Secondary | LLM phishing (GPT-4.1 / DeepSeek 3.2 / Llama 3.3 70B) + PhishNChips legit 1,000. Generator artifacts possible. |
| O2 | Frontiers human | 6,000 | EXISTS | Secondary | Human 2007–2008 corpora — never presented as modern. |
| O3 | BEC (yoadjei) | 5,181 | EXISTS | Secondary | 4,181 clean BEC (+1,000 legit pairing). |
| O4 | BEC-poisoned | 5,181 | EXISTS | Secondary | Clean-vs-poisoned contrast on the 1,187 actually-changed rows only (3,024/4,211 bodies byte-identical to clean). |
| O5 | PhishFuzzer (existing slice) | 205 | EXISTS | Secondary | Too small to rank models (n=205); report with wide CIs. Only set with its own legit emails (102). |
| O6 | PhishFuzzer Manual 300 | 300 (103 phishing / 102 valid / 95 spam) | NEW — downloaded, not scored | Secondary real-human check | Filter Source == Manual; drop the 1 known training-overlapping row; report Spam separately or excluded; labelling protocol undocumented — report that gap with the numbers. Licence CC BY-NC 4.0. |
| O7 | Zenodo v3 validation | 2,000 (1,000/1,000) | NEW — not downloaded | Synthetic track | 95% template-generated from 26+26 templates; 100 real rows. Group-aware splits by template ID. Licence NOT VERIFIED — confirm on the record before use. |
| O8 | Zero-Day corpus (Kaggle) | 60,000 (30,000/30,000) | NEW — not downloaded | Synthetic track | Template-based NLP augmentation, 10 phishing categories + 7 legit types, 5% typo injection, `[URL]` tokens. Licence NOT STATED — confirm before use. Scoring subset (stratified n=2,000) to be fixed before the run; scoring all 60,000 is a cost decision, not a default. |
| O9 | Held-out generator | TBD | NOT RUN YET — slot only | Unseen-generator test | A generator used in NO augmentation track, named at execution time. The point of O9 is that it cannot be chosen after seeing results: the generator is fixed before any A1/A2 training, and if no held-out generator is available at execution time, O9 stays NOT RUN YET rather than being filled with a track-A1 generator. |

Shared OOD caveats (RESULTS.md §11.6): the legit class is a shared 1,000-email
PhishNChips sample in 5 of the 6 existing sets, so FPR estimates depend on it;
no verified real-world 2023+ phishing+legit email-body corpus was found
(14 candidates searched, 13 inspected); temporal analysis was not run (no
timestamps in any OOD set).

### 3.1 Mapping O0–O9 dataset IDs to the brief TRACK numbers (added at coordination, 10 Dec 2026)

O0–O9 are **dataset IDs**, not the brief §I TRACK numbers. The mapping to the canonical brief
TRACKs (doc 14, §3) is: O0–O5 (existing OOD sets) are scored under brief TRACK 5
(unseen-generator OOD evaluation); O6 (Manual 300, real-human) is scored under brief TRACK 6
(independent external real-world OOD); O7–O8 (Zenodo v3, Zero-Day, synthetic-track) are scored
under brief TRACK 5 (5B synthetic-track); O9 (held-out generator) is the brief TRACK 5
unseen-generator test slot. Augmentation tracks A0–A4 in §2 are the brief TRACKs 1–4
(LLM-only, GAN-only, combined, controlled NLP) in the same order.

## 4. Robustness perturbations (cross-cutting; legacy P2-04)

| Perturbation | Definition | Status |
|---|---|---|
| R1 truncated | Truncate test emails (existing definition in `apply_perturbation`, `baselines.py:572`) | EXISTS — but BiLSTM truncated F1 exactly equals clean F1: re-check with predictions saved first (P2-04a) |
| R2 urls_removed | Remove URLs (existing definition) | EXISTS — but DistilBERT urls_removed F1 exactly equals clean F1: re-check with predictions saved first (P2-04a) |
| R3 typo_synonym | Typo / synonym substitution (existing definition) | EXISTS |
| R4 homoglyph | Unicode-confusable substitution (e.g. Latin a → Cyrillic а); confusable map + substitution rate + fields recorded before the run | NEW — definition required before the run |
| R5 adversarial_paraphrase | Meaning-preserving rephrasing by a stated generator + prompt + seed; compared against R3 so paraphrase is not confounded with typos | NEW — generator/prompt/seed required before the run |
| R6 image_hidden_text | Body text rendered as an image (pixels only), scored through the multimodal extension's OCR path | NEW — only via the multimodal OCR path; if unavailable, NOT RUN YET |

Robustness runs use threshold 0.5 (matching the existing protocol), no
retraining, no threshold fitting, per-perturbation predictions saved (the
current loaded-checkpoint robustness runs are F1-only and not recomputable —
do not repeat that). R4–R6 run on the in-distribution test set and on O0
(PhishNChips) and O6 (Manual 300) at minimum.

## 5. Experiment ID grammar

Every cell in the matrix has one ID. The grammar is:

```
<PHASE>-<MODEL|COMBO>-<METHOD>-<TRACK><RATIO>-<SEEDSET>-<EVAL>
```

- `PHASE`: `S` (single-model) or `E` (ensemble).
- `MODEL`: `ROB`, `DIS`, `BIL`, `CNN`, `LR`, `SVC`.
- `COMBO`: `C01`…`C15` (07, §5).
- `METHOD`: `M1`…`M5` (07, §6); single-model cells use `M0` (no fusion).
- `TRACK`: `A0`…`A4`; `A0` carries no ratio.
- `RATIO`: `r10`, `r25`, `r50`, `r100` (percent of balanced-train size added).
- `SEEDSET`: `s42` (seed 42 only), `s3` (42/1/7), `s5` (42/1/7 + 2 further seeds).
- `EVAL`: `ID` (in-distribution test), `O0`…`O9` (OOD track), `R1`…`R6`
  (robustness perturbation), `MM` (multimodal n=96), `LAT` (latency), `CAL`
  (calibration), `XAI` (faithfulness).

Examples: `S-ROB-M0-A0-s42-ID` (RoBERTa seed 42, original data, in-distribution
— already exists); `S-CNN-M0-A0-s3-ID` (CNN retrain, 3 seeds — new);
`E-C11-M1-A0-s42-ID` (shortlist ensemble, soft vote, original data, seed 42);
`E-C11-M2-A1r25-s3-O0` (shortlist ensemble, weighted, LLM 25%, 3 seeds,
PhishNChips). A run is identified by its full ID; a partial ID is a family,
not a result.

## 6. Matrix tables

### 6.1 Single-model training matrix (Phase S)

A0 has no ratio. "Exists" means the training run (or verified checkpoint +
saved predictions) already exists; everything else is new work.

| Model | A0 (s42 / s3 / s5) | A1–A4 × r10/r25/r50/r100 (s3) | A1–A4 × ratios (s5) | New training runs (s3 basis) |
|---|---|---|---|---|
| RoBERTa | s42 exists; s3 **needs seeds 1/7**; s5 new | 16 cells (4 tracks × 4 ratios), s3 each | Extension, shortlist only | 2 (seeds 1/7, A0) + 16 runs × 3 seeds = 48 + s5 ext. |
| DistilBERT | s3 exists | 16 cells, s3 each | Extension | 48 |
| BiLSTM | s3 predictions exist; s1/7 checkpoints **need retrain** | 16 cells, s3 each | Extension | 2 (seeds 1/7 checkpoints, A0) + 48 |
| CNN | s42 predictions only; **retrain s3** | 16 cells, s3 each | Extension | 3 (A0 retrain) + 48 |
| TF-IDF+LR | s3 exists (refit) | 16 cells, s3 each (CPU-cheap) | Extension | 48 refits |
| TF-IDF+SVC | s3 exists (refit) | 16 cells, s3 each (CPU) | Extension | 48 refits |

Counts (3-seed basis, excluding s5 extensions): A0 completions 7 training runs
(RoBERTa ×2, BiLSTM ×2, CNN ×3); A1–A4: 6 models × 4 tracks × 4 ratios × 3
seeds = **288 training runs**. Total single-model training runs in the full
factorial: **295**. This is the design, not a schedule: execution is staged
(§8) and gated per stage, and the TF-IDF runs (≈8 s / ≈109 s each, CPU) are
two orders of magnitude cheaper than the transformer runs. The GPU budget is
dominated by RoBERTa (training time UNRECORDED — measure on the first seed-1
run and re-budget) and DistilBERT (~389 s/seed). No stage is authorised until
its quota check is stated.

### 6.2 Single-model evaluation matrix (per training cell)

Every training cell is evaluated on: ID (frozen test, n=3,495), O0–O5
(existing OOD), R1–R3 (existing perturbations), CAL (ECE in-distribution +
per OOD set), LAT (median/P90/P95, batch 1/8/32, GPU+CPU where applicable),
XAI (faithfulness on the 97-email protocol, where the method applies). O6–O9
and R4–R6 are evaluated for A0 cells first, then for the augmentation cells
that pass the Stage B gate (§8). Multimodal (MM, n=96) is evaluated for A0
cells of the five backbones that have it, and for augmentation cells only on
the shortlist models.

Outputs per evaluation cell: per-email `y_pred` + `y_prob` (saved, not
F1-only), metrics JSON (accuracy, precision, recall, F1, ROC-AUC, PR-AUC,
P@R.90, FPR, confusion matrix, ECE-10, threshold used + validation
precision/recall at that threshold), latency JSON, run manifest (environment,
lockfile hash, quota state, seed, config hash).

### 6.3 Ensemble matrix (Phase E)

Methods M1–M2 for all 15 combinations; M3–M5 for the shortlist only
(E-C01, E-C03, E-C11, E-C13, E-C02, E-C15). Track A0 first (Stage C); augmented
tracks for the shortlist only (Stage D).

| Combination | M1/M2 (A0) | M3/M4/M5 (A0) | M1/M2 (A1–A4, r25/r50) | M1/M2 (full ratio ladder) |
|---|---|---|---|---|
| E-C11 (primary) | Yes | Yes | Yes | Yes, if Stage D gate passes |
| E-C03, E-C01, E-C13, E-C15 | Yes | Yes (M5 for E-C02/E-C13; M3 for E-C11/E-C03/E-C01; M4 for E-C13/E-C15 where multimodal applies) | Yes | Conditional |
| E-C02 | Yes | M5 only (OOD track) | Yes (OOD focus) | Conditional |
| E-C05, E-C06, E-C08, E-C04, E-C12 | Yes | No | No | No |
| E-C10 (control) | Yes | No | No | No |
| E-C07, E-C09, E-C14 | **NOT RUN YET** (CNN) | **NOT RUN YET** | **NOT RUN YET** | **NOT RUN YET** |

Ensemble evaluation per cell: ID, O0–O5, CAL, LAT (measured ensemble latency,
not the sum of member latencies), R1–R3. O6–O9 and R4–R6 for shortlist A0
cells, then for augmented shortlist cells that pass the gate. MM for M4 cells.
Ensemble members are the seed-matched single-model cells: an `s3` ensemble
cell uses the three per-seed member probabilities (mean within member, then
fuse), never a single seed presented as a seed mean.

### 6.4 Full cell counts (for planning, not for execution in one run)

| Phase | Families | Cells (evaluation) |
|---|---|---|
| S training | 6 models × (1 A0 + 16 augmented) | 295 training runs (s3 basis) |
| S evaluation | 102 training cells × (ID + 6 OOD + 3 robustness + CAL + LAT + XAI) | ~1,700 evaluation cells (XAI/LAT not applicable to every model; exact count per run manifest) |
| E (M1/M2, A0) | 12 runnable combinations × 2 methods | 24 ensemble cells (+ 3 blocked) |
| E (M3–M5, A0) | 6 shortlist combinations × up to 3 methods | ≤ 18 ensemble cells |
| E (augmented, shortlist) | 6 combinations × 2 methods × 4 tracks × 2 ratios (r25/r50 first) | 96 ensemble cells; full ladder (4 ratios) = 192 |

The matrix is deliberately complete on paper and staged in execution (§8).
A cell that is not run is NOT RUN YET, never zero-filled and never carried
forward from another cell's numbers.

## 7. Acceptance criteria (pre-defined, before any run)

These criteria are fixed in this design so that no result can be re-labelled a
success after seeing it. They apply to the primary endpoint of each phase.
Secondary endpoints are reported regardless of the primary outcome.

### 7.1 Single-model augmentation (Phase S)

For a (model, track, ratio) cell to be declared an improvement over the same
model's A0 cell, ALL of the following must hold on the 3-seed (or 5-seed) mean:

- **S1 (primary):** O0 (PhishNChips) F1 improves, with the paired bootstrap 95%
  CI on the F1 difference (augmented − A0, paired by email, per seed, then
  averaged over seeds) excluding zero.
- **S2 (no in-distribution harm):** in-distribution F1 does not drop by more
  than 0.5 points (paired bootstrap CI on the ID F1 difference must exclude
  −0.5 points, i.e. the lower bound is above −0.5).
- **S3 (precision floor):** in-distribution precision stays ≥ 0.96 (the
  RoBERTa hypothesis threshold from 06, H-R1) — for models whose A0 precision
  is already below 0.96, the criterion is no drop of more than 0.5 points.
- **S4 (calibration):** O0 ECE does not worsen by more than 0.05 points vs A0.
- **S5 (recall floor):** validation recall at the fitted threshold stays ≥ 0.85
  (the deployment ladder rule).

A cell meeting S1 but failing S2–S5 is reported as "OOD gain with
in-distribution/calibration cost", not as an improvement. A track is declared
effective for a model only if at least two ratios meet S1–S5 (a single-ratio
pass is a signal to replicate, not a finding).

### 7.2 Ensembles (Phase E)

For an ensemble cell to be declared better than its best single member
(best by the same metric, same track, same seed set), ALL of the following
must hold:

- **E1 (primary):** in-distribution F1 improves, paired bootstrap 95% CI on
  the F1 difference (ensemble − best member, paired by email) excluding zero,
  after Holm correction across the family of primary ensemble comparisons
  (§9).
- **E2 (accuracy):** accuracy improves with its paired bootstrap CI excluding
  zero, OR accuracy is unchanged (CI includes zero) while F1 improves — an
  accuracy regression with a CI excluding zero fails the cell even if F1
  improves.
- **E3 (precision floor):** ensemble precision is not below the best member's
  precision by more than 1.0 point (paired CI lower bound above −1.0).
- **E4 (recall floor):** recall at the validation-fitted threshold ≥ 0.85.
- **E5 (calibration):** ensemble in-distribution ECE ≤ 0.03, and no worse than
  the best member's ECE by more than 0.01.
- **E6 (OOD, shortlist only):** O0 F1 improves vs the best member with CI
  excluding zero, OR O0 ECE improves by ≥ 0.05 with no O0 F1 regression
  beyond −0.5 points. An ensemble that wins in-distribution and collapses OOD
  is reported as such, not as a general win.

A method (M2/M3/M4/M5) is declared better than M1 for the same combination
only if E1–E5 hold for the method-vs-M1 comparison as well. A combination that
fails E1 is not rescued by a secondary metric.

### 7.3 OOD and robustness (cross-cutting)

- **O1:** an OOD claim is made per track, never pooled across tracks. A model
  that wins on O1 (Frontiers LLM) and loses on O0 has not "generalised".
- **O2:** PhishFuzzer (O5, n=205) and Manual 300 (O6, n=300) are reported with
  exact binomial / bootstrap CIs; no ranking claim is made from either alone.
- **O3:** a robustness claim requires the perturbation to change the input
  (report the fraction of emails actually changed by the perturbation) — a
  perturbation that changes nothing cannot produce a robustness finding, and
  the P2-04a no-op anomalies (BiLSTM/R1, DistilBERT/R2) must be resolved
  before R4–R6 are interpreted.
- **O4:** threshold-transfer results are labelled target-domain recalibration
  and never presented as pure OOD performance.

### 7.4 Multimodal (M4 cells only)

- **MM1:** multimodal F1 (n=96) is reported per backbone with the same
  thresholds as the text evaluation; a multimodal gain that depends on the
  n=24 validation threshold fit is reported with that caveat.
- **MM2:** max-fusion is a negative control only (see 07, §6.4).

## 8. Staging and gates (execution order)

| Stage | Content | Gate to next stage |
|---|---|---|
| Stage A — single-model A0 completion | RoBERTa seeds 1/7; BiLSTM seeds 1/7 checkpoints; CNN retrain s3; 5-seed decision (D-04) | Owner go-ahead per run; quota check per GPU run; checkpoints verified (hash + subset re-score) before any evaluation uses them |
| Stage B — single-model augmentation | A1–A4 ratio ladder, s3, all 6 models; TF-IDF first (CPU-cheap, de-risks the pipeline), then BiLSTM/CNN, then DistilBERT, then RoBERTa | Stage A complete; generators chosen (D-06); 200-row audit + leakage audit per synthetic batch; interim review after the r25 cells — if no track shows an S1 signal at r25 for any model, the r50/r100 ladder is re-scoped by the owner rather than run blind |
| Stage C — ensembles, A0 | M1/M2 all runnable combinations; M3–M5 shortlist; O0–O5 + CAL + LAT + R1–R3 | Stage A complete; calibration policy decided (D-13); stacking budget approved (D-12) before any M3 run |
| Stage D — ensembles, augmented | Shortlist combinations × M1/M2 × A1–A4 × r25/r50 first; full ladder conditional on the Stage B signal | Stage B interim review + Stage C results; weights/calibration re-fitted per track (never carried across tracks) |
| Stage E — OOD extension + robustness | O6–O9 scoring for A0 cells; R4–R6 (after P2-04a re-check); threshold-transfer tables | Corpus list approved (D-09); perturbation definitions recorded before the run |
| Stage F — reporting | Regenerated system-complexity report, updated RESULTS.md, paper-correction inputs | All prior stages' run manifests complete; no cell reported from a partial manifest |

## 9. Statistical plan

- **Paired bootstrap:** 2,000 resamples, seed 42, paired by email (resample
  email indices; recompute both metrics on the same resample). Report the mean
  difference and the 95% percentile CI in points. Primary metrics: F1 and
  accuracy; secondary: precision, recall, ROC-AUC, PR-AUC. Use the repo's own
  functions (`bootstrap_f1_ci`, `bootstrap_precision_ci`, `baselines.py:397,
  433`) so the method matches the published intervals.
- **McNemar:** exact two-sided binomial test on paired classification errors
  only (`mcnemar_test`, `baselines.py:364`; `scipy.stats.binomtest`). Report
  b/c counts, never just the p-value. McNemar is not a precision test and is
  never reported as one.
- **Seed-mean analysis:** per-seed metrics reported alongside mean ± std;
  seed is a random effect, not a replicate to be pooled silently. Paired
  comparisons across seeds use the per-seed paired differences (n=3 or 5
  differences) with a bootstrap over emails within seed, then average — never
  a t-test on 3 points presented as a strong claim.
- **Multiple-comparison correction (Holm):** families are defined before the
  run: (F1) the 12 runnable M1/M2 A0 ensemble-vs-best-member comparisons;
  (F2) the 6 shortlist M3–M5-vs-M1 comparisons; (F3) the per-model
  augmentation families (4 tracks × 4 ratios = 16 comparisons per model, Holm
  within model); (F4) the 6 OOD tracks × 5 model pairs already published for
  O0–O5 (existing correction: within-set Holm, and global Holm across 36 pairs
  × sets — the RoBERTa–BiLSTM O0 McNemar p=0.0359 is significant within-set
  but not globally, and stays borderline). Holm-adjusted p-values (or
  equivalently, CIs widened by the Holm procedure) are the reported values;
  unadjusted values are shown alongside, never instead.
- **Calibration:** ECE-10 (binary), per cell, with 95% bootstrap CIs on the ECE
  difference where a calibration claim is made. Reliability diagrams saved per
  shortlist cell.
- **Power / sample-size note:** the in-distribution test (n=3,495) can resolve
  ~0.5-point F1 differences (the published CIs are ~±0.5–1.0 points wide);
  PhishFuzzer (n=205) cannot resolve anything below ~5 points and is
  descriptive only. No post-hoc power claim is made; CIs carry the uncertainty.
- **Pre-registration:** this document (with §7) is the pre-registration. Any
  analysis not listed here is exploratory and labelled as such. Any change to
  §7 after seeing results is recorded as a change with a reason, not silently
  edited.
- **Reproducibility:** every run records environment (lockfile hash), quota
  state, seed(s), config hash, checkpoint hashes, and per-email predictions.
  A result without a run manifest is NOT RUN YET.

## 10. What is UNVERIFIED / NOT RUN YET

1. Every cell in §6 except the A0 single-model cells already existing (and the
   CNN/BiLSTM/RoBERTa A0 gaps listed in 06, §9).
2. All of O6–O9 (no scoring has happened on any of them); O9 has no generator
   named.
3. All of R4–R6 (definitions not yet written); R1/R2 no-op anomalies
   unresolved.
4. All M3–M5 cells; all augmented ensemble cells.
5. Any 5-seed cell.
6. The RoBERTa training-time estimate (1–2 GPU-hours for seeds 1/7) — the
   Stage A budget rests on an unmeasured number until the first seed-1 run
   records `train_seconds`.
7. The CTGAN/TVAE rendering step (tabular row → email text) — no procedure
   exists yet; until it does, track A2 cannot train any text member.

## 11. Owner decisions needed

| ID | Decision | Blocks |
|---|---|---|
| D-04 | 5 seeds vs 3 seeds per model; the two extra seed values | §6.1, §8 Stage A |
| D-06 | Generators: LLM + prompt + seed; CTGAN/TVAE version + hyperparameters; 200-row audit protocol; A2 rendering procedure | §2, §8 Stage B |
| D-09 | OOD corpus list (O6/O7/O8 roles; O9 generator fixed before any A1/A2 training) | §3, §8 Stage E |
| D-12 | Stacking (M3) GPU budget: 5 fine-tuning runs per transformer member | §6.3, §8 Stage C |
| D-13 | Calibration policy (temperature vs isotonic; Platt vs isotonic for LR; validation-ECE 0.05 trigger) | §7.2 E5 |
| D-17 | Interim-review rule: re-scope the r50/r100 ladder if no r25 signal, or run the full ladder regardless | §8 Stage B |
| D-18 | Accept the cell counts in §6.4 as the planning envelope, or cut the factorial (e.g. drop the A2 track for transformers if the rendering procedure fails) | §6 |
