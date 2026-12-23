# 07 — Hybrid Ensemble Architecture (Phase 1 design)

**Status:** DRAFT — design only. No training, no GPU use, no commits, no file edits
to existing code or results. Prepared 2026-12-10, repo
`~/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`.
This document is part of the **Phase 1 design** track. (Legacy files under
`results/reproducibility_phase1/phase2_configs/` carry a legacy directory name; that
name is legacy. This design supersedes nothing and executes nothing.)

**Scope:** all ensemble combinations (Transformer+Classical,
Transformer+Transformer, Transformer+Deep Learning, Classical+Classical,
multi-model), input representation, probability compatibility, and the fusion
methods — soft voting, weighted averaging, stacking with out-of-fold
meta-training, late fusion, calibration-aware ensembling — each with inputs,
weight selection, meta-model procedure, calibration requirements and threshold
protocol (validation only). Ranked shortlist in §8. Companion documents:
`06_INDIVIDUAL_MODEL_EXPERIMENT_PLAN.md` (per-model plans),
`08_ENSEMBLE_EXPERIMENT_MATRIX.md` (experiment IDs, matrix, acceptance
criteria), `09_MODEL_COMPLEMENTARITY_ANALYSIS_PLAN.md` (measured
complementarity evidence — the numbers this architecture is justified from).

## 1. What was actually inspected

| Source | What was taken from it |
|---|---|
| `src/phishing_xai/baselines.py` | `build_tfidf_lr` (native `predict_proba`), `build_tfidf_svm` (`CalibratedClassifierCV`, sigmoid, 3-fold, train only), `build_torch_baseline`, `train_distilbert`, `distilbert_predict_proba`, `fit_threshold_for_recall`, `select_deployment_model`, `mcnemar_test`, `bootstrap_precision_ci`, `evaluate_multimodal` (weighted fusion precedent), `evaluate_explainability`. |
| `src/phishing_xai/model.py`, `train.py`, `evaluate.py` | Transformer loading, training loop, metric computation (see 06, §1). |
| `scripts/run_baselines.py` | Per-model+seed training and result merging; the pattern any ensemble driver must follow (per-seed entries, aggregate recomputed from per-seed entries). |
| `results/RESULTS.md` §7 | Multimodal weighted fusion (d) precedent: per-backbone thresholds fitted on validation only; max-fusion failure mode (P 0.6316, FPR 0.5833 for DistilBERT) — the reason max-fusion is excluded as a primary method here. |
| `results/baselines/baseline_results.json` | Saved per-seed `y_pred`/`y_prob` for all six models; the only legitimate input to the exploratory ensemble diagnostics in 09. |
| `results/RESULTS.md` §11.2–11.3 | Calibration (ECE) and threshold-transfer evidence: OOD ECE 0.30–0.49 for all models; fitted thresholds ~0.99 detect almost nothing on PhishNChips. |
| `results/reproducibility_phase1/phase2_configs/P2-02…P2-06` (legacy, DO NOT EXECUTE) | Gates and open decisions reused with attribution. |

No ensemble was trained, fitted or evaluated under this design. The only
ensemble numbers in this track are the exploratory soft-vote diagnostics in 09
(§5), computed read-only from saved predictions at threshold 0.5 — they are
diagnostics, not validated ensemble results, and are labelled as such wherever
they appear.

## 2. Design principles

1. **Probabilities in, probabilities out.** Every member must emit a calibrated
   P(phishing) on the same email. Members that cannot emit probabilities do not
   enter a probability-fusion ensemble (they may enter a rank-fusion or
   vote-fusion variant, §6.4, with the loss of calibration stated).
2. **Calibration before fusion.** Fusion of uncalibrated probabilities inherits
   the worst member's miscalibration. OOD ECE is 0.30–0.49 for every member;
   in-distribution ECE is 0.006–0.032. Calibration is therefore a stage of the
   ensemble, not a property of its members (§4).
3. **Thresholds on validation only.** Ensemble thresholds (including any
   per-member weight fitted on validation) are fitted on the validation split
   (n=2,803) and frozen before test. No threshold, weight or meta-model ever
   sees test or OOD labels during fitting. Threshold-transfer analysis on OOD
   uses labelled OOD data and is labelled target-domain recalibration, not OOD.
4. **Out-of-fold everything for stacking.** The meta-model trains only on
   out-of-fold predictions (§6.3). A meta-model trained on in-fold predictions
   is a leakage bug, not a design choice.
5. **A member must earn its place.** A combination enters the shortlist only if
   measured complementarity (09) supports it: low error overlap, complementary
   false-negative / false-positive patterns, or a ranking gain. Adding a member
   because it exists is not a justification.
6. **Cost is part of the architecture.** Every combination carries its inference
   cost (sum of member latencies + fusion overhead) and its explanation cost.
   An ensemble that doubles latency for +0.1 F1 points is a documented
   trade-off, not a win.
7. **Explainability is a member property, not an ensemble property.** Fusing
   probabilities does not fuse explanations. An ensemble's explanation is
   defined per method in §7; no ensemble may claim the faithfulness of its best
   member.

## 3. Input representation

All six members consume the same cleaned email text (`clean_text`, from
`src/phishing_xai/data.py`), but tokenise it differently. The ensemble does not
impose a common tokenisation; it fuses member outputs, not member inputs
(late fusion). The per-member input contracts are:

| Member | Input representation | Max length | Tokenizer / vectorizer | Notes |
|---|---|---|---|---|
| RoBERTa | Raw cleaned text → BPE subwords | 512 tokens | `roberta-base` AutoTokenizer | Truncation at 512; 3 faithfulness emails too short after truncation (n=97/100). |
| DistilBERT | Raw cleaned text → WordPiece subwords | 256 tokens | `distilbert-base-uncased` AutoTokenizer | Truncation at 256; same 97-email faithfulness set. |
| BiLSTM | Word indices from train-fit vocabulary | 128 tokens | `SimpleTokenizer`, vocab 30,000, fit on train only | Embedding dim 200, trained from scratch. |
| CNN | Word indices from train-fit vocabulary | 256 tokens | `SimpleTokenizer`, vocab 30,000, fit on train only | Same tokenizer family as BiLSTM; different max length — do not share a tokenized cache across the two without recording the length. |
| TF-IDF+LR | Word 1–2 grams, sublinear TF, min_df 2 | — (whole text) | `TfidfVectorizer`, fit on train only | No truncation; sees the full text the transformers truncate away. This is a genuine representational difference, not a bug. |
| TF-IDF+SVC | Char_wb 3–6 grams, sublinear TF, min_df 2 | — (whole text) | `TfidfVectorizer(analyzer="char_wb")`, fit on train only | Character features survive word substitution; robust to typo/homoglyph shift by construction. |

Consequences for the architecture:

- **No shared input tensor.** The ensemble driver calls each member's own
  `predict_proba(texts)` (the `BaselineModel` / `TextScorer` interface,
  `baselines.py:920, 2499`) on the same raw texts and fuses the returned
  probabilities. This keeps every member's preprocessing exactly as validated.
- **Truncation asymmetry is a feature to measure, not a defect to fix.**
  RoBERTa sees 512 tokens, DistilBERT 256, BiLSTM 128, TF-IDF the whole text.
  The ensemble experiment matrix (08) includes a truncation-robustness check
  per combination; if a combination's gain comes only from TF-IDF seeing
  truncated-away text, that must be reported as the mechanism.
- **Synthetic augmentation changes member inputs differently.** LLM-generated
  text changes all members' inputs; CTGAN/TVAE tabular rows must be rendered
  back to text before any member can score them (see 08, §2) — the rendering
  step is part of the augmentation design, and a tabular row that cannot be
  rendered faithfully cannot enter a text-member ensemble.

## 4. Probability compatibility

This is the section the whole architecture stands or falls on. The six members
do not emit the same kind of number.

| Member | Probability source | Calibrated? | In-dist ECE-10 | OOD (PhishNChips) ECE-10 | Compatibility note |
|---|---|---|---|---|---|
| RoBERTa | Softmax over 2 logits | No (raw softmax) | 0.0108 | 0.483 | Well calibrated in-distribution by luck of the training, not by method. Re-check after any retrain. |
| DistilBERT | Softmax over 2 logits | No (raw softmax) | 0.0151 | 0.491 | Worst OOD calibration; mean P(phishing) 0.018 on phishing. Must be calibrated before fusion. |
| BiLSTM | Sigmoid/softmax over logits | No | 0.0201 | 0.474 | Squashed scores OOD (mean 0.054 on phishing). |
| CNN | Softmax over logits | No | 0.0189 | NOT RUN YET | No OOD measurement at all; calibrate on validation, verify on OOD after the retrain. |
| TF-IDF+LR | `predict_proba` (logistic) | Natively probabilistic, not post-calibrated | 0.0316 | 0.301 | Worst in-distribution ECE of the six, best OOD ECE. Native does not mean calibrated. |
| TF-IDF+SVC | `CalibratedClassifierCV`, sigmoid, 3-fold, train only | Yes — Platt scaling on train folds | 0.0060 | 0.417 | **Already calibrated by construction** (`build_tfidf_svm`, `baselines.py:1036`). The calibration is fitted on the train split; it is not a validation calibration and must be re-checked on validation before fusion. |

Rules:

1. **SVC probabilities are usable as probabilities** — because
   `CalibratedClassifierCV(method="sigmoid", cv=3)` is already in the builder.
   What is NOT already done: (a) a validation-set check of that calibration
   (ECE on validation, not train); (b) any re-calibration if validation ECE
   exceeds 0.05; (c) an isotonic alternative if the sigmoid shape is wrong on
   validation. All three are ensemble-stage steps, not member changes. Never
   fuse raw `decision_function` scores — they are unbounded margins, not
   probabilities, and averaging them with softmax outputs is a category error.
2. **LR probabilities are usable but must be checked.** Logistic regression
   emits probabilities natively, but its in-distribution ECE (0.0316) is the
   worst of the six. Platt scaling fitted on validation is the default
   correction; isotonic is the alternative if validation n allows (n=2,803;
   isotonic on 2,803 points is feasible but must be regularised — record the
   bin count).
3. **Transformer / BiLSTM / CNN softmax outputs must be temperature-scaled on
   validation before fusion.** Temperature T is fitted on validation only
   (single scalar per member, minimising validation NLL). Isotonic is not
   recommended for the transformers (their validation probabilities are already
   near 0/1; isotonic would overfit the validation set's few uncertain points).
4. **Calibration is re-fitted per augmentation track.** A member trained on
   augmented data has different probabilities; its temperature / Platt
   parameters from the original-data run do not transfer. The ensemble
   experiment matrix (08) therefore calibrates inside each (model × track)
   cell, never across cells.
5. **Calibration-aware ensembling (§6.5) is the default for OOD-facing
   combinations.** In-distribution, plain soft voting on temperature-scaled
   probabilities is acceptable; for any combination whose claim includes OOD,
   the ensemble must carry its own calibration stage (temperature on the
   ensemble output, fitted on validation) and report OOD ECE before and after.
6. **Report both ECEs.** Every ensemble reports binary ECE-10 in-distribution
   and per OOD set, plus mean P(phishing) on phishing vs legit. An ensemble
   that improves F1 while worsening ECE has traded calibration for accuracy and
   must say so.

## 5. Combinations

Fifteen combinations are defined. IDs (E-C01…) are the canonical references
used in 08. "Members" are seed-42 instances unless stated; multi-seed
ensembles use the per-seed mean probability per member (a seed-ensemble inside
each member) before cross-member fusion.

### 5.1 Transformer + Classical (E-C01 – E-C04)

| ID | Members | Rationale |
|---|---|---|
| E-C01 | RoBERTa + TF-IDF+SVC | Best recall (RoBERTa) + best F1/accuracy (SVC). Measured: agreement 0.9823, error Jaccard 0.1948, both-wrong only 15/3,495, both-FN 0 — no phishing email is missed by both. Oracle accuracy 0.9957. |
| E-C02 | RoBERTa + TF-IDF+LR | Best recall + best OOD F1 (LR). Measured: agreement 0.9794, error Jaccard 0.2421, both-FN 3. The OOD-facing pair. |
| E-C03 | DistilBERT + TF-IDF+SVC | Best precision (DistilBERT) + best F1 (SVC). Measured: agreement 0.9774, error Jaccard 0.1596, McNemar p=0.0032 (SVC fewer errors). Exploratory soft vote: P 0.9893 / R 0.9788 / F1 0.9840. |
| E-C04 | DistilBERT + TF-IDF+LR | Best precision + best OOD F1. Measured: agreement 0.9717, error Jaccard 0.1538 (lowest of any pair), both-FN 8. The precision/OOD pair. |

### 5.2 Transformer + Transformer (E-C05)

| ID | Members | Rationale |
|---|---|---|
| E-C05 | RoBERTa + DistilBERT | The two transformers: complementary error profiles (RoBERTa 42 FP / 9 FN; DistilBERT 17 FP / 51 FN). Measured: agreement 0.9768, error Jaccard 0.1900, complementary-TP 46, both-FN 7. Exploratory soft vote: P 0.9856 / R 0.9841 / F1 0.9849 — but the paired bootstrap vs SVC includes zero on both accuracy and F1 (09, §5), so this pair alone does not beat the best single model. Highest combined latency of any pair (GPU 24.57 ms). |

### 5.3 Transformer + Deep Learning (E-C06 – E-C08)

| ID | Members | Rationale |
|---|---|---|
| E-C06 | RoBERTa + BiLSTM | Lowest probability rank correlation of any pair (Spearman 0.7995) — the most representationally diverse pair. Measured: agreement 0.9705, error Jaccard 0.1557, complementary-TP 52, both-FN 4. McNemar p=0.00015. |
| E-C07 | RoBERTa + CNN | Measured: agreement 0.9722, error Jaccard 0.1709, complementary-TP 54, both-FN 3. **Blocked until the CNN retrain** (no checkpoint, no OOD). |
| E-C08 | DistilBERT + BiLSTM | Measured: agreement 0.9685 (lowest of all 15 pairs), error Jaccard 0.1791, complementary-TP 72 (second-highest), both-FN 15. The highest-disagreement pair — the most to gain, and the most to lose if the disagreement is noise. |
| E-C09 | DistilBERT + CNN | Measured: agreement 0.9691, error Jaccard 0.1756, complementary-TP 78 (highest of all pairs), both-FN 12. **Blocked until the CNN retrain.** |

### 5.4 Classical + Classical (E-C10)

| ID | Members | Rationale |
|---|---|---|
| E-C10 | TF-IDF+LR + TF-IDF+SVC | Two views of the same TF-IDF signal (word vs char n-grams). Measured: agreement 0.9851 (highest of all pairs), error Jaccard 0.3500 (second-highest), both-FP 21 (highest). The least diverse pair — the control case: if this pair gains, the gain is from averaging, not complementarity. Exploratory soft vote F1 0.9846, below SVC alone (0.9854). Expected verdict: no gain. Included deliberately as the null-combination control. |

### 5.5 Multi-model (E-C11 – E-C15)

| ID | Members | Rationale |
|---|---|---|
| E-C11 | RoBERTa + DistilBERT + TF-IDF+SVC | **Shortlist leader.** The three strongest members on complementary axes (recall / precision / F1). Measured: all-three-wrong only 9/3,495 (oracle accuracy 0.9974), and 0 of the 9 are phishing (all 9 are legit) — no phishing email is missed by all three. Exploratory soft vote: P 0.9879 / R 0.9902 / F1 0.9890, accuracy 0.9917, errors 29 (vs SVC 41, RoBERTa 51); paired bootstrap vs SVC: accuracy +0.34 pts [+0.00, +0.66], F1 +0.45 [+0.03, +0.91] — the only exploratory combination whose F1 interval excludes zero against the best single model. |
| E-C12 | RoBERTa + DistilBERT + BiLSTM | The three neural models. All-three-wrong 12/3,495 (oracle 0.9966). Exploratory soft vote F1 0.9852. Tests whether a classical member is necessary. |
| E-C13 | RoBERTa + DistilBERT + TF-IDF+SVC + TF-IDF+LR | E-C11 plus LR (the OOD leader). All-four-wrong 8/3,495 (oracle 0.9977). Exploratory soft vote F1 0.9883, accuracy 0.9911. Tests whether LR's OOD strength adds in-distribution value. |
| E-C14 | All six models | Everything, including CNN. All-six-wrong 6/3,495 (oracle 0.9983). Exploratory soft vote F1 0.9860 — below E-C11, i.e. adding BiLSTM and CNN to E-C11 dilutes it in-distribution. **Blocked until the CNN retrain.** |
| E-C15 | All except CNN (5 models) | E-C14 without the blocked member. Exploratory soft vote F1 0.9887, accuracy 0.9914, errors 30. The practical "everything available" combination. |

Combinations NOT defined (and why): RoBERTa+BiLSTM+CNN without a transformer
pair or classical member (no rationale beyond "all neural except DistilBERT" —
fold into E-C12/E-C14); any combination whose only classical member is LR
without SVC where the claim is in-distribution F1 (LR is the OOD member, SVC
the in-distribution member — mixing them up is a design error, not a variant);
any combination including the bigger hidden-256 BiLSTM (deliberately unsaved,
single seed, not a member of the six-model set).

## 6. Fusion methods (E6)

Five methods. Each combination in §5 is tested under M1 and M2 as standard;
M3–M5 are tested on the shortlist only (E-C01, E-C03, E-C11, E-C13, E-C15),
to bound the compute and the multiple-comparison burden (08, §6).

### M1 — Soft voting (equal weights)

- **Inputs:** per-member calibrated probabilities (§4), one per member.
- **Procedure:** arithmetic mean of probabilities; predict phishing if mean ≥
  threshold. Threshold fitted on validation (precision-first rule, §6.6).
- **Weight selection:** none (equal). This is the reference method — every
  other method must beat it, not merely match it.
- **Calibration requirement:** per-member temperature/Platt on validation (§4);
  no ensemble-level calibration.
- **Cost:** sum of member latencies + negligible fusion overhead.
- **Known result (exploratory, 09 §5):** E-C11 soft vote F1 0.9890 at threshold
  0.5 (not validation-fitted — the validated number will differ).

### M2 — Weighted averaging (validation-fitted weights)

- **Inputs:** per-member calibrated probabilities.
- **Procedure:** weighted mean Σ wᵢ·pᵢ, wᵢ ≥ 0, Σ wᵢ = 1; predict phishing if
  weighted mean ≥ threshold.
- **Weight selection:** grid search on validation only (step 0.05 per weight for
  pairs; step 0.1 for triples+ with a coarse-to-fine pass), optimising the
  precision-first objective (maximise precision subject to validation recall ≥
  0.85). Weights and threshold are fitted jointly on validation and frozen.
  Report the selected weights and the validation objective value; report the
  sensitivity (how much test F1 moves if weights shift by one grid step) as a
  fragility check. A weight that collapses to 1.0 for one member means the
  ensemble is that member — report it as such and drop the combination.
- **Calibration requirement:** per-member calibration (§4) + ensemble-level
  temperature on the weighted output, fitted on validation.
- **Cost:** sum of member latencies + negligible fusion overhead.
- **Risk:** weight overfitting on validation (n=2,803). Mitigation: the
  coarse grid, the fragility check, and a held-out check — weights fitted on a
  random 50% of validation, evaluated on the other 50%, before the test
  evaluation. If the two halves disagree on the best weights, the weights are
  unstable and M1 is preferred.

### M3 — Stacking (out-of-fold meta-training)

- **Inputs:** per-member calibrated probabilities AND, optionally, per-member
  rank features (percentile rank of pᵢ within the validation set) — ranks are
  included as a variant, not by default, because they discard calibration.
- **Meta-model procedure:** 5-fold cross-fitting on the TRAIN split
  (n=11,215 balanced 14,078): for each fold, members are trained (or, for
  already-trained members, their out-of-fold predictions are generated by
  scoring the held-out fold with the member trained on the other four folds —
  for the transformer members this means 5 fine-tuning runs per member, which
  is the dominant cost of this method and must be budgeted explicitly). The
  meta-model (logistic regression, L2 C=1.0 default; gradient boosting as a
  second variant only if LR underfits — record the choice) trains on the
  out-of-fold predictions with the true labels. The meta-model is then applied
  to validation to fit its threshold, and to test exactly once.
  **Critical constraint:** members used in stacking must be re-trained inside
  the cross-fitting loop; using the existing seed-42 checkpoints' predictions
  on train as meta-features is leakage (the members saw those emails in
  training). The only legitimate shortcut is for the TF-IDF members, whose
  refit is cheap (~8 s / ~109 s) — re-fit them per fold. For RoBERTa /
  DistilBERT / BiLSTM / CNN, cross-fitting means re-training; if the GPU budget
  does not cover it, stacking is NOT RUN YET for that combination — do not
  substitute in-fold predictions.
- **Calibration requirement:** meta-model outputs are probabilities; Platt
  scaling on validation. Per-member calibration still applies (§4), because
  the meta-model's inputs are the member probabilities.
- **Threshold protocol:** fitted on validation from meta-model probabilities,
  precision-first rule.
- **Cost:** highest of all methods (5× member training + meta-training).
  Budget it as a separate GPU stage with its own quota check.
- **Expected value:** stacking can learn "trust SVC on short emails, trust
  RoBERTa on long ones" only if the meta-features support it — the base variant
  uses probabilities only; a second variant adds two cheap meta-features
  (email length in tokens, member disagreement count) and is reported
  separately. If stacking does not beat M2, the extra complexity is not
  justified — that is a publishable negative result, not a failure.

### M4 — Late fusion (modality-aware; the multimodal precedent)

- **Inputs:** per-member calibrated probabilities, plus the multimodal
  extension's per-modality scores where the email has image/PDF/QR content
  (OCR text score, QR score, PDF score — see RESULTS.md §7).
- **Procedure:** the weighted-fusion rule from the multimodal evaluation:
  fused score = Σ wₘ·sₘ over available modalities, with a corroboration gate
  (a high fused score without corroboration from a second modality does not
  fire — the rule that produced RoBERTa's single multimodal failure
  `scanned_pdf_001.eml`). For text-only emails, late fusion reduces to M2 with
  text-member weights. For multimodal emails, the image/PDF/QR scores enter as
  additional members with their own validation-fitted weights.
- **Weight selection:** as M2, on validation — separately for the text-only
  subset and the multimodal subset (the multimodal validation set is n=24; the
  weights for the multimodal branch are therefore high-variance and must be
  reported with that caveat, or fitted on the combined validation + multimodal
  validation with the split stated).
- **Calibration requirement:** per-member (§4) + per-modality calibration where
  the modality score is a probability; rule-based modality scores are not
  probabilities and enter only through the corroboration gate, never as an
  averaged probability.
- **Threshold protocol:** validation-fitted, per branch (text-only threshold,
  multimodal threshold). The recall floor is 0.85 for both branches.
- **Excluded:** max-fusion (take the maximum member score) as a primary method.
  The DistilBERT multimodal ablation shows why: max fusion P 0.6316 / R 1.00 /
  F1 0.7742 / FPR 0.5833 — maximising recall by taking the most alarmed member
  destroys precision. Max-fusion may be reported as a negative control only.
- **Scope note:** late fusion is the only method that spans the text and
  multimodal evaluations. Its text-only performance must be reported separately
  from its multimodal performance; a combined number hides which branch did
  the work.

### M5 — Calibration-aware ensemble

- **Inputs:** per-member calibrated probabilities + per-member validation ECE.
- **Procedure:** two variants. (a) **ECE-weighted averaging:** weights
  wᵢ ∝ 1 / (ECEᵢ + ε), ε = 0.01, normalised — members that are better
  calibrated on validation count more. (b) **Selective ensemble:** a member is
  included for a given email only if its probability is in its calibrated
  region (validation reliability diagram: bins where |confidence − accuracy| ≤
  0.05); otherwise the ensemble falls back to the remaining members, and if no
  member is in its calibrated region, to the single best-calibrated member
  (SVC, ECE 0.0060). Variant (a) is the primary; variant (b) is exploratory
  and must report its fallback rate.
- **Weight selection:** variant (a) weights are computed from validation ECE,
  not fitted — no optimisation, no overfitting risk beyond the ECE estimate
  itself. Variant (b) thresholds come from the validation reliability diagram.
- **Calibration requirement:** this method IS a calibration method; it still
  reports ensemble-level ECE before and after, in-distribution and per OOD set.
  Its claim is OOD robustness, not in-distribution F1.
- **Threshold protocol:** validation-fitted, precision-first; plus a
  threshold-transfer table per OOD set (floors 0.85 / 0.90 / 0.95).
- **Hypothesis:** M5 beats M1/M2 on OOD (PhishNChips F1 and ECE) while matching
  them in-distribution. If it does not, the OOD failure is a ranking failure
  that calibration cannot fix — which is itself the finding (cf. SVC's OOD
  verdict: ranking failure first).

## 7. Threshold protocol (validation only; applies to every method)

1. Fit the method's parameters (weights / meta-model / calibration) on train /
   validation as specified per method. Never on test, never on OOD.
2. Fit the operating threshold on validation by the precision-first rule:
   among thresholds achieving validation recall ≥ 0.85, choose the one with
   maximum validation precision. Record the threshold, the validation
   precision/recall/F1 at that threshold, and the threshold at 0.5 for
   comparability.
3. Freeze threshold + weights + calibration. Evaluate on test exactly once per
   (combination × method × track × seed-set) cell.
4. Report the 0.5-threshold metrics alongside the fitted-threshold metrics —
   the gap between them is the threshold's contribution, and a combination
   whose gain exists only at a fitted threshold that does not transfer to OOD
   has a fragile gain.
5. OOD threshold transfer is a separate analysis (floors 0.85 / 0.90 / 0.95 on a
   20% OOD slice, evaluated on the remaining 80%), labelled target-domain
   recalibration. It is never presented as the OOD result at the validation
   threshold.

## 8. Ranking and shortlist

Ranking criteria, in order: (1) scientific justification (measured
complementarity, 09); (2) compatibility (probability and calibration
feasibility, §4); (3) expected complementarity (error overlap, ranking vs
operational gain); (4) implementation cost (latency, GPU for stacking,
checkpoint availability). Each combination is scored qualitatively; the
shortlist is the set that survives all four.

| Rank | ID | Combination | Justification | Compatibility | Cost (GPU ms, batch 1)* | Verdict |
|---|---|---|---|---|---|---|
| 1 | E-C11 | RoBERTa + DistilBERT + TF-IDF+SVC | Strongest measured case: 9 all-wrong, 0 phishing missed by all three; only exploratory combo with F1 CI excluding zero vs SVC | All three emit probabilities; SVC already calibrated; transformers need temperature scaling | 15.50+9.07 = 24.57 (+8.47 CPU SVC, parallelisable) | **SHORTLIST — primary** |
| 2 | E-C03 | DistilBERT + TF-IDF+SVC | Best precision + best F1; McNemar p=0.0032; exploratory soft vote F1 0.9840 | As E-C11, one fewer member | 9.07 (+8.47 CPU) | **SHORTLIST** |
| 3 | E-C01 | RoBERTa + TF-IDF+SVC | Best recall + best F1; both-FN 0; oracle 0.9957 | As E-C11 | 15.50 (+8.47 CPU) | **SHORTLIST** |
| 4 | E-C13 | R + D + SVC + LR | E-C11 + OOD leader; all-four-wrong 8; exploratory F1 0.9883 | LR needs validation Platt check | 24.57 (+9.56 CPU) | **SHORTLIST** |
| 5 | E-C02 | RoBERTa + TF-IDF+LR | The OOD-facing pair; LR best OOD F1 | LR calibration check needed | 15.50 (+1.09 CPU) | **SHORTLIST — OOD track only** |
| 6 | E-C15 | All except CNN | Practical "everything available"; exploratory F1 0.9887, errors 30 | Needs all calibrations; most complex M1/M2 | GPU 15.50+9.07+8.37 = 32.94 (+9.56 CPU) | **SHORTLIST — M1/M2 only** |
| 7 | E-C05 | RoBERTa + DistilBERT | Complementary FP/FN profiles; but exploratory gain vs SVC not significant; highest pair latency | Compatible | 24.57 GPU | Test under M1/M2; drop if no gain |
| 8 | E-C06 | RoBERTa + BiLSTM | Most diverse probabilities (Spearman 0.7995); both-FN 4 | Compatible | 23.87 GPU | Test under M1/M2 |
| 9 | E-C08 | DistilBERT + BiLSTM | Highest disagreement (110); complementary-TP 72; but both-FN 15 (worst of the shortlist candidates) | Compatible | 17.44 GPU | Test under M1/M2; OOD watch |
| 10 | E-C04 | DistilBERT + TF-IDF+LR | Lowest error Jaccard (0.1538); precision/OOD pair | LR calibration check | 9.07 (+1.09 CPU) | Test under M1/M2; OOD track |
| 11 | E-C12 | R + D + BiLSTM | Tests whether classical member is necessary; all-three-wrong 12 | Compatible | 32.94 GPU | Test under M1/M2 |
| 12 | E-C09 | DistilBERT + CNN | Highest complementary-TP (78) | **Blocked: no CNN checkpoint** | 9.07 + CNN ? | **NOT RUN YET until CNN retrain** |
| 13 | E-C07 | RoBERTa + CNN | Both-FN 3; complementary-TP 54 | **Blocked: no CNN checkpoint** | 15.50 + CNN ? | **NOT RUN YET until CNN retrain** |
| 14 | E-C14 | All six | Oracle 0.9983, but exploratory soft vote (0.9860) below E-C11 — dilution | **Blocked: no CNN checkpoint** | 32.94 GPU + CNN ? | **NOT RUN YET until CNN retrain** |
| 15 | E-C10 | TF-IDF+LR + TF-IDF+SVC | Least diverse pair (agreement 0.9851, error Jaccard 0.3500); exploratory soft vote below SVC alone | Compatible; cheapest | 9.56 CPU total | **Control only** — expected no gain; include to falsify the "averaging always helps" claim |

\* GPU latencies are the canonical medians (batch 1, T4); CPU members run in
parallel with GPU members in a deployed ensemble, so the wall-clock cost is
approximately max(GPU sum, CPU sum) + fusion overhead, not the arithmetic sum.
The table states the sums so the cost is not hidden; the matrix (08) records
measured ensemble latency per combination.

**Shortlist (run first, all five methods where specified):** E-C11 (primary),
E-C03, E-C01, E-C13, E-C02 (OOD track), E-C15 (M1/M2 only). **Second wave:**
E-C05, E-C06, E-C08, E-C04, E-C12. **Blocked:** E-C07, E-C09, E-C14 (CNN
retrain). **Control:** E-C10.

**Ensemble implication in one paragraph:** the evidence supports ensembles
built around the RoBERTa–DistilBERT–SVC core (E-C11 and its subsets): the three
members miss different emails (only 9/3,495 missed by all three, none of them
phishing), their error sets overlap little (Jaccard 0.16–0.19), and the
exploratory soft vote is the only combination whose F1 gain over the best
single model has a confidence interval excluding zero. It rejects the
classical+classical pair as a gain candidate (E-C10: highest agreement, highest
error overlap, exploratory vote below SVC alone) and the all-six combination as
currently specified (E-C14 dilutes E-C11 in-distribution). It leaves open
whether BiLSTM and CNN add anything once the classical members are present —
that is what E-C12/E-C15 and the post-retrain E-C14 are for — and whether any
ensemble survives OOD, where every member's calibration collapses (ECE
0.30–0.49) and the gain, if any, must come from M5 or from threshold transfer,
not from in-distribution averaging.

## 9. What is UNVERIFIED / NOT RUN YET

1. Every ensemble result except the exploratory soft-vote diagnostics in 09
   (§5) — those use threshold 0.5 on saved test predictions, with no
   validation-fitted weights, no per-member calibration beyond what the members
   already carry, and no held-out evaluation. They are upper-bound-flavoured
   diagnostics, not validated results.
2. No stacking run exists; the cross-fitting cost for transformer members (5
   fine-tuning runs per member) has never been budgeted or approved.
3. No ensemble OOD result exists; no ensemble ECE has been measured.
4. No ensemble latency has been measured (only the sum of member latencies).
5. CNN-containing combinations (E-C07, E-C09, E-C14) cannot run until the CNN
   retrain (06, §5.4) produces a verified checkpoint.
6. The multimodal branch of late fusion (M4) rests on a synthetic n=96 test
   set (n=24 validation) — any weight fitted there is high-variance.
7. Whether temperature scaling actually improves transformer OOD calibration in
   this study — hypothesised, not measured.

## 10. Owner decisions needed

| ID | Decision | Blocks |
|---|---|---|
| D-11 | Approve the shortlist (E-C11 primary; E-C03, E-C01, E-C13, E-C02, E-C15) and the second wave | §8 |
| D-12 | Approve stacking (M3) given its cost: 5 fine-tuning runs per transformer member — GPU budget and quota check per combination | §6.3 |
| D-13 | Calibration policy: temperature scaling for transformers (default) vs isotonic; Platt vs isotonic for LR; validation-ECE threshold (0.05 proposed) that triggers re-calibration | §4 |
| D-14 | Meta-model choice for stacking (logistic regression default vs gradient boosting variant) and meta-features (probabilities only vs + length/disagreement) | §6.3 |
| D-15 | Late fusion (M4) multimodal branch: fit weights on n=24 validation, or pooled validation — and accept the variance caveat | §6.4 |
| D-16 | Ensemble latency budget: maximum acceptable wall-clock latency for a deployed ensemble (governs whether E-C15/E-C14 are deployable or research-only) | §8 |
