# Phase 1 Design — Draft 12: Ensemble Explainability Plan

**Status:** DRAFT for owner review. Design only — no data generated, no training, no GPU use, no commits, no existing file modified, no ensemble built.
**Repo:** `~/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`.
**Scope:** Brief section F5. Ensemble explanation strategy: per-component explanations, component prediction contributions, agreement/disagreement between component explanations, aggregation rules, confidence/uncertainty, dominance detection, analyst inspection of conflicting evidence. Worked example for RoBERTa + TF-IDF + LR.
**Naming note:** This work is **Phase 1 design**. The repo contains a legacy directory named `phase2_configs/`; that name is legacy only.

## 1. What was actually inspected

- **No ensemble code exists.** `grep -rln "ensemble" src/ scripts/` returns nothing. There is no soft-voting, weighted-averaging, stacking, late-fusion or calibration-aware ensemble implementation in the repo, and therefore no ensemble explanation code. Everything in this draft is a design for work that does not yet exist. Every ensemble verdict is consequently "NOT RUN YET" until an ensemble is built and explained under Draft 13's protocol.
- `src/phishing_xai/multimodal.py::fuse_email` (~424–484) — the repo's only fusion precedent: weighted vs max fusion of per-part scores, with `contributions` (per-channel weighted contributions), `most_contributing_modality`, `corroborated` (weighted fusion requires corroboration), `winning_part`, `context_score` and `context_score_source`. This design reuses its *reporting pattern* (per-channel contributions + a named most-contributing channel + a corroboration concept) for model ensembles, but the two fusions are different objects: multimodal fusion combines evidence channels for one email under one scorer; ensemble fusion combines different models' predictions.
- `src/phishing_xai/baselines.py` — every model exposes `predict_proba(texts)` via `BaselineModel` (§2 of Draft 10), which is the interface any ensemble will consume. `select_deployment_model` (precision-first ladder, recall floor 0.85) is the existing model-selection rule an ensemble must be compared against, not replaced silently.
- `src/phishing_xai/lita.py`, `explain.py`, `faithfulness.py`, `baselines.py::explain_word_scores` — the per-model explanation methods the ensemble plan composes (Draft 10, §§2.1–2.5). Their compatibility matrix (Draft 10, §4) is reproduced in §3 below for the ensemble context.
- `results/RESULTS.md` §§ 6, 11 — model comparison numbers used in §8 (McNemar, paired bootstrap CIs, OOD behaviour). The ensemble candidates in the brief are: RoBERTa+DistilBERT, RoBERTa+TF-IDF+LR/SVC, DistilBERT+TF-IDF+LR/SVC, RoBERTa+BiLSTM/CNN, multi-model. Methods: soft voting, weighted averaging, stacking, late fusion, calibration-aware.

## 2. The core problem (stated plainly)

An ensemble's prediction is a function of its components' predictions. An ensemble's *explanation* must therefore answer three questions, in order, and must not collapse them into one number:

1. **What did each component predict, and how confidently?** (per-component prediction + confidence)
2. **What evidence did each component cite?** (per-component explanation, in that component's own attribution space)
3. **How did the components' evidence combine into the ensemble's decision?** (combination rule, dominance, disagreement)

Question 3 is where most ensemble-explanation designs fail: they average token scores across models whose attribution spaces are incompatible (different tokenisers, different methods, different scales) and present the average as "the ensemble's explanation". This draft forbids that except under the labelled heuristic in §6.

## 3. Per-component explanation capability (from Draft 10)

| Component | LIME | Second method (for LITA) | LITA name | Ensemble-relevant caveat |
|---|---|---|---|---|
| RoBERTa | Yes | TI (IG) | LITA | Most faithful single model (comp @5 0.1055); slowest to explain (30.87 s/email) |
| DistilBERT | Yes | TI (IG) | LITA | Least faithful (comp @5 0.0498); 2× faster than RoBERTa |
| BiLSTM | Yes | Captum IG | LITA-IG | Different IG (zero baseline, no normalisation); fastest (1.87 s/email, UNVERIFIED as tuned-checkpoint measurement) |
| CNN | Yes (LIME only) | None | — (must not be called LITA) | Checkpoint UNVERIFIED; no second method |
| TF-IDF+LR | Yes | TF-IDF×LR coefficients | LITA-coefficients | Global linear second method; different semantics from TI/IG |
| TF-IDF+SVC | Yes (LIME only) | None | — (must not be called LITA) | Char-ngram model explained at word level (representation mismatch) |

**Consequence.** There is no single explanation method that runs natively on every component. Any ensemble explanation is therefore *necessarily* a composition of different methods, and the composition rules (§§5–6) are the design — not an afterthought.

## 4. Ensemble methods and what explaining them requires

| Ensemble method | How it combines | What must be explained | Explanation feasibility |
|---|---|---|---|
| **Soft voting** | Mean of component probabilities | Each component's probability + its explanation; the mean itself needs no explanation (it is arithmetic) | Feasible: per-component explanations + contribution table (§5) |
| **Weighted averaging** | Weighted mean of probabilities, weights fit on validation | Same as soft voting, plus the weights and their provenance (which validation metric set them) | Feasible; weights must be reported with the validation numbers that produced them, never as unexplained constants |
| **Stacking** | Meta-learner (e.g. logistic regression) over component probabilities (and optionally component features) | Component probabilities + meta-learner coefficients + per-component explanations. The meta-learner's coefficients are themselves an explanation of *how much the ensemble trusts each component*, and must be reported as such | Feasible with caveats: the meta-learner must be fit on validation only (test untouched); its coefficients are global, not per-email |
| **Late fusion** | Component decisions combined after independent scoring (cf. `multimodal.py::fuse_email`: weighted vs max, corroboration gate) | Same as weighted averaging, plus the fusion rule and gate outcome per email | Feasible; reuses the multimodal reporting pattern (`contributions`, `most_contributing_*`, `corroborated`) |
| **Calibration-aware** | Component probabilities recalibrated (e.g. Platt/isotonic on validation) before combination | Recalibration maps per component (before/after), plus everything above. A component whose raw probability is 0.99 but calibrated 0.70 has a different evidentiary status | Feasible; requires the calibration to be fit on validation only and the reliability diagrams to be stored. **Note:** DistilBERT is the worst-calibrated model in the repo (ECE 0.4910 on OOD; RESULTS.md §11) — calibration changes its contribution most, and that change must be visible, not hidden inside the ensemble |

**Out of scope for Phase 1 (recorded, not designed):** ensembles whose components are themselves ensembles (nested explanation), and any ensemble that includes the dummy classifier (NOT VALID — see Draft 10).

## 5. Per-component explanations and prediction contributions (the mandatory output)

For **every** email the ensemble explains, the output record contains, per component:

| Field | Content |
|---|---|
| `component` | Model name (e.g. `roberta`, `tfidf_lr`) |
| `p_phishing` | Component's predicted P(phishing) |
| `pred_class` | Component's predicted class at the ensemble's operating threshold (and at 0.5, if different — record both when they differ) |
| `confidence` | `max(p, 1-p)`; plus the component's calibration status (ECE on validation, if known) |
| `weight` | Ensemble weight for this component (1/n for soft voting; fitted weight otherwise; meta-learner coefficient for stacking) |
| `contribution` | `weight × p_phishing` (for averaging methods) or the component's input value to the meta-learner (for stacking); the contributions must sum to the ensemble score (arithmetic check, asserted in code) |
| `explanation_method` | The component's actual method (`lita`, `lita-ig`, `lita-coefficients`, `lime_only`) — never a generic "LITA" |
| `top5_positive` / `top3_negative` | Top words with signed scores, in the component's own attribution space |
| `explanation_latency_s` | Measured per component (RoBERTa dominates; budget in §9) |
| `ti_engine`, `lime_samples`, `lime_alignment` | Provenance fields from Drafts 10–11 |
| `untrained_fallback` | Per component (a fallback component poisons the ensemble silently if not flagged) |

And at ensemble level:

| Field | Content |
|---|---|
| `ensemble_score` | Final P(phishing) after combination (and after calibration, if calibration-aware) |
| `ensemble_class` | Final predicted class |
| `unanimous` | Boolean: all components agree on the class |
| `dissenters` | Components predicting the other class, with their probabilities |
| `dominant_component` | Component with the largest \|contribution − 0.5 × weight\| (i.e. the one pulling the ensemble hardest toward its side); see §7 for the dominance rule |
| `margin` | \|ensemble_score − threshold\| — a small margin with dissenters means a fragile decision |
| `most_contributing_component` | Largest absolute contribution (mirrors `most_contributing_modality` in `fuse_email`) |

## 6. Aggregation rules — what may and may not be combined

### 6.1 The prohibition (explicit rule)

**Do NOT average token explanations from incompatible attribution spaces.** Concretely, the following averages are forbidden in any Phase 1 output:

- Averaging RoBERTa's LITA scores with BiLSTM's LITA-IG scores (different IG implementations, different baselines, different normalisation).
- Averaging RoBERTa's LITA scores with TF-IDF+LR's LITA-coefficients scores (local gradient attribution vs global linear coefficients).
- Averaging word scores across models with different tokenisers/word lists without a position-aligned mapping (RoBERTa BPE vs BiLSTM word tokens vs TF-IDF char ngrams produce different word segmentations; the string-keyed alignment already collapses repeated words within one model — Draft 10, AUDIT-03).
- Averaging signed scores with unsigned scores, or normalised [-1, 1] scores with raw scores.

Any output that violates this rule is a misrepresentation, not a simplification.

### 6.2 What aggregation IS permitted

| Aggregation | Permitted? | Conditions |
|---|---|---|
| **Rank aggregation** (e.g. mean reciprocal rank of a word across components' top-k lists) | Yes, as a **HEURISTIC** (§6.3) | Only over components' *ranked word lists*, never over raw scores; only words present in ≥2 components' lists; labelled HEURISTIC |
| **Vote counting** (how many components place word *w* in their top-5) | Yes | Report the count and the component names; a word cited by 3/3 components is consensus evidence, a word cited by 1/3 is single-model evidence |
| **Probability combination** (soft vote / weighted mean / stacking) | Yes | This is the ensemble itself, not an explanation aggregation; the arithmetic is exact and auditable |
| **Contribution decomposition** (§5) | Yes | Exact arithmetic on probabilities; always permitted |
| **Narrative synthesis** ("RoBERTa and LR agree on 'verify' and 'account'; BiLSTM alone cites 'urgent'") | Yes, as analyst text | Must cite the per-component lists it summarises; must not invent a word no component cited |
| **Score averaging across components** | **No** (§6.1) | Forbidden unless the components share an attribution space (see §6.4) |

### 6.3 The HEURISTIC label (mandatory)

Any aggregation that is not exact arithmetic on probabilities must be labelled **HEURISTIC** in the output record and in any display, and must carry its own independent evaluation (§8.3): the heuristic's top-k words are scored for faithfulness *against the ensemble's own probability function* (delete/keep the heuristic's top-k words, measure the ensemble's probability change — Draft 13, §3). A heuristic that fails its own faithfulness test is reported as failed and excluded from analyst output. The label is not decorative: it is the mechanism that stops a plausible-looking average from being quoted as the ensemble's explanation.

### 6.4 The one exception: shared attribution space

Score averaging is permitted **only** between components that share (a) the same explanation method, (b) the same tokeniser/word segmentation, and (c) the same normalisation. In this repo that means: **RoBERTa + DistilBERT LITA scores may be averaged** (both use transformers-interpret IG + LIME + `magnitude_preserving` normalisation + the same `split_words` alignment), provided the average is labelled with both components and the per-component scores are retained alongside. No other pair in the candidate set qualifies: RoBERTa+BiLSTM fails (a) and (b); RoBERTa+TF-IDF+LR fails (a) and (c); DistilBERT+TF-IDF+LR fails (a) and (c). If a future component shares RoBERTa's space (e.g. another HF transformer explained identically), it joins the permitted set by the same test.

## 7. Agreement, disagreement, dominance, uncertainty

### 7.1 Agreement / disagreement between component explanations

For each explained email, compute on the components' top-5 word lists:

| Measure | Definition | Interpretation |
|---|---|---|
| Pairwise Jaccard (top-5) | \|A∩B\| / \|A∪B\| per component pair | 0 = disjoint evidence; 1 = identical evidence |
| Pairwise Spearman (ranked top-5, ties = missing) | Rank correlation of shared words' scores | Negative values mean the components rank shared evidence in opposite order (already observed cross-model: RoBERTa–BiLSTM Spearman -0.4974, n=10) |
| Consensus count | Words in ≥2 components' top-5; words in all components' top-5 | The ensemble's shared evidence, if any |
| Prediction agreement | Fraction of components agreeing with the ensemble class | Distinct from explanation agreement: components can agree on the class while citing different words, and vice versa |

**Reporting rule.** Prediction agreement and explanation agreement are reported in separate columns, always. Conflating them ("the models agree") hides the case that matters most: same verdict, different reasons.

### 7.2 Dominance detection

A component **dominates** an email's decision when removing it (or setting its weight to zero) flips the ensemble's predicted class, *or* when its contribution alone exceeds the decision margin. Procedure per email:

1. Compute the ensemble score with all components.
2. For each component, recompute the ensemble score with that component's weight set to zero (weights renormalised) — a leave-one-out (LOO) pass. Cost: one arithmetic recomputation per component; no model re-inference, no re-explanation.
3. Record `dominant_component` (flips the class on removal, or largest margin contribution) and `loo_flips` (list of components whose removal flips the class).
4. **Single-model dominance flag:** if exactly one component's removal flips the class *and* that component dissents from the others' majority, the decision is effectively a single-model decision wearing an ensemble's clothes. Flag it `single_model_dominant: true` and surface it to the analyst. This is the most important dominance output: it tells the analyst when the ensemble adds no robustness for this email.

### 7.3 Model-level confidence / uncertainty

The ensemble plan distinguishes three quantities that are often confused:

| Quantity | Definition | Source in this repo |
|---|---|---|
| **Component confidence** | `max(p, 1-p)` per component | Directly from `predict_proba` |
| **Ensemble disagreement** | Spread of component probabilities (std, range, number of dissenters) | Computed from §5 fields; high spread = high epistemic uncertainty *between* models |
| **Calibration** | Whether a stated probability matches observed frequency (ECE) | Known per model on validation/OOD (DistilBERT ECE 0.4910 OOD is the worst); a calibration-aware ensemble must show before/after reliability, not just a recalibrated point estimate |

**Selective prediction (design, not implemented).** The plan specifies the rule form but not the thresholds: an email is *deferred to a human analyst* when (a) the ensemble margin is below a threshold **and** there is at least one dissenter, or (b) a single-model dominance flag is set **and** the dominant component's confidence is below its validation median. Thresholds are fit on validation only, reported with the validation deferral rate, and are an owner decision (D-C5). No selective-prediction mechanism exists in the repo today; this is a Phase 1 design for a later implementation.

### 7.4 Analyst inspection of conflicting evidence

When components disagree — on the class, on the top words, or both — the analyst-facing output must show the conflict, not resolve it silently. Required display elements for a conflicting email:

1. **Per-component verdict strip:** each component's class, probability, and weight, in one row each, with dissenters highlighted.
2. **Evidence table:** each component's top-5 positive and top-3 negative words, side by side, with consensus words marked (cited by ≥2 components) and singleton words marked (cited by 1 component only).
3. **Dominance banner:** if `single_model_dominant` is set, a banner stating which model effectively decided and what the other models said.
4. **Margin and deferral indicator:** ensemble margin, and whether the selective-prediction rule (if adopted) defers the email.
5. **What would change the decision:** the LOO result in one line ("Removing RoBERTa flips this to Safe; removing LR does not").

What the display must **not** do: present a merged/averaged word list as "the ensemble's top words" (forbidden by §6.1, except the §6.4 shared-space case), or hide a dissenting component.

## 8. Worked example — RoBERTa + TF-IDF + LR

A worked example with **illustrative numbers only** (no new run was performed; the per-model figures below are taken from RESULTS.md where stated, and the ensemble arithmetic is shown so the reader can verify it — the ensemble itself has never been built or evaluated, so every ensemble-level number is a *template*, not a result).

**Setup.** Soft-voting ensemble, equal weights (1/2, 1/2), threshold 0.5. One test email (phishing, correctly classified by both components in this template).

| Field | RoBERTa | TF-IDF+LR |
|---|---|---|
| P(phishing) | 0.97 | 0.88 |
| Predicted class | Phishing | Phishing |
| Confidence | 0.97 | 0.88 |
| Weight | 0.5 | 0.5 |
| Contribution | 0.485 | 0.440 |
| Explanation method | LITA (`magnitude_preserving`, alpha=0.5, LIME 1000, TI) | LITA-coefficients (LIME 1000 + TF-IDF×LR coefficients) |
| Top-5 positive words | verify, account, urgent, suspended, click | verify, account, password, update, link |
| Top-3 negative words | invoice, meeting, report | invoice, schedule, team |
| Explanation latency | ~30.9 s | ~0.1 s (LIME over a fast sklearn model; exact figure NOT RUN YET) |

**Ensemble level (template arithmetic).**

- Ensemble score = 0.5 × 0.97 + 0.5 × 0.88 = **0.925** → Phishing.
- Unanimous: yes. Dissenters: none. Margin: |0.925 − 0.5| = 0.425 (large).
- LOO: removing RoBERTa → 0.88 (still Phishing); removing LR → 0.97 (still Phishing). No dominance flag.
- Explanation agreement: top-5 Jaccard = |{verify, account}| / |{verify, account, urgent, suspended, click, password, update, link}| = 2/8 = **0.25**. Consensus words: `verify`, `account`. Singleton words: `urgent`, `suspended`, `click` (RoBERTa only); `password`, `update`, `link` (LR only).
- **What the analyst sees:** both models agree on the verdict and on two words; RoBERTa's distinctive evidence is urgency/suspension language, LR's is credential language. The agreement is real but partial (Jaccard 0.25) — the ensemble's verdict is corroborated, its *reasons* are complementary, not identical.
- **What must NOT be shown:** an averaged word list such as "verify 0.9, account 0.85, urgent 0.45 …" merging RoBERTa's LITA scores with LR's LITA-coefficients scores. Those numbers live in different spaces (§6.1). The HEURISTIC rank aggregation (§6.2) may be shown *alongside*, labelled HEURISTIC, with its own faithfulness score — never as the headline.

**A conflicting variant (template).** If RoBERTa said P=0.97 Phishing and LR said P=0.42 Safe, the ensemble score would be 0.695 → Phishing, with LR as a dissenter, margin 0.195, and LOO showing that removing RoBERTa flips the decision to Safe (`single_model_dominant: true`, RoBERTa). The analyst display would banner exactly that, show both evidence tables, and — under the §7.3 deferral rule — the email would be a deferral candidate if the margin threshold were set above 0.195. The ensemble's value here is not that it is "more accurate" but that it *makes the conflict visible*.

## 9. Evaluation of ensemble explanations (design; execution in Draft 13)

1. **Ensemble faithfulness.** The ensemble's own probability function is the object under test: delete/keep the top-k words from (a) each component's list and (b) the HEURISTIC merged list, and measure the *ensemble* probability change. A component explanation is faithful to the ensemble only if deleting its top words moves the ensemble score. Report per-component and per-heuristic comprehensiveness/sufficiency against the ensemble function.
2. **Dominance audit.** On a fixed sample (n=150, same sample as Draft 11 §4.3 where possible), report the fraction of emails with `single_model_dominant: true`, broken down by true label. If the fraction is high (>30% as a pre-registered bar, owner-adjustable), the ensemble is not adding robustness on those emails and the ensemble design (weights, members) must be revisited.
3. **Disagreement audit.** Report the distribution of pairwise top-5 Jaccard across component pairs and the correlation between explanation agreement and prediction agreement. Hypothesis H-C3 (§10) predicts they are only weakly correlated.
4. **Cost.** Ensemble explanation cost is the sum of component explanation costs (RoBERTa dominates at ~30.9 s/email). A 3-component ensemble explaining 150 emails costs ~150 × (30.9 + 15.7 + ~2) s ≈ 2 hours of GPU time for RoBERTa+DistilBERT+BiLSTM — the execution track must confirm quota. Caching per-component explanations (they do not depend on the ensemble) is mandatory: explain each component once, combine many ways.

## 10. Hypotheses

- **H-C1.** The HEURISTIC rank aggregation is *less* faithful to the ensemble function than the best single component's explanation (because it mixes spaces), even when it looks more "complete" to a human reader. Testable by §9.1.
- **H-C2.** Single-model dominance is common (>30% of emails) for ensembles that pair a strong transformer with a strong linear model, because the two models' probabilities are both near 0/1 and the ensemble score is effectively decided by whichever is more extreme.
- **H-C3.** Prediction agreement and explanation agreement are only weakly correlated (Spearman < 0.3): components frequently agree on the verdict while citing different words, and occasionally disagree on the verdict while citing the same words.
- **H-C4.** Calibration-aware ensembling changes DistilBERT's contribution more than any other component's (it is the worst calibrated), and the change is visible as a systematic shift in `dominant_component` frequencies — i.e. calibration is not a neutral preprocessing step for explanation purposes.

## 11. XAI compatibility matrix (ensemble view)

Verdicts: **C** = COMPATIBLE · **CW** = COMPATIBLE WITH CAVEATS · **NV** = NOT VALID · **NI** = NOT IMPLEMENTED / NOT RUN YET. The ensemble column records whether the method can be used *as part of* an ensemble explanation under this plan.

| Method | RoBERTa | DistilBERT | BiLSTM | CNN | TF-IDF+LR | TF-IDF+SVC | In ensemble explanation |
|---|---|---|---|---|---|---|---|
| LIME | CW | CW | CW | CW | CW | CW | CW (per component; cost sums) |
| TI (IG) | C | C | NV | NV | NV | NV | CW (transformer components only) |
| Captum IG (`baselines.py`) | NI | NI | CW | CW | NV | NV | CW (BiLSTM/CNN components only) |
| LITA-magnitude | C | C | CW¹ | NV | CW² | NV | CW (per component, named correctly) |
| LITA-minmax (legacy) | CW | CW | CW | NV | CW² | NV | CW (sensitivity only) |
| TF-IDF+LR coefficients | NV | NV | NV | NV | CW | NV | CW (LR component only) |
| Score averaging across components | — | — | — | — | — | — | **NV** (forbidden, §6.1) except RoBERTa+DistilBERT shared space (§6.4) |
| Rank aggregation (HEURISTIC) | — | — | — | — | — | — | CW³ (labelled HEURISTIC, independently evaluated) |
| Contribution decomposition | — | — | — | — | — | — | C (exact arithmetic) |
| LOO dominance | — | — | — | — | — | — | C (exact arithmetic) |

1. "LITA-IG": different IG implementation.
2. "LITA-coefficients": global linear second method.
3. HEURISTIC label mandatory; must pass its own faithfulness test (§9.1) or be excluded.

## 12. Assumptions (explicit)

1. No ensemble exists yet; this plan designs explanations for ensembles that will be built by a separate track. The ensemble builder must expose per-component `predict_proba` and fitted weights/meta-learner coefficients, or the explanation plan cannot run.
2. Per-component explanations are computed once and cached; ensemble combinations reuse them. Re-explaining per ensemble would multiply GPU cost without new information.
3. All ensemble weights/thresholds/calibrations are fit on validation only; the test set is used once for the final ensemble evaluation (same discipline as `baselines.py`).
4. The ensemble's operating threshold follows the precision-first ladder (highest precision subject to recall ≥ 0.85 on validation) unless the owner approves a different rule; the explanation plan does not choose the threshold.
5. Checkpoints used are the verified ones (RoBERTa seed 42, DistilBERT 3 seeds, BiLSTM seed 42); CNN is UNVERIFIED and any ensemble containing it inherits that flag.

## 13. What is UNVERIFIED

- **UNVERIFIED-C1.** Every ensemble-level number: no ensemble has been built, evaluated, or explained. The worked example (§8) is template arithmetic, not a result.
- **UNVERIFIED-C2.** Whether the stored TF-IDF+SVC artefact retains the uncalibrated estimator (affects whether SVC can ever gain a coefficient method).
- **UNVERIFIED-C3.** Per-component explanation latency for TF-IDF models under LIME (no timing run exists); the ~0.1 s figure in §8 is an order-of-magnitude guess, not a measurement.
- **UNVERIFIED-C4.** Whether stacking meta-learner coefficients are stable across validation folds (no stacking implementation exists to test).
- **UNVERIFIED-C5.** BiLSTM 1.87 s/email as a tuned-checkpoint measurement (inherited from Draft 10) — it enters the ensemble cost budget, so the budget inherits the uncertainty.

## 14. Owner decisions needed

1. **D-C1. Which ensemble(s) to build first.** Recommendation: RoBERTa + TF-IDF+LR (soft voting) — the worked example (§8) — because it pairs the most faithful model with the most interpretable one and exercises every composition rule (different methods, different spaces, shared-space exception does not apply).
2. **D-C2. Approve the prohibition in §6.1** (no averaging token explanations across incompatible spaces) and the HEURISTIC labelling rule (§6.3) as standing rules for all ensemble output.
3. **D-C3. Approve the shared-space exception (§6.4)** for RoBERTa+DistilBERT, or forbid score averaging entirely.
4. **D-C4. Approve the dominance flag and its display (§§7.2, 7.4)** — in particular whether a `single_model_dominant` email is automatically a deferral candidate.
5. **D-C5. Set the selective-prediction thresholds (§7.3)** or defer selective prediction out of Phase 1.
6. **D-C6. Approve the dominance-audit bar (§9.2)** — the 30% figure is a proposed bar, not a measured one.
