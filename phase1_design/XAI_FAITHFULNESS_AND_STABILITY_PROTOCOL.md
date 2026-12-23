# Phase 1 Design — Draft 13: XAI Faithfulness and Stability Protocol

**Status:** DRAFT for owner review. Design only — no data generated, no training, no GPU use, no commits, no existing file modified.
**Repo:** `~/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`.
**Scope:** Brief section F6. Full protocol for comprehensiveness, sufficiency, deletion/insertion tests, stability (perturbation + seed), feature/token agreement, randomisation/sanity checks, cross-method agreement, explanation latency, analyst interpretability. Includes the before-vs-after synthetic-data-augmentation comparison and faithfulness under distribution shift (Track 9).
**Naming note:** This work is **Phase 1 design**. The repo contains a legacy directory named `phase2_configs/`; that name is legacy only.

## 1. What was actually inspected

- `src/phishing_xai/faithfulness.py` (whole file) — `predict_probability` (default `max_length=128`), `select_top_k_indices` (deterministic tie-break), `perturb_text_drop_indices` / `perturb_text_keep_indices` (single-space re-join), `compute_instance_faithfulness` (comp = P(y|x) − P(y|x\top-k); suff = P(y|x) − P(y|top-k)), `evaluate_faithfulness_single_method` (ks 1, 3, 5), `evaluate_random_baseline` (5 seeds, base 42).
- `src/phishing_xai/baselines.py` — `evaluate_faithfulness_with_proba_fn` (~2107), `evaluate_random_baseline_with_proba_fn` (~2829): identical maths over any `predict_proba`.
- `scripts/run_faithfulness.py` — defaults (sample 100, `max_length=128`, LIME 300, ks [1,3,5], resume on, global top-20 words), RoBERTa path vs scorer path, `alpha_eff`, `untrained_fallback` per record.
- `scripts/run_ablation.py` — k=3 only, n=49, LIME 200, means/stds only, no CIs, no selection criterion.
- `scripts/run_multimodal_faithfulness.py` — 6 samples, k=5, LIME 200, winning-part selection.
- `scripts/run_latency_explain_time.py` — cited (not re-read line by line); the latency numbers it produced are in RESULTS.md §10.
- `src/phishing_xai/data.py::truncate_text_to_model_window` — shared truncation so all methods see the same string.
- `src/phishing_xai/explain.py`, `lita.py` — the methods under test (Draft 10).
- `results/RESULTS.md` §§ 5.1, 5.2, 6, 8, 10, 11 — all benchmark numbers cited below.
- `results/paper_audit/alpha_ablation_audit.md` — cited by RESULTS.md §5.2 for the DistilBERT CIs (not re-read in full).

## 2. Baseline state (what the protocol must improve on)

| Weakness in the existing protocol | Evidence | Fix in this draft |
|---|---|---|
| LIME sample count differs between benchmark (300) and ablation (200) | Draft 10, AUDIT-01 | Frozen configuration (§3) |
| No confidence intervals; "best" claimed from means | Ablation: means/stds only; DistilBERT leads include zero (RESULTS.md §5.2) | Paired bootstrap CIs on every comparison (§9) |
| One k only in the ablation (k=3) | `run_ablation.py` | ks {1, 3, 5} + deletion/insertion AUC (§4) |
| OOM failures silently dropped | 3/100 faithfulness, 1/50 ablation | Failure accounting (§10) |
| No stability measurement of any kind | Nothing in the repo | §6 |
| No sanity/randomisation checks | Random baseline exists but no model/attribution randomisation test | §7 |
| No cross-method agreement beyond one n=10 comparison | RoBERTa–BiLSTM Jaccard 0.1004, Spearman -0.4974 | §8 |
| Perturbation re-joins words with single spaces | `faithfulness.py` | Documented as a limitation; insertion test added as a complement (§4) |
| Faithfulness measured on probability, models saturated | Best comp 0.1115; multimodal phishing comp 0.004–0.065 at P≈0.999 | Log-odds variant as a secondary metric (§4.4) |
| No latency standard | Latency measured once, on 10 emails, LIME 1000 | §11 |
| No human interpretability evaluation | Nothing in the repo | §12 (analyst study design) |

## 3. Frozen protocol configuration

No faithfulness run under this protocol is comparable with any other unless it uses this configuration. Deviations are permitted only as named sensitivities, reported separately.

| Parameter | Value | Source / note |
|---|---|---|
| Sample | **n=150 test emails**, stratified 75 phishing / 75 safe, seed 42, from `results/splits.json` test indices; includes 25 long emails (>300 tokens). Larger than the old n=97 because the effects of interest are ~0.01–0.03. The old n=97 sample is retained as a named subset for backward comparison where ids overlap. | New |
| `max_length` | **128 tokens** (headline, matching the existing benchmark); **512 tokens** as a named sensitivity on the 25 long emails | `run_faithfulness.py` default |
| LIME | Frozen per Draft 11 §3.1: 1000 samples, all words cap 500, kernel 25, seed 42 | Draft 11 |
| TI engine | Recorded per email (`ti_engine`); TI internals pinned before running (Draft 11 §6.2) | Closes AUDIT-07/08 |
| ks | {1, 3, 5} | Existing |
| Random baseline | 5 seeds, base 42 (existing); plus the randomisation checks in §7 | `faithfulness.py` |
| Target class | Predicted class; misclassified emails flagged, not dropped | Existing |
| `untrained_fallback` | Recorded per record; fallback rows never pooled with trained rows | Existing |
| Statistics | Paired bootstrap 95% CIs (10,000 resamples, seed 42) on every method-vs-method difference; per-email win rates; means + stds | §9 |
| Outputs | Per-email JSONL records + summary JSON with CIs; every record carries method, model, checkpoint id/hash, `ti_engine`, `lime_samples`, `lime_alignment`, `max_length`, `untrained_fallback` | §10 |

## 4. Comprehensiveness, sufficiency, deletion / insertion

### 4.1 Definitions (unchanged from the code — do not redefine)

- **Comprehensiveness** @k: `P(y|x) − P(y|x \ top-k)`. Higher is more faithful: removing the words the explanation calls important should reduce the model's confidence in its prediction.
- **Sufficiency** @k: `P(y|x) − P(y|top-k)`. Lower is more faithful: the top-k words alone should suffice to keep the model's confidence.

Both are computed in `faithfulness.py::compute_instance_faithfulness` and its `baselines.py` twin. The protocol keeps these definitions and adds the tests below; it does not replace them.

### 4.2 Deletion test (extension of comprehensiveness)

Delete words in the explanation's ranked order (1st, 2nd, …, up to min(20, n_words)) and record P(y|x) after each deletion. Report:

- **Deletion AUC**: area under the deletion curve (probability vs number deleted), normalised by the number of deletions. Lower AUC = the explanation identifies the decision-driving words earlier. A random ordering's deletion AUC is the null; every method must beat it.
- **Deletion @5** must equal comprehensiveness @5 (arithmetic identity — asserted in code as a cross-check, not assumed).

### 4.3 Insertion test (extension of sufficiency)

Start from an empty (or baseline) input and insert words in the explanation's ranked order, recording P(y|x) after each insertion. Report:

- **Insertion AUC**: area under the insertion curve. Higher AUC = the top words alone reconstruct the decision faster.
- **Insertion @5** must equal `P(y|top-k)` used in sufficiency (same identity check).

**Why both.** Deletion and insertion test different failure modes: an explanation can score well on deletion (its words matter) but poorly on insertion (its words alone do not suffice, e.g. because the decision needs their context), and vice versa. The old protocol measured only the deletion/insertion endpoints at k ∈ {1,3,5}; the curves add the ordering information.

**Baseline-input caveat.** Insertion starts from an empty input, which the code represents as `" "` (see `predict_probability`: empty string → single space). An empty input is off-distribution for every model; the insertion curve's absolute values are therefore less interpretable than its *ordering* relative to random insertion. Report both the curve and the random-insertion curve; judge the method by the gap, not by the absolute AUC.

### 4.4 Probability vs log-odds (saturation fix)

The models are highly confident (multimodal phishing samples at P ≈ 0.999; text-test probabilities similarly saturated for correct predictions). On the probability scale, deleting 5 words from a P=0.999 prediction can move the probability by at most 0.001 per unit of log-odds near the ceiling — the metric is compressed exactly where the models are most confident. The protocol therefore reports every comprehensiveness/sufficiency number **twice**:

| Scale | Definition | Role |
|---|---|---|
| Probability (headline) | As in §4.1 | Backward-compatible with all published numbers |
| Log-odds (secondary) | `logit P(y|x) − logit P(y|x\top-k)` (and the sufficiency analogue), with probabilities clipped to [1e-6, 1−1e-6] | Discriminating metric under saturation; the one used for method ranking when the probability-scale differences are within noise |

Hypothesis H-D1 (§13) predicts the log-odds scale separates methods that the probability scale cannot. If it does not, the secondary metric is dropped in the next revision — it is a diagnostic, not a replacement, until the data say otherwise.

### 4.5 Perturbation limitations (recorded, not hidden)

1. **Re-joining with single spaces** (`perturb_text_drop_indices` joins kept words with `" "`). Punctuation tokens become detached from their words, and contractions split by the word regex re-join differently from the original. The perturbed text is therefore not just "the original minus k words" — it is a re-tokenized variant. The protocol records this and adds a **token-level deletion variant** as a sensitivity: delete the top-k *tokens* (not words) from the token id sequence and re-run, so the perturbation does not pass through string re-joining. If word-level and token-level comprehensiveness disagree materially, the string artefact is a confound and must be reported.
2. **Length change.** Deleting words shortens the sequence, which changes positional embeddings and the `[SEP]` position. This is inherent to deletion-based faithfulness; the insertion test (§4.3) is the partial control (it lengthens from empty rather than shortening from full).
3. **Special tokens.** `[CLS]`/`[SEP]`/`<s>`/`</s>`/padding must never be deletable or insertable. Draft 11 §5.4.2 requires an assertion; this protocol requires the assertion to be tested (feed an explanation that ranks a special token top-1 and confirm it is excluded) before the benchmark runs.

## 5. Stability protocol (perturbation + seed)

No stability measurement exists in the repo. This section is entirely new.

### 5.1 LIME seed stability

For each model, on a 30-email subset (stratified, including 5 long emails): explain each email with LIME seeds {42, 1, 7} at the frozen 1000 samples. Report mean top-5 Jaccard and mean Spearman across seed pairs, per model. Pre-registered bar: mean Jaccard ≥ 0.8. Below the bar, LIME is too unstable to support per-email claims at this sample count, and the sample count is raised (Draft 11 §3.3.1).

### 5.2 Input-perturbation stability

For each model, on the same 30 emails, apply three *meaning-preserving* perturbations and re-explain:

| Perturbation | Construction | What it tests |
|---|---|---|
| **Case change** | Lowercase the email (or uppercase the first letter of each sentence — one fixed rule, recorded) | Whether attributions track content or surface form |
| **Whitespace/punctuation normalisation** | Collapse repeated spaces; normalise curly quotes to straight quotes | Whether attributions are robust to formatting noise (the kind OCR/PDF extraction introduces) |
| **Synonym replacement (10% of words)** | WordNet synonym replacement via the existing `augment.py::synonym_replacement` (already used for robustness in `baselines.py::apply_perturbation`) | Whether attributions survive a paraphrase that preserves meaning |

For each perturbation report: (a) whether the predicted class flips (if it flips, the email is excluded from the stability denominator and counted separately as a *prediction-stability* failure); (b) mean top-5 Jaccard between the original and perturbed explanations; (c) mean absolute change in P(phishing). Pre-registered bar: mean Jaccard ≥ 0.7 for case/whitespace, ≥ 0.5 for synonym replacement. These bars are proposals (D-D3), not measurements.

### 5.3 Model-seed stability (DistilBERT only in Phase 1)

DistilBERT has 3 trained seeds (42, 1, 7); RoBERTa has 1; BiLSTM seed 42 only is verified (seeds 1/7 checkpoints missing). For DistilBERT, explain the same 30 emails under each seed and report cross-seed top-5 Jaccard/Spearman. This measures whether the *explanation* is a property of the architecture/task or of one particular training run. RoBERTa and BiLSTM cross-seed stability is NOT RUN YET (no checkpoints) and is recorded as such — it must not be inferred from DistilBERT.

### 5.4 IG stability (deterministic — different test)

IG is deterministic given the model, so seed stability does not apply. Instead: the step-count and baseline sensitivities from Draft 11 §6.3–6.4 *are* the IG stability test (n_steps ∈ {20, 50, 100, 200}; baselines {zero, `[BOS]+[PAD]+[EOS]`, `<unk>`/`[MASK]`}). Report top-5 Jaccard vs the headline configuration and the convergence-delta distribution (§6.2 of Draft 11).

## 6. Feature / token agreement

### 6.1 Within-model cross-method agreement

For each model, on the n=150 sample: top-5 Jaccard and Spearman between every pair of methods available for that model (LIME vs TI/IG vs LITA vs coefficients where applicable). Report the full matrix with paired bootstrap CIs on the mean Jaccard. Purpose: establish whether the methods corroborate each other on the same model. Low agreement between LIME and TI on the same model (already suggested by their divergent faithfulness: LIME comp 0.1115/suff 0.1640 vs TI comp 0.0337/suff 0.2058 on RoBERTa) would mean LITA is averaging two methods that disagree — which is a fact the LITA design must confront, not a reason to pick one silently.

### 6.2 Cross-model agreement (extension of the n=10 finding)

The existing finding (RoBERTa–BiLSTM top-5 Jaccard 0.1004, Spearman -0.4974, n=10) is extended to the n=150 sample for every model pair, using each model's headline method (LITA / LITA-IG / LITA-coefficients / LIME-only as applicable). Report the full matrix. Hypothesis H-D5 (§13) predicts uniformly low agreement — different architectures cite different evidence — which is itself a finding with deployment consequences (an analyst cannot transfer intuition from one model's explanations to another's).

### 6.3 Token-level vs word-level agreement

For the transformer models, compute agreement between the raw token-level top-5 (before aggregation) and the word-level top-5 (after mean-aggregation). If aggregation changes the top-5 materially (Jaccard < 0.8), the aggregation choice is load-bearing and the sensitivity in Draft 11 §5.4.1 becomes mandatory rather than optional.

## 7. Randomisation / sanity checks (model and attribution)

Adapted from the standard sanity-check literature (Adebayo et al.): an attribution method that produces similar explanations for a trained model and a randomised model is not explaining the model.

| Check | Construction | Pass criterion (pre-registered) |
|---|---|---|
| **Model randomisation** | Re-initialise the classification head (or the top transformer layer) with the same random seed procedure as training, keep the rest; explain 30 emails with LITA/TI. | Mean top-5 Jaccard between trained-model and randomised-model explanations < 0.5. If the explanations barely change, the method is insensitive to the model weights and its faithfulness numbers are suspect. |
| **Label randomisation** | (Design only; needs a retrained model, so it is NOT in Phase 1 execution.) Train a model on shuffled labels and compare explanations. | Recorded as a Phase 1 design gap: the check is valid but requires training, which this track does not authorise. The owner may commission it as a separate training run. |
| **Attribution randomisation** | Shuffle each explanation's scores across words (keeping the score multiset) and recompute comprehensiveness/sufficiency. | Shuffled explanations must score at the random-baseline level. If a shuffled explanation scores like the real one, the metric is broken (e.g. the perturbation, not the ranking, drives the result). |
| **Random baseline (existing)** | 5 random permutations, base seed 42 (`faithfulness.py`) | Every method must beat the random baseline's 95% CI on comprehensiveness @5. A method that does not is reported as "not better than random", not ranked. |

**Scope note.** The model-randomisation check needs a modified model, not a retrained one (re-initialising a head is a weight operation, not training). It is within the design's scope but requires owner approval to run (D-D4), because it creates a modified checkpoint that must never be confused with a trained one (naming + manifest discipline required).

## 8. Cross-method agreement (summary reporting)

The §6 matrices are reported in a single table per model-pair set, with:

- Mean Jaccard and Spearman, with paired bootstrap 95% CIs.
- Per-email distributions (not just means): the fraction of emails with Jaccard = 0 (no shared top-5 words at all) is reported alongside the mean, because a mean of 0.10 can hide a bimodal distribution (half the emails agree fully, half not at all).
- The n=10 historical numbers are shown in the same table with their n labelled, so the extension is visible.

## 9. Statistics (mandatory for every comparison)

1. **Paired bootstrap 95% CIs** (10,000 resamples, seed 42) on every method-vs-method and alpha-vs-alpha mean difference, computed on per-email paired differences. A claim of "better" requires the CI to exclude zero.
2. **Per-email win rates**: the fraction of emails where method A beats method B on the metric. A method can win on the mean while losing on most emails (outlier-driven); both numbers are reported.
3. **No p-value-only claims.** Where a p-value is reported (e.g. a paired test), the effect size (mean difference + CI) is reported alongside. The old ablation's means/stds-only reporting is retired.
4. **Multiple comparisons.** The protocol compares ~6 methods × 3 ks × 2 scales. No formal correction is mandated, but every table reports the *number of comparisons made*, so a reader can judge how much selection has occurred. Pre-registered primary comparisons (§4.3 criterion, headline k=5) are distinguished from exploratory ones.
5. **Sample-size justification.** n=150 was chosen because the effects of interest are ~0.01–0.03 with per-email std ~0.1–0.2 (from the old ablation's stds); at n=150 the standard error of a paired mean difference is ~0.01–0.015, which is the resolution needed. This is a design calculation, not a power analysis from raw data (the raw per-email records would be needed for an exact one — UNVERIFIED-D6).

## 10. Recording, failure accounting, reproducibility

Every run under this protocol writes:

- **Per-email JSONL records** with: email id, true/pred label, `p_orig`, model, checkpoint path + SHA-256 (or `UNVERIFIED` if the checkpoint is not in the manifest), method, `alpha`, variant, `ti_engine`, `lime_samples`, `kernel_width`, `lime_alignment`, `max_length`, truncation length, `untrained_fallback`, per-k comp/suff on both scales, deletion/insertion AUCs, convergence delta (IG), latency, and the top-5/top-3 word lists.
- **Run manifest** with: the frozen configuration (§3), the pre-registered criterion (for ablations), the sample ids, the seed, library versions, device, and the git HEAD.
- **Failure log**: every skipped/failed email with id, word/token length, label, failure mode (OOM, too short, timeout), and the device. Failures are reported as a rate with a breakdown, never silently dropped. The old benchmark's 3/100 OOM failures are the reason: without knowing *which* emails failed, the benchmark's bias against long emails cannot be quantified.
- **Resume discipline**: resume (`--resume`) appends only records whose configuration matches the current run's manifest; a configuration change invalidates the resumed file rather than mixing rows.

## 11. Explanation latency protocol

| Element | Specification |
|---|---|
| What is timed | Wall-clock seconds per email for the *full* explanation (LIME + TI + combination), per model and per method, on the same 30-email subset as §5.1. Report median, mean, std, min, max. |
| Device | GPU model + memory recorded (existing numbers are Tesla T4, 14.56 GiB); CPU timings recorded separately with the device verified in code (the repo has a prior CPU-latency bug where a "CPU" timing was measured on CUDA — `baselines.py::assert_baseline_on_cpu` exists precisely because of it). |
| LIME samples | Timed at the frozen 1000 samples; also timed at 200/300 so the old numbers can be cost-compared. |
| Budget | A per-email latency budget is an owner decision (D-D5). The protocol proposes: report latency alongside faithfulness in every table, so a method that is 2× more faithful at 16× the cost (RoBERTa LITA vs BiLSTM LITA-IG: 30.87 vs 1.87 s/email) is judged with both numbers visible. |
| Multimodal | Latency per part and per email (extraction + explanation + box drawing) on the 6-sample set; the n=6 limitation applies to latency as well. |

## 12. Analyst interpretability (human evaluation design)

Faithfulness is necessary but not sufficient: an explanation can be faithful and still useless to an analyst. The protocol designs (but does not run) a small analyst study:

- **Participants.** 3–5 analysts (the owner plus colleagues; no external recruitment in Phase 1). Each rates the same 20 emails (10 phishing, 10 safe, stratified by model agreement/disagreement).
- **Materials per email.** The email text, the model's verdict + probability, and the explanation in the analyst display format (per-component tables for ensembles, §7.4 of Draft 12; top-5 positive / top-3 negative words for single models). Two display variants are compared: (a) words only; (b) words + the model's confidence and the dominance/deferral indicators.
- **Tasks.** For each email: (1) state whether you would act on the verdict (act / defer / override) and why, in one sentence; (2) rate "the explanation helped me decide" (1–5); (3) mark any word in the explanation that looks wrong or irrelevant.
- **Metrics.** Inter-analyst agreement on act/defer/override (Fleiss' κ); mean helpfulness by display variant (paired, per-analyst); fraction of top-5 words marked wrong/irrelevant, per method. A method whose words are frequently marked wrong is failing interpretability even if it passes faithfulness.
- **Scope control.** This is a design, not a run: no participants are recruited and no materials are built in this track. The owner decides whether to run it (D-D6) and whether 20 emails is the right size.

## 13. Synthetic-data augmentation: before-vs-after comparison

**Hypothesis under test (H-D6, stated as a hypothesis — the outcome is NOT assumed):** training on synthetic data may improve detection (accuracy/F1/OOD) but reduce explanation faithfulness and stability — because synthetic templates concentrate the model's evidence on a narrower set of surface cues, so explanations become sharper but less representative of real-email evidence, and small input changes flip which template cue dominates. The alternative (synthetic data *improves* faithfulness, by giving the model cleaner evidence) is equally live. The protocol designs the test; it does not prejudge it.

**Design.**

| Element | Specification |
|---|---|
| Models | The same architecture trained (a) without synthetic augmentation and (b) with it, on the same splits, same seed, same hyperparameters — the *only* difference is the augmentation. The (b) model does not exist yet; it is built by the synthetic-data track (Track 9 / GPU infrastructure track), not by this track. |
| Sample | The same n=150 test emails (§3) for both models, so the comparison is paired per email. |
| Metrics (paired per email) | Comprehensiveness/sufficiency @5 (both scales, §4.4); deletion/insertion AUC; LIME seed stability (§5.1); input-perturbation stability (§5.2); cross-method agreement (§6.1); top-5 Jaccard between the (a) and (b) models' explanations on the same emails. |
| Decision rule (pre-registered) | The augmentation is judged to *harm* explanations if the paired bootstrap 95% CI on (comp@5 after − comp@5 before) excludes zero on the negative side **and** the stability Jaccard (§5.2) drops by more than 0.1. It is judged to *help* if the CI excludes zero on the positive side. Otherwise the verdict is "no detected effect at n=150". All three outcomes are reportable; there is no default assumption. |
| Confounds to record | Synthetic-data volume and template diversity (from the synthetic-data track); whether the (b) model's accuracy changed (a model that got worse at detection may also get worse at explanation for unrelated reasons — report both, do not attribute causally without the paired design holding accuracy roughly constant or adjusting for it). |
| Labelling | Every (b) result is labelled with the synthetic-data version/provenance. A (b) model trained on synthetic data whose provenance is undocumented is UNVERIFIED and its explanations are not pooled with (a). |

## 14. Faithfulness under distribution shift (Track 9)

**Question.** Do explanations remain faithful when the email comes from a different distribution from the training data — modern/AI-written phishing, or the OOD set where the best model reaches only F1 0.3112 (RESULTS.md §11)?

**Design.**

| Element | Specification |
|---|---|
| Shift sets | (a) The existing OOD set (PhishNChips / the set behind RESULTS.md §11 — the exact set identifier must be confirmed with the Track 9 owner, as this draft does not re-derive it); (b) the robustness perturbation sets (truncation / URL-removed / typo-synonym, already implemented in `baselines.py::apply_perturbation`); (c) synthetic modern phishing, if the synthetic-data track produces it. |
| Sample | n=100 per shift set (or the full set if smaller), stratified by true label where labels exist. |
| Metrics | Same as §4 (comp/suff @5, both scales; deletion/insertion AUC) computed with the *same* frozen configuration. The headline comparison is in-distribution comp@5 vs shifted comp@5, per model, with paired bootstrap CIs where the emails are paired (perturbation sets) and unpaired CIs where they are not (OOD set). |
| Prediction-quality interaction | Report faithfulness separately for correctly vs incorrectly classified shifted emails. Hypothesis H-D7 (§15) predicts faithfulness collapses on misclassified shifted emails (the explanation explains a wrong decision). If faithfulness is low *only* on misclassified emails, the problem is the model's shift robustness, not the explanation method; if it is low on correctly classified shifted emails too, the explanation method itself fails under shift. |
| Stability under shift | The §5.2 perturbation battery is itself a shift test; its Jaccard bars apply. In addition, report cross-shift top-5 Jaccard: the same model's explanations on the in-distribution vs shifted versions of the *same* email (perturbation sets only, where pairing exists). |
| Latency under shift | Shifted emails may be longer (modern phishing) — record latency and OOM rate per shift set (§10 failure log applies). |
| What is NOT claimed | Faithfulness under shift does not establish detection under shift. The two are reported side by side (detection F1 + explanation comp@5) and the gap between them is the finding. |

## 15. Hypotheses

- **H-D1 (saturation).** The log-odds scale (§4.4) separates methods that the probability scale cannot: the ranking of methods by log-odds comp@5 differs from the probability-scale ranking, and the log-odds differences have CIs that exclude zero where the probability-scale ones do not.
- **H-D2 (stability).** LIME seed stability is high (Jaccard ≥ 0.8) at 1000 samples, but input-perturbation stability is low for synonym replacement (Jaccard < 0.5) — i.e. explanations are stable to sampling noise but fragile to paraphrase.
- **H-D3 (cross-seed).** DistilBERT cross-seed top-5 Jaccard is below 0.5: the explanation depends materially on which seed was trained, so single-seed explanation claims (RoBERTa, BiLSTM) carry an unquantified seed variance.
- **H-D4 (randomisation).** The model-randomisation check (§7) passes for TI/IG (Jaccard < 0.5 vs randomised head) but is borderline for LIME, because LIME's surrogate partly reflects the data distribution rather than the model.
- **H-D5 (cross-model).** Cross-model top-5 Jaccard on n=150 stays below 0.2 for every pair, extending the n=10 finding (0.1004) — architectures cite different evidence.
- **H-D6 (synthetic data).** Synthetic augmentation reduces faithfulness and stability (§13) — stated as a hypothesis with a pre-registered decision rule, not as an assumed outcome.
- **H-D7 (shift).** Faithfulness collapses on misclassified shifted emails but holds (within 0.03 of in-distribution comp@5) on correctly classified shifted emails (§14).

## 16. XAI compatibility matrix (protocol view)

Which protocol elements apply to which model/method. **Y** = applies · **P** = applies with the stated caveat · **N** = does not apply.

| Protocol element | RoBERTa | DistilBERT | BiLSTM | CNN | TF-IDF+LR | TF-IDF+SVC | Ensembles |
|---|---|---|---|---|---|---|---|
| Comp/suff @1,3,5 (probability) | Y | Y | Y | Y | Y | Y | Y¹ |
| Comp/suff (log-odds) | Y | Y | Y | Y | Y | Y | Y¹ |
| Deletion / insertion AUC | Y | Y | Y | Y | Y | Y | Y¹ |
| Token-level deletion sensitivity | Y | Y | P² | P² | N | N | P² |
| LIME seed stability | Y | Y | Y | Y | Y | Y | Y³ |
| Input-perturbation stability | Y | Y | Y | Y | Y | Y | Y³ |
| Model-seed stability | N⁴ | Y | N⁴ | N⁴ | N⁵ | N⁵ | P⁶ |
| IG step/baseline stability | Y | Y | Y | Y | N | N | P⁶ |
| Model randomisation check | Y | Y | Y | Y | P⁷ | P⁷ | P⁶ |
| Attribution randomisation check | Y | Y | Y | Y | Y | Y | Y |
| Cross-method agreement | Y | Y | Y | P⁸ | Y | P⁸ | Y⁹ |
| Cross-model agreement | Y | Y | Y | Y | Y | Y | Y⁹ |
| Latency protocol | Y | Y | Y | Y | Y | Y | Y¹⁰ |
| Analyst interpretability | Y | Y | Y | Y | Y | Y | Y |
| Synthetic before/after | Y | Y | Y | Y | Y | Y | P¹¹ |
| Faithfulness under shift | Y | Y | Y | Y | Y | Y | Y |

1. Against the ensemble's own probability function (Draft 12, §9.1).
2. Word-level tokens for BiLSTM/CNN; token-level deletion = word-level deletion there.
3. Per component; ensemble-level stability is the stability of the *combination*, measured separately.
4. Only one verified seed exists (RoBERTa, BiLSTM seed 42; CNN UNVERIFIED).
5. sklearn models are deterministic given the data; seed stability is vacuous — report as N/A, not as "stable".
6. Applies per component; ensemble-level cross-seed stability needs multi-seed ensembles, which do not exist yet.
7. Randomising a linear model's coefficients is well-defined (shuffle the coefficient vector); the check is meaningful but its interpretation differs from the neural case — record the difference.
8. CNN and TF-IDF+SVC have only LIME, so cross-method agreement is degenerate (one method); report the degeneracy rather than a matrix.
9. Cross-method agreement for ensembles means agreement *between components'* explanations (Draft 12, §7.1).
10. Ensemble latency is the sum of component latencies; the caching rule (Draft 12, §9.4) applies.
11. Only if an ensemble is built on both the (a) and (b) models; otherwise per-component only.

## 17. Assumptions (explicit)

1. The frozen configuration (§3) is adopted before any new run; otherwise the protocol cannot deliver comparable numbers.
2. GPU quota and owner go-ahead are obtained by the execution track; this design authorises no compute.
3. The n=150 sample and the n=100 shift samples are drawn from the canonical splits; no email is used for both selection (Draft 11 §4.3) and confirmation unless the protocol explicitly says so.
4. Checkpoints are the verified ones; CNN results carry the UNVERIFIED flag.
5. The analyst study (§12) is a design only; no participants, materials, or sessions are arranged by this track.
6. The synthetic (b) model and the shift sets are produced by other tracks; this protocol consumes them, it does not build them.

## 18. What is UNVERIFIED

- **UNVERIFIED-D1.** transformers-interpret 0.10.0 internals (inherited from Draft 11).
- **UNVERIFIED-D2.** Whether any stored row used the Captum fallback (inherited).
- **UNVERIFIED-D3.** BiLSTM 1.87 s/email as a tuned-checkpoint measurement (inherited).
- **UNVERIFIED-D4.** CNN checkpoint provenance (inherited).
- **UNVERIFIED-D5.** Which stored rows predate the alpha-inversion correction / LIME softmax fix (inherited from Draft 10).
- **UNVERIFIED-D6.** Exact power calculation for n=150 (needs the raw per-email records; the §9.5 justification is a design calculation from published stds).
- **UNVERIFIED-D7.** The exact identity of the OOD/shift set behind RESULTS.md §11 (to be confirmed with the Track 9 owner before the §14 runs are specified).
- **UNVERIFIED-D8.** Whether special tokens can leak into top-k lists (assertion designed, not yet run).
- **UNVERIFIED-D9.** Whether raw token-level TI attributions were saved (needed for §6.3 without re-running).

## 19. Owner decisions needed

1. **D-D1. Approve the frozen protocol configuration (§3)** — in particular n=150, ks {1,3,5}, and the mandatory paired bootstrap CIs.
2. **D-D2. Approve the log-odds secondary metric (§4.4)** as a diagnostic, and confirm it stays secondary until the data support promoting it.
3. **D-D3. Set the stability bars (§5.2)** — the proposed 0.7 (case/whitespace) and 0.5 (synonym) Jaccard bars are proposals, not measurements.
4. **D-D4. Approve the model-randomisation check (§7)** — it creates a modified checkpoint that must be manifest-disciplined so it is never confused with a trained one.
5. **D-D5. Set a per-email explanation latency budget (§11)** or confirm latency is reported without a budget.
6. **D-D6. Approve or defer the analyst interpretability study (§12)** and its size (20 emails, 3–5 analysts).
7. **D-D7. Approve the synthetic before/after decision rule (§13)** — in particular the "harm" threshold (CI excludes zero negative *and* stability drop > 0.1).
8. **D-D8. Confirm the Track 9 shift sets (§14)** — exact OOD set identifier and whether synthetic modern phishing will exist in time for the shift runs.
