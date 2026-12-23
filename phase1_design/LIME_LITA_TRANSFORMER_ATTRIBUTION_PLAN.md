# Phase 1 Design — Draft 11: LIME / LITA / Transformer Attribution Plan

**Status:** DRAFT for owner review. Design only — no data generated, no training, no GPU use, no commits, no existing file modified.
**Repo:** `~/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`.
**Scope:** Brief sections F1–F4. Plans for LIME per model, LITA (with an alpha-ablation design that *can* establish an optimum), Transformer Attribution, and Integrated Gradients per model.
**Naming note:** This work is **Phase 1 design**. The repo contains a legacy directory named `phase2_configs/`; that name is legacy only.

## 0. Definitions (fixed — do not redefine)

**LITA** (from `src/phishing_xai/lita.py::combine_scores`, matching paper Eq. 2):

> `LITA = alpha * LIME_norm + (1 - alpha) * TI_norm`, where each method's word scores are first normalised to [-1, 1] and `alpha` is the LIME weight: `alpha = 0` is pure TI, `alpha = 1` is pure LIME, `alpha = 0.5` is the balanced hybrid.

Two normalisation variants exist: `magnitude_preserving` (current default; signed max-abs scaling, preserves zero/sign/ratios) and `minmax` (legacy; distorts magnitudes by forcing min to -1 and max to +1). This draft uses `magnitude_preserving` everywhere unless a legacy sensitivity is explicitly requested.

**Fidelity** in this draft means: the explanation's agreement with the *model's own* behaviour under intervention (comprehensiveness/sufficiency, Draft 13), not agreement with human judgement. Human interpretability is a separate evaluation (Draft 13, §8).

## 1. What was actually inspected

This plan builds on Draft 10's audit. The code facts it relies on (all verified by reading the files at HEAD `6a23709`):

- `explain.py::LimeExplainer` — `LimeTextExplainer`, seed 42, shared `split_words` regex, batched softmax `predict_proba` (batch 32), `explain(num_features=None → all words cap 500, num_samples=1000 default)`.
- `explain.py::TransformerExplainer` — transformers-interpret 0.10.0 primary, Captum `LayerIntegratedGradients` fallback (`n_steps=50`, `internal_batch_size=5`, L2-normalised, `[BOS]+[PAD]+[EOS]` baseline), position-table cap (`pos_rows - 2`), pre-truncation to `max_length` tokens before TI sees the text.
- `explain.py::aggregate_subword_attributions_to_words` — offset-mapping, **mean** over subwords, occurrences kept distinct.
- `lita.py` — `combine_scores`, `compute_lita_scores`, `build_hybrid_word_attributions` (LIME aligned by lowercase word string; missing word → 0.0).
- `baselines.py::lime_scores_for_text` (model-agnostic LIME, default 300 samples), `::tfidf_lr_coefficient_scores`, `::integrated_gradients_scores` (Captum IG for BiLSTM/CNN: `n_steps=50`, zero baseline, no L2 normalisation, cuDNN disabled), `::explain_word_scores` (per-scorer dispatch; `lime_only` returns a copy of LIME scores with `alpha_eff=1.0`).
- `scripts/run_faithfulness.py` (LIME 300, ks 1/3/5, `max_length=128`), `scripts/run_ablation.py` (LIME 200, alphas [0, 0.25, 0.5, 0.75, 1.0], k=3, n=49, means/stds only), `scripts/run_explain.py` (LIME 1000, `num_features=15`).
- `requirements-lock.txt` — `lime==0.2.0.1`, `transformers-interpret==0.10.0`, `captum==0.9.0`.
- `results/RESULTS.md` §§ 5.1–5.2 — benchmark and ablation numbers cited in §2 below.

## 2. Baseline state the plans start from

| Fact | Value | Source |
|---|---|---|
| Best faithfulness (comprehensiveness @5) | RoBERTa LIME 0.1115; RoBERTa LITA-magnitude 0.1055; BiLSTM LITA-magnitude 0.0950 | RESULTS.md §5.1 |
| Worst faithfulness | DistilBERT LITA-magnitude 0.0498; TI alone (RoBERTa) 0.0337 | RESULTS.md §5.1 |
| Alpha ablation (RoBERTa, k=3, n=49) | Comp peaks at alpha=0.75 (0.1424); sufficiency best at alpha=0.5 (0.0665) | RESULTS.md §5.2 |
| No universal optimum | Alpha 0.5 best on both metrics only for DistilBERT (both variants) and BiLSTM-minmax; DistilBERT paired 95% CIs include zero | RESULTS.md §5.2 |
| Ablation vs benchmark not comparable | Nested samples (49 ⊂ 97) but LIME 200 vs 300 samples | Draft 10, AUDIT-01 |
| Cross-model agreement (n=10) | RoBERTa–BiLSTM top-5 Jaccard 0.1004, Spearman -0.4974 | RESULTS.md §6 |
| Explanation latency (median) | RoBERTa LITA 30.87 s/email; DistilBERT 15.69 s/email; BiLSTM LITA-IG 1.87 s/email (UNVERIFIED as tuned-checkpoint measurement) | RESULTS.md §10 |
| Failures | 3/100 faithfulness emails (CUDA OOM), 1/50 ablation email | Task brief; Draft 10, AUDIT-10 |

## 3. F1 — LIME plan per model

### 3.1 Frozen configuration (applies to every model; owner decision D-B1)

The audit's central finding is that LIME has no frozen configuration: four sample counts and two `num_features` policies exist across scripts. No new LIME result is comparable with any old one until this is fixed. The plan therefore **freezes** the following before any new run, and records every value in each output record:

| Parameter | Frozen value | Rationale / note |
|---|---|---|
| Library | `lime==0.2.0.1` (pinned) | Already pinned in `requirements-lock.txt` |
| Splitter | Shared `split_words` regex (`explain.py`) | Guarantees LIME, TI-aggregation and faithfulness see identical word lists |
| `num_samples` | **1000** | Matches `run_explain.py`; the largest value already used, so convergence is most likely; cost is accepted (see §3.4) |
| `num_features` | **All words, cap 500** | Matches the faithfulness path; the `num_features=15` policy in `run_explain.py` is retired for benchmark use (kept only for single-email display, labelled as such) |
| `kernel_width` | **25 (library default) for the main run; grid [10, 25, 50, 100] as a sensitivity** | Default is unexamined (AUDIT-02); the grid tests H-A2 without changing the headline |
| Distance metric | Cosine (library default) | Not varied in Phase 1 |
| Seed | 42 for the headline; seeds {42, 1, 7} for the stability sub-study (Draft 13, §5) | Single-seed LIME has never had its variance measured |
| Target class | Predicted class | Matches all existing runs; misclassified emails are flagged, not dropped |
| Probabilities | Softmax (already fixed in `LimeExplainer.predict_proba`) | The pre-fix raw-logit behaviour must never be reintroduced |
| `max_length` | **128 tokens** for the faithfulness benchmark (existing protocol); **512 tokens** for the long-email sub-study | The 128-token window is a protocol choice, not a model limit; Draft 13 tests whether truncation changes the ranking |

### 3.2 Per-model LIME specification

| Model | How LIME is invoked | Tokenisation | Perturbation | Feature representation | Fidelity check |
|---|---|---|---|---|---|
| RoBERTa | `LimeExplainer(model, tokenizer)` | HF BPE tokeniser for the model; words via `split_words` on the truncated string | Word removal (LIME's internal sampling) | Word-level weights for predicted class | Comprehensiveness/sufficiency @ k=1,3,5 (Draft 13) + LIME self-consistency (§3.3) |
| DistilBERT | Same, via `DistilBertScorer` / `TransformerExplainer` path | WordPiece tokeniser; words via `split_words` | Same | Same | Same |
| BiLSTM | `lime_scores_for_text(scorer.predict_proba, …)` | `SimpleTokenizer` word-level; words via `split_words` | Same | Same | Same |
| CNN | Same as BiLSTM | Same | Same | Same | Same |
| TF-IDF+LR | `lime_scores_for_text` over the sklearn pipeline's `predict_proba` | TF-IDF word 1–2gram vectoriser for the model; words via `split_words` for the explanation | Same | Same; plus coefficient scores as a cross-check (§3.5) | Same |
| TF-IDF+SVC | `lime_scores_for_text` over the **calibrated** pipeline's `predict_proba` | TF-IDF char 3–5gram vectoriser for the model; words via `split_words` for the explanation | Same | Same | Same; note the representation mismatch (§3.5) |
| Dummy | — | — | — | — | **NOT VALID** (constant output; excluded from all LIME plans) |

### 3.3 LIME fidelity: self-consistency before faithfulness

Before LIME is used to judge any model, LIME must be shown to be stable on that model. For a fixed set of 30 test emails per model (stratified: 15 phishing / 15 safe, including 5 long emails > 300 tokens):

1. **Sample-count convergence.** Explain each email at `num_samples` ∈ {200, 300, 1000, 2000}. Report mean top-5 Jaccard between successive counts. Pre-registered bar: mean Jaccard(1000, 2000) ≥ 0.8, otherwise the frozen 1000 is insufficient and the headline count is raised.
2. **Seed stability.** Explain each email at seeds {42, 1, 7} with 1000 samples. Report mean top-5 Jaccard and Spearman across seeds. This is the first LIME variance measurement in the project.
3. **Kernel sensitivity.** Explain each email at `kernel_width` ∈ {10, 25, 50, 100}. Report whether the faithfulness ranking of methods changes with kernel width. If it does, the kernel is a confound and must be reported alongside every LIME number.
4. **Neighbourhood sanity.** Record, per email, the mean predicted probability over LIME's perturbed samples and the fraction of perturbations that flip the prediction. If perturbations almost never flip the prediction, the surrogate is fit on a near-constant neighbourhood and its weights are unreliable — report and investigate rather than publishing the weights.

### 3.4 Cost budget

LIME dominates explanation latency (RoBERTa LITA 30.87 s/email median at 1000 samples). Freezing at 1000 samples keeps the benchmark cost at the already-measured level; the convergence sub-study (§3.3) adds ~4× cost on 30 emails per model only. No new GPU quota is authorised by this design; the execution track must obtain a quota check and owner go-ahead before running.

### 3.5 Representation mismatches to record (not fix silently)

- **TF-IDF+SVC** is a *character* 3–5gram model explained at *word* level. A word-level LIME weight for SVC conflates many overlapping character ngrams. The plan records this mismatch in every SVC explanation record and adds a character-ngram LIME variant as a Phase 1 extension (perturb characters ngrams, not words) — design only here; implementation is a later decision.
- **TF-IDF+LR** has two explanations (LIME and coefficients) that answer different questions. The plan requires both to be reported side by side with their top-5 Jaccard, so the reader can see whether the local surrogate agrees with the global linear model.
- **Repeated words** (AUDIT-03): until the string-keyed alignment is replaced by a position-keyed alignment, every LITA record must carry `lime_alignment: "string-keyed (repeated words share one score)"` so the limitation is visible.

### 3.6 Hypotheses

- **H-B1.** LIME top-5 sets at 200 vs 1000 samples agree less on long emails (>300 tokens) than on short ones (Jaccard gap ≥ 0.2), which would explain part of the ablation/benchmark incomparability.
- **H-B2.** Kernel width changes LIME comprehensiveness monotonically on long emails (wider kernel → higher comprehensiveness), because the default width fits the surrogate on perturbations too far from the instance.
- **H-B3.** LIME seed variance is small (top-5 Jaccard ≥ 0.85 across seeds) at 1000 samples — i.e. LIME is stable once the sample count is frozen, and the historical instability was a sample-count artefact.

## 4. F2 — LITA plan (exact definition, alpha mechanism, ablation that can establish an optimum)

### 4.1 Definition (fixed)

LITA is exactly `alpha * LIME_norm + (1 - alpha) * TI_norm` with per-method normalisation to [-1, 1] before combination (`magnitude_preserving` variant), `alpha` the LIME weight, `alpha=0` pure TI, `alpha=1` pure LIME. No redefinition is permitted. The second method differs by model (Draft 10, §2.4): TI for RoBERTa/DistilBERT, Captum IG for BiLSTM ("LITA-IG"), TF-IDF×LR coefficients for TF-IDF+LR ("LITA-coefficients"). Those names are mandatory in every table.

### 4.2 What the old ablation could not establish (and why)

The 2026 ablation (n=49, k=3, LIME 200, means/stds only) could not establish an optimum because: (a) no selection criterion was pre-registered — comprehensiveness and sufficiency disagree (RoBERTa comp peaks at 0.75, sufficiency at 0.5); (b) no confidence intervals or paired tests were computed (DistilBERT's leads include zero); (c) it used a different LIME sample count from the benchmark, so its alphas are not the benchmark's alphas; (d) it evaluated one k only; (e) n=49 gives wide intervals on differences of ~0.01–0.03.

### 4.3 New ablation design (pre-registered)

**Pre-registered selection criterion (the missing piece).** Before any run, the owner approves ONE of:

- **Criterion C1 (recommended): combined faithfulness.** Select the `alpha` maximising `mean(comp@5 − suff@5)` on the *validation-split* sample (see below), with the tie-break "smallest `alpha` within the 95% CI of the best". Rationale: it rewards both identifying important words (comp) and identifying sufficient words (suff) in one number, and the tie-break prefers the TI-heavy explanation, which is cheaper to compute.
- **Criterion C2:** lexicographic — maximise `comp@5`, subject to `suff@5` within 0.02 of the best sufficiency. Rationale: prioritises the metric with the larger dynamic range.
- **Criterion C3:** per-model `alpha` (each model gets its own optimum) vs **C4:** one global `alpha` for all models. This is a separate decision from C1/C2: the old data already suggests per-model optima differ (RoBERTa 0.75 comp / 0.5 suff; DistilBERT 0.5; BiLSTM 0.5/0.25). The plan defaults to **per-model** `alpha` (C3) unless the owner explicitly wants a single global value for deployment simplicity.

The criterion is written into the run's metadata file *before* the run starts, and the run's conclusion is judged against it. Changing the criterion after seeing results is forbidden; if the data motivate a different criterion, that is a new pre-registration, not a revision.

**Design.**

| Element | Specification |
|---|---|
| Sample | **n=150 test emails**, stratified 75 phishing / 75 safe, drawn with seed 42 from `results/splits.json` test indices, **disjoint from the §3.3 sub-study where possible**; includes 25 long emails (>300 tokens). Larger than the old n=49 because the effects of interest are ~0.01–0.03 and the old intervals were too wide. |
| Split discipline | `alpha` is **selected on a validation sample** (n=100 validation emails, same protocol) and **confirmed on the test sample** (n=150). Selecting `alpha` on the same emails it is evaluated on is the selection bias the old ablation baked in. |
| LIME | Frozen configuration from §3.1 (1000 samples, all words, seed 42) — the same count as the benchmark, so ablation and benchmark are finally comparable. |
| Alphas | [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0] — finer grid than the old 0.25 steps, because the old peak (0.75) sits between grid points and the true peak location is unknown. |
| Variants | `magnitude_preserving` only for the headline; `minmax` as a legacy sensitivity on the validation sample only. |
| Metrics | Comprehensiveness and sufficiency at k ∈ {1, 3, 5} (not k=3 only); plus deletion/insertion AUC (Draft 13, §3) as a secondary check. |
| Statistics | Per-email paired differences vs alpha=0.5; **paired bootstrap 95% CIs** (10,000 resamples, seed 42) on every `alpha` vs 0.5 difference and on the selected-vs-runner-up difference; no claim of "best" unless the CI excludes zero. Report means, stds, CIs, and per-email win rates. |
| Models | RoBERTa, DistilBERT, BiLSTM (each with its own second method, named correctly). TF-IDF+LR included with "LITA-coefficients" label. CNN and TF-IDF+SVC excluded (no second method — see Draft 10, §2.4). |
| Failure handling | OOM/long-email failures are recorded with email id, length and label, and reported as a failure rate — not silently dropped (the old benchmark lost 3/100 without recording which). A CPU fallback run for failed emails is a separate owner decision (it changes the device, hence the numbers). |
| Outputs | Per-email records (JSONL) with `ti_engine`, `lime_samples`, `lime_alignment`, `alpha`, `variant`, `untrained_fallback`; summary with CIs; the pre-registered criterion and the selected `alpha` per model. |

### 4.4 Hypotheses

- **H-B4.** With the frozen LIME configuration and a finer grid, RoBERTa's comprehensiveness peak moves from 0.75 toward 0.5–0.625 (the old 0.75 peak was partly LIME noise at 200 samples).
- **H-B5.** No single `alpha` wins on both metrics for RoBERTa even at n=150 — the trade-off is structural (LIME favours comprehensiveness, TI favours sufficiency in the old data: LIME comp 0.1115/suff 0.1640 vs TI comp 0.0337/suff 0.2058), so the pre-registered criterion, not the data alone, decides the optimum.
- **H-B6.** Per-model `alpha` beats global `alpha` by a margin that survives the CI — i.e. the optimum genuinely differs by architecture, not by noise.

## 5. F3 — Transformer Attribution plan

### 5.1 What "Transformer Attribution" covers (and what it does not)

Three distinct families are often conflated under this name. The plan treats them separately and never merges their numbers:

| Family | Method | Status in repo | Plan |
|---|---|---|---|
| **Gradient-based (IG)** | Integrated Gradients via transformers-interpret / Captum | Implemented (§2.2, §2.3) | §6 (this draft) — the primary attribution family |
| **Attention-based** | Raw attention weights; attention rollout; attention × gradient | **Not implemented anywhere** | §5.2 — design only; validation required before any claim |
| **Layer-wise / relevance** | Layer-wise Relevance Propagation (LRP), DeepLIFT, Gradient×Input, attention-flow | Not implemented | §5.3 — feasibility assessment; no implementation in Phase 1 unless the owner approves a specific method |

### 5.2 Attention-based attribution — design with a validation gate

**The rule.** Raw attention weights must never be presented as explanations, and never be equated with faithfulness, without validation. This is a standing rule for this project, not a suggestion: attention in a fine-tuned classifier distributes weight for representational reasons (including to `[CLS]`/separator and punctuation tokens) that need not track decision relevance, and the repo has no attention-extraction code at all, so any attention number quoted now would be invented.

**Design (validation-gated, two stages).**

- **Stage 1 — extraction (mechanical).** Extract per-layer, per-head attention weights for the predicted class on the §4.3 sample (n=150), using the model's own forward pass with `output_attentions=True`. Aggregate per token by (a) last-layer mean over heads, (b) last-layer max over heads, (c) attention rollout (Abnar & Zuidema) across layers. Record all three; do not pick one post hoc. Cost: one forward pass per email — negligible next to LIME.
- **Stage 2 — validation (the gate).** Score each aggregation with the *same* faithfulness protocol as IG (comprehensiveness/sufficiency @ k=1,3,5, Draft 13) on the same emails. **Gate:** an attention aggregation is admitted as an explanation method only if its comprehensiveness @5 beats the random baseline's 95% CI *and* is within 0.05 of the IG comprehensiveness @5 on the same sample. If no aggregation passes, attention is reported as "measured, not admitted" and excluded from all analyst-facing output. This gate is pre-registered before Stage 1 runs.
- **Cross-architecture consistency.** Compute attention-faithfulness for RoBERTa and DistilBERT on the *same* 150 emails and report the per-email correlation of their top-5 sets. Hypothesis H-B8 below predicts low agreement; a high agreement would be evidence that attention tracks a shared, architecture-independent signal.

**What attention is NOT used for in Phase 1.** Explaining BiLSTM/CNN (no attention mechanism in the implemented architectures — BiLSTM has max+mean pooling, no attention layer), explaining TF-IDF models, or any ensemble explanation (Draft 12). Adding an attention layer to BiLSTM would change the model and is out of scope.

### 5.3 Layer-wise methods — feasibility assessment (no implementation in Phase 1)

| Method | Feasibility for RoBERTa/DistilBERT | Phase 1 decision |
|---|---|---|
| Gradient×Input | Trivially available (gradient of output w.r.t. embeddings × embeddings); Captum `InputXGradient` | **Candidate for a secondary comparison** in the §6 IG runs: cheap, same code path as IG with `n_steps=1`. Requires owner approval; if approved, it is reported as its own method, never merged with IG. |
| DeepLIFT / LRP | Captum supports DeepLIFT for some architectures; LRP for transformers needs a dedicated implementation (e.g. `transformers-interpret` does not ship it; LRP-for-BERT implementations exist but are not pinned or audited here) | **Not in Phase 1.** Feasibility (library availability, baseline/reference choice, cost) is recorded as an open question for the owner; no implementation is designed here. |
| Attention rollout / attention flow | Implementable from `output_attentions` in ~50 lines | Covered by §5.2 Stage 1(c). |
| Token relevance via layer-wise IG | IG attributed at an intermediate layer (e.g. last hidden state) rather than the embedding layer | **Design note only.** Captum `LayerIntegratedGradients` can target any layer; the plan notes it as a possible follow-up if embedding-layer IG proves unfaithful, but layer choice would need its own pre-registered comparison. Not run in Phase 1. |

### 5.4 Token relevance: rules for every attribution family

1. **Subword → word aggregation is a design choice, not a default.** Mean-aggregation is current; sum- and max-aggregation are computed as sensitivities on the stored token attributions (no new model runs) and compared on comprehensiveness. The aggregation that maximises comprehensiveness @5 on the validation sample is adopted, and the choice is recorded.
2. **Special tokens are excluded from top-k and from faithfulness.** `[CLS]`/`[SEP]`/`<s>`/`</s>`/padding tokens must never appear in a top-k list or be deletable in a faithfulness perturbation. (Current code skips zero-offset tokens in aggregation; whether special tokens can leak into `select_top_k_indices` via a high score is UNVERIFIED — Draft 13 adds an assertion.)
3. **Sign is preserved and reported.** Negative attributions (evidence *against* the predicted class) are first-class: top-k selection uses the signed score (current code does), and analyst output shows the top-5 positive and top-3 negative words separately. A method that only reports magnitudes hides counter-evidence.
4. **Truncation is part of the method.** Every attribution record states the token window (128 vs 512) and the number of words actually explained. An explanation of a truncated email is an explanation of the truncated email, not of the original.

### 5.5 Hypotheses

- **H-B7.** Raw last-layer attention fails the §5.2 gate (comprehensiveness @5 not beating random's CI, or >0.05 below IG) — i.e. attention is not a faithful explanation for this fine-tuned classifier, and the gate correctly excludes it.
- **H-B8.** Cross-architecture top-5 agreement for attention (RoBERTa vs DistilBERT) is low (Jaccard < 0.2), consistent with the already-measured RoBERTa–BiLSTM LITA Jaccard of 0.1004 — different architectures attend to different evidence.
- **H-B9.** Gradient×Input agrees with IG more closely (top-5 Jaccard > 0.6) than attention agrees with either, because both are gradient methods on the same model.

## 6. F4 — Integrated Gradients plan per model

### 6.1 IG validity by model (explicit)

| Model | IG valid? | Implementation | Baseline | Steps | Aggregation | Notes |
|---|---|---|---|---|---|---|
| RoBERTa | **Yes** | transformers-interpret primary; Captum LIG fallback (`explain.py`) | TI internal (UNVERIFIED); fallback `[BOS]+[PAD]+[EOS]` | TI internal (UNVERIFIED); fallback 50 | Sum over embedding dims; L2-normalised (fallback only); mean over subwords → words | Pre-registration must pin TI internals first (§6.2) |
| DistilBERT | **Yes** | Same path (`TransformerExplainer` handles `distilbert.embeddings`) | Same | Same | Same | Same caveats as RoBERTa |
| BiLSTM | **Yes** | Captum LIG (`baselines.py::integrated_gradients_scores`) | All-zero (`<pad>`) ids | 50, `internal_batch_size=5` | Sum over embedding dims; **no** L2 normalisation; word-level (1 token = 1 word) | Baseline neutrality UNVERIFIED; convergence delta discarded |
| CNN | **Yes** | Same `baselines.py` function (model.embedding) | All-zero ids | 50 | Same as BiLSTM | Never benchmarked for faithfulness (CNN is `lime_only` in `explain_word_scores`); IG exists but is unused for CNN explanations |
| TF-IDF+LR | **No — NOT VALID** | — | — | — | — | Linear model on sparse TF-IDF features; no embedding layer, no gradient. Use coefficient scores (§2.5 of Draft 10) or LIME. |
| TF-IDF+SVC | **No — NOT VALID** | — | — | — | — | Same as LR; additionally the calibrated wrapper is not differentiable end-to-end. |
| Dummy | **No — NOT VALID** | — | — | — | — | Constant output; gradient is zero everywhere. |

### 6.2 Pre-registration requirements (before any new IG run)

1. **Pin TI internals.** Read the installed `transformers-interpret==0.10.0` source and record: `n_steps`, baseline construction, normalisation, and whether it attributes the embedding layer or the input ids. If TI's defaults cannot be pinned, the primary path is re-implemented as an explicit Captum call with recorded parameters and TI is dropped as the primary. This closes UNVERIFIED-01.
2. **One baseline per implementation, recorded.** The fallback's `[BOS]+[PAD]+[EOS]` baseline and the BiLSTM zero baseline are different references; each IG record must state its baseline. A baseline-sensitivity sub-study (zero vs `[BOS]+[PAD]+[EOS]` vs all-`[MASK]`/`<unk>` for BiLSTM) is designed in §6.4.
3. **Convergence delta recorded.** Both Captum call sites already request `return_convergence_delta=True` and discard it. The plan requires the delta to be stored per email and summarised (mean, max, fraction with |delta| > 0.05). Any email with |delta| > 0.05 is flagged; if more than 5% of emails exceed it, `n_steps` is raised from 50 to 100 and the run repeated on the flagged emails.
4. **Engine recorded.** Every record carries `ti_engine ∈ {transformers-interpret, captum-fallback}` (closes AUDIT-07).

### 6.3 Integration steps, embedding attribution, aggregation

| Element | RoBERTa / DistilBERT | BiLSTM / CNN |
|---|---|---|
| Steps | TI internal (to be pinned); fallback 50 | 50 |
| Step-count sensitivity | Re-run 30 emails at n_steps ∈ {20, 50, 100, 200} (fallback path only, so the parameter is actually controlled); report top-5 Jaccard vs 50 and convergence delta vs steps | Same 30-email sub-study on the `baselines.py` path |
| Embedding attribution | Attribute `word_embeddings` layer; sum over embedding dims | Attribute `model.embedding`; sum over embedding dims |
| Aggregation to words | Offset-mapping, mean over subwords (current); sum/max as sensitivities (§5.4.1) | Identity (word-level tokens); truncation to `tokenizer.max_len` (256) recorded |
| Stability | Same 30 emails at IG seeds — IG is deterministic given the model, so "stability" here means stability across `n_steps` and baseline, not across random seeds (Draft 13, §5) | Same |
| Target | Softmax probability of predicted class (both paths already do this) | Same |

### 6.4 Baseline-selection sub-study (BiLSTM/CNN and the Captum fallback)

Baselines to compare on the same 30 emails per model: (a) all-zero/`<pad>` (current for BiLSTM); (b) `[BOS]+[PAD]+[EOS]` (current for the transformer fallback); (c) all-`<unk>` (BiLSTM) / all-`[MASK]` (transformers — if the tokeniser supports it). For each baseline report: baseline prediction P(phishing) (a neutral baseline should be near the class prior, ~0.38 on this dataset — UNVERIFIED, to be computed), mean |convergence delta|, and comprehensiveness @5. The baseline with the smallest mean |delta| and the highest comprehensiveness is adopted; if they disagree, the choice is escalated to the owner with both numbers shown.

### 6.5 Hypotheses

- **H-B10.** IG convergence at 50 steps is adequate for short emails but not for 512-token emails (|delta| grows with length); the step-count sensitivity will show a length threshold above which 100 steps are needed.
- **H-B11.** The zero baseline is *not* neutral for BiLSTM (baseline prediction far from the class prior), and switching to `[BOS]+[PAD]+[EOS]`-style baselines changes top-5 words materially (Jaccard < 0.7) — i.e. BiLSTM's published LITA-IG numbers are baseline-sensitive.
- **H-B12.** After pinning TI internals, the primary and fallback engines agree closely on the same emails (top-5 Jaccard > 0.8); if they do not, the fallback's L2 normalisation (not its baseline) is the cause, and normalisation must be harmonised before any fallback row is pooled with primary rows.

## 7. XAI compatibility matrix (plan view)

Same verdicts as Draft 10, §4, with the plan's additions marked **(P)**. **C** = COMPATIBLE · **CW** = COMPATIBLE WITH CAVEATS · **NV** = NOT VALID · **NI** = NOT IMPLEMENTED.

| Method | RoBERTa | DistilBERT | BiLSTM | CNN | TF-IDF+LR | TF-IDF+SVC | Ensembles |
|---|---|---|---|---|---|---|---|
| LIME (frozen §3.1) | CW | CW | CW | CW | CW | CW¹ | NI |
| LITA-magnitude (Eq. 2) | C | C | CW² | NV³ | CW⁴ | NV³ | NI |
| IG (transformers-interpret) | C | C | NV | NV | NV | NV | NI |
| IG (Captum, `explain.py` fallback) | CW⁵ | CW⁵ | NV | NV | NV | NV | NI |
| IG (Captum, `baselines.py`) | NI | NI | CW⁶ | CW⁶ | NV | NV | NI |
| Gradient×Input (P) | CW⁷ | CW⁷ | CW⁷ | CW⁷ | NV | NV | NI |
| Attention, raw (P) | Gate⁸ | Gate⁸ | NV⁹ | NV⁹ | — | — | NI |
| Attention rollout (P) | Gate⁸ | Gate⁸ | NV⁹ | NV⁹ | — | — | NI |
| TF-IDF+LR coefficients | NV | NV | NV | NV | CW | NV¹⁰ | NI |
| LRP / DeepLIFT | NI¹¹ | NI¹¹ | NI¹¹ | NI¹¹ | NV | NV | NI |

1. Word-level LIME on a char-ngram model — representation mismatch; char-ngram LIME variant is a Phase 1 extension.
2. "LITA-IG": different IG implementation (zero baseline, no normalisation).
3. No second method; `lime_only` in code — must not be labelled LITA.
4. "LITA-coefficients": second method is a global linear explanation.
5. Different baseline/normalisation from primary; engine must be recorded per email.
6. Zero baseline untested; convergence delta discarded (both fixed by §6.2).
7. Candidate secondary comparison only, owner approval required; reported as its own method.
8. Admitted only if it passes the §5.2 validation gate; otherwise "measured, not admitted".
9. No attention mechanism in the implemented architectures.
10. Not implemented (calibrated wrapper hides coefficients); `LinearSVC.coef_` exists in principle.
11. Feasibility not established in Phase 1; no implementation designed here.

## 8. Assumptions (explicit)

1. The frozen LIME configuration (§3.1) is adopted before any new run; otherwise the ablation in §4.3 is not comparable with the benchmark and the design fails on its own terms.
2. GPU quota and owner go-ahead are obtained by the execution track before any run in this plan; this design authorises no compute.
3. The validation sample for `alpha` selection (n=100) and the test sample (n=150) are drawn from the canonical splits in `results/splits.json`; no email is used for both selection and confirmation.
4. Checkpoints used are the verified ones (RoBERTa seed 42, DistilBERT seeds 42/1/7, BiLSTM seed 42 verified 2026-12-04); any run on an unverified checkpoint (CNN) is labelled UNVERIFIED in its outputs.
5. `untrained_fallback` runs are pipeline smoke tests only and are never pooled with trained-checkpoint results.

## 9. What is UNVERIFIED

- **UNVERIFIED-B1.** transformers-interpret 0.10.0 internal IG steps/baseline/normalisation (§6.2.1 must close this).
- **UNVERIFIED-B2.** Whether any stored row used the Captum fallback (no engine field).
- **UNVERIFIED-B3.** Whether raw token-level TI attributions were saved (needed for the aggregation sensitivity, §5.4.1, without re-running).
- **UNVERIFIED-B4.** BiLSTM 1.87 s/email as a tuned-checkpoint measurement (inherited from Draft 10).
- **UNVERIFIED-B5.** CNN checkpoint provenance (inherited).
- **UNVERIFIED-B6.** Whether special tokens can leak into top-k lists (Draft 13 adds an assertion; not yet verified in code).
- **UNVERIFIED-B7.** The class prior / expected neutral-baseline prediction (~0.38) used in §6.4 — to be computed from the splits, not assumed.
- **UNVERIFIED-B8.** Whether the stored TF-IDF+SVC artefact retains the uncalibrated estimator (needed for a coefficient method and for the char-ngram LIME variant).

## 10. Owner decisions needed

1. **D-B1. Freeze the LIME configuration (§3.1).** Approve `num_samples=1000`, all-words/cap-500, kernel grid as sensitivity. Without this, nothing else in this draft is executable as a comparable benchmark.
2. **D-B2. Choose the alpha selection criterion (§4.3).** C1 (recommended, combined faithfulness with TI-favouring tie-break) or C2 (lexicographic), and C3 (per-model alpha, recommended) vs C4 (one global alpha).
3. **D-B3. Approve the ablation sample sizes (n=100 validation + n=150 test) and the finer alpha grid.** The cost is ~250 emails × 9 alphas of faithfulness evaluation per model; the execution track must confirm GPU quota.
4. **D-B4. Approve or reject Gradient×Input as a secondary comparison (§5.3).** Cheap, but it adds a method to every table.
5. **D-B5. Approve the attention validation gate (§5.2).** In particular the admission bar (beats random's CI *and* within 0.05 of IG @5) — or set a different bar before Stage 1 runs.
6. **D-B6. Decide the LRP/DeepLIFT question (§5.3).** Defer (recommended) or commission a feasibility note.
7. **D-B7. Decide whether the char-ngram LIME variant for TF-IDF+SVC (§3.5) is in scope for Phase 1** or deferred.
