# Phase 1 Design — Draft 10: XAI Methods Audit

**Status:** DRAFT for owner review. Design only — no data generated, no training, no GPU use, no commits, no existing file modified.
**Repo:** `~/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`.
**Scope:** Brief section F (intro). Audit of every existing explainability implementation in the repo: what it is, where it lives, which models it runs on, known limitations and bugs, and validity verdicts.
**Naming note:** This work is **Phase 1 design**. The repo contains a legacy directory named `phase2_configs/`; that name is legacy only and is not used for this work except when a path must be cited.

## 1. What was actually inspected

| File | What was read | Line-level findings |
|---|---|---|
| `src/phishing_xai/lita.py` (196 lines) | Whole file | `normalize_minmax` (min–max to [-1, 1]); `normalize_magnitude_preserving` (signed max-abs scaling); `combine_scores` = `alpha*LIME_norm + (1-alpha)*TI_norm`; `compute_lita_scores`; `build_hybrid_word_attributions` (LIME aligned to TI by lowercase cleaned word; missing LIME word → 0.0; TI word order and repeated occurrences preserved) |
| `src/phishing_xai/explain.py` (~430 lines) | Whole file | `LimeExplainer` (batched softmax `predict_proba`; `LimeTextExplainer`, seed 42, shared `split_words` regex); `TransformerExplainer` (transformers-interpret primary, Captum `LayerIntegratedGradients` fallback, position-embedding cap, pre-truncation to `max_length`); `aggregate_subword_attributions_to_words` (offset-mapping, mean over subwords, occurrences kept distinct); `draw_lita_boxes_on_image` (OCR box matching) |
| `src/phishing_xai/faithfulness.py` (~150 lines) | Whole file | `predict_probability` (default `max_length=128`); `select_top_k_indices` (deterministic tie-break by index); `perturb_text_drop_indices` / `perturb_text_keep_indices` (re-join with single spaces); `compute_instance_faithfulness`; `evaluate_faithfulness_single_method` (ks 1, 3, 5); `evaluate_random_baseline` (5 seeds, base 42) |
| `src/phishing_xai/baselines.py` | `evaluate_faithfulness_with_proba_fn` (~2107), `tfidf_lr_coefficient_scores` (~2145), `lime_scores_for_text` (~2163), `integrated_gradients_scores` (~2203), `evaluate_explainability` (~2260), `_explain_method_name` / `explain_word_scores` (~2874–3000), `load_scorer` (~2726, signature only) | Model-agnostic faithfulness over any `predict_proba`; TF-IDF+LR coefficient scores; model-agnostic LIME; Captum IG for BiLSTM/CNN (zero baseline, cuDNN disabled, no L2 normalisation); per-scorer second-method dispatch |
| `scripts/run_faithfulness.py` | Whole file | Defaults: `sample_size=100`, `max_length=128`, `num_samples_lime=300`, ks [1,3,5]; RoBERTa path vs scorer path; `alpha_eff` 0.5 or 1.0 (`lime_only`); resume on by default; global top-20 words per class; `untrained_fallback` recorded per record |
| `scripts/run_ablation.py` | Whole file | Alphas [0.0, 0.25, 0.5, 0.75, 1.0], both variants, `k=3` only, `sample_size=50`, LIME 200 samples; means/stds only, no confidence intervals, no selection criterion |
| `scripts/run_explain.py` | Whole file | `--lime_samples` default 1000 (debug 30); RoBERTa path uses `num_features=15` (top-15 LIME only); baseline path uses `explain_word_scores`; `--alpha` default 0.5, variant `magnitude_preserving` |
| `scripts/run_multimodal_faithfulness.py` | First ~80 lines + docstring | 6 `.eml` samples, k=5, LIME 200, winning part by P(phishing), reuses `faithfulness.py` unmodified; `untrained_fallback` carried |
| `src/phishing_xai/checkpoint.py` | Whole file | `require_checkpoint` fail-fast; kinds `roberta` / `distilbert` only; `allow_untrained` path records `untrained_fallback=true` |
| `src/phishing_xai/data.py` | `truncate_text_to_model_window` (~71–105) | Character-boundary truncation to the token window; shared by LIME/TI/faithfulness so all methods see the same string |
| `src/phishing_xai/multimodal.py` | `fuse_email` (~424–484) | Weighted vs max fusion, per-part scores, `contributions`, `most_contributing_modality`, corroboration gate — the repo's only fusion precedent |
| `results/RESULTS.md` | §§ 5.1, 5.2, 6, 8, 10, 11 | Faithfulness numbers, alpha ablation numbers, latency, cross-model agreement, OOD |
| `requirements-lock.txt` | XAI pins | `lime==0.2.0.1`, `transformers-interpret==0.10.0` (its `ipython` pin deliberately excluded), `captum==0.9.0` |
| `results/paper_audit/alpha_ablation_audit.md` | Cited by RESULTS.md §5.2 | Paired 95% CIs for DistilBERT include zero (cited, not re-read in full) |

No ensemble code exists anywhere in the repo: `grep -rln "ensemble" src/ scripts/` returns nothing. Every ensemble verdict in §5 is therefore a design verdict, not an audit of existing code.

## 2. Method inventory

### 2.1 LIME (`lime==0.2.0.1`, `LimeTextExplainer`)

**What it is.** Local surrogate: perturb the email by randomly removing words, fit a weighted linear model in the neighbourhood, report per-word weights for the predicted class.

**Where it lives.** `explain.py::LimeExplainer` (transformer path, batched, softmax probabilities); `baselines.py::lime_scores_for_text` (model-agnostic path over any `predict_proba`).

**Configuration actually in code.**

| Setting | Transformer path (`explain.py`) | Model-agnostic path (`baselines.py`) |
|---|---|---|
| Splitter | `split_words` regex: URLs, contractions, words, numbers, punctuation kept as separate tokens | Same shared `split_words` |
| Kernel / distance | Library defaults (`kernel_width=25`, cosine distance) — never tuned, never reported | Same defaults |
| `num_samples` | 1000 (`run_explain.py`), 300 (`run_faithfulness.py`), 200 (`run_ablation.py`), 100 (`explain_word_scores` default) — **four different values across scripts** | Same call chain |
| `num_features` | `None` → all words, cap 500 (`run_faithfulness.py`, `run_ablation.py`); 15 (`run_explain.py`) | `None` → all words, cap 500 |
| Seed | 42 (fixed) | 42 (fixed) |
| Target | Predicted class (`labels=[pred_class]`) | Predicted class |
| Probabilities | Softmax (a documented fix: raw logits were previously passed to LIME) | Caller-supplied `predict_proba` (rows re-normalised in `BaselineModel`) |

**Models it runs on.** All of them (RoBERTa, DistilBERT, BiLSTM, CNN, TF-IDF+LR, TF-IDF+SVC, dummy) — it needs only `predict_proba`.

**Known limitations / bugs.**

1. **Sample-count inconsistency (AUDIT-01).** The same email explained with 200 vs 300 vs 1000 LIME samples is a different explanation. The faithfulness benchmark (300) and the alpha ablation (200) are therefore **not directly comparable**, even though their samples are nested. No LIME convergence check (e.g. stability of top-k across sample counts) has ever been run.
2. **Kernel never tuned (AUDIT-02).** `kernel_width=25` is a library default chosen for short texts; phishing emails are long (up to 512 tokens). Whether the local neighbourhood is meaningful at this width is UNVERIFIED.
3. **Word-alignment collapse (AUDIT-03).** In `lita.py::build_hybrid_word_attributions` and in `run_faithfulness.py`, LIME scores are aligned to TI words through a dict keyed by lowercase word string. Every occurrence of a repeated word receives the **same** LIME score, while TI keeps occurrences distinct. On emails where a phishing keyword repeats, this inflates/deflates the hybrid for all but one occurrence. (RESULTS.md §6 notes the same collapse depresses the RoBERTa–BiLSTM Jaccard slightly.)
4. **Missing-word zero-fill (AUDIT-04).** A word absent from LIME's returned list gets score 0.0. With `num_features=15` in `run_explain.py`, every word outside the top 15 is silently zeroed, so the LITA record in `explanations.json` is TI-dominated for 15+ words while the faithfulness record (all words) is not. The two scripts produce structurally different LITA scores for the same email.
5. **Explains the predicted class, including when wrong (AUDIT-05).** For a misclassified email, LIME/TI/LITA explain why the model chose the wrong label. That is the correct object for faithfulness, but any analyst-facing display must label it as such; no display code does.
6. **Perturbation distribution shift (AUDIT-06).** LIME's perturbed texts (random word subsets joined with spaces) are off-distribution for a model trained on fluent email. This is inherent to LIME, not a code bug, but it bounds how literally the weights can be read.
7. **Cost.** LIME dominates explanation latency (RoBERTa LITA 30.87 s/email median; see §4).

**Validity verdict: COMPATIBLE WITH CAVEATS for every model except the dummy.** For the dummy classifier (constant output) LIME fits a surrogate to a constant function: **NOT VALID**.

### 2.2 Transformers-Interpret / Integrated Gradients (`transformers-interpret==0.10.0`, Captum `0.9.0`)

**What it is.** Gradient-based token attribution: Integrated Gradients of the target-class probability with respect to the input embeddings, computed by `SequenceClassificationExplainer` (transformers-interpret), with a hand-written Captum `LayerIntegratedGradients` fallback.

**Where it lives.** `explain.py::TransformerExplainer.explain_raw` and `._explain_with_captum`; token→word aggregation in `aggregate_subword_attributions_to_words`.

**Configuration actually in code.**

| Setting | Primary (transformers-interpret) | Fallback (Captum, `explain.py`) |
|---|---|---|
| Engine | `SequenceClassificationExplainer(model, tokenizer)` | `LayerIntegratedGradients(forward_fn, word_embeddings)` |
| Target | Target class (predicted class, or explicit) | Same |
| Output | Softmax target probability (TI default) | Softmax target probability |
| Steps | Library internal (UNVERIFIED — not set in repo code; see §6) | `n_steps=50`, `internal_batch_size=5` |
| Baseline | Library internal (UNVERIFIED — not set in repo code) | `[BOS] + [PAD]*(N-2) + [EOS]` token ids |
| Normalisation | Library internal | L2-normalised token vector (`token_attrs / norm`) |
| Truncation | Caller truncates text to `max_length` tokens **before** calling TI (TI tokenizes internally with no truncation) | Same pre-truncation, plus `_clean_text` (spaces around punctuation) |
| Position-table cap | `max_length = min(max_length, pos_rows - 2)` — RoBERTa 514 rows → 512 | Same |

**Why the pre-truncation exists (verified in comments).** An untruncated >512-token email makes RoBERTa position ids exceed the 514-row table and raises a CUDA scatter-gather index-out-of-bounds assert (Stage C, 2026-11-19: email_27, 896 words / 1029 tokens; email_30, 1290 tokens). The fix is in `explain_raw`, not downstream.

**Known limitations / bugs.**

1. **Silent engine switch (AUDIT-07).** If transformers-interpret raises, `explain_raw` logs a warning and falls back to Captum. The two engines differ in baseline and normalisation, yet **no output field records which engine actually ran**. It is UNVERIFIED whether any benchmark row used the Captum fallback. Any future run must record `ti_engine ∈ {transformers-interpret, captum-fallback}` per email.
2. **TI internals UNVERIFIED (AUDIT-08).** Number of integration steps, baseline, and normalisation inside transformers-interpret 0.10.0 are not set or asserted anywhere in the repo. The audit treats TI as a black box with library defaults; Draft 11 requires pinning these down before any new benchmark.
3. **Subword aggregation is a mean (AUDIT-09).** `aggregate_subword_attributions_to_words` averages subword scores per word via offset mapping. Mean-aggregation dilutes a single strongly-attributed subword inside a long word (e.g. a suspicious domain split into many pieces). Sum-aggregation was never compared. The choice is unexamined, not wrong.
4. **OOM failure mode (AUDIT-10).** TI OOM'd on a 512-token email on a T4 (14.56 GiB); the fallback then also OOMs unless CUDA cache is freed first (`_free_cuda`). 3/100 faithfulness emails and 1/50 ablation emails failed this way. Long emails are therefore **systematically under-represented** in the benchmark (the failures are the longest emails, not random ones).
5. **Captum fallback `_clean_text` changes the input (AUDIT-11).** The fallback inserts spaces around `.,!?()` before tokenizing, so the fallback explains a differently-tokenized string than the primary path. Token counts and offsets can differ between engines for the same email.

**Validity verdict: COMPATIBLE for RoBERTa and DistilBERT** (both are HF `PreTrainedModel`s with `word_embeddings`; `TransformerExplainer` explicitly handles `roberta` / `distilbert` / `bert` embedding layers). **NOT VALID for BiLSTM, CNN, TF-IDF+LR, TF-IDF+SVC, dummy** — transformers-interpret requires a HF model/tokenizer pair; the torch baselines use a word-level `SimpleTokenizer` and are served by the separate Captum implementation in `baselines.py` instead (§2.3).

### 2.3 Captum Integrated Gradients for torch baselines (`baselines.py::integrated_gradients_scores`)

**What it is.** A second, independent IG implementation for the from-scratch BiLSTM/CNN classifiers: `LayerIntegratedGradients` on `model.embedding`, word-level tokens (one token = one word via `SimpleTokenizer`).

**Configuration actually in code.** `n_steps=50`, `internal_batch_size=5`, baseline = all-zero token ids (`torch.zeros_like(input_ids)`, i.e. `<pad>` ids), forward = softmax target-class probability, model in eval mode, **cuDNN disabled for the attribution call only** (cuDNN RNN backward requires training mode; disabling it switches the LSTM to the native implementation). Token scores = sum over embedding dims; **no L2 normalisation**.

**Known limitations / bugs.**

1. **Two IG implementations disagree by construction (AUDIT-12).** This implementation uses a zero baseline and no normalisation; the `explain.py` Captum fallback uses a `[BOS]+[PAD]+[EOS]` baseline and L2 normalisation; transformers-interpret uses its own internal defaults. Three IG flavours exist in one repo with no cross-check that they agree. They must never be compared as if they were one method.
2. **Zero baseline is the padding token (AUDIT-13).** Baseline = all `<pad>` ids. Whether "all padding" is a neutral reference for a BiLSTM trained with `padding_idx=0` is UNVERIFIED; the embedding of `<pad>` is frozen at its random initialisation (it receives no gradient through the padded positions only if the mask excludes them — the forward masks by `input_ids != 0`, but the IG interpolation passes through the embedding layer directly). The baseline's neutrality has never been tested (e.g. by checking that the baseline prediction is near chance and that convergence delta is small).
3. **Convergence delta computed but discarded (AUDIT-14).** `return_convergence_delta=True` is set in both Captum call sites, but the returned delta is ignored (`attributions, _ = ...`). No run has ever checked IG convergence. Draft 11 makes the delta a recorded field.
4. **cuDNN toggle is call-scoped but global (AUDIT-15).** `torch.backends.cudnn.flags(enabled=False)` is a process-global flag restored on context exit; correct as written, but any concurrent attribution call in the same process would silently share the flag. No concurrent use exists today; the constraint must be recorded if attribution is ever parallelised.

**Validity verdict: COMPATIBLE WITH CAVEATS for BiLSTM and CNN** (differentiable torch models with an embedding layer; the caveats are the untested baseline and the discarded convergence delta). **NOT VALID for TF-IDF+LR / TF-IDF+SVC** (no embedding layer, not differentiable) **and not implemented for RoBERTa/DistilBERT** (those use §2.2; this function assumes a word-level `SimpleTokenizer` and the docstring states it does not support DistilBERT).

### 2.4 LITA — the hybrid (`src/phishing_xai/lita.py`)

**What it is.** LITA combines LIME and TI attributions at word level. Exact definition (quoted from `lita.py::combine_scores`, which states it matches paper Eq. 2):

> `combine_scores = alpha * LIME_norm + (1 - alpha) * TI_norm`, where `alpha` is the LIME weight: `alpha = 0` is pure TI, `alpha = 1` is pure LIME, `alpha = 0.5` is the balanced hybrid.

Each method's scores are normalised to [-1, 1] **before** combination, so `alpha` weights normalised scales, not raw scales.

**Variants.**

| Variant | Normalisation | Status |
|---|---|---|
| `magnitude_preserving` (default) | Signed max-abs scaling `x / max(|x|)`; zero stays 0, signs preserved, relative ratios preserved | Current |
| `minmax` (legacy) | Min–max to [-1, 1] | Legacy; **distorts magnitudes by forcing min to -1 and max to +1 regardless of raw scale** (documented in the module docstring) |

**History (from the docstring).** The combination was previously implemented inverted (`(1-alpha)*LIME + alpha*TI`); corrected per `decision.md` Section A (A1). Any result computed before that correction has `alpha` meaning the opposite of what its label says. The audit did not re-verify which stored results predate the fix — see §6, UNVERIFIED-06.

**Where it lives.** `lita.py::compute_lita_scores` (pure combination), `lita.py::build_hybrid_word_attributions` (alignment + combination for display), called from `run_faithfulness.py`, `run_ablation.py`, `run_explain.py`, `run_multimodal_faithfulness.py`, and via `baselines.py::explain_word_scores`.

**What "LITA" means per model (this is not one method).**

| Model | Second method in the hybrid | What the code actually computes |
|---|---|---|
| RoBERTa | Transformers-Interpret IG | LITA as defined in the paper |
| DistilBERT | Transformers-Interpret IG | LITA as defined in the paper |
| BiLSTM | Captum IG (`baselines.py`) | "LITA-IG": same combination formula, different IG implementation (zero baseline, no normalisation) — **not the same second method as RoBERTa's** |
| TF-IDF+LR | TF-IDF × LR coefficient (`tfidf_lr_coefficient_scores`) | "LITA-coefficients": a hybrid of LIME with a **global** linear coefficient vector, not a local gradient attribution. Same formula, different semantics |
| TF-IDF+SVC, CNN, dummy | None (`lime_only`) | `second_scores` is a **copy of the LIME scores** and `alpha_eff` is forced to 1.0, so the "LITA" score is pure LIME. The code is honest about this (`ti_available=False`, `alpha_effective=1.0`), but any downstream table that labels these rows "LITA" without the `lime_only` qualifier is mislabelled |

**Known limitations / bugs.**

1. **Normalisation before combination hides scale (AUDIT-16).** Each method is normalised to [-1, 1] independently, so a method whose raw attributions are all near zero still contributes at full scale. `alpha = 0.5` is therefore not "equal influence" in any raw-score sense. This is by design in the paper's Eq. 2, but it means `alpha` cannot be interpreted as a reliability weight.
2. **The `minmax` variant is kept as a live option (AUDIT-17).** Both variants are evaluated in every benchmark run. The minmax variant's distortion is documented, but its numbers still appear in summary tables alongside the current variant; a reader who does not know the history can quote the wrong one. Draft 13 recommends reporting minmax only as a legacy sensitivity, never as a headline.
3. **Alpha has no selection criterion (AUDIT-18).** The ablation (§5.2) shows no universal optimum: RoBERTa comprehensiveness peaks at `alpha=0.75` (0.1424) while sufficiency is best at `alpha=0.5` (k=3); DistilBERT and BiLSTM-minmax peak at 0.5 on both; DistilBERT's leads are not statistically established (paired 95% CIs include zero). No criterion for choosing `alpha` was ever pre-registered. Draft 11 designs one.
4. **LIME/TI alignment is by string, not by position (AUDIT-03, repeated).** See §2.1.3.

**Validity verdict: COMPATIBLE for RoBERTa and DistilBERT; COMPATIBLE WITH CAVEATS for BiLSTM (different IG) and TF-IDF+LR (different second method — rename it); NOT VALID as "LITA" for TF-IDF+SVC, CNN, dummy** (there is no second method; the value is pure LIME and must be labelled so).

### 2.5 TF-IDF+LR coefficient scores (`baselines.py::tfidf_lr_coefficient_scores`)

**What it is.** Per-word score = TF-IDF value of the word in this document × the logistic-regression coefficient for the phishing class. A global-model explanation, not a local one: the coefficient vector is the same for every email; only the TF-IDF weighting varies.

**Models.** TF-IDF+LR only. TF-IDF+SVC has no equivalent implemented, although `LinearSVC` exposes `coef_` — the calibrated wrapper (`CalibratedClassifierCV`) hides the underlying pipeline, so a coefficient method for SVC would need the uncalibrated estimator. UNVERIFIED whether the stored artefact retains it.

**Validity verdict: COMPATIBLE WITH CAVEATS for TF-IDF+LR.** Caveats: it is a global linear explanation (faithful to the model by construction, but it cannot capture interactions and it answers a different question from LIME/IG); it is not comparable to local attributions without a stated mapping; and it must not be called "TI" or "IG" in any table.

### 2.6 Multimodal LITA (`explain.py::draw_lita_boxes_on_image`, `scripts/run_multimodal_faithfulness.py`, `src/phishing_xai/multimodal.py::fuse_email`)

**What it is.** Text extracted from an email part (body / OCR / PDF / QR-decoded) is explained with the ordinary text LITA pipeline; the top-k LITA words are then drawn as red bounding boxes on the source image by matching OCR word boxes.

**Where it lives.** `run_multimodal_faithfulness.py` (faithfulness on 6 `.eml` samples, k=5, LIME 200); `draw_lita_boxes_on_image` (box drawing); `multimodal.py::fuse_email` (weighted/max fusion of per-part scores with `contributions` and `most_contributing_modality` — the repo's only fusion precedent, and the design basis for Draft 12).

**Known limitations / bugs.**

1. **n=6 (AUDIT-19).** Multimodal faithfulness rests on six samples. Comprehensiveness 0.004–0.065 on phishing samples is uninterpretable at that n, and the model is saturated (P ≈ 0.999) so dropping top words barely moves the probability — a ceiling effect, not necessarily an explanation failure. The benign sample's comp 0.9418 shows the metric can move when the model is not saturated.
2. **Box matching is substring matching (AUDIT-20).** A box matches a top word if the strings are equal or (length ≥ 4 and) one contains the other. This can box the wrong occurrence or a longer word containing the target (e.g. "account" matching "accounts"). No evaluation of box correctness exists.
3. **Explanation is text-only; the image is never explained (AUDIT-21).** The pipeline explains extracted text, not pixels. There is no gradient or perturbation method over the image itself, so a phishing cue that is purely visual (logo spoofing, layout) has no attribution. The bounding box is a *display* of a text attribution, not an image attribution.
4. **Fusion has explanations only per part (AUDIT-22).** `fuse_email` returns per-part scores and contributions but no explanation of the fused decision; the corroboration gate (weighted fusion requires corroboration) is a decision rule with no accompanying "why this gate fired" evidence. Draft 12 addresses this.

**Validity verdict: COMPATIBLE WITH CAVEATS for the text-extraction path** (same methods as §2.1–2.4, same caveats, plus n=6 and the ceiling effect). **NOT VALID as image explanation** — no pixel-level attribution exists.

### 2.7 Checkpoint fail-fast interaction (`src/phishing_xai/checkpoint.py`)

**What it is.** `require_checkpoint` raises `FileNotFoundError` naming the Kaggle dataset to fetch, before any HF model is loaded, unless `--allow-pretrained-fallback` is passed, in which case the run proceeds on untrained base weights and records `untrained_fallback=true`.

**Interaction with XAI.** Every XAI script gates on it (`run_faithfulness.py`, `run_ablation.py`, `run_explain.py`). This matters because an explanation computed on untrained `roberta-base` is a valid *pipeline* test but **not detection evidence** — and the multimodal extension run of 2026-11-12 is the cautionary case: the checkpoint was absent, predictions ran on the untrained fallback, every part scored 0.43–0.44 and all 6 samples were labelled Safe, and the report correctly recorded verdicts as "Not measured".

**Gaps.**

1. **Only RoBERTa and DistilBERT are gated (AUDIT-23).** `CHECKPOINT_SOURCES` has exactly two kinds. BiLSTM/CNN/TF-IDF artefacts are loaded through `baselines.py::load_scorer` with a different format check (`phishing_xai.baseline.v1`); a RoBERTa `.pt` passed as a baseline checkpoint falls through to refitting on the train split instead of raising (documented behaviour, but a silent refit is a different failure mode from a loud raise).
2. **Kaggle versions not live-verified at implementation time (AUDIT-24).** The module docstring states the Kaggle CLI was not installed and both datasets are private, so the recorded versions (RoBERTa v1, DistilBERT v2) could not be live-verified when the gate was written. If a newer version has since been published, the error message points at a stale version.
3. **Corrupt checkpoint raises `RuntimeError`, not a provenance error (AUDIT-25).** A present-but-corrupt file raises with a re-download remedy. There is no hash check at load time: a wrong file that happens to load (e.g. a different model's state dict with matching keys) would not be caught by the gate. Hash verification exists in the manifest (`PHASE1_CONSISTENCY_AUDIT.md`: 5 verified / 6 missing) but is not wired into the XAI scripts.

**Validity verdict: COMPATIBLE.** The gate does what it claims for the two transformer models. The gaps are coverage (other models) and verification (no hash at load), not correctness of the gate itself.

## 3. Measured results the audit relies on (from RESULTS.md, not re-measured)

Faithfulness benchmark, k=5 (RoBERTa n=97 of 100; DistilBERT n=97, same 97 email ids, verified overlap; BiLSTM n=97):

| Model | Method | Comprehensiveness @5 | Sufficiency @5 |
|---|---|---|---|
| RoBERTa | LITA-magnitude | 0.1055 | 0.0809 |
| RoBERTa | LIME | 0.1115 | 0.1640 |
| RoBERTa | TI | 0.0337 | 0.2058 |
| RoBERTa | Random | 0.0165 | 0.4258 |
| DistilBERT | LITA-magnitude | 0.0498 | 0.0363 |
| DistilBERT | LIME | 0.0469 | 0.0538 |
| DistilBERT | LITA-minmax | 0.0494 | 0.0146 |
| DistilBERT | Random | 0.0004 | 0.2843 |
| BiLSTM | LITA-magnitude | 0.0950 | -0.0027 |
| BiLSTM | LIME | 0.0814 | 0.0002 |
| BiLSTM | LITA-IG (Captum) | 0.0752 | -0.0044 |
| BiLSTM | Random | 0.0145 | 0.1826 |

Alpha ablation, k=3, n=49 (RoBERTa, magnitude variant): alpha 0.0 comp 0.0703 / suff 0.1743; 0.25 comp 0.0947 / suff 0.1074; 0.5 comp 0.1296 / suff 0.0665; 0.75 comp 0.1424 / suff 0.1169; 1.0 comp 0.1272 / suff 0.1900. No universal optimum; DistilBERT paired 95% CIs include zero.

Cross-model agreement (n=10): RoBERTa–BiLSTM top-5 Jaccard 0.1004, Spearman -0.4974 — the two models point at largely different words.

Explanation latency (median, same 10 test emails, LIME 1000 samples): RoBERTa LITA 30.87 s/email (mean 36.65, std 22.85, range 14.62–75.92); DistilBERT LITA 15.69 s/email; BiLSTM LITA-IG 1.87 s/email — **the 1.87 figure is UNVERIFIED as a tuned-checkpoint measurement** (its stored JSON entry has no checkpoint field). LIME dominates the cost; a RoBERTa LITA explanation is ~2,000× slower than a single RoBERTa GPU inference (15.50 ms).

Faithfulness is **low in absolute terms** for every model and method (best comprehensiveness 0.1115 on a 0–1 scale). This is the single most important audit finding: the explanations beat random, but not by much, and the gap between methods is small relative to the gap between any method and a faithful explanation.

## 4. XAI compatibility matrix

Verdicts: **C** = COMPATIBLE · **CW** = COMPATIBLE WITH CAVEATS · **NV** = NOT VALID · **NI** = NOT IMPLEMENTED (technically possible, no code) · **—** = not applicable.

| Method | RoBERTa | DistilBERT | BiLSTM | CNN | TF-IDF+LR | TF-IDF+SVC | Dummy | Ensembles |
|---|---|---|---|---|---|---|---|---|
| LIME | CW¹ | CW¹ | CW¹ | CW¹ | CW¹ | CW¹ | NV² | NI³ |
| Transformers-Interpret (IG) | C | C | NV⁴ | NV⁴ | NV⁵ | NV⁵ | NV⁵ | NI³ |
| Captum LIG (`explain.py` fallback) | CW⁶ | CW⁶ | NV⁴ | NV⁴ | NV⁵ | NV⁵ | NV⁵ | NI³ |
| Captum IG (`baselines.py`) | NI⁷ | NI⁷ | CW⁸ | CW⁸ | NV⁵ | NV⁵ | NV⁵ | NI³ |
| LITA-magnitude (paper Eq. 2) | C | C | CW⁹ | NV¹⁰ | CW¹¹ | NV¹⁰ | NV² | NI³ |
| LITA-minmax (legacy) | CW¹² | CW¹² | CW¹² | NV¹⁰ | CW¹¹ ¹² | NV¹⁰ | NV² | NI³ |
| TF-IDF+LR coefficients | NV⁵ | NV⁵ | NV⁵ | NV⁵ | CW¹³ | NV¹⁴ | NV⁵ | NI³ |
| Multimodal LITA + boxes | CW¹⁵ | CW¹⁵ | CW¹⁵ | CW¹⁵ | CW¹⁵ | CW¹⁵ | NV² | NI³ |
| Attention (raw) | NI¹⁶ | NI¹⁶ | NI¹⁶ | — | — | — | — | NI³ |

Notes:

1. CW: four different `num_samples` across scripts (AUDIT-01); kernel untuned (AUDIT-02); string-based alignment collapse (AUDIT-03); cost dominates latency.
2. NV: constant model; any attribution is noise.
3. NI: no ensemble code exists in the repo. Ensemble explainability is design-only in Draft 12; no verdict can be given until an ensemble exists to explain.
4. NV: transformers-interpret requires a HF `PreTrainedModel`/tokenizer pair; torch baselines use `SimpleTokenizer`.
5. NV: not differentiable / no embedding layer.
6. CW: silent engine switch with no per-email record (AUDIT-07); different baseline and L2 normalisation from the primary path (AUDIT-11, AUDIT-12).
7. NI: technically valid (RoBERTa/DistilBERT have embedding layers) but the function assumes a word-level `SimpleTokenizer`; using it would need adaptation and would duplicate §2.2.
8. CW: zero (`<pad>`) baseline untested (AUDIT-13); convergence delta discarded (AUDIT-14); cuDNN toggle is process-global (AUDIT-15).
9. CW: "LITA-IG" uses the §2.3 IG, not transformers-interpret — same formula, different second method.
10. NV: no second method exists, so `explain_word_scores` returns a copy of the LIME scores with `alpha_eff=1.0`; calling the result "LITA" is a mislabel.
11. CW: second method is TF-IDF×LR coefficients, a global linear explanation — this is a different hybrid ("LITA-coefficients"), not the paper's LITA.
12. CW: minmax distorts magnitudes by construction; report as legacy sensitivity only, never as a headline.
13. CW: global linear explanation; faithful by construction but answers a different question from local attributions.
14. NV: not implemented for SVC (calibrated wrapper hides coefficients); `LinearSVC.coef_` exists in principle — implementation gap, not a mathematical impossibility.
15. CW: n=6; ceiling effect from saturated probabilities; box matching is substring-based; no pixel-level attribution (AUDIT-19–21).
16. NI: no attention-based explanation is implemented anywhere. Raw attention must never be equated with faithfulness without validation (Draft 11, §4).

## 5. Assumptions (explicit)

1. **Code as read is code as run.** The audit read the repo at HEAD `6a23709` on branch `feature/multimodal-baselines`. Stored benchmark numbers were produced by earlier versions of these scripts; where a script has changed since (e.g. the fail-fast gate, the LIME softmax fix, the alpha-inversion correction), the audit assumes the stored numbers were produced by the corrected code unless a discrepancy register entry says otherwise. That assumption is UNVERIFIED for individual rows (see UNVERIFIED-06).
2. **RESULTS.md numbers are taken as reported.** No benchmark was re-run (design-only track; GPU use forbidden). The audit checks consistency of the numbers with the code paths, not the numbers themselves.
3. **Library defaults are as documented for the pinned versions** (`lime 0.2.0.1`, `transformers-interpret 0.10.0`, `captum 0.9.0`). TI's internal IG steps/baseline were not verified against the installed library source (UNVERIFIED-01).
4. **The 97-email benchmark sample is the same 97 ids for RoBERTa and DistilBERT** (RESULTS.md states a verified 97/97 overlap). The audit did not re-check the id lists.
5. **"Faithfulness" in this repo means comprehensiveness/sufficiency under word deletion/retention.** No other faithfulness notion (insertion, counterfactual, human-judged) has been measured.

## 6. Research hypotheses arising from the audit

- **H-A1 (LIME sample count).** Increasing LIME samples from 200 to 1000 changes top-5 word sets on long emails materially; the 200-sample ablation and 300-sample benchmark therefore rank alphas differently in part because of LIME noise, not because of `alpha`. Testable by re-explaining the same emails at 200/300/1000 samples and measuring top-k overlap.
- **H-A2 (kernel width).** The default `kernel_width=25` is too narrow for 512-token emails, so LIME's local surrogate is fit on perturbations that are mostly far from the instance; a wider kernel (or a distance metric suited to long text) raises LIME comprehensiveness. Testable; needs a pre-registered kernel grid.
- **H-A3 (saturation).** The low absolute faithfulness is partly a ceiling effect: the models are highly confident (P ≈ 0.99), so deleting 5 words cannot move the probability much. Faithfulness measured on **log-odds** rather than probability, or on lower-confidence emails, will show larger and more discriminating values. Testable without new models.
- **H-A4 (aggregation).** Mean-aggregation of subword scores dilutes multi-piece words; sum-aggregation (or max-aggregation) raises TI comprehensiveness on emails whose key evidence is a long domain/URL token. Testable on stored TI outputs if raw token attributions were saved (UNVERIFIED whether they were).
- **H-A5 (cross-method disagreement is real, not noise).** RoBERTa–BiLSTM top-5 Jaccard 0.1004 / Spearman -0.4974 reflects genuinely different decision strategies (subword contextual vs word-level sequential), not only measurement noise. Testable by comparing within-model LIME-vs-TI agreement against cross-model agreement on the same emails.

## 7. What is UNVERIFIED

- **UNVERIFIED-01.** transformers-interpret 0.10.0 internal IG configuration (n_steps, baseline, normalisation). Not set in repo code; not checked against installed library source.
- **UNVERIFIED-02.** Whether any benchmark row was computed via the Captum fallback rather than transformers-interpret (no per-email engine field exists).
- **UNVERIFIED-03.** Whether raw token-level TI attributions were saved anywhere (needed to test H-A4 without re-running explanations).
- **UNVERIFIED-04.** BiLSTM explanation latency 1.87 s/email as a tuned-checkpoint measurement (stored JSON entry has no checkpoint field).
- **UNVERIFIED-05.** CNN checkpoint provenance (UNVERIFIED); consequently every CNN explanation number inherits that uncertainty.
- **UNVERIFIED-06.** Which stored faithfulness/ablation rows predate the alpha-inversion correction and the LIME softmax fix. If any predate them, their labels mean the opposite of what they say (alpha) or rest on unnormalised logits (LIME).
- **UNVERIFIED-07.** Whether the stored TF-IDF+SVC artefact retains access to the uncalibrated `LinearSVC` coefficients (needed for a coefficient method for SVC).
- **UNVERIFIED-08.** The 3 OOM-failed faithfulness emails and 1 OOM-failed ablation email: their lengths and labels are not recorded in the summary; the benchmark's bias against long emails is therefore unquantified.
- **UNVERIFIED-09.** No explanation-stability measurement exists at all (LIME seed variation, perturbation stability, cross-seed model agreement). Stability is NOT RUN YET.
- **UNVERIFIED-10.** No uncertainty / selective-prediction mechanism exists. Whether low-faithfulness explanations coincide with low-confidence predictions is unknown.

## 8. Owner decisions needed

1. **D-A1. Freeze the LIME configuration.** Approve a single `num_samples` (recommendation: 1000, matching `run_explain.py`, with a convergence check) and a single `num_features` policy (all words, cap 500) for every future XAI run, so benchmarks and ablations become comparable. Until this is decided, no new faithfulness number can be compared with an old one.
2. **D-A2. Retire or quarantine `minmax`.** Decide whether the legacy variant stays in benchmark tables (as a sensitivity) or is removed from headline reporting. Recommendation: keep the code, drop it from headline tables.
3. **D-A3. Rename the non-paper hybrids.** Approve "LITA-IG" (BiLSTM) and "LITA-coefficients" (TF-IDF+LR) as the recorded names, and forbid labelling `lime_only` rows as "LITA" in any table.
4. **D-A4. Record the TI engine per email.** Approve adding `ti_engine` to every explanation/faithfulness record (one-line change in `explain_raw` callers; no behaviour change). Without it, AUDIT-07 cannot be closed.
5. **D-A5. Scope of the re-benchmark.** The audit implies the existing benchmark mixes LIME sample counts, two IG implementations, and an unknown engine mix. Decide: (a) accept the existing numbers as a baseline with the caveats recorded here, or (b) commission a clean re-benchmark under the frozen configuration from Draft 13 (GPU quota + owner go-ahead required; not authorised by this design track).
6. **D-A6. BiLSTM latency figure.** Decide whether the 1.87 s/email figure may still be quoted (with its UNVERIFIED flag) or must be withdrawn from the paper until re-measured on the verified tuned checkpoint.
