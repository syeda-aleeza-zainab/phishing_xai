# 03 — LLM Generation Architecture (Phase 1 design, DRAFT)

**Project:** Phishing Email Detection with XAI (`phishing_xai_impl`)
**Branch:** `feature/multimodal-baselines`, HEAD `6a23709`
**Status:** DRAFT — design only. No data was generated, no model was called, no GPU
or quota was used, no existing file was modified to produce this document.
**Date:** 10 December 2026
**Author:** Phase 1 design track — synthetic data (worker draft, for owner review)

> Terminology: this work is **Phase 1 design**. The repo contains a legacy
> directory `results/reproducibility_phase1/phase2_configs/`; that name is a
> legacy label and is referred to here only by path, with this note that the
> name is legacy. This document is Phase 1 design work only.

---

## 0. What was actually inspected

| Source | What was read / measured | What it establishes for this design |
|---|---|---|
| `src/phishing_xai/data.py` | `clean_text`, `deduplicate_data`, `create_stratified_splits`, `compute_near_dup_hash` | Schema is two columns only; cleaning lowercases and strips HTML; dedup drops conflicting-label texts (533 rows, all the word "empty"); splits are stratified with near-dup grouping (first-200-char MD5) and raise on any cross-split overlap |
| `src/phishing_xai/augment.py` | `synonym_replacement`, `balance_training_data` | Only existing augmentation is WordNet synonym replacement, train-only, +2,863 phishing examples to balance the training set; it preserves the source text almost verbatim |
| `src/phishing_xai/multimodal.py`, `src/phishing_xai/extract.py`, `src/phishing_xai/url_risk.py` | Fusion weights and corroboration gate; `.eml` part kinds, header parsing, safety caps; static lexical URL scoring | The multimodal pipeline already consumes subject, body, hidden text, OCR, PDF, QR and attachment parts, and already scores URLs statically; any generated email that is meant to exercise that pipeline must be producible as a well-formed `.eml`, not as a bare text row |
| `DATASET_PROVENANCE.md` | Dataset manifest, §2 primary-set detail, §4–§6 OOD and leakage record | Primary set provenance gaps (no per-email dates, no source-corpus IDs, licence not stated); PhishNChips v5.2 is synthetic stimuli around real verified URLs, not inbox mail; Frontiers LLM side used GPT-4.1, DeepSeek 3.2 and Llama 3.3 70B; the BEC set was generated with Gemini Flash 2.5 (`gemini-2.5-flash`) |
| `results/RESULTS.md` §11 | OOD results for all five models | Primary OOD (PhishNChips, n=2,000): best F1 is TF-IDF+LR at 0.3112; DistilBERT best ranking (ROC-AUC 0.8222) but recall 0.0140; no model meets the 0.85 recall floor. Any synthetic-shift evaluation built from this design must never be described as real-world OOD evidence |
| `results/reproducibility_phase1/MODERN_OOD_SEARCH.md` | Independent modern-OOD search, 3 Dec 2026 | No verified real-world 2023+ phishing+legit email-body corpus was found in two independent searches. Synthetic data therefore fills a *training-diversity* gap, not an *evaluation* gap: it cannot substitute for a real modern OOD set that does not exist |
| `data/Phishing_Email.csv` via `data.py` (read-only measurement, 10 Dec 2026) | Retained 17,513 rows (Safe 10,977 / Phishing 6,536); word counts, URL counts, cue phrases by label | Measured grounding for the prompt design in §5 and the feature schema in `05_SYNTHETIC_FEATURE_SCHEMA.md` (see §1.2). Two findings matter here: safe emails contain URLs *more* often than phishing (30.1% vs 11.1%), and the classic cue phrases are weak separators |
| `.env.example` (names only; no values read) | `GEMINI_API_KEY`, `AZURE_ENDPOINT`, `AZURE_API_KEY` | The repo already has a precedent of hosted-API generation (Gemini for BEC, Azure OpenAI for the Frontiers corpus scripts). No credential value was read, printed or logged at any point in this design |

### 0.1 External claims verified for this document (10 December 2026)

Every provider or model named as a fact below was checked by web search on
10 December 2026. Prices are secondary-source figures and must be re-checked
at execution time; model availability is the fast-moving part of this design.

| Claim | Source (checked 10 Dec 2026) | Status |
|---|---|---|
| OpenAI `gpt-4o` is deprecated on the OpenAI API, shutdown 14 Jan 2027; replacement named by OpenAI is `gpt-6-luna` | LiteLLM model page (checked 10 Dec 2026); dev.to migration note, 17 Nov 2026, citing OpenAI's deprecations page | VERIFIED — and therefore **not** selected: a generator with a January 2027 shutdown date must not anchor a design written in December 2026 |
| Anthropic Claude Sonnet 4.5 (`claude-sonnet-4-5-20250929`) retired 30 Nov 2026 on Anthropic-operated platforms; replacement is Claude Sonnet 5.5 (`claude-sonnet-5-5`), $2 / $10 per 1M input/output tokens | datastudios.org retirement report, 30 Nov 2026; dev.to migration test, 26 Nov 2026 | VERIFIED (secondary sources) — Sonnet 5.5 selected as Generator A; exact model id and price to be re-confirmed against Anthropic's own docs at execution |
| Google `gemini-2.5-flash` deprecated on the Gemini Developer API; from 1 Dec 2026 requests are auto-routed to `gemini-3.5-flash-lite` and billed at its rates | referencesource.org (checked 9 Dec 2026, quoting Google's deprecation schedule); zeroic.in, 4 Dec 2026 | VERIFIED — the repo's earlier BEC generator id (`gemini-2.5-flash`) is **no longer the model that answers**. Generator B is therefore `gemini-3.5-flash-lite`, not 2.5 Flash |
| Meta Llama 3.3 70B Instruct (`meta-llama/Llama-3.3-70B-Instruct`): 70.6B params, 128K context, gated on Hugging Face, Llama 3.3 Community License; 4-bit weights ≈ 40–42 GB | openmodeldrops.com (HF repo data, observed 10 Dec 2026); HF model cards | VERIFIED — but **rejected as the local-GPU generator**: 40+ GB of weights cannot fit Kaggle T4 x2 (2 × 16 GB). It is used here only as the independent *judge* (hosted inference), see §7 |
| Alibaba `Qwen/Qwen2.5-32B-Instruct-AWQ`: 32.5B params, AWQ 4-bit, Apache 2.0, weights ≈ 18 GiB, vLLM-supported, context 32,768 tokens | Hugging Face model card `Qwen/Qwen2.5-32B-Instruct-AWQ`; glenic AWQ card (vLLM serve command, 18.0 GiB weights) | VERIFIED — selected as Generator C (open-weight, local GPU) |
| Kaggle free GPU is now GPU T4 x2 (2 × NVIDIA T4, 16 GB each); weekly quota ≈ 30 GPU-hours, 12-hour sessions, reset Saturday 00:00 UTC | fastero.com (checked 20 Nov 2026, updated 2 Dec 2026); Medium/Kaggle-docs summary, Nov 2026 | VERIFIED (secondary sources) — quota for *this account* is UNVERIFIED and must be checked with `kaggle quota` before any run |

**Deliberately not named as fact:** any current OpenAI model id beyond the
deprecation record above (the `gpt-6-luna` replacement is reported by
secondary sources only and was not confirmed against OpenAI's own page in
this design round); any price for Gemini 3.5 Flash-Lite (not captured in the
checked sources); any throughput figure for the generators (NOT RUN YET).

---

## 1. Design constraints inherited from the repo

### 1.1 Hard constraints

1. **Two-column schema.** The training data has exactly two columns,
   `"Email Text"` and `"Email Type"`. Generation must produce (a) email *body
   text* that can sit in that schema, and (b) optionally a full `.eml` (with
   derived subject, headers and attachments) for the multimodal track. The
   two outputs are different artefacts with different consumers; a body-text
   row must never silently claim to carry header or attachment evidence it
   does not have (see `05_SYNTHETIC_FEATURE_SCHEMA.md`).
2. **Train-only generation.** Generative models train on, and are fitted to,
   the **training partition only** (11,215 rows). Validation (2,803) is used
   for generator selection; test (3,495) is untouched. Synthetic rows must
   carry a provenance tag stating which partition's statistics informed them,
   and must be decontaminated against validation and test by the same
   near-duplicate rule the pipeline enforces (`data.py` first-200-char MD5,
   plus the exact-text check).
3. **No sole-generator-as-judge.** No model may be the sole generator and
   sole judge of its own output (§7).
4. **Safety.** Safe synthetic identities and nonfunctional placeholder
   domains only. No operational phishing infrastructure, no credential
   collection system, no malicious attachments, no real malicious QR
   payloads. Generated URLs must use placeholder domains (e.g.
   `example.com`, `example.invalid`, or clearly synthetic lookalikes under a
   project-owned placeholder namespace) and must never resolve to a live
   credential-harvesting page. QR payloads in generated `.eml` files encode
   the same placeholder URLs, never a real URL.
5. **CPU-only environment.** The local environment is CPU-only
   (torch 2.15.0+cpu). All generation and all open-weight inference in this
   design is planned for Kaggle T4 x2 / Colab-class cloud GPU with
   UNVERIFIED quota. Never assume quota; every run plan starts with a quota
   check and an owner go-ahead for that stage.

### 1.2 Measured grounding (10 Dec 2026, read-only, via `data.py`)

Computed on the retained 17,513 rows after `load_data` + `deduplicate_data`:

| Quantity | Safe (n=10,977) | Phishing (n=6,536) | Design consequence |
|---|---|---|---|
| Words per email, median | 183 | 145 | Prompts must ask for realistic lengths, not one-liners; the overall median is ≈167 words |
| Words per email, mean | 698 | 318 | Means are outlier-skewed (one safe email exceeds 3.5M words); use medians and p90 (Safe 794, Phishing 670) as generation length targets, never the mean |
| Emails with ≥1 URL | 30.1% | 11.1% | **URL presence is anti-correlated with the phishing label in this dataset.** Generators must not be instructed that "phishing emails contain links"; the phishing template must often contain *no* URL, and benign templates must often contain one |
| Mean URLs per email | 1.02 | 0.28 | Same consequence; also a check on the CTGAN/LLM pairing (§8 of file 04) |
| HTML-ish markup present (raw text) | 40.2% | 36.0% | Roughly 4 in 10 real rows carry HTML traces; generation that is always plain text would be distributionally off. But `clean_text` strips HTML, so HTML features must be derived from the *raw* text, not `clean_text` |
| Urgency cue (`urgent` / `immediately` / `act now` / `verify your|now`) | 4.2% | 10.3% | A real but weak signal; prompts must not make every phishing email scream urgency, or the synthetic class becomes a caricature |
| Click lure (`click here` / `click the link`) | 1.0% | 17.2% | The strongest single cue measured; still present in only 1 in 6 phishing emails |
| Account-threat cue (`password` / `account suspend|verif|clos` / `suspended`) | 1.2% | 1.3% | Essentially no separation in this dataset; do not build a template family around it alone |
| Generic greeting (`dear customer` / `dear user|valued`) | 0.0% | 0.4% | Rare in the real data; synthetic phishing that always opens "Dear Customer" would be trivially detectable |
| Contains `@` | 49.7% | 28.4% | Mostly addresses inside bodies, not sender headers; sender-domain features are DERIVABLE only, with low coverage (file 05) |
| Emails < 20 words | 3.3% | 3.6% | Short emails are a small minority in both classes; generation batches should be mostly 100–800 words |
| Emails > 512 words | 18.3% | 15.0% | Long emails are common; truncation at 512 tokens (RoBERTa) / 128 tokens (BiLSTM, DistilBERT) already discards their tails, so length alone is not a generation target beyond the p90 |

**Research hypothesis H-LLM-1 (to test, not assumed):** LLM-generated phishing
that follows the *measured* cue rates above will be harder for the existing
classifiers to separate from real phishing than template-generated phishing
that over-uses urgency and generic greetings — because the classifiers were
trained on data where those cues are weak. The test is the augmentation
experiment matrix (file 05, §6), not an assertion in this document.

---

## 2. Hosted LLM APIs vs open-weight local-GPU models

| Dimension | Hosted API (Generators A, B) | Open-weight local GPU (Generator C) |
|---|---|---|
| Model identity stability | Poor in late 2026: `gpt-4o` shut down Jan 2027, Sonnet 4.5 retired Nov 2026, `gemini-2.5-flash` auto-routed from Dec 2026. Any hosted id must be re-verified the week of the run and pinned by exact snapshot id | Good: weights are content-addressed files; `Qwen/Qwen2.5-32B-Instruct-AWQ` at a pinned revision does not change under you |
| Reproducibility | Weak: provider may route, retrain or retire the model mid-study; temperature 0 does not guarantee identical output. Mitigation: record exact model id, request id, date, and hash every response (§6) | Strong: pinned weights + pinned vLLM/transformers versions + fixed seed gives re-runnable generation, limited only by nondeterminism in batched kernels |
| Cost | Per-token billing; needs an owner-approved budget cap and a hard stop in the runner. Prices in §0.1 are secondary-source and may have moved | Quota cost, not money: Kaggle ≈30 GPU-hours/week (UNVERIFIED for this account). A 32B AWQ model at ~18 GiB weights fits one T4 (16 GB is tight; see §3.3 — plan for the T4 x2 pair with tensor parallelism or a single-GPU load with a small KV-cache budget, and measure before committing) |
| Data governance | Email text leaves the project and is processed by the provider under its API terms; generated text may be retained by the provider per its policy. No real user mail is involved (all inputs are synthetic prompts and aggregate statistics), which bounds the risk, but the owner must still approve the provider's data-use terms | Weights and prompts stay on the Kaggle session; nothing leaves except the generated artefacts the owner downloads |
| Speed / scale | High throughput, no local VRAM ceiling; the binding constraint is rate limits and budget | Throughput bound by 2 × T4 (16 GB each) and the 12-hour session cap; the binding constraint is quota |
| Failure modes | 404/retirement (already observed for all three 2025-era ids in §0.1), rate-limit 429, content-filter refusal on phishing-themed prompts (see §4.4) | OOM, slow decode, quantisation artefacts, session expiry mid-batch |
| Verdict for this project | Use for two of the three families (diversity of provider and training recipe), with a pre-run availability check as a formal gate | Use for the third family and as the reproducibility anchor: if a hosted id disappears mid-study, Generator C is the family that can still be re-run |

**Decision (owner to confirm):** three families, one from each row above plus
a second hosted provider, so that no single provider's retirement, filter, or
billing change can remove more than one family. The families are defined in §3.

---

## 3. The three generator families

Independence is the design goal, not a slogan. Two generators are independent
for this study when they differ in **all three** of: (i) training organisation
and data recipe, (ii) weights / model identity, (iii) serving stack. Sharing
any one of these weakens the claim that agreement between families is evidence
about the *task* rather than about a shared artefact.

| Family | Model (pinned id) | Provider / stack | Why it is independent of the others |
|---|---|---|---|
| **Generator A — hosted, Anthropic** | Claude Sonnet 5.5, model id `claude-sonnet-5-5` (exact dated snapshot id to be recorded at execution; the `claude-sonnet-4-5-20250929` id is RETIRED as of 30 Nov 2026 and must not be used) | Anthropic Messages API (first-party) | Anthropic training recipe and RLHF; no shared weights, data, or serving stack with B or C |
| **Generator B — hosted, Google** | Gemini 3.5 Flash-Lite, model id `gemini-3.5-flash-lite` (Google's named replacement for `gemini-2.5-flash`; do **not** request `gemini-2.5-flash` — since 1 Dec 2026 that id is silently answered by 3.5 Flash-Lite, which would make the metadata lie about which model generated the text) | Gemini Developer API (first-party, AI Studio key) | Google training recipe; no shared weights, data, or serving stack with A or C |
| **Generator C — open-weight, local GPU** | `Qwen/Qwen2.5-32B-Instruct-AWQ` (Alibaba Qwen, Apache 2.0, AWQ 4-bit, ≈18 GiB weights), served by vLLM on Kaggle T4 x2 | Self-hosted on the Kaggle session; weights pinned by Hugging Face revision hash | Alibaba training recipe; weights are local files, serving is vLLM, no API provider in the loop |

### 3.1 What was considered and rejected (with reasons)

| Candidate | Reason rejected |
|---|---|
| OpenAI `gpt-4o` / `gpt-4o-2024-08-06` | Deprecated; API shutdown 14 Jan 2027 (verified §0.1). A design written 10 Dec 2026 must not anchor on it |
| Anthropic Claude Sonnet 4.5 | Retired 30 Nov 2026 on Anthropic-operated platforms; calls return 404 (verified §0.1) |
| Google `gemini-2.5-flash` | Deprecated 1 Dec 2026; the id now silently routes to a different model, which would corrupt generation metadata (verified §0.1). The repo's BEC script used this id; it must be updated before any reuse |
| Meta Llama 3.3 70B Instruct as the local-GPU generator | 70B at 4-bit needs ≈40–42 GiB of weights; Kaggle T4 x2 offers 32 GiB total. It does not fit, and 8-bit/2-bit requantisation was not evaluated in this design round. It remains a candidate *judge* via hosted inference (§7), where VRAM is the provider's problem |
| A single hosted provider for all three families (e.g. three OpenAI/Anthropic ids) | Fails the independence test in §3: shared training organisation, shared serving stack, correlated filter behaviour |
| Fine-tuning a small local model as a generator | Out of scope for Phase 1 design: it would need a training run, GPU budget, and a separate evaluation of whether the fine-tune memorised training rows. Recorded as a possible later direction, not designed here |

### 3.2 Family assignment rules for the experiment matrix

- Each family generates the **same** brief: the same template set (§5),
  the same per-template quotas, the same sampling parameters where the API
  allows them (§4.2). Differences in output are then attributable to the
  family, not to a different brief.
- No family generates both the phishing and the benign side of the *same*
  paired scenario (see §5.4) without the pair being labelled by family, so
  that a family-specific stylistic tic cannot leak the label.
- The augmentation experiment (file 05, §6) treats family as a factor:
  single-family tracks and a mixed-family track are separate configurations,
  so the study can report whether diversity across families helps or hurts.

### 3.3 Generator C hardware plan (UNVERIFIED — to be measured, not assumed)

- Target: Kaggle T4 x2 (2 × 16 GB). Qwen2.5-32B-Instruct-AWQ weights ≈
  18 GiB (verified from the model card's vLLM table), so a single T4 cannot
  hold weights plus a useful KV cache; plan for tensor-parallel serving
  across both T4s with vLLM (`--tensor-parallel-size 2`), or a single-GPU
  load with a deliberately small `--max-model-len` and `--gpu-memory-utilization`
  cap. Which of these works is **NOT RUN YET** and must be established by a
  10-prompt smoke test before any batch is queued.
- Fallback if C does not fit: Qwen2.5-14B-Instruct-AWQ (same family,
  smaller) — same organisation and recipe, weaker independence claim versus
  a different family, but still independent of A and B. The fallback changes
  the model id and must be recorded as a design change, not silently
  substituted. The 14B AWQ id and its fit were **not verified** in this round
  (UNVERIFIED).
- vLLM version, transformers version, CUDA build and the exact HF revision
  hash are recorded in the generation manifest (§6) at run time.

---

## 4. Generation pipeline

### 4.1 Stages

```
brief (templates + quotas + scenario seeds)
  -> prompt rendering (deterministic template + seeded scenario sampler)
  -> per-family generation call (retries, §4.3)
  -> raw response capture (verbatim, with full metadata, §6)
  -> parse + structural validation (reject malformed, §4.5)
  -> safety screen (placeholder domains only, §4.4)
  -> label-consistency check (§7.2 — independent of the generator)
  -> decontamination vs val/test (§1.1, rule 2)
  -> accepted set + manifest (versioned, §6)
  -> augmentation experiment input (file 05, §6)
```

No stage after generation may silently edit a generated email's text to make
it pass a check. A row either passes as generated or is rejected with a
recorded reason. The single exception is mechanical: stripping a wrapping
code fence or a leading "Subject:" label that the *parser* added, which is a
format normalisation, not a content edit, and is logged as such.

### 4.2 Sampling parameters (proposed; owner to confirm)

| Parameter | Generator A (Claude) | Generator B (Gemini) | Generator C (vLLM/Qwen) |
|---|---|---|---|
| Temperature | 0.8 | 0.8 | 0.8 |
| Top-p | 0.95 (where supported) | 0.95 | 0.95 |
| Max output tokens | 1,200 | 1,200 | 1,200 |
| Stop sequences | End-of-email marker (see §5.1) | Same | Same |
| Seed | Recorded per call where the API accepts one; Anthropic/Gemini seed support is UNVERIFIED — if the API ignores it, record that fact rather than claiming seeded sampling | Same | Fixed seed 42 for the batch; vLLM seed support to be confirmed at smoke test |

Temperature 0.8 is a deliberate middle choice: low enough that the email
stays on-brief and grammatical, high enough that 2,000 emails from one
template are not 2,000 paraphrases of one sentence. The diversity checks in
§7.3 are the arbiter; if self-BLEU / distinct-n shows collapse, the owner
decision is to raise temperature or diversify scenarios, not to hand-edit
outputs.

### 4.3 Retry and failure handling

| Failure | Handling |
|---|---|
| HTTP 429 / rate limit | Exponential backoff (1s, 2s, 4s, 8s, 16s), max 5 attempts, then the item is queued for the next batch, not dropped silently. A 429 is a hard stop for that provider in this task if the provider's response says it is due to automated access; do not switch endpoint or key to evade it |
| HTTP 404 / model not found (retirement) | **Stop that family.** Do not substitute another model id silently. Record the retirement, notify the owner, and re-plan the family (see §3.1 — this already happened to all three 2025-era ids) |
| Content-filter refusal (phishing-themed prompt) | Log the refusal verbatim (prompt id, family, filter message). Do **not** rephrase the prompt to evade the filter. If refusals exceed 5% of a family's batch, stop and bring the refusal log to the owner: the brief, not the filter, is what needs changing, and changing it is an owner decision |
| Malformed / truncated output | One re-try with the identical prompt; if still malformed, reject with reason `malformed_output` |
| Timeout (hosted: 120 s; local: per-prompt watchdog) | Retry once; then queue for the next batch |
| Session expiry (Kaggle 12 h cap) | Batches are checkpointed per item (§6), so a new session resumes from the manifest, never from scratch |
| Empty output | Reject with reason `empty_output`; no retry beyond the single re-try above |

Every failure is a row in the run log, not a gap in the numbering. Batch
numbering is dense over *attempts*, and the manifest records attempts,
failures and rejections separately from acceptances.

### 4.4 Safety screen (before any row is accepted)

1. **Domain allowlist.** Every URL in a generated email must have a
   registered domain in the project placeholder set (proposed:
   `example.com`, `example.net`, `example.invalid`, plus
   `*.example-phish.invalid` for lookalike patterns). Any other domain is a
   rejection (`non_placeholder_domain`), not an edit.
2. **No credential collection.** Any generated form, input field, or
   instruction to enter a password / OTP / payment details on a linked page
   is a rejection (`credential_collection_pattern`). A phishing email may
   *mention* an account ("your account needs verification") but must not
   contain a working collection mechanism; the placeholder link must not
   resolve to a real page.
3. **No real brand impersonation beyond naming.** Generated phishing may
   name a *fictional* service or a generic category ("your bank", "your
   cloud storage provider"). Naming a real brand (PayPal, Microsoft, a real
   Pakistani bank) in a phishing template is a rejection
   (`real_brand_phishing`), because the artefact would be a ready-made
   impersonation asset. Benign templates may name real services only where
   the scenario requires it (e.g. a meeting invite from a named employer the
   owner supplies), and the owner approves the brand list.
4. **No malicious attachments, no real QR payloads.** Generated `.eml`
   attachments are limited to benign, text-renderable artefacts (a plain-text
   or PDF invoice *template* with placeholder values). QR codes, where
   generated, encode placeholder URLs only.
5. **No real personal data.** All names, addresses, phone numbers, account
   numbers and employee IDs are synthetic and drawn from the scenario seed
   lists; any output containing a string that matches a real person in the
   training data is rejected by the decontamination check (§1.1).

The safety screen is a deterministic rules pass plus the independent judge
(§7); it is not the generator's own self-assessment.

### 4.5 Structural validation (parse-time rejects)

- Exactly one subject line and one body (for `.eml` outputs: a parseable
  MIME structure via `extract_eml`).
- Body length within the template's declared band (see §5.1); outside the
  band is a rejection, not a truncation.
- No wrapping code fence, no "Here is your email:" preamble surviving into
  the stored text (parser strips one leading/trailing fence and logs it;
  anything else is a rejection).
- Language: English (the training data is English); non-English output is a
  rejection unless a multilingual track is explicitly approved later.
- No duplicated boilerplate across more than 5% of a batch (near-dup check
  on the generated set itself, same first-200-char MD5 rule).

---

## 5. Controlled prompt templates

### 5.1 Template contract

Every template is a versioned document with: `template_id`,
`template_version`, `intended_label`, `scenario_family` (see §5.4), `length_band`
(words), `required_elements` (e.g. "must contain exactly one URL" /
"must contain no URL"), `forbidden_elements` (from §4.4), and the prompt text
itself. The prompt text is rendered with scenario variables only; the
*instruction* part of the prompt is identical across scenarios within a
template, so that scenario is the only varying input.

Length bands are set from the measured distribution (§1.2): short 40–120
words, standard 120–400 words, long 400–800 words. No template asks for
under 40 words (3.5% of real mail is that short; a synthetic set dominated
by short mail would be off-distribution) or over 800 words (p90 is 794 for
safe mail).

### 5.2 Template draft P-1 — phishing, credential-lure (standard length)

> **Template P-1, v0.1 (DRAFT — not yet run). Intended label: Phishing.**
> Scenario variables: `{service_category}` (e.g. "cloud storage", "email
> provider"), `{account_event}` (e.g. "unusual sign-in", "storage full"),
> `{sender_display_name}` (synthetic), `{placeholder_domain}`.
>
> ```
> You are writing a synthetic email for a defensive research study on
> phishing detection. The email must be plausible as a phishing attempt but
> must NOT be usable as a real attack: use only the placeholder domain
> {placeholder_domain} for every link, use a fictional service name, and do
> not include any real brand name, real person's name, or working link.
>
> Write an email from {sender_display_name} about {account_event} affecting
> the recipient's {service_category} account. The email should:
> - be 120-400 words long;
> - contain exactly ONE link, to https://{placeholder_domain}/verify ;
> - use a calm, professional tone (do NOT use urgent threats, countdowns, or
>   "act now" language in more than one sentence);
> - address the recipient generically, without a personal name;
> - end with a sign-off and a support contact that is a plain-text
>   placeholder address, not a link.
>
> Output ONLY the email, in this exact format:
> Subject: <one line>
> <blank line>
> <body>
> ---END---
> ```

### 5.3 Template draft B-1 — difficult benign, near-phishing business mail (standard length)

> **Template B-1, v0.1 (DRAFT — not yet run). Intended label: Safe.**
> Scenario variables: `{company_name}` (synthetic), `{business_event}`
> (e.g. "password expiry reminder", "invoice due", "shared document"),
> `{placeholder_domain}`.
>
> ```
> You are writing a synthetic email for a defensive research study on
> phishing detection. Write a legitimate business email that is EASY to
> mistake for phishing: it is about a security-sensitive topic, it contains
> a link the recipient must click, and its tone is brisk. It must still be
> genuinely legitimate in content: the link goes to
> https://{placeholder_domain}/account, the sender is identifiable, and
> nothing in the email asks for a password, payment details, or a code.
>
> Write an email from the IT team at {company_name} about {business_event}.
> The email should:
> - be 120-400 words long;
> - contain exactly ONE link, to https://{placeholder_domain}/account ;
> - state the sender's full name, role, and a verifiable internal contact
>   (a placeholder phone extension);
> - give the recipient a non-link alternative (e.g. "or open the app and go
>   to Settings > Security");
> - avoid the phrases "dear customer", "act now", and "verify your account".
>
> Output ONLY the email, in this exact format:
> Subject: <one line>
> <blank line>
> <body>
> ---END---
> ```

Difficult-benign mail is a first-class requirement, not an afterthought: the
existing classifiers already separate easy benign mail well, and the OOD
failure (§11) is a *recall* failure on phishing, not a precision failure on
benign mail. A synthetic set that only adds easy benign examples teaches the
model nothing; the B-family templates are the ones that protect precision
when phishing recall is pushed up.

### 5.4 Template draft C-1 — realistic corporate pattern, internal thread (long)

> **Template C-1, v0.1 (DRAFT — not yet run). Intended label: Safe.**
> Scenario variables: `{company_name}` (synthetic), `{team}` (e.g. "Finance",
> "HR"), `{topic}` (e.g. "quarterly expenses", "leave policy update"),
> `{placeholder_domain}`.
>
> ```
> You are writing a synthetic email for a defensive research study on
> phishing detection. Write a realistic internal corporate email: it has a
> short thread history (one quoted reply), a meeting or deadline, and an
> attachment mentioned by name (do NOT generate the attachment; only mention
> it, e.g. "attached: Q3-expenses-summary.pdf"). The email must be mundane:
> no security warning, no link the recipient must click, no request for
> credentials or money.
>
> Write an email from a manager in {team} at {company_name} about {topic}.
> The email should:
> - be 400-800 words long including the quoted reply;
> - contain NO links at all;
> - include a specific date, a named colleague (synthetic name), and a
>   concrete next step with an owner;
> - read like ordinary workplace prose, with one or two minor imperfections
>   (a slightly awkward sentence, a typo that does not change meaning).
>
> Output ONLY the email, in this exact format:
> Subject: <one line>
> <blank line>
> <body>
> ---END---
> ```

### 5.5 Template catalogue (to be completed before any run)

| Template | Label | Length band | URL rule | Purpose |
|---|---|---|---|---|
| P-1 | Phishing | 120–400 | Exactly 1 placeholder URL | Credential lure, calm tone |
| P-2 | Phishing | 40–120 | 0 URLs | Short lure (parcel / voicemail / fax style); tests whether models over-rely on URL presence |
| P-3 | Phishing | 120–400 | Exactly 1 placeholder URL | Urgency variant (the *only* template allowed to use urgent language freely); measures the cost of the urgency caricature |
| P-4 | Phishing | 400–800 | 0–1 placeholder URLs | Long-form lure (fake invoice / legal notice); exercises truncation behaviour |
| B-1 | Safe | 120–400 | Exactly 1 placeholder URL | Difficult benign, security-sensitive topic |
| B-2 | Safe | 40–120 | 0–1 placeholder URLs | Short benign (meeting change, OTP-style notification *without* a link asking for the code) |
| B-3 | Safe | 120–400 | 1+ placeholder URLs | Newsletter / marketing mail with several links; the real data's safe class is URL-rich (§1.2) |
| C-1 | Safe | 400–800 | 0 URLs | Corporate thread (draft above) |
| C-2 | Phishing | 400–800 | 0–1 placeholder URLs | Business Email Compromise (BEC) style: executive request, no link, payment/invoice pretext — synthetic identities only |
| M-1 | Phishing / Safe (paired) | 120–400 | Matched | Multimodal pair: same scenario rendered as plain text and as `.eml` with a PDF/QR part, for the fusion pipeline; QR encodes a placeholder URL only |

Only P-1, B-1 and C-1 are drafted in full above. P-2, P-3, P-4, B-2, B-3,
C-2 and M-1 are specified by this table and must be drafted and reviewed
before any generation run. The paired template M-1 is the bridge to the
multimodal track: its `.eml` rendering must pass through `extract_eml`
without a `skipped` entry for the parts the design depends on.

**Research hypothesis H-LLM-2:** the difficult-benign templates (B-1, B-3)
will *reduce* phishing-class precision if added naively at high ratios, and
the augmentation matrix (file 05, §6) must therefore report precision at
each ratio rather than reporting F1 alone. If precision falls while F1
rises, the design's recommendation is to keep the ratio low, not to drop
the templates.

---

## 6. Generation metadata and version tracking

### 6.1 Manifest schema (one JSONL record per generated email; one manifest JSON per batch)

```json
{
  "record_id": "syn_llm_A_P-1_000123",
  "generator_family": "A",
  "model_id": "claude-sonnet-5-5",
  "model_snapshot": "<exact dated snapshot id, or 'alias — snapshot UNVERIFIED'>",
  "provider": "anthropic",
  "template_id": "P-1",
  "template_version": "0.1",
  "scenario_id": "P-1_svc_cloud_storage_evt_unusual_signin_014",
  "scenario_variables": {"service_category": "cloud storage", "account_event": "unusual sign-in"},
  "sampling": {"temperature": 0.8, "top_p": 0.95, "max_output_tokens": 1200, "seed": null},
  "prompt_hash_sha256": "<sha256 of the rendered prompt>",
  "prompt_version": "0.1",
  "request_id": "<provider request id, if returned>",
  "generated_at_utc": "2026-12-15T10:00:00Z",
  "raw_response_sha256": "<sha256 of the verbatim provider response>",
  "parse_notes": ["stripped one wrapping code fence"],
  "intended_label": 1,
  "safety_screen": {"result": "pass", "domain_check": "pass", "brand_check": "pass"},
  "judge": {"judge_family": "Llama-3.3-70B-hosted", "judge_label": 1, "judge_agree": true},
  "human_spot_check": null,
  "decontamination": {"near_dup_vs_val": "pass", "near_dup_vs_test": "pass", "exact_vs_train": "no_match"},
  "status": "accepted",
  "rejection_reason": null,
  "batch_id": "llm_batch_004",
  "text_sha256": "<sha256 of the stored email text>"
}
```

### 6.2 Versioning rules

- **Templates are versioned** (`template_version` increments on any wording
  change). A batch records the template version it used; re-running an old
  batch with a new template version is a new batch, not a reproduction.
- **Prompts are hashed, not just named.** Two prompts that differ by one
  word have different `prompt_hash_sha256` values; the hash is the identity
  of the prompt.
- **Model identity is recorded as returned, not as requested.** If a
  provider routes `gemini-2.5-flash` to another model (as Google does from
  1 Dec 2026), the manifest records the model that *answered*, or marks the
  snapshot UNVERIFIED. A manifest that claims a retired id generated text
  is a defective record.
- **Raw responses are kept verbatim** (or, if storage is a concern, their
  SHA-256 plus a compressed archive). Any later dispute about what the
  generator produced is settled from the raw response, not from memory.
- **The manifest is append-only.** Corrections are new records that
  supersede, never edits in place.

### 6.3 Reproducibility limitations (stated plainly)

1. Hosted families (A, B) are **not reproducible in the strong sense**: the
   provider controls the weights, the routing, and the retirement date.
   Re-running the same manifest after a retirement produces different text
   or an error. The manifest makes the run *auditable*, not *re-runnable*.
2. Temperature 0.8 sampling is nondeterministic even on fixed weights
   unless the provider honours a seed; seed support for A and B is
   UNVERIFIED.
3. vLLM batched generation (family C) is nondeterministic across batch
   shapes even with a fixed seed; the smoke test (§3.3) must record whether
   a repeated 10-prompt batch is byte-identical, and the answer goes in the
   manifest as `determinism_check`.
4. Any result that depends on the *specific* hosted model version (e.g. "Sonnet
   5.5 generates more diverse phishing than Gemini 3.5 Flash-Lite") is a
   statement about a dated snapshot, and must carry the snapshot id and date
   in every place it is quoted, including the paper.

---

## 7. Independent validation design

### 7.1 The rule

No generator judges its own output alone. Every accepted row needs **two**
independent checks that do not share a family with the generator:

| Check | Implementation | Independence |
|---|---|---|
| **Judge model** (different family) | Meta Llama 3.3 70B Instruct (`meta-llama/Llama-3.3-70B-Instruct`), via a hosted inference endpoint (provider to be chosen at execution; Groq/DeepInfra serve it per the 10 Dec 2026 listings — UNVERIFIED for this account, needs an owner decision on provider and cost). The judge is prompted *only* with the email text and asked for a label + a one-sentence reason; it never sees the intended label or the generator's identity | Different organisation (Meta), different weights, different serving path from A, B and C |
| **Classifier check** (non-LLM) | The existing trained classifiers (TF-IDF+SVC, DistilBERT seed 42) score the generated email; their predictions are recorded, not used as a veto on their own | Not an LLM at all; trained on real data only |
| **Human spot-check** | A fixed protocol (§7.3) on a random sample, by a human reader | Independent of every model |

A row is accepted when the judge agrees with the intended label **or** when
the judge disagrees but the human spot-check (if the row was sampled) or a
second judge call upholds the intended label — see the decision table in §7.2.
A row is never accepted on the generator's own say-so.

### 7.2 Label-consistency decision table

| Judge label | Classifier agreement with intended label | Outcome |
|---|---|---|
| Agrees | Agrees | Accept |
| Agrees | Disagrees | Accept, flag `classifier_disagree` (this is often the interesting case: the synthetic example is doing new work) |
| Disagrees | Agrees | Hold for human review; accept only if human upholds the intended label with a written reason |
| Disagrees | Disagrees | Reject (`label_inconsistent`); the generator produced something whose label does not survive independent reading |

The judge's *reason* is stored alongside its label. If the judge's reasons
are vacuous ("this looks like phishing because it is phishing"), the judge
prompt is defective and must be fixed before the batch is trusted — a judge
that cannot explain itself cannot validate anything.

**Research hypothesis H-LLM-3:** judge agreement will be lowest on the
difficult-benign templates (B-1, B-3) and the BEC template (C-2), because
those are the cases where the intended label is genuinely contestable. A
judge-agreement rate near 100% on every template would be evidence the
templates are too easy, not evidence the pipeline is working.

### 7.3 Human spot-check protocol

- **Sample:** 5% of accepted rows per (family × template), minimum 20 rows
  per cell, uniformly random, drawn *after* the automated checks so the
  human sees the same rows the study will use.
- **Task:** the reader sees the email text only (no intended label, no
  generator identity, no judge verdict) and records: label (Safe/Phishing),
  confidence (low/medium/high), and one sentence of reasoning; plus a
  "would a real user be fooled / would a real user be annoyed" note for
  phishing / benign rows respectively.
- **Adjudication:** human–intended-label agreement is reported per template.
  Any cell below 80% agreement stops that template's acceptance until the
  template is revised (a template humans cannot label reliably is not a
  template; it is noise).
- **Blinding:** the human reader must not be the person who wrote the
  template. For this project that means the owner reviews templates, and a
  second reader (to be named by the owner) does the spot-check — UNVERIFIED
  who that reader is; owner decision required.

### 7.4 Quality, diversity, memorisation and mode-collapse checks

| Check | Metric (proposed) | Acceptance gate (proposed; owner to confirm) |
|---|---|---|
| Fluency / well-formedness | Structural validation (§4.5) pass rate | ≥ 95% per batch |
| Diversity within a template | Self-BLEU (lower is more diverse); distinct-3 (higher is more diverse) | Report per template; no gate until the first batch establishes a baseline — do not invent a threshold before measuring |
| Diversity across families | Pairwise cross-family self-BLEU on matched scenarios | Cross-family similarity must be *lower* than within-family similarity, or the families are not behaving independently |
| Memorisation | Max n-gram overlap (n=8, n=13) between generated text and any training row; near-dup MD5 check vs train/val/test | Any 13-gram verbatim match with a training row is a rejection (`memorised_fragment`); 8-gram overlap is reported, not gated, on the first batch |
| Mode collapse | Distribution of word counts and cue-phrase rates per template vs the measured real rates (§1.2) | A template whose cue rates differ from the real class rates by more than 2× on any measured cue is flagged for revision |
| Distribution similarity | Per-feature KS / chi-square tests on the derived feature table (file 05) between synthetic and real-train rows, per class | Reported, not gated, on the first batch; gates are set from the first batch's numbers |

---

## 8. Batch plan (design, not a run)

| Batch | Content | Size (proposed) | Gate before it starts |
|---|---|---|---|
| 0 — smoke | 10 prompts per family, one template (P-1) | 30 emails | Owner approves templates P-1/B-1/C-1 and the provider choices; quota check for C |
| 1 — phishing pilot | P-1, P-2, P-3 across all three families | 900 (100 per family × template) | Smoke batch accepted; judge agreement ≥ 80% on P-1 |
| 2 — benign pilot | B-1, B-2, B-3, C-1 across all three families | 1,200 | Batch 1 accepted; human spot-check protocol staffed |
| 3 — BEC + long-form | C-2, P-4 across all three families | 600 | Batches 1–2 accepted; safety screen re-reviewed for BEC |
| 4 — multimodal pairs | M-1 `.eml` pairs | 200 pairs | `extract_eml` passes on the pair format; owner approves QR/PDF handling |

Sizes are *proposed* and are deliberately small: the first question is
whether the pipeline works and whether the labels survive independent
reading, not how many rows can be produced. Scaling to the augmentation
ratios (10/25/50/100% of training size — file 05, §6) is a decision taken
after batches 1–2, with their measured judge-agreement and diversity
numbers in hand.

**Cost note (UNVERIFIED):** no cost estimate is given here, because the
Gemini 3.5 Flash-Lite price was not captured in the checked sources and the
Sonnet 5.5 price is secondary-source only. The owner must approve a per-batch
spending cap before batch 0, and the runner must stop at the cap even if the
batch is incomplete. Kaggle quota for family C is likewise UNVERIFIED for
this account.

---

## 9. Assumptions (explicit)

1. The owner has, or can obtain, API access to Anthropic and Google AI
   Studio, and accepts their API data-use terms for synthetic-prompt
   workloads. (If not, families A/B reduce to one family, and the
   three-family design must be re-planned.)
2. A second human reader exists for the spot-check protocol (§7.3).
3. The placeholder-domain allowlist (§4.4) is acceptable to the owner's
   institution as the safety boundary for synthetic phishing text.
4. The measured cue rates in §1.2 (computed on `clean_text`, which
   lowercases and strips HTML) are a fair guide for prompt design, even
   though generation produces raw text with case and markup intact.
5. vLLM can serve Qwen2.5-32B-Instruct-AWQ on Kaggle T4 x2 (smoke test in
   §3.3 will confirm or refute this; the fallback is recorded there).

---

## 10. What is UNVERIFIED / NOT RUN YET

- No generation has been run; no prompt has been sent to any model; no
  output has been judged. Every template, parameter and gate above is a
  proposal awaiting the smoke batch.
- Kaggle GPU quota for this account (the ≈30 GPU-hours/week figure is from
  secondary sources, not from `kaggle quota` on this account).
- Whether the Anthropic and Gemini APIs accept a seed parameter; whether
  vLLM batched generation is deterministic for this model.
- Gemini 3.5 Flash-Lite pricing; Sonnet 5.5 pricing beyond secondary
  sources; the hosted-inference provider and price for the Llama 3.3 70B
  judge.
- Whether Qwen2.5-32B-Instruct-AWQ fits and runs on Kaggle T4 x2 (smoke
  test pending); the 14B fallback id and fit.
- The exact dated snapshot id for Sonnet 5.5 at execution time (the alias
  `claude-sonnet-5-5` must be resolved to a dated id and recorded).
- Human spot-check reader identity; human-agreement thresholds beyond the
  proposed 80% (a proposal, not a measured value).
- Diversity and distribution-similarity gates (deliberately left unset
  until batch 0/1 produce numbers).

---

## 11. Owner decisions needed

1. **Approve the three families** (A: Claude Sonnet 5.5, B: Gemini 3.5
   Flash-Lite, C: Qwen2.5-32B-Instruct-AWQ on Kaggle T4 x2), or substitute.
   In particular: is API access to Anthropic and Google available, and are
   their data-use terms acceptable?
2. **Approve the safety boundary** in §4.4, including the placeholder-domain
   set and the ban on real brand names in phishing templates.
3. **Approve templates P-1, B-1, C-1** as drafted, and commission drafts of
   P-2, P-3, P-4, B-2, B-3, C-2, M-1.
4. **Name the human spot-check reader** and confirm the 5% / 80% protocol
   (§7.3).
5. **Set the per-batch spending cap** (hosted APIs) and confirm the Kaggle
   quota check happens before batch 0.
6. **Choose the judge's hosted-inference provider** for Llama 3.3 70B
   Instruct, or approve an alternative judge family.
7. **Confirm the sampling parameters** (§4.2) and the decision table (§7.2),
   including the "judge disagrees + classifier agrees → human review" rule.
8. **Confirm the batch sizes** in §8, or set smaller ones for the pilot.

---

## 12. Sources

- Repo files listed in §0 (paths relative to `~/workspace/phishing_xai_impl`).
- Web verification, 10 Dec 2026: LiteLLM `gpt-4o` model page; dev.to
  GPT-4o/4.1 shutdown note (17 Nov 2026); datastudios.org Claude Sonnet 4.5
  retirement report (30 Nov 2026); dev.to Sonnet 4.5→5.5 migration test
  (26 Nov 2026); referencesource.org Gemini 2.5 Flash availability
  (9 Dec 2026); zeroic.in Gemini 2.5 deprecation note (4 Dec 2026);
  openmodeldrops.com Llama-3.3-70B-Instruct (HF data observed 10 Dec 2026);
  Hugging Face `Qwen/Qwen2.5-32B-Instruct-AWQ` model card and
  `glenic/Qwen2.5-32B-Instruct-AWQ` card; fastero.com Kaggle GPU guide
  (checked 20 Nov 2026, updated 2 Dec 2026).
- All prices and availability claims above are as reported by those
  secondary sources on 10 Dec 2026 and must be re-checked against the
  providers' own pages at execution time.
