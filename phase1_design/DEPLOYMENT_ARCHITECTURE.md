# 16 — Deployment Architecture (Phase 1 design)

**Project:** Phishing Email Detection with Explainable Transformers — Phase 1 design.
**Repo:** `~/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`.
**Status:** DRAFT design document. Architecture only. **No server code was written, no service was
built or deployed, no model was run.** Nothing in this document is a deployed system or a claim that
one exists.
**Date:** 10 December 2026.
**Naming note:** this work is **Phase 1 design**. The legacy directory
`results/reproducibility_phase1/phase2_configs/` is referred to only by path; its "phase2" name is
legacy and does not change the status of this work.

## 0. What was actually inspected

| Source | What it contributed |
|---|---|
| `src/phishing_xai/extract.py` | Extraction contract: `.eml` → `{body_text, parts, headers, links, flags, skipped}`; part kinds; safety limits (B5) |
| `src/phishing_xai/multimodal.py` | Fusion contract: `fuse_email`, weights, corroboration gate, `FusionConfig` defaults, overlay helpers |
| `src/phishing_xai/url_risk.py` | Static URL scoring: signals, weights, `UrlRiskConfig`, offline-only behaviour |
| `src/phishing_xai/checkpoint.py` | Fail-fast checkpoint gate (`require_checkpoint`, Kaggle sources, `--allow-pretrained-fallback`) |
| `src/phishing_xai/config.py` (`FusionConfig`, `XAIConfig`) | Fusion weights 0.45/0.20/0.20/0.15, threshold placeholder 0.5, high-confidence threshold 0.75, LITA α=0.5 default |
| `scripts/run_multimodal_predict.py` | End-to-end prediction path (scoring parts + context, fusion, `--explain` with LITA + overlays) |
| `scripts/run_multimodal_eval.py` | Ablations (a)–(d), validation-only threshold fitting, untrained-fallback labelling |
| `PHASE1_CONSISTENCY_AUDIT.md` + `PHASE1_DISCREPANCY_REGISTER.md` (D-01–D-18) | Verified latency values, D-13 second latency run, D-11 deployment-wording fix, limitations §F |
| `results/canonical_results.json` (482 records) | Verified latency, ECE, and OOD reference values cited in §6 |
| `results/splits.json` | Split sizes (train 11,215 / val 2,803 / test 3,495) |
| `requirements-lock.txt` | CPU environment actually pinned (Python 3.12.3, torch 2.15.0+cpu, transformers 5.23.0, scikit-learn 1.9.1) |

**What does not exist yet (verified by inspection): no deployment server exists in the repo.** There is
no HTTP service, no queue, no mail-gateway integration, no monitoring, no model registry, and no
audit-log store. Every component in §2 is therefore a design proposal mapped onto existing research
code, not a description of a running system. Where this document says "the system does X", read it as
"the proposed system must do X".

## 1. Purpose, scope, and the central warning

### 1.1 Purpose

Define a deployment architecture for phishing-email detection that reuses the existing research
pipeline (parsing, text classification, URL analysis, OCR/PDF/QR extraction, fusion, explanation)
without pretending the research pipeline is already a deployable service.

### 1.2 Scope

Inbound email → verdict + explanation → analyst review → audit log. Covered: ingestion, parsing,
classification, URL analysis, OCR/PDF/QR extraction, individual and hybrid/ensemble inference,
confidence calibration, versioned thresholds, explanations, analyst review, audit logs, monitoring,
model version management, failure modes and fallbacks. Not covered: mail-server administration,
user-account provisioning, legal/compliance review of blocking mail, and any integration with a
specific mail provider — all UNVERIFIED / out of scope and requiring separate decisions (§11).

### 1.3 Central warning (binding on all wording)

**Offline research performance does not guarantee deployment readiness.** The evidence:

- Best OOD F1 is 0.3112 (TF-IDF+LR on PhishNChips); RoBERTa recall on the same set is 0.0280 and
  DistilBERT recall is 0.0140. A model that misses ~97–99% of phishing on the best available modern
  set cannot be deployed as a primary detector on modern mail without a redesign of the operating
  point — and the known recalibration route (recall 0.81–0.85) costs FPR 0.35–0.70, which is not usable.
- The primary OOD set is synthetic stimuli around real URLs, not inbox mail; no verified real-world
  2023+ phishing+legit email-body corpus was found in two independent searches.
- Explanation faithfulness is low in absolute terms (RoBERTa LITA comprehensiveness 0.1055 /
  sufficiency 0.0809 at k=5, n=97); explanations must be presented as indicative, never as proof.
- The fusion threshold is a 0.5 PLACEHOLDER (never tuned on validation); the multimodal gain on n=96
  is not significant; leakage beyond hash grouping is UNVERIFIED (D-08).

Consequence: **the only deployment posture this architecture endorses at present is shadow /
advisory mode** (score mail, log verdicts, show them to an analyst, take no automated action — §9).
Any move to automated action requires the owner decisions in §11 and fresh evidence from the
evaluation protocol (draft `14_OOD_GENERALISATION_PROTOCOL.md`, TRACK 0–9).

## 2. Component architecture

```
                        ┌─────────────────────────────────────────────────┐
                        │                  INGESTION                    │
                        │  mail source → intake queue → .eml store     │
                        │  (dedupe by Message-ID; quarantine on parse │
                        │   failure — never drop silently)              │
                        └───────────────┬─────────────────────────────────┘
                                        │ .eml bytes
                        ┌───────────────▼─────────────────────────────────┐
                        │              EXTRACTION  (extract.py)           │
                        │  extract_eml → body_text, parts (subject,     │
                        │  image, pdf_text, pdf_ocr, pdf_image, qr,     │
                        │  html_text, hidden_text, docx, zip_listing,   │
                        │  svg_text, attachment_text), headers (SPF/    │
                        │  DKIM/DMARC, Reply-To), links, flags, skipped │
                        └───────────────┬─────────────────────────────────┘
                                        │ extraction dict
              ┌─────────────────────────┼─────────────────────────┐
              │                         │                         │
   ┌──────────▼──────────┐  ┌───────────▼───────────┐  ┌────────▼────────┐
   │  URL ANALYSIS       │  │  TEXT SCORING         │  │  OCR / PDF / QR │
   │  (url_risk.py)      │  │  Stage 1 + Stage 2  │  │  (extract.py)   │
   │  score_url per URL; │  │  (§4, §5)             │  │  OCR text, QR   │
   │  worst-URL summary  │  │                       │  │  payloads, PDF  │
   │  static only — no   │  │                       │  │  text layer     │
   │  URL ever fetched   │  │                       │  │                 │
   └──────────┬──────────┘  └───────────┬───────────┘  └────────┬────────┘
              │                         │                         │
              └─────────────────────────┼─────────────────────────┘
                                        │ per-part scores, url_score, flag_score
                        ┌───────────────▼─────────────────────────────────┐
                        │              FUSION  (multimodal.py)           │
                        │  fuse_email: weighted (0.45/0.20/0.20/0.15) + │
                        │  corroboration gate; max-rule baseline kept    │
                        │  for comparison only, never for decisions      │
                        └───────────────┬─────────────────────────────────┘
                                        │ fused score, verdict, reasons
                        ┌───────────────▼─────────────────────────────────┐
                        │        CALIBRATION + THRESHOLDS (§7)           │
                        │  calibrated P(phishing); versioned threshold   │
                        │  config; routing decision (§4)                 │
                        └───────────────┬─────────────────────────────────┘
                                        │
              ┌─────────────────────────┼─────────────────────────┐
              │                         │                         │
   ┌──────────▼──────────┐  ┌───────────▼───────────┐  ┌────────▼────────┐
   │  EXPLANATION        │  │  ANALYST REVIEW       │  │  AUDIT LOG +    │
   │  (§8) LITA/LIME/TI  │  │  (§9) queue, labels,  │  │  MONITORING     │
   │  + overlays; async  │  │  feedback loop        │  │  (§10) metrics, │
   │  only, never on the │  │                       │  │  drift, alerts  │
   │  verdict path       │  │                       │  │                 │
   └─────────────────────┘  └───────────────────────┘  └─────────────────┘
```

### 2.1 Ingestion

- **Input:** one `.eml` per email (the only input format `extract_eml` accepts). Any mail source must
  deliver RFC 5322 messages; format conversion is the integrator's job and is NOT designed here.
- **Dedupe:** by Message-ID where present; identical Message-ID + identical body hash → single
  processing, count recorded. (Message-ID can be absent or forged; the dedupe key and its failure
  mode are recorded per email, not assumed.)
- **Quarantine, not drop:** an email that fails to parse is quarantined with the parse error and a
  null verdict (`verdict: "unprocessed"`, reason recorded). It is never silently dropped and never
  scored as Safe.
- **PII handling:** raw `.eml` retention, retention period, and access control are UNVERIFIED and
  require an owner decision (§11). The architecture stores the extraction dict and the verdict
  separately from raw bytes so retention policies can differ; it does not set the policy.

### 2.2 Email parsing — `src/phishing_xai/extract.py` (existing)

The extractor is the single parsing contract for the whole system. Its behaviour is already fixed
and is reused unchanged:

- **Output shape:** `{body_text, parts, headers, links, flags, skipped}`. `body_text` is visible
  plain-text/HTML body only; Subject is a separate `subject` part and is never folded into
  `body_text` silently.
- **Part kinds:** `body_text, subject, image, pdf_text, pdf_ocr, pdf_image, qr, html_text,
  hidden_text, docx, zip_listing, svg_text, attachment_text`. Each part carries `kind, filename,
  text, boxes, qr_urls, page`.
- **Hidden text** (`display:none`, `visibility:hidden`, `font-size:0`, white-on-white) is NEVER
  silently dropped and NEVER mixed into the scored `body_text`; it gets its own part plus a flag.
  This is a security property of the design: hidden text is evidence, and mixing it into the body
  would let an attacker dilute the visible-text score.
- **Headers:** Subject, From, Reply-To, Return-Path, Message-ID (+ domain), loosely parsed SPF /
  DKIM / DMARC verdicts from Authentication-Results. Note: these verdicts are only as trustworthy
  as the Authentication-Results header the receiving infrastructure wrote; the design records the
  raw header alongside the parsed verdicts.
- **Safety limits (B5, module constants, enforced by skip-and-record, never by crashing):**
  15 MB per attachment, 20 PDF pages, 50 parts per email, Pillow decompression-bomb pixel cap,
  500 ZIP members, 100 MB total uncompressed ZIP, nested-message depth 3, OCR budget 30 s per part
  (documented budget; no signal-based timeout — the caller enforces it with a worker timeout).
  Every skip is recorded in `skipped` with `{part, reason}` and the skip list is part of the audit
  record (§10): a verdict on a partially-extracted email must say so.
- **Static only:** no URL in the email, QR code, or PDF is ever fetched or visited.

**Design gaps in the existing extractor (carried as limitations, not fixed here):** OCR depends on a
Tesseract binary being present (missing binary → empty OCR text with a warning, recorded as skipped);
QR decoding depends on pyzbar/OpenCV; PDF rendering for overlays depends on PyMuPDF. The deployment
must treat "OCR unavailable" as a degraded mode (§9.3), not as "no image content".

### 2.3 Text classification

- **Scorers:** the six existing scorers — RoBERTa, DistilBERT, BiLSTM, CNN, TF-IDF+LR, TF-IDF+SVC —
  loaded through the existing `baselines.load_scorer` / `model.load_tokenizer_and_model` paths.
  No new model is introduced by this architecture.
- **What is scored:** every part (via `part_id`, canonical `<kind>[:<filename>][#p<page>]`) plus the
  concatenated context built by `build_concatenated_context` (sections in order `[SUBJECT] [BODY]
  [HIDDEN] [OCR] [PDF] [ATTACHMENT] [QR_URL]`, truncated to the model window — 512 tokens for
  RoBERTa, 256 for DistilBERT in the existing runs; the per-model window is a versioned config
  value, §7). Empty/whitespace-only texts score 0.0 without calling the scorer.
- **Truncation is a recorded property:** a 512-token window truncates long emails; the truncated
  fraction is recorded per email. A verdict on a heavily truncated email is flagged in the analyst
  view (§9). The truncation behaviour is NOT redesigned here (long-email handling is an open
  decision, §11).

### 2.4 URL analysis — `src/phishing_xai/url_risk.py` (existing)

- **Static lexical scoring only.** `score_url` uses scheme, IP host, `@`, punycode/non-ASCII,
  suspicious TLD, shortener, http-vs-https, subdomain count, hyphens, brand mismatch against a
  22-brand table, generic lure words in subdomains, high-entropy tokens, and a QR-only bump
  (+0.10). Weights live in `UrlRiskConfig`; the email's `url_score` is the worst (max) single-URL
  score. No DNS lookup, no fetch, no reputation feed.
- **Known limits (design constraints):** the brand table is a fixed 22-brand heuristic list, not a
  blocklist and not exhaustive — a phishing URL impersonating a brand outside the table gets no
  brand-mismatch signal. The registered-domain fallback (last two labels, small multi-label suffix
  set) can mis-count subdomains by one label for obscure public suffixes. The suspicious-TLD list
  is heuristic. **URL risk is therefore a supporting channel (weight 0.20 in fusion), never a
  standalone verdict.** Adding a reputation feed or a learned URL model is an explicit future
  decision (§11), not part of this architecture.
- **QR URLs** are scored with `in_qr=True` (a QR code hides the link from the reader). PDF
  hyperlinks stored in the `qr_urls` slot of `pdf_text`/`pdf_ocr` parts are plain links and are
  scored with `in_qr=False` — the distinction is load-bearing and must be preserved by any
  reimplementation.

### 2.5 OCR / PDF / QR extraction — `src/phishing_xai/extract.py` (existing)

- **Images:** OCR via Tesseract (deterministic preprocessing variants, original first), QR decode via
  pyzbar then OpenCV fallback. A QR payload produces both an `image` part and a `qr` part.
- **PDFs:** text layer via pdfplumber per page; pages without text are rendered (PyMuPDF, 200 dpi)
  and OCR'd; embedded images on every page are extracted and OCR'd/QR-decoded even when the page
  has a text layer (`pdf_image` parts), with near-duplicate embedded-image text (token Jaccard
  ≥ 0.8 vs page text) skipped as a duplicate unless it carries a QR code.
- **Attachments:** `.docx` text + links, `.zip` member listing only (members are NEVER extracted),
  `.svg` text + links (scripts dropped, never executed), plain-text attachments. Risky ZIP members
  (double extensions, `.exe/.js/.scr/.iso/.img/.lnk/.hta`) raise flags.
- **Failure semantics:** every extraction failure is a recorded skip, never a crash and never a
  silent omission. The verdict record carries the skip list so an analyst can see what was not
  examined.

### 2.6 Individual and hybrid / ensemble inference

Two inference modes, both already implemented in research code; the architecture assigns them
different roles:

| Mode | Implementation | Role in deployment |
|---|---|---|
| Individual scorer | One model scored on the concatenated context and/or per part | Stage 1 triage (§4); per-model scores retained for audit and for the ensemble |
| Hybrid / ensemble | `multimodal.fuse_email` (weighted fusion) over context + max part + URL + flags, with corroboration gate | Stage 2 decision (§4); the only mode that may produce a Phishing verdict |
| Baseline (comparison only) | `fusion="max"` — verdict flips if ANY part scores ≥ threshold | Research comparison only. **Never used for a deployment decision**: it is recall-heavy and precision-poor by construction, and ignores URL/flag/context evidence. |

**Fusion contract (existing, reused unchanged):** weighted final score =
0.45·context + 0.20·max-part + 0.20·URL + 0.15·flags. Corroboration gate: a Phishing verdict
additionally requires ≥ 2 of the 3 channels (context, max part, URL) at/above 0.5, or one channel
plus flag score ≥ 0.30, or a fused score ≥ 0.75 (high-confidence threshold). A fused score above
the decision threshold without corroboration stays Safe, with the reason recorded. The fusion
weights, the gate, and the 0.75 high-confidence threshold are versioned config values (§7); changing
them is a config change with a recorded rationale, never a silent edit.

**Ensemble across models (design, NOT yet implemented):** the architecture provides for a
cross-model ensemble (e.g. DistilBERT + RoBERTa + TF-IDF+LR) as a Stage 2 option, but no ensemble
method is specified here — method selection (voting, stacking, score averaging, precision-first
ladder) is an open decision to be settled by the evaluation protocol (draft 14, TRACK 9) before any
ensemble is deployed. Until then, Stage 2 uses the single-scorer fusion above.

## 3. Data flow and storage (proposed)

| Store | Contents | Notes |
|---|---|---|
| Intake queue | Raw `.eml` bytes + intake metadata (received time, source, Message-ID) | Bounded queue; back-pressure behaviour defined in §9.3 (shed load by delaying, never by skipping verdicts silently) |
| Extraction store | Extraction dict per email (parts, headers, links, flags, skipped) | Keyed by email ID; OCR text included (it is evidence) |
| Prediction store | Per-part scores, context score, URL/flag scores, fused score, verdict, threshold + config versions, checkpoint hashes, timestamps | Append-only; predictions are never overwritten by a re-score — a re-score is a new record |
| Explanation store | LITA/LIME/TI outputs + overlay images, linked to the prediction record | Generated asynchronously (§8); absence of an explanation never blocks a verdict |
| Audit log | One record per email per stage transition (§10) | Append-only, tamper-evident by design intent (mechanism TBD — §11) |
| Model registry | Model version records (§7.3): checkpoint hash, config, thresholds, evaluation summary, status (shadow / candidate / live / retired) | Checkpoints stored OUTSIDE Git, per the reproducibility plan (draft 17) |

No database technology is prescribed. The choice (and the PII/retention policy) is an owner decision
(§11). What is prescribed is the record shape: every verdict must be reconstructable from the
prediction store + the registry entry it cites, without access to the live service.

## 4. Two-stage inference design

### 4.1 The routing rule (binding)

> **Stage 1 (fast triage) scores every email with the cheap scorer. Stage 2 (expensive ensemble)
> runs only for emails Stage 1 cannot decide confidently. A Phishing verdict may only come from
> Stage 2 (or from a Stage 1 score above the high-confidence threshold with corroboration, §4.3).
> A Safe verdict may only be issued after Stage 2, or by a Stage 1 score below the low-confidence
> threshold. Everything in between goes to Stage 2 or to analyst review — never to a default.**

Concretely, with the calibrated Stage 1 score `s` (calibrated P(phishing), §7.1) and two versioned
cut points `T_low` and `T_high` (fitted on validation only, never on test or OOD, never on live mail):

| Stage 1 score | Route |
|---|---|
| `s < T_low` | **Safe (Stage 1 only).** Low-confidence band. Recorded as a Stage 1 Safe with the score and threshold version. |
| `T_low ≤ s < T_high` | **Stage 2.** Full pipeline: all scorers, fusion, URL + flags, explanation queued. |
| `s ≥ T_high` | **Stage 2 (fast path).** Still runs Stage 2 — a single cheap scorer never issues a Phishing verdict on its own. Stage 2 confirms or overturns; disagreement is logged and routed to analyst review (§9). |

`T_low` and `T_high` do not exist yet: their values must be fitted on the validation split and
approved before deployment (open decision, §11). The routing rule above is the design; the numbers
are not.

### 4.2 Stage 1 — fast first-stage model

- **Scorer:** TF-IDF+LR (CPU 1.09 ms/email, verified 2026-11-19 rerun) is the proposed Stage 1
  scorer: it is the cheapest verified scorer, the best OOD F1 (0.3112) of any model on PhishNChips,
  and CPU-only. Alternative Stage 1 scorer: DistilBERT on GPU (9.07 ms) if a GPU is provisioned —
  but that choice changes the cost model (§6) and is a deployment decision, not a default.
- **Input:** body + subject text only (no OCR, no PDF, no QR, no URL scoring in Stage 1). Stage 1
  is deliberately blind to attachments: its job is triage, not a verdict.
- **Output:** calibrated score + routing decision. Stage 1 scores are logged for every email (they
  are the baseline against which Stage 2's added value is measured).
- **Failure:** if Stage 1 fails (model load error, timeout), the email goes to Stage 2 directly
  (fail-open to the expensive path, never fail-closed to Safe). See §9.3.

### 4.3 Stage 2 — expensive second-stage ensemble

- **Runs:** full extraction (all parts), all available scorers on parts + concatenated context,
  URL risk on every URL, flag scoring, weighted fusion with corroboration gate.
- **Verdict rule:** Phishing iff fused score ≥ versioned threshold AND corroborated (§2.6). Safe
  otherwise. The fused score, the per-channel contributions, the corroboration result, and the
  most-contributing modality are all recorded.
- **Explanation:** queued asynchronously (§8). The verdict does not wait for the explanation.
- **Disagreement handling:** if Stage 1 and Stage 2 disagree (Stage 1 high / Stage 2 Safe, or
  Stage 1 low / Stage 2 Phishing), the email is flagged `stage_disagreement: true` and routed to
  analyst review. Disagreement rate is a monitored metric (§10).

### 4.4 What the two-stage design does NOT do

- It does not make the OOD problem go away: Stage 1 (TF-IDF+LR) recall on PhishNChips is 0.185 and
  Stage 2 (RoBERTa) recall is 0.0280. Two stages of models that both miss modern phishing still
  miss modern phishing. The architecture bounds cost; it does not fix generalisation.
- It does not set the operating point: the recall floor (0.85, per the precision-first ladder) and
  the thresholds are fitted on validation and approved by the owner. If no configuration meets the
  floor, the system stays in shadow mode (§9.1) — the architecture never lowers the floor silently
  to make a deployment look viable.

## 5. Latency budget

### 5.1 Verified per-email costs (from `results/canonical_results.json`; 2026-11-19 rerun unless noted)

| Component | Verified value | Source / status |
|---|---|---|
| TF-IDF+LR, CPU | 1.09 ms | 2026-11-19 rerun (the value cited in RESULTS.md and the paper) |
| RoBERTa, GPU | 15.50 ms | 2026-11-19 rerun |
| RoBERTa, CPU | 242.50 ms | 2026-11-19 rerun |
| DistilBERT, GPU | 9.07 ms | Second measurement run (DistilBERT evals kernel) |
| DistilBERT, CPU | 118.62 ms | Second measurement run (the stored 9.55 ms "CPU" value is a WITHDRAWN mislabelled GPU timing — D-12) |
| BiLSTM, GPU | 8.37 ms | 2026-11-19 rerun |
| BiLSTM, CPU | 19.90 ms | 2026-11-19 rerun |
| LITA explanation, RoBERTa | 30.87 s/email | 2026-11-19 rerun |
| LITA explanation, DistilBERT | 15.69 s/email | Measured (only measured DistilBERT figure; RoBERTa/BiLSTM LITA costs otherwise unrecorded in the legacy P2-05 config) |
| LITA-IG, BiLSTM | 1.87 s/email | Paper claim; provenance UNVERIFIED (D-16c) — second run measured 1.66 s; do not budget on 1.87 s |

**D-13 unresolved:** a second latency run (DistilBERT evals kernel) measured RoBERTa GPU 17.83 ms
(vs 15.50 ms) and CPU 234.58 ms (vs 242.50 ms), RoBERTa LITA 34.04 s (vs 30.87 s). Neither run is
declared canonical. The budget below uses the 2026-11-19 rerun values and carries a ±15% planning
margin; the D-13 resolution run (draft 14, TRACK 8) must replace these with a single canonical
measurement before any capacity commitment.

**NOT measured (UNVERIFIED / NOT RUN YET):** CNN latency (CPU 1.65 ms withdrawn, GPU 1.33 ms
unverified — no valid CNN latency exists); end-to-end per-email time (preprocessing + classification
+ explanation); P90/P95 latencies; batch-size 8/32 latencies; OCR time per image/PDF page; QR decode
time; extraction time per email. The budget table is therefore a planning estimate, not a capacity
guarantee.

### 5.2 Budget table (planning estimate, CPU deployment unless noted)

Assumptions (stated, §5.3): single email, batch size 1, median costs, extraction + OCR estimated
(not measured) and shown separately so the estimate stays honest.

| Path | Components (median) | Estimated total | Notes |
|---|---|---|---|
| Stage 1 only (Safe, low band) | TF-IDF+LR CPU 1.09 ms + parsing/extraction (unmeasured) | ~1 ms scoring + extraction | Cheapest path; extraction dominates and is unmeasured |
| Stage 2, DistilBERT fusion (GPU) | DistilBERT GPU 9.07 ms + TF-IDF+LR 1.09 ms + URL/flags (unmeasured, sub-ms scale expected — UNVERIFIED) + extraction/OCR (unmeasured) | ~10 ms scoring + extraction | Proposed default Stage 2 |
| Stage 2, RoBERTa fusion (GPU) | RoBERTa GPU 15.50 ms + TF-IDF+LR 1.09 ms + URL/flags + extraction/OCR | ~17 ms scoring + extraction | Higher cost, no demonstrated OOD advantage (RoBERTa OOD recall 0.0280) |
| Stage 2, CPU-only (no GPU) | RoBERTa CPU 242.50 ms or DistilBERT CPU 118.62 ms + LR 1.09 ms | ~120–245 ms scoring + extraction | Feasible for low volume; not for interactive use |
| Explanation (async, off the verdict path) | LITA RoBERTa 30.87 s / DistilBERT 15.69 s per email | 16–31 s, async | Never on the verdict path; see §8. Budgeted as a queue, not a latency |

### 5.3 Budget assumptions and what would invalidate them

1. Median, batch-1, single-email costs. Batching, concurrency, cold starts, and queueing are not
   in these numbers.
2. Extraction/OCR time is the largest unknown: a 20-page PDF with OCR could dominate the total.
   Any capacity claim made before extraction is measured is UNVERIFIED.
3. GPU numbers assume a Kaggle Tesla T4-class GPU (the environment the measurements were made in).
   A different GPU changes every GPU number; the GPU model is a versioned deployment parameter (§7).
4. The ±15% margin covers the D-13 run-to-run spread only; it does not cover hardware change,
   model change, or load.

### 5.4 GPU / CPU requirements (proposed)

| Deployment size | Proposed | Rationale |
|---|---|---|
| Shadow / advisory pilot (low volume) | CPU-only; DistilBERT CPU 118.62 ms + LR 1.09 ms | No GPU provisioning needed; interactive latency is not required in shadow mode |
| Full Stage 2 on GPU | 1 × T4-class GPU (or equivalent); CPU fallback to the CPU numbers above | GPU halves the transformer cost; the fallback path must be tested, not assumed |
| Explanation workers | Separate async workers (CPU or GPU); LITA is the bottleneck (16–31 s/email) | Explanation throughput, not verdict latency, sets the worker count; cap the explanation queue and sample (see §8) |

No GPU is required to run this architecture in shadow mode. A GPU is required only if the owner
wants Stage 2 transformer scoring at interactive latency — a decision, not a prerequisite.

## 6. Confidence calibration

- **Calibration is per-model and per-deployment, never global.** In-distribution ECE is 0.006–0.032;
  on PhishNChips it is 0.301–0.491. A calibrator fitted in-distribution does not transfer to OOD
  (draft 14, TRACK 4). The architecture therefore stores the calibrator version and the data it was
  fitted on alongside every calibrated score, and reports calibration metrics per deployment slice.
- **Method:** no recalibration method is endorsed yet (Platt / isotonic / temperature scaling are
  candidates to be tested per draft 14, TRACK 4). Until a method is tested and approved, scores are
  reported as raw model probabilities with the calibration status `uncalibrated` and the known ECE
  range stated. **Raw probabilities must never be presented to an analyst as calibrated
  probabilities.**
- **Thresholds are versioned, not fitted live.** Every threshold (decision threshold, `T_low`,
  `T_high`, fusion high-confidence threshold 0.75) lives in a versioned threshold config with:
  fitted-on dataset + split, fitting criterion (precision-first ladder, recall floor 0.85), fitted
  values, approval record, effective-from timestamp. A threshold change is a config deployment
  (§7.2), never an in-place edit.
- **Threshold transfer is a diagnostic, not a deployment mechanism.** Thresholds fitted on OOD data
  (as in the transfer analysis) are never deployed; they only measure how far the score distribution
  has shifted.

## 7. Versioning and model management

### 7.1 What is versioned (every versioned item carries an ID, a hash, and an effective range)

- Model checkpoints (SHA-256, per the reproducibility plan, draft 17; stored outside Git).
- Tokenizer version and model window (`max_length` per model).
- Fusion config (weights, corroboration gate, high-confidence threshold).
- Threshold config (§6).
- URL-risk config (`UrlRiskConfig` weights) and brand table version.
- Extraction config (safety limits B5, OCR/QR tool versions).
- Explanation config (explainer, α, k, LIME sample count — see §8).
- Environment lockfile (`requirements-lock.txt` lineage; GPU driver/CUDA versions for GPU deployments).

### 7.2 Promotion lifecycle

`shadow → candidate → live → retired`. Rules:

- A new model version enters as **shadow**: it scores live mail, takes no action, and its verdicts
  are compared against the live version and analyst labels for a pre-defined evaluation window.
- Promotion to **candidate** requires the evaluation-protocol acceptance criteria (draft 14) to be met
  on the shadow window, with the evidence filed in the registry.
- Promotion to **live** requires owner approval, recorded with the evidence reference.
- **Retired** versions are never deleted from the registry; their checkpoints remain retrievable for
  audit. Rollback is a registry operation (re-point the live pointer), not a redeploy.
- **No silent fallback:** if the live checkpoint is missing or fails to load, the service fails
  loudly (§9.3) — it never silently runs on untrained base weights.

### 7.3 Model registry (record shape, proposed)

Each registry entry: model name, version ID, checkpoint SHA-256 + storage location, tokenizer
version, training config reference, evaluation summary (in-distribution + OOD tables with evidence
labels), threshold config ID, status, promoted-by + date, retired-by + date (if any). The registry is
the single source of truth for "which model is live"; the service reads it at startup and on
explicit reload only.

## 8. Explanations

- **Explainability is asynchronous and advisory.** LITA (15.69 s/email DistilBERT; 30.87 s/email
  RoBERTa) is far too slow for the verdict path. Explanations are generated by async workers after
  the verdict, for (a) all Phishing verdicts, (b) all stage disagreements, (c) a sampled fraction of
  Safe verdicts (sampling rate versioned). The verdict never waits for the explanation.
- **Methods:** LIME, Transformers-Interpret (TI), LITA (α configurable; current default 0.5, but
  α=0.5 as "best balance" is FALSE on current numbers — RoBERTa comprehensiveness peaks at α=0.75
  and no selection criterion exists; the deployed α must be chosen per draft 14, TRACK 7, and
  recorded). A random baseline is computed in evaluation, not in deployment.
- **Presentation (binding):** explanations are shown with their faithfulness numbers and their
  limits. Absolute faithfulness is low (RoBERTa LITA comprehensiveness 0.1055 / sufficiency 0.0809
  at k=5, n=97); an explanation must never be presented as proof of why the model decided, and
  the top-k words must never be presented as the complete reason. Overlays (scanned-PDF pages, QR
  regions) are generated by the existing overlay helpers and stored with the explanation record.
- **What is NOT explained in deployment:** the URL-risk and flag channels have human-readable
  reasons by construction (each signal adds a reason string); those reasons are part of the verdict
  record directly, not via LITA.
- **Explanation cost control:** the explanation queue is bounded; when it fills, lower-priority
  items (sampled Safe verdicts) are dropped and the drop count is monitored (§10). Phishing
  verdicts are never dropped from the explanation queue.

## 9. Analyst review, failure modes, and fallbacks

### 9.1 Operating modes

| Mode | Automated action | Analyst role | When |
|---|---|---|---|
| **Shadow (endorsed now)** | None. Scores and verdicts are logged and shown; mail flows unchanged. | Reviews sampled verdicts, labels disagreements, builds the evaluation set for promotion decisions. | Current state and the only mode this architecture endorses without new evidence. |
| Advisory | Verdict + explanation shown inline (e.g. banner); no blocking, no quarantine. | Reviews flagged mail; feedback logged. | Requires owner decision + a defined false-positive budget (§11). |
| Automated action (block/quarantine) | System acts on Phishing verdicts. | Reviews appeals / false positives. | **NOT endorsed.** Requires the §11 decisions plus evidence that no current model meets the recall floor at a usable FPR — which is the opposite of the current evidence. |

### 9.2 Analyst review queue

- **Contents:** all Phishing verdicts, all stage disagreements, all unprocessed/quarantined emails,
  a sampled fraction of Safe verdicts, and any email where extraction was partial (non-empty
  `skipped` list).
- **Analyst actions:** confirm / overturn verdict (with reason), mark explanation quality, flag
  novel phishing patterns. Every action is logged with analyst ID and timestamp and feeds back
  into the evaluation set (labels are versioned; an overturned verdict does not rewrite history —
  it appends a correction record).
- **Feedback loop (design, not implemented):** analyst labels accumulate as a labelled set for
  future evaluation. They are NEVER used for training without a separate decision (training on
  analyst labels changes the training distribution and needs its own protocol).

### 9.3 Failure modes and fallbacks

| Failure | Detection | Fallback | Verdict |
|---|---|---|---|
| Checkpoint missing / corrupt | `require_checkpoint` at startup and before scoring; SHA-256 mismatch on load | **Fail loudly.** Service refuses to score; alert. Never fall back to untrained base weights for a reported verdict (the 2026-11-12 precedent: untrained fallback scored 0.43–0.44, all Safe — not valid results). A smoke test may use `--allow-pretrained-fallback` only with `untrained_fallback: true` recorded and numbers labelled NOT detection evidence. | No verdict; email queued for retry once the checkpoint is restored. |
| Model load / inference error | Exception + timeout on the scorer | Retry once on the same stage; then route to analyst review as unprocessed with the error recorded. | `unprocessed`, not Safe. |
| Extraction failure / partial extraction | Non-empty `skipped`; parse exception | Score what was extracted; record the skip list; route to analyst review if any part was skipped. Never present a verdict on a partially extracted email as if it were complete. | Verdict with `partial_extraction: true` flag, or `unprocessed` if the body itself failed. |
| OCR / QR tools unavailable | Tesseract/pyzbar/OpenCV missing at runtime | Extraction continues without OCR/QR; the email is flagged `ocr_unavailable: true` and routed to review if it has image/PDF attachments. | Verdict on text only, flagged. |
| URL-risk config / brand table stale | Registry version check | Continue with the recorded version; alert that the table is stale. A stale heuristic table is a known degradation, not a silent one. | Normal verdict; staleness recorded. |
| Explanation worker overload | Queue depth metric (§10) | Drop sampled-Safe explanations first; never drop Phishing explanations; alert on sustained overload. | Verdict unaffected (explanations are async). |
| Intake overload / back-pressure | Queue depth + latency metrics | Delay processing (queue grows); shed load only by explicit owner-approved policy (e.g. defer sampled-Safe Stage 2) — never by silently skipping verdicts. | Delayed verdict, never a missing verdict. |
| Calibration / threshold config missing | Startup validation against the registry | Refuse to start scoring; alert. | No verdict. |
| Stage 1 / Stage 2 disagreement | Comparison of stage verdicts | Route to analyst review; log as a disagreement for the monitoring dashboard. | Stage 2 verdict stands as the recorded verdict, marked `stage_disagreement: true`. |

**Fail-fast is a design principle, not a preference:** every fallback above either produces a
flagged verdict, an `unprocessed` record, or a loud refusal. There is no path in this architecture
where a missing model, a failed extraction, or a missing config silently becomes a Safe verdict.

## 10. Audit logs and monitoring

### 10.1 Audit log (per email, append-only)

Each email produces one audit record containing: email ID (Message-ID + intake hash), received
timestamp, extraction summary (parts by kind, skipped list), per-model scores + checkpoint hashes,
URL/flag scores + reasons, fused score + threshold + config versions, verdict + corroboration,
stage routing (`T_low`/`T_high` values used), explanation record link (or `pending`/`dropped`),
analyst actions (if any), processing durations per stage, and the model registry version in force.
The audit record is sufficient to reconstruct the verdict without the live service (draft 17
defines the paper trail for publication; the same principle applies operationally).

### 10.2 Monitoring (metrics, all with alert thresholds to be set at deployment time — values TBD, §11)

- **Volume:** emails/hour, Stage 2 fraction, explanation queue depth.
- **Quality:** verdict distribution (Phishing/Safe/unprocessed), stage-disagreement rate, analyst
  overturn rate (overall and per model version), FPR estimate on the analyst-labelled sample.
- **Performance:** per-stage latency (median, P90, P95 — P90/P95 are NOT measured yet and must be
  added by TRACK 8), GPU utilisation, error rate by failure mode (§9.3).
- **Drift:** score distribution shift (calibration drift — ECE on the analyst-labelled sample over
  time), input drift (attachment-type mix, language mix, URL-domain mix), and a periodic re-run of
  the OOD evaluation on newly labelled mail. Drift alerts are advisory (they trigger review, not
  automatic retraining — retraining is never automatic in this architecture).
- **Integrity:** checkpoint hash verification on every load; config version mismatch alerts;
  audit-log completeness checks (every intake record has a matching verdict or `unprocessed` record).

### 10.3 What monitoring must never do

- Never use live-mail labels (analyst overturns) to silently refit thresholds. Threshold changes go
  through §7.2.
- Never auto-retrain. Retraining is a research action with its own protocol and owner go-ahead.
- Never report a monitored metric as a research result without the evaluation-protocol provenance
  (draft 14): operational metrics describe the deployment; research metrics describe the models.

## 11. Assumptions, UNVERIFIED items, and owner decisions needed

### 11.1 Assumptions (stated)

1. Input is RFC 5322 `.eml`; the mail source and any format conversion are out of scope.
2. Shadow mode is the starting posture; no automated action is assumed.
3. GPU numbers assume a T4-class GPU; CPU numbers assume the measured environment (Python 3.12.3,
   torch 2.15.0+cpu, transformers 5.23.0, scikit-learn 1.9.1).
4. The latency budget (§5.2) assumes median, batch-1 costs and excludes extraction/OCR time, which
   is unmeasured.
5. Analyst review capacity exists (a human reviews the queue). If no analyst is available, the
   architecture degrades to shadow-with-logging-only, and the review queue becomes a backlog metric.

### 11.2 UNVERIFIED / NOT RUN YET

- No deployment server exists; every component mapping in §2 is a design proposal, not a description
  of running code.
- No end-to-end latency measurement (preprocessing + classification + explanation); no P90/P95; no
  batch-size 8/32 latencies; no CNN latency; no OCR/extraction timing.
- D-13: which latency run is canonical (15.50 ms vs 17.83 ms RoBERTa GPU) — unresolved.
- No recalibration method tested; no `T_low`/`T_high` values fitted; no tuned fusion threshold
  (0.5 is a placeholder); no ensemble method selected.
- No database, queue, or hosting technology chosen; no PII/retention policy; no tamper-evidence
  mechanism for the audit log.
- No false-positive budget, no alert thresholds, no analyst capacity estimate.
- Leakage beyond hash grouping UNVERIFIED (D-08); RoBERTa seeds 1/7 checkpoints missing; BiLSTM
  seeds 1/7 checkpoints missing.

### 11.3 Owner decisions needed

1. **Operating mode:** confirm shadow mode as the starting posture, and state the conditions (and
   evidence) under which advisory or automated action would even be considered.
2. **Stage 1 scorer:** TF-IDF+LR on CPU (proposed) vs DistilBERT on GPU — and whether a GPU is
   provisioned at all.
3. **Thresholds:** approve the fitting procedure for `T_low`, `T_high`, and the decision threshold
   (validation-only, precision-first ladder, recall floor 0.85), and the consequence if no
   configuration meets the floor (staying in shadow mode is the default in this design).
4. **Ensemble method:** select (or defer) the cross-model ensemble method for Stage 2 (draft 14,
   TRACK 9 decides the evidence; the owner decides whether to deploy it).
5. **LITA α and explanation sampling rate** for deployment (draft 14, TRACK 7).
6. **Technology and policy:** database/queue/hosting choices; raw-mail retention period and access
   control; audit-log tamper-evidence mechanism; PII handling.
7. **False-positive budget and alert thresholds** for monitoring (§10.2), and analyst capacity for
   the review queue.
8. **URL-risk evolution:** whether to add a reputation feed or a learned URL model, or to keep the
   static heuristic table as a supporting channel only.
9. **Long-email handling:** whether truncation at the model window is acceptable in deployment, or
   a chunking/long-context approach is required (design NOT RUN YET).
10. **Retraining policy:** confirm that retraining is never automatic and always requires a separate
    protocol and go-ahead.

## 12. Traceability

| Design element | Source in repo |
|---|---|
| Extraction contract, safety limits | `src/phishing_xai/extract.py` (docstring + B5 constants) |
| Fusion weights, corroboration gate | `src/phishing_xai/multimodal.py` (`fuse_email`, `FusionConfig`) |
| URL signals and weights | `src/phishing_xai/url_risk.py` (`UrlRiskConfig`, `BRAND_DOMAINS`) |
| Fail-fast checkpoint gate | `src/phishing_xai/checkpoint.py` (`require_checkpoint`, `CHECKPOINT_SOURCES`) |
| Ablations (a)–(d), validation-only thresholds | `scripts/run_multimodal_eval.py` |
| Prediction path | `scripts/run_multimodal_predict.py` |
| Verified latencies, ECE, OOD values | `results/canonical_results.json`; `PHASE1_CONSISTENCY_AUDIT.md` |
| Limitations carried forward | Audit §F (see draft 14, §2.4) |
| Evaluation acceptance criteria | Draft `14_OOD_GENERALISATION_PROTOCOL.md` (TRACK 0–9) |
| Manifest / paper-trail requirements | Draft `17_REPRODUCIBILITY_AND_TRACKING_PLAN.md` |

*End of draft. Architecture only — no server code was written and no service was deployed.*
