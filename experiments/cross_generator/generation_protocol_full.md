# Cross-Generator Full Generation Protocol (1,200 emails)

Date: 23 December 2026. Stage approved by Aleeza (~6.1 GPU-hours) after
the feasibility pilot completed 36/36 with 0 failures
(`cross_generator_feasibility_report.md`). Notebook:
`qwen_full_generation_kaggle.ipynb`, built by `build_full_notebook.py`.
This document is the pre-registered protocol for the full stage; the
notebook implements it exactly. No classifier is run in this stage, and
no cross-generator claim is made before review, leakage audit, freezing
and the separate evaluation stage.

## Question

Does augmentation with 602 Muse-family LLM-generated emails improve
performance on emails from a genuinely independent generator family
(Qwen), or was the observed gain same-generator style adaptation?

## Generator (frozen)

- Model: `Qwen/Qwen2.5-14B-Instruct`, revision
  `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8` (pinned in the notebook;
  pilot-proven).
- Quantization: bitsandbytes NF4 4-bit (double-quant, fp16 compute,
  `device_map="cuda:0"`, `attn_implementation="eager"`). Deviation from
  the originally proposed AWQ variant is documented in the feasibility
  report; same family/weights lineage, different quantization method.
  The full stage uses this same stack; any further change must be
  documented before generation.
- Independence: Qwen (Alibaba) vs Muse (Anthropic); Muse is not
  Qwen-based, a Qwen fine-tune, or a Qwen distillation. Licence
  Apache 2.0 per desk research; live verification against the
  repository licence file remains a pending condition from the
  feasibility report.
- Decoding: temperature 0.8, top_p 0.95, sequential single-stream
  generation (batched generation not risked), per-example seed
  `100000 + index` (100001-101200).
- Hardware: one Kaggle T4 (GPU 0 if T4 x2 selected), Internet ON.

## Dataset plan (pre-registered, asserted in notebook)

1,200 emails = 6 domains x 2 intended labels x 100:

| Domain | Phishing | Legitimate |
|---|---|---|
| account_security | 100 | 100 |
| finance_invoices | 100 | 100 |
| hr_recruitment | 100 | 100 |
| cloud_file_sharing | 100 | 100 |
| delivery_purchasing | 100 | 100 |
| business_communication (incl. BEC) | 100 | 100 |

- Scenario templates: 20 distinct briefs per domain-label cell
  (240 total), each cycled 5 times with deterministically varied tone
  (10 tones), urgency (phishing) / register (legitimate), and sender
  role (5 per domain). All 1,200 prompts are distinct (asserted).
- Length bands, matched per class to prevent the pilot's length
  shortcut (phishing median 130 vs legitimate 91 words):
  short 40-80 words, medium 81-140, long 141-220; exactly
  200 per band per class. Bands are assigned round-robin within each
  domain-label cell (34/33/33 per cell) with a per-domain offset so
  class totals balance exactly. Bands are generation targets stated in
  the prompt; final word-count medians by label are reported in the
  summary. Examples are never silently trimmed or cleaned to fit.
- `max_new_tokens` by band: short 220, medium 340, long 480.
- Sample IDs `qwen_full_0001` to `qwen_full_1200`; prompt IDs record
  domain, label, template and cycle.

## Prompt rules (every email)

- Fictional names and companies only. Every email address, link or
  domain must end in `.example` or be `example.com` / `example.org` /
  `example.net`. No real companies, people, banks or websites; no live
  phishing URLs or credential-collection endpoints; no bracketed
  placeholders; no meta markers ("as an AI", "sample", "synthetic",
  "fictional" self-reference). These rules answer the pilot's 6/36
  synthetic-marker flags, including two non-`.example` domains.
- Phishing emails must contain a clear deceptive request (`.example`
  link, credential/payment/code/sensitive-data ask) identifiable as
  fraudulent, answering the pilot's 2 ambiguous phishing labels.
- Legitimate emails must be genuinely benign: no password/code/card
  requests, no threat pressure; not defanged phishing.
- Output format `SUBJECT:` / `BODY:` only, no explanation. Raw output
  preserved verbatim for every email, including failures.

## Leakage controls

- Generator sees scenario prompts only; never Muse emails, existing
  evaluation texts/labels, PhishNChips messages, predictions or
  explanations. No few-shot examples from any existing dataset.
- Pilot emails are feasibility evidence only and never enter this set.
- Intended label is not ground truth. After generation: independent
  (ideally dual) label review with adjudication; predeclared exclusion
  rules (ambiguous label, placeholder artifacts, non-`.example`
  domains, malformed output) applied with reasons recorded, never
  silent cleaning. Shortfalls are reported, never silently topped up
  with a different generator or prompt regime.
- Leakage audit before freezing: exact, normalized-text, n-gram and
  semantic near-duplicate checks against original train/val/test,
  synthetic-train 602, held-out synthetic-OOD 598 and PhishNChips;
  manual inspection of high-similarity pairs.
- The set is never used for training, threshold fitting, or model /
  prompt selection. Frozen with a SHA-256 manifest before inference.

## Execution, saving, resume

- Outputs in `/kaggle/working/cross_generator_full/`:
  `generation_plan.json`, `qwen_full_generation.jsonl` (per email:
  sample_id, domain, intended_label, length_band, band bounds,
  max_new_tokens, prompt_id, seed, scenario, tone, register,
  sender_role, subject, body, raw_output, prompt/output tokens,
  latency, word_count, status), `qwen_full_runtime_measurements.csv`,
  `qwen_checkpoint_availability.csv`, `qwen_environment_manifest.txt`,
  `qwen_full_summary.json`.
- Incremental append + flush + fsync after every email; per-email
  try/except so one failure records a failure row and generation
  continues. Progress with elapsed/ETA every 25 emails.
- Resume-safe: existing `sample_id`s in the JSONL are skipped, so a
  restarted session continues rather than regenerating. Note Kaggle
  working-directory persistence depends on how the notebook is run;
  download outputs promptly.
- Checkpoint availability cell (previous notebook output attached as
  input) records the 8 checkpoints with SHA-256, as in the pilot.
  Training is never rerun. Checkpoint-to-probability correspondence
  remains pending for the evaluation stage; RoBERTa folders have no
  `config.json` and loading code must not assume one.

## Runtime estimate (measured pilot rate, not assumed)

Pilot: 10.4 tokens/s sequential, mean output 171.6 tokens,
16.42 s/email, download 132.26 s, loading 110.72 s, peak VRAM
9.461 GiB. Full stage estimate: 1,200 x 171.6 / 10.4 = 5.50 h
generation, +10% retry allowance + ~0.07 h overhead = **~6.1
GPU-hours**, inside Kaggle's session limit. Length bands may shift
mean output length (long band up to 220 words); progress ETA in the
notebook uses the actual run rate. If actual consumption approaches
the approved budget materially beyond the estimate, stop and seek
re-approval rather than silently continuing. GPU quota must be
checked live immediately before the run (27h08m remained after the
pilot, 23 Dec 2026).

## After generation (separate stages, separate approvals)

1. Download and hash all outputs; verify counts (1,200 rows, status
   breakdown, length medians by label, band adherence).
2. Independent label review + adjudication; exclusions with reasons.
3. Leakage / near-duplicate audit; freeze dataset + SHA-256 manifest.
4. Checkpoint correspondence check, then evaluation of the eight
   existing checkpoints (no retraining, threshold 0.5 primary,
   validation-fitted thresholds secondary, paired bootstrap CIs;
   DistilBERT seed-level + mean/SD, RoBERTa single seed pair).
5. Claim rules as in `cross_generator_generation_protocol.md`:
   gains across DistilBERT seeds on Qwen emails support cross-generator
   transfer for this generator pair only; success does not establish
   real-world inbox robustness or deployment readiness.
