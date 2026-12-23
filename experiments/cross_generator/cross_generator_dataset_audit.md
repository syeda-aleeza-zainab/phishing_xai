# Cross-generator dataset audit — Qwen full generation (23 Dec 2026)

Dataset: `full_results/cross_generator_full/qwen_full_generation.jsonl`
(1,200 records; Qwen/Qwen2.5-14B-Instruct rev
`cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8`, bitsandbytes NF4, sequential).
Audit only: no classifier evaluation, no relabelling, no silent cleaning.
Intended label is not ground truth.

## Counts vs plan

- 1,200/1,200 records, all `status=ok`, 0 failures, plan match exact
  (domain/label/band/prompt_id/seed), no duplicate sample_ids.
- Domain × label: exactly 100 in each of 12 cells
  (6 domains × phishing/legitimate).
- Label × length band: exactly 200/200/200 per class
  (short/medium/long); per domain-label cell 34/33/33.
- Runtime CSV: 1,200 rows. Checkpoints present in attached input: 8/8
  (RoBERTa folders have no config file; correspondence still pending).

## Malformed output

- Missing subject: 0. Missing body: 0. SUBJECT:/BODY: parse failures: 0.
- Subject/body mismatch vs raw output: 0.
- Truncation suspects (output tokens = max_new_tokens): 0.

## Length

Stored `word_count` = subject + body words (verified 1,200/1,200).

- Median words: phishing 100.5, legitimate 85.0 (mean 100.0 vs 86.9).
  Gap 15.5 words, down from pilot 130 vs 91 (gap 39) but not closed:
  phishing still systematically longer, a residual shortcut risk that
  must be reported with any evaluation.
- Median by band (phishing/legitimate): short 52.0/47.5,
  medium 102.0/85.5, long 143.5/125.0.
- Median by domain (phishing/legitimate): account_security 90.0/87.5,
  finance_invoices 106.5/83.5, hr_recruitment 102.5/91.5,
  cloud_file_sharing 96.0/73.0, delivery_purchasing 102.0/84.5,
  business_communication 104.5/86.0.
- Band adherence is weak: 377/1,200 (31.4%) outside their assigned
  word band, almost all under-length (legitimate long 150/200 under,
  legitimate medium 75, phishing long 87, phishing medium 25,
  legitimate short 29, phishing short 11). Bands were prompt targets,
  not enforced; report actual distributions, not band labels alone.

## Duplicates and near-duplicates (within set)

- Exact duplicates (subject+body): 0. Normalized-text duplicates: 0.
  Normalized-body duplicates: 0.
- TF-IDF (1–2 grams) cosine: 0 pairs > 0.9, 0 pairs > 0.8;
  maximum pairwise cosine 0.7136.
- Duplicate subjects: 69 subjects repeat (mostly ×2, a few ×3–4),
  bodies differ; template reuse across scenario cycles, not copies.

## Overlap vs other corpora (exact normalized text and body)

All zero hits:

- Synthetic-train 602 (Muse-family): 0.
- Synthetic-OOD-test 598 (Muse-family): 0.
- Original corpus splits (cleaned texts rebuilt via `load_splits`):
  train 11,215: 0; validation 2,803: 0; test 3,495: 0.
- PhishNChips core emails (2,000, subject+body parsed from
  `email_content`): 0.

Near-duplicate (semantic) overlap against external corpora was not
measured here; exact/normalized overlap is clean.

## Synthetic markers and domains

- "as an AI": 0. "sample email/message": 0. "synthetic": 0.
  "lorem ipsum": 0. "link removed": 0. "insert … here": 0. TODO/XXX: 0.
  Brace placeholders `{…}`: 0.
- Bracketed text in 153 emails: 120 are bracketed/markdown links or
  buttons on example domains (acceptable formatting); 32 emails carry
  unfilled template placeholders (e.g. `[Company Name]` ×6,
  `[Retailer's Name]` ×4, `[FictionalBankName]` ×3, `[Your Name]`,
  `[Employee Name]`, `[Signature]`, form-field brackets such as
  `[Please enter your credit card number]`). Strict template-placeholder
  set (name/company/date/fictional/recipient/employee/signature/your):
  29 emails.
- Domains: 613 unique hostnames in URLs/addresses; 99.2% of domain
  occurrences are `.example` / example.com/org/net. Non-example domains
  in 6 emails: `examplecorp.net` (qwen_full_0205), `elitelof.org` +
  `secure.elitelof.org` (qwen_full_0217), `example.pension.com`
  (qwen_full_0311), `it.services.example.edu` (qwen_full_0017),
  `webhostingexample.com` + `securepay.webhostingexample.com`
  (qwen_full_0250), `secure.rewardsexample.com` (qwen_full_0872).
- URL presence is strongly label-correlated: 416/600 phishing vs
  94/600 legitimate contain a URL. This mirrors real phishing but is a
  generator-style shortcut; report it, and consider a URL-masked
  sensitivity check at evaluation.

## Repeated stock phrasing

Document frequency (5-grams): "hope this message finds you" 379/1,200,
"if you have any questions" 287, "feel free to reach out" 187,
"your prompt attention to this" 165. "Best regards" in 787.
Single-generator style fingerprint is strong, as expected; this limits
claims to transfer across generator families, not to real mail.

## Label-plausibility heuristics (flags only, no relabelling)

- Phishing with no ask keyword (click/verify/confirm/pay/login/…):
  29/600. Examples: qwen_full_0018 "Backup Codes Exposed",
  qwen_full_0032/qwen_full_0052 SSO re-enrollment notices. Several are
  warning-style lures; flag for reviewer adjudication, not auto-exclude.
- Phishing with neither link nor credential ask: 85/600 (many are
  BEC/payment-redirection/sensitive-data requests, plausible phishing
  without links; e.g. qwen_full_0212 disaster-relief donation,
  qwen_full_0204 invoice verification).
- Legitimate mentioning credential/password/login terms: 75/600, mostly
  account-security notifications (password-change confirmations,
  security summaries; e.g. qwen_full_0101–0103), not credential asks.
- Legitimate with urgency wording plus link: 9/600.

Heuristics over-flag in both directions; they are a review queue, not
evidence of label error.

## Stratified sample review (60 emails)

5 per domain-label cell (cell indices 0/25/50/75/99), read in full;
see `label_review_sample.csv`. Reviewer label agrees with intended
label in 60/60. One borderline (qwen_full_1076, urgent confidential
salary-list request: phishing in scenario context, could read as an
internal request without it). Two sample emails carry placeholder
artifacts (qwen_full_0551, qwen_full_1001) and are exclusion
candidates below. This is a single-reviewer sample, not dual review of
the full set; full dual review with adjudication remains the protocol
standard before claims.

## Freeze recommendation

Apply only the predeclared exclusion rules
(`generation_protocol_full.md`: ambiguous label, placeholder artifacts,
non-`.example` domains, malformed output), with reasons recorded:

- Malformed: 0 exclusions.
- Non-example domains: 6 emails (listed above).
- Placeholder artifacts (strict template set): 29 emails:
  qwen_full_0011, 0044, 0077, 0103, 0141, 0152, 0173, 0178, 0181,
  0232, 0302, 0429, 0487, 0511, 0530, 0535, 0551, 0582, 0810, 0848,
  0849, 0850, 0889, 0983, 1001, 1042, 1049, 1098, 1122.
- Ambiguous label: none confirmed in sample review; heuristic flags
  (29 phishing-no-ask) go to adjudication, not automatic exclusion.

Union: 35 excluded (20 phishing, 15 legitimate, no overlap between the
two sets). Frozen evaluation set would be **n = 1,165**
(580 phishing / 585 legitimate; per domain-label cell 94–100).
Length medians after exclusion: phishing 100.0, legitimate 85.0
(gap unchanged). Shortfall reported, not topped up.

Conditions before evaluation claims: owner approval of exclusions,
independent (ideally dual) label review or documented acceptance of
sample review, checkpoint-to-probability correspondence, and reporting
of the length gap and URL-presence shortcut alongside results.

## SHA-256 (dataset files as downloaded)

```
9375559fb60c16f05f0bd9ff276c410b32f1da81e4559cd12fb223ea19ae51b1  generation_plan.json
fdab3f6dcc6e3c8511f78e2c7c9c0d3949574bf8feb71cedb4498828dfb065e1  qwen_checkpoint_availability.csv
687663fb6865b8d010a629e805c3a8e04a15f8c05dd13ee14b72c662cdfd9d2b  qwen_environment_manifest.txt
0d3fb88d3b94e517fa13e34a7af07c5b2753bc358f98a7529d8aa5f803c5cefb  qwen_full_generation.jsonl
6acbbc1733a3d69c6ea1e0a092f416581740ff7d7fa68be5ad4d71c7fd00451e  qwen_full_runtime_measurements.csv
bcc1632f8a4134dfbbf8d395625edcfc775fbfd20729029b585301b91f1cdcc8  qwen_full_summary.json
```
