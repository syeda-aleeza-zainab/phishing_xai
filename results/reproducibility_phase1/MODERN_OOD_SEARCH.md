# Independent Modern OOD Dataset Search — Phase 2 Preparation

**Project:** Phishing Email Detection with XAI. **Repo:** `/home/hatch/workspace/phishing_xai_impl`,
branch `feature/multimodal-baselines`, HEAD `6a23709`. **Search date:** 3 December 2026.
**Status:** preparation only. No dataset file was downloaded, no model was run, no GPU was used,
no existing file was modified.

**Question asked:** does a real, modern (2023+) phishing + legitimate EMAIL corpus (email bodies,
not URLs/websites, not SMS) exist that could serve as an out-of-distribution test set for this study?

**Short answer: no verified real-world 2023+ phishing + legitimate email-body corpus was found
in this search either.** The Phase 0 headline finding stands on the evidence re-checked here —
but it stands as a finding *of this search*, not as a universal claim. The audit's warning
(PAPER_SCIENTIFIC_AUDIT.md) remains correct: a universal "no such corpus exists" cannot be
supported by any finite search, and this search did resolve three items the Phase 0 hunt left
open (candidate #14, the DataPhish companion dataset, and the PhishFuzzer Manual-300 provenance),
and found four candidates the Phase 0 hunt missed. None of the four is a real-world corpus.

**Best available options for Phase 2 (see §4):** PhishFuzzer Manual 300 as a small secondary
real-human check (n = 300, the only real-human modern slice found); Zenodo "Phishing validation
emails" v3 and the Zero-Day corpus as synthetic-track sets; NEST-Phish as a tiny synthetic
secondary check. The primary OOD set remains PhishNChips v5.2, labelled honestly as
URL-grounded synthetic stimuli, not real-world mail.

---

## 1. Search protocol (written before the results)

Scope: a corpus qualifies for the verdict "suitable" only if it meets ALL of these gates:

1. **Modality:** full email bodies (subject + body text), not URLs, webpages, features, or SMS.
2. **Both classes:** phishing AND legitimate emails in the same corpus (or an explicitly
   pairable legit set from the same source).
3. **Modern:** collection dates (not upload dates) in 2023–2026, evidenced by per-email dates,
   a dated collection statement, or a dated release of freshly collected mail.
4. **Real-world:** human-written mail from real inboxes / real attacks — not synthetic,
   template-generated, or LLM-generated prose. (Synthetic corpora are recorded separately as
   synthetic-track candidates; they cannot satisfy the question as asked.)
5. **Accessible:** publicly downloadable without payment, membership, or author request.
6. **Usable:** a stated licence permitting research benchmarking, and no overlap with the
   training corpora (Enron, Ling, CEAS-08, Nazario, Nigerian Fraud, SpamAssassin, TREC).

### 1.1 Search terms used (fresh, independent of the Phase 0 hunt's terms)

- `"zero-day phishing emails corpus" Kaggle mutahirshaukat`
- `arXiv 2511.21448 DataPhish "Constructing and Benchmarking" Labeled Email Dataset`
- `Opara styloai AI-generated phishing emails Kaggle dataset GPT-4o 63 legitimate`
- `Kaggle phishing email dataset 2026 new dataset`
- `Zenodo phishing email dataset 2025 2026 corpus`
- `"phishing email" dataset 2026 corpus real-world emails benchmark paper`
- `MeAJOR phishing email dataset download`
- `LLMGen-Phishing-Email-Dataset Hugging Face DeepSeek OpenAI phishing legitimate`

### 1.2 Sources checked (all five required, plus two more)

| # | Source | How checked | Date |
|---|---|---|---|
| 1 | Kaggle | Web search + direct fetch of dataset pages (zero-day, NEST-Phish, irfanahammad 12k) | 2026-12-03 |
| 2 | Hugging Face | HF datasets API (`huggingface.co/api/datasets?search=phishing%20email`, per-dataset API for Dizzzy0x00/LLMGen-Phishing-Email-Dataset) + web search (MeAJOR-split, jev-boost derivative card) | 2026-12-03 |
| 3 | Zenodo | Web search + direct fetch of record pages (23954793 v3, 20250116, 23634300, 23677326) | 2026-12-03 |
| 4 | GitHub | Direct fetch of `github.com/DataPhish/PhishFuzzer` (README + repo structure, current commit 2dd52fd) | 2026-12-03 |
| 5 | Google Scholar / arXiv | Web search + direct fetch of arXiv abstract pages (2511.21448, 2609.30683, 2609.04474, 2507.17978) | 2026-12-03 |
| 6 | Publisher / author pages | Teesside University repository record + PDF for Opara et al. 2025; Frontiers article for Gutierrez et al. 2026 | 2026-12-03 |
| 7 | IEEE DataPort | Web search result for the multi-source phishing/spam/ham dataset | 2026-12-03 |

### 1.3 What was NOT done

- No dataset file was downloaded (per the task's hard constraint). Every count, date, and
  licence below comes from page text, API metadata, or a paper abstract — never from an
  inspected file. Where a page did not state a value, the value is recorded as **unknown**,
  not estimated.
- No Kaggle CLI / HF CLI was used (no dataset download, no authenticated listing).
- The Phase 0 hunt's files were read first only to know what had already been covered
  (`experiments/modern_phishing_ood/reports/dataset_provenance.md`, 14 candidates); every
  search above was then run fresh, and every open item was re-checked from the live source.
- Three Phase 0 §14 items were NOT re-checked in this round (time-boxed): `tommyf1 /
  phishing-email-dataset`, `prince7489 / phishing-email-detection-2026-dataset` (both tiny,
  tens of KB, no provenance checked in Phase 0 either), and the small HF sets `luongnv89 /
  phishing-email`, `nosadaniel / phishing-email-training-dataset`, `cybersectony /
  PhishingEmailDetectionv2.0`. They remain uninspected; none is a plausible primary set on
  size alone, but that is not a verdict on their contents.

### 1.4 Independence note

This search re-ran its own queries and opened the live pages itself. Where it agrees with the
Phase 0 hunt, that is agreement between two independent passes, not copying: the PhishNChips,
Frontiers, BEC, isuranga, ethancratchley, francescogreco97, Zenodo-curated, legacy-seven,
PhreshPhish, PhishTank/OpenPhish/APWG, and RSB-1000 verdicts were carried over only after the
fresh searches returned the same sources (or, for the carried-over rows, because no new
evidence surfaced). The four new candidates (§3) and the three resolutions (§2) are new work.

---

## 2. Resolutions of the Phase 0 hunt's open items

These three items are what the Phase 0 audit flagged as the reason the universal claim was
unsupportable. All three now resolve — and none of them yields a real-world corpus.

### 2.1 Candidate #14 (Zero-Day Phishing Emails Corpus) — RESOLVED, synthetic

- **Source:** https://www.kaggle.com/datasets/mutahirshaukat/zero-day-phishing-emails-corpus
- **Recency evidence:** Kaggle page "Updated: 2026-05-11T05:10:56.15Z"; file
  `Zero-Day_Phishing_Emails_Corpus.csv`, 31.4 MB.
- **Counts:** 60,000 emails — 30,000 phishing + 30,000 legitimate (per the page description).
- **Content (page text, quoted):** "This CSV file contains 60,000 emails generated using
  advanced template-based NLP augmentation. It covers 10 phishing attack categories and 7
  legitimate email types, with 5% adversarial typo injection for robustness testing." Bodies
  carry `[URL]` tokens masking links. Preview rows show template artefacts (e.g. "Appointment
  reminder: May 08, 2026 at 13:54 AM" — a 13:54 AM timestamp is incoherent; legit rows name
  Pakistani banks HBL / UBL / Meezan / Jazz alongside global brands, a generator's entity list
  rather than a real inbox mix).
- **Licence:** not stated on the fetched page text. Not verified — check before any use.
- **Access:** public Kaggle page (file itself not downloaded in this search).
- **Verdict: UNSUITABLE as a real-world OOD set; SUITABLE as a synthetic-track set.**
  It is template-generated by its own description. It is large, balanced, modern-themed, and
  has a built-in 5% typo-injection slice that could serve the robustness track — but it must
  never be reported as real-world phishing. What would be needed to use it: download + inspect
  (label integrity, duplicate/template rate, exact + near-duplicate overlap vs training,
  licence confirmation).

### 2.2 DataPhish companion dataset (arXiv:2511.21448) — RESOLVED, it is PhishFuzzer

- **Finding:** there is no separate companion dataset to locate. The arXiv ID 2511.21448 was
  first submitted 26 Nov 2025 as "Constructing and Benchmarking: a Labeled Email Dataset for
  Text-Based Phishing and Spam Detection Framework" (Toth, Bisztray & Dubniczky), withdrawn in
  v3/v4, and re-issued 20 Mar 2026 as v5 under a new title and author list: "The Phish, The
  Spam, and The Valid: Generating Feature-Rich Emails for Benchmarking LLMs" (Toth, Gruschka &
  Bisztray) — the PhishFuzzer paper. The withdrawn v1 abstract's "integrates recent real-world
  emails, curated public datasets, and controlled synthetic samples" describes the same
  PhishFuzzer seed set, not a second corpus.
- **Dataset location (confirmed):** https://github.com/DataPhish/PhishFuzzer — the only repo
  in the DataPhish org; 3,300 seed emails + 19,800 LLM-rephrased variants.
- **Verdict: RESOLVED — no additional corpus exists behind this citation.** The "recent
  real-world emails" in it are the PhishFuzzer Manual 300 (§2.3). Nothing further to locate.

### 2.3 PhishFuzzer Manual 300 provenance — PARTIALLY VERIFIED

- **Source:** https://github.com/DataPhish/PhishFuzzer (README, fetched 2026-12-03; repo
  created 2026-03-12, current commit 2dd52fd, 5 commits, 6 stars).
- **What the README now confirms (Methodology §1, quoted):** "Private Collection (300):
  Manually curated from anonymized personal and corporate submissions. Balanced across
  phishing, spam, and legitimate categories (100 each)." Ethics §6: "All emails underwent
  manual de-identification, content sanitization, and structured metadata validation…
  University of Oslo" ethics guidelines. `Source` field: "Manual for privately collected
  emails"; `Year` = "Email sent/created year".
- **Discrepancy to note:** the README says 100 per class, but the seed file counts measured
  in Phase 0 are 103 Phishing / 102 Valid / 95 Spam. The 300 total agrees; the per-class
  split does not. Do not quote "100 each" as a measured fact until the file is re-counted.
- **What is still NOT verified:** how the 300 were labelled (no labelling protocol is
  documented for the Manual subset itself — only the 99-email motivation-benchmark subset,
  33 per class, was expert-labelled; motivation labels for the rest are LLM-annotated with
  Gemini-2.5-Flash). No collection dates beyond the per-row `Year` field (2024: 22, 2025: 210,
  2026: 65, 2023: 2, 2022: 1). No statement of which inboxes / organisations submitted them.
- **Verdict: SUITABLE as a small secondary real-human check only (n = 300), with caveats.**
  It is the only real-human modern slice found anywhere in this search. Use it exactly as
  Phase 0 recommended (Manual rows only, Spam excluded or reported separately, 1 known
  training-overlapping row dropped), and report the labelling-protocol gap alongside the
  numbers. What would fully verify it: the authors' collection/labelling protocol (email
  them), plus a re-count of the file and a near-duplicate overlap audit.

### 2.4 Opara et al. 2025 GPT-4o set (63 + 63) — STILL NOT LOCATED

- **Source:** Opara, Modesti & Golightly, Expert Systems with Applications 276 (2025) 127044,
  doi 10.1016/j.eswa.2025.127044. Paper (Teesside repository PDF + ScienceDirect) states the
  dataset "is publicly available on Kaggle" and that the link is "included in the paper in
  Subsection ??" — the cross-reference is literally broken in the published text ("??"), so
  no Kaggle slug exists in the paper as published.
- **Searches this round:** web searches for "Opara styloai", "AI-generated phishing emails
  Kaggle", and the Teesside/ScienceDirect records returned the paper only — no Kaggle slug,
  no dataset page. The Frontiers 2026 paper also repeats the "publicly available on Kaggle"
  claim without a link.
- **Verdict: NOT LOCATED (unchanged).** At n = 126 it would be a tiny supplementary set at
  best. What would resolve it: email the authors (c.opara@tees.ac.uk, from the paper).

---

## 3. New candidates found by this search (missed by the Phase 0 hunt)

### 3.1 NEST-Phish — synthetic enterprise set, n = 146

- **Source:** https://www.kaggle.com/datasets/emilywinokur/synthetic-email-corpus
- **Paper:** Winokur et al., "Nebulon Enterprise Simulated Threats for Phishing Research
  (NEST-Phish)", arXiv:2609.04474, September 2026.
- **Recency evidence:** dataset v1.0, release date 1 September 2026; Kaggle updated
  2026-09-08. It therefore existed before the Phase 0 hunt (19–20 Nov 2026) and was missed
  by it; the arXiv paper is dated September 2026.
- **Counts:** final retained set 146 emails (matched synthetic legitimate + phishing).
  Phishing/legitimate split is **not stated on the Kaggle page** — unknown from sources
  checked; the paper would need to be consulted.
- **Format:** `final_email_dataset.csv` (email_id, theme, date, sender, recipient, subject,
  body, true_label phish/legit, six binary phishing-cue indicators, total signal count) +
  `seed_dataset.csv`, participant-response files, `data_dictionary.xlsx`.
- **Licence:** CC BY-SA 4.0 (stated on the Kaggle page).
- **Access:** public Kaggle page (files not downloaded in this search).
- **Nature:** fully synthetic by design — "All emails are synthetic… tied to the fictitious
  organization Nebulon… does not contain real organizational communications." Enterprise
  themes (IT, finance, HR, compliance, document sharing, shipping, travel).
- **Verdict: SUITABLE as a tiny synthetic secondary check only; UNSUITABLE as a primary OOD
  set.** n = 146 is too small for a primary set and the prose is synthetic. Its value is
  narrow: matched phish/legit pairs with interpretable cue annotations, useful for the XAI /
  explanation track (cue annotations vs LITA top-k tokens) rather than for detection
  generalisation. What would be needed: download + inspect (phish/legit split, overlap vs
  training, body-length distribution).

### 3.2 Zenodo "Phishing validation emails" v3 — template-generated validation set, n = 2,000

- **Source:** https://zenodo.org/records/23954793 (v3; v2 at records/23947153)
- **Recency evidence:** published 4 November 2026, Version v3. (Existed at the Phase 0 hunt,
  19–20 Nov 2026, and was missed.)
- **Counts:** 2,000 emails — 1,000 Safe + 1,000 Phishing; all 2,000 texts distinct.
- **Format:** `Phishing_validation_emails_v3.csv` (378.7 kB; full email text + binary label)
  + `phishing_v3_metadata.csv` (template identifier per record) + generation script
  `make_phish_v3.py` + `validate.py` + `data_dictionary.md` + CHANGELOG.
- **Licence:** not visible in the fetched Zenodo page text. Not verified — check the record
  before any use.
- **Nature (record description, quoted):** "Ninety-five percent of the messages are
  synthetically generated from 26 phishing and 26 safe templates; the remaining 100 are real
  communications collected by the authors from personal email inboxes and SMS message
  histories, with headers and identifiers removed." v3 added four phone-/reply-based phishing
  templates and six URL-bearing safe templates, cutting a URL-rule baseline from 96.8% (v2)
  to 77.6%. Authors acknowledge University of Twente / Saxion / Sofia Tech Park support.
  Short texts ("short English-language email-body texts").
- **Verdict: SUITABLE as a synthetic-track secondary set; UNSUITABLE as a real-world OOD
  set.** 95% template-generated, so it tests template generalisation, not real phishing.
  Two genuine strengths: (a) it is explicitly designed as a held-out test set ("train a
  classifier on a separate corpus and evaluate it on these 2,000 records"), and (b) the
  per-record template IDs support group-aware cross-validation, which directly answers the
  template-memorisation concern. The 100 real rows are a bonus, not a corpus — and they are
  not separately identified in the description (check the metadata file). What would be
  needed: download + inspect (licence, template-ID coverage, the 100 real rows identifiable
  or not, overlap vs training, body lengths).

### 3.3 English Phishing email-Dataset (irfanahammad) — ~12k, method unstated

- **Source:** https://www.kaggle.com/datasets/irfanahammad/english-phishing-email-dataset-12k-samples
- **Recency evidence:** Kaggle updated 2026-05-30. No collection dates stated.
- **Counts:** ~12,000 samples (per the dataset slug/title). Phishing/legitimate split is
  **not stated on the fetched page text** — unknown.
- **Format:** columns visible in the page preview include subject, body, sender, label
  (safe/phishing), urgency, and boolean feature flags. Rows show heavy template repetition
  in the preview (e.g. "Your account will be permanently deleted. Verify now!" and "Send
  $49 in gift cards to unlock your $10,000 inheritance!" recur with slot-filled names,
  amounts, and lookalike sender domains such as verify@Netflix-login-secure.com).
- **Licence:** CC BY 4.0 ("Created by Irfan Ahmed, Released under Attribution 4.0
  International").
- **Access:** public Kaggle page (file not downloaded in this search).
- **Verdict: NEEDS INSPECTION.** Generation method is unstated on the page and the preview
  rows look template-generated, but that is a preview impression, not a measured finding.
  What would be needed: download + inspect (exact counts and split, duplicate/template rate,
  generation method if documented in the file or notebook, overlap vs training, licence
  already known). Do not use until inspected.

### 3.4 Dizzzy0x00 LLMGen-Phishing-Email-Dataset (Hugging Face) — GPT-written, mixed-language

- **Source:** HF dataset `Dizzzy0x00/LLMGen-Phishing-Email-Dataset` (API record fetched
  2026-12-03).
- **Recency evidence:** HF `lastModified` 2025-12-13. No per-email dates in sources checked.
- **Counts:** unknown from sources checked. HF size category 1K–10K rows. A derivative
  dataset card (clm-project/jev-boost-re-phish-llmgen) describes the source as "GPT-written
  phishing and legitimate emails (subject, from, body, link)".
- **Format:** email records with subject / from / body / link (per the derivative card);
  languages English + Chinese (HF tags `language:en`, `language:zh`).
- **Licence:** Apache-2.0 (HF tag).
- **Access:** public, ungated (HF API: `private: false, gated: false`).
- **Nature:** LLM-generated (GPT-written) phishing + legitimate — synthetic by construction.
- **Verdict: NEEDS INSPECTION; synthetic track only at best.** Mixed-language (Chinese
  portion is out of scope for this English-only study) and counts are unverified. What would
  be needed: inspect the card/files (exact counts and split, English-only subset size,
  generation prompts/model, overlap vs training).

### 3.5 Park et al. 2026 — 2.9M real-world phishing emails, NOT publicly available

- **Source:** Park, Lee, Ji & Kim, "A Large-Scale Empirical Study of Modern Phishing Email
  Content", arXiv:2609.30683, submitted 25 Sep 2026.
- **Recency evidence:** 2.9M distinct real-world phishing emails collected June 2025–June
  2026 (13 months) in collaboration with APWG; attachments include 272K images, 143K PDFs,
  57K calendar invitations. This is the largest genuinely modern real-world phishing email
  collection found in this search.
- **Counts:** 2.9M phishing; **no legitimate class** (phishing-only measurement study).
- **Format / access:** no dataset, code, or data link appears on the arXiv abstract page;
  no public release was found. APWG's eCrime Exchange (the source) is members-only — the
  same barrier Phase 0 recorded for APWG feeds (§12).
- **Licence:** not applicable — no public release.
- **Verdict: UNSUITABLE (not publicly accessible; phishing-only).** The corpus exists but
  cannot be used as an OOD test set from public sources. What would be needed: contact the
  authors / APWG for access, and a matched legitimate set from the same era. Recorded here
  because it proves modern real-world phishing mail exists at scale in private hands — the
  gap is access, not existence.

### 3.6 MeAJOR Corpus — legacy multi-source, leakage

- **Source:** Mendes et al., "MeAJOR Corpus: A Multi-Source Dataset for Phishing Email
  Detection", arXiv:2507.17978 (v1 Jul 2025, v2 Nov 2025); data via Zenodo (GECAD, Porto).
- **Counts:** 135,894 samples (paper) / 108,685 in the Zenodo record's preprocessed files.
- **Sources:** TREC-05, TREC-06, TREC-07, Nazario Phishing Corpus, Nigerian Fraud — the
  training set's own sources.
- **Verdict: UNSUITABLE — leakage.** A modern release date on a legacy-source compilation
  does not make it modern or out-of-distribution. Surfaced via the NEST-Phish paper's
  dataset review; not in the Phase 0 list.

### 3.7 IEEE DataPort multi-source phishing/spam/ham set — legacy multi-source, leakage

- **Source:** https://ieee-dataport.org/documents/multi-source-phishing-spam-ham-email-dataset-spf-url-and-structural-features
- **Sources:** Nazario Phishing Corpus, MeAJOR Corpus, Enron Fraud Email Dataset,
  `realprogrammersusevim/email-dataset`, `rf-peixoto/phishing_pot` — aggregated into one
  normalised CSV with SPF/URL/structural features.
- **Verdict: UNSUITABLE — leakage (training sources) and no modern collection claim.**
  Recorded because it is new since the Phase 0 hunt's window and could otherwise be
  mistaken for a fresh corpus.

### 3.8 PhishVN content study (Zenodo) — Vietnamese, synthetic, restricted

- **Source:** https://zenodo.org/records/23634300, published 25 Oct 2026, v1.1.0.
- **Counts:** simulated Vietnamese SMS + email corpus; `synthetic_email.csv` 127 rows (193
  phishing lures over seven scenarios + 143 benign service notifications, both classes
  written by one LLM, no human-written or real message, every link an inert placeholder).
- **Access:** files restricted (login required to check access).
- **Verdict: UNSUITABLE.** Wrong language (Vietnamese), synthetic, tiny email part, and
  restricted access. Recorded for completeness.

### 3.9 Zenodo "Comparative Analysis of Transformer-Based and Classical ML Models…" — paper only

- **Source:** http://zenodo.org/records/23677326, published 1 Oct 2026, v1.
- **Counts:** paper only (`Artículo 1.pdf`, 1.6 MB) — no dataset files. Its corpus (82,689
  cleaned emails from nine public datasets) is legacy-source by construction.
- **Verdict: UNSUITABLE — no data files; legacy sources.**

---

## 4. Full candidate table (this search)

Verdicts: **suitable** = meets all §1 gates (none does for the primary real-world slot);
**suitable (secondary / synthetic track)** = usable in a labelled secondary or synthetic role;
**unsuitable** = fails a hard gate; **needs inspection** = cannot be judged from page text alone;
**not located** = claimed to exist but no retrievable copy found.

| # | Candidate | Source | Date evidence | Size (phish / legit) | Licence | Verdict |
|---|---|---|---|---|---|---|
| 1 | PhishNChips v5.2 | HF `AreLit/PhishNChips` | Released Apr 2026 | 2,000 (1,000 / 1,000) | MIT | Suitable (primary, synthetic-stimuli — carried over from Phase 0, not re-verified this round) |
| 2 | PhishFuzzer Manual 300 | GitHub `DataPhish/PhishFuzzer` | Per-row Year 2024–2026 | 300 (103 / 102; +95 spam) | CC BY-NC 4.0 | Suitable (small secondary real-human check, with caveats — §2.3) |
| 3 | Frontiers 2026 multi-LLM corpus | Zenodo 20250116 | Published May 2026 | 9,986 phish / 0 legit | CC BY 4.0 | Suitable (synthetic track, phishing-only — carried over) |
| 4 | Adversarial BEC dataset | Kaggle `yoadjei/adversarial-bec-email-dataset` | Updated Nov 2025 | 4,181 phish / 0 legit | CC BY 4.0 | Suitable (synthetic track, phishing-only — carried over) |
| 5 | Zero-Day Phishing Emails Corpus | Kaggle `mutahirshaukat/zero-day-phishing-emails-corpus` | Updated 2026-05-11 | 60,000 (30,000 / 30,000) | Not stated on page | Suitable (synthetic track only — §2.1) |
| 6 | Zenodo Phishing validation emails v3 | Zenodo 23954793 | Published 2026-11-04 | 2,000 (1,000 / 1,000) | Not visible on page | Suitable (synthetic-track secondary — §3.2) |
| 7 | NEST-Phish | Kaggle `emilywinokur/synthetic-email-corpus` | Released 2026-09-01 | 146 (split unknown) | CC BY-SA 4.0 | Suitable (tiny synthetic secondary — §3.1) |
| 8 | isuranga SPAM + Genuine 100k | Kaggle `isuranga/spam-genuine-mail-contents-dataset` | In-data dates 2024–2025 | 100,000 (50k spam / 50k ham) | Not stated; page says simulated | Unsuitable (template-simulated — carried over, re-confirmed) |
| 9 | ethancratchley Email Phishing Dataset | Kaggle `ethancratchley/email-phishing-dataset` | Updated 2025-04-01 | >500k rows, features only | Apache 2.0 | Unsuitable (no raw text — carried over) |
| 10 | Human-LLM Generated (francescogreco97) | Kaggle `francescogreco97/human-llm-generated-phishing-legitimate-emails` | In-data dates 2007–2022 | 4,000 (2,000 / 2,000 claimed) | Not recorded | Unsuitable (pre-2023; broken LLM files — carried over) |
| 11 | Opara et al. 2025 GPT-4o set | Paper doi 10.1016/j.eswa.2025.127044 | Generated Aug–Sep 2024 | 126 (63 / 63) | CC BY-NC (paper) | Not located (§2.4) |
| 12 | Zenodo Phishing Email Curated Datasets | Zenodo 8339691 | Sources 1995–2022 | 11 corpora | Not recorded | Unsuitable (pre-2023 — carried over) |
| 13 | Legacy "seven-phishing" compilations | Kaggle / HF (naserabdullahalam, zefang-liu, subhajournal, puyang) | Uploads 2023–2026; corpora 1995–2022 | Up to ~82,500 / 203k | LGPL-3.0 etc. | Unsuitable — leakage (carried over) |
| 14 | MeAJOR Corpus | arXiv:2507.17978; Zenodo (GECAD) | Sources TREC-05/06/07, Nazario, Nigerian Fraud | 135,894 (split not stated here) | Not recorded | Unsuitable — leakage (§3.6) |
| 15 | IEEE DataPort multi-source set | IEEE DataPort | Sources Nazario, MeAJOR, Enron Fraud | Not stated | Not recorded | Unsuitable — leakage (§3.7) |
| 16 | PhreshPhish | HF `phreshphish/phreshphish` | Samples Mar–Dec 2025 | 666,315 webpages | CC BY 4.0 | Unsuitable (webpages, not email — carried over) |
| 17 | PhishTank / OpenPhish / APWG feeds | phishtank.com, openphish.com | Live feeds | URLs only | Feed terms | Unsuitable as email source (carried over; see also #19) |
| 18 | RSB-1000 | HF `RevealWire/rsb-1000` | Frozen Oct 2026 | 1,000 (780 scam / 220 legit) | CC BY 4.0 | Unsuitable (SMS-style, not email — carried over) |
| 19 | Park et al. 2026 APWG corpus (2.9M) | arXiv:2609.30683 | Collected Jun 2025–Jun 2026 | 2.9M phish / 0 legit | No public release | Unsuitable (not publicly accessible; phishing-only — §3.5) |
| 20 | PhishVN content study | Zenodo 23634300 | Published Oct 2026 | 127 email rows (Vietnamese) | Not recorded | Unsuitable (wrong language, synthetic, restricted — §3.8) |
| 21 | Zenodo "Comparative Analysis…" paper | Zenodo 23677326 | Published Oct 2026 | Paper only, no data files | Not applicable | Unsuitable (no data — §3.9) |
| 22 | irfanahammad English Phishing 12k | Kaggle `irfanahammad/english-phishing-email-dataset-12k-samples` | Updated 2026-05-30 | ~12,000 (split unknown) | CC BY 4.0 | Needs inspection (§3.3) |
| 23 | Dizzzy0x00 LLMGen-Phishing-Email-Dataset | HF `Dizzzy0x00/LLMGen-Phishing-Email-Dataset` | Created 2025-12-13 | 1K–10K (split unknown) | Apache-2.0 | Needs inspection; synthetic track only at best (§3.4) |

**Candidate count: 23 rows** (14 from the Phase 0 list re-checked or carried over + 9 newly
examined). Of the 23: 0 meet all §1 gates for the primary real-world slot; 7 are usable in a
secondary or synthetic-track role (#1–#7); 14 are unsuitable; 2 need inspection (#22–#23);
1 is not located (#11).

---

## 5. Conclusion

**No verified real-world 2023+ phishing + legitimate email-body corpus was found in this
search.** That sentence is now true of two independent searches (Phase 0, 19–20 Nov 2026; this
search, 3 Dec 2026) covering Kaggle, Hugging Face, Zenodo, GitHub, arXiv/Google Scholar,
publisher pages, and IEEE DataPort — but it is still a statement about what these searches
found, not a proof that no such corpus exists anywhere. The paper must never state the
universal version. The honest paper wording is: "no verified real-world 2023+ phishing-plus-
legitimate email-body corpus was found in searches of [sources, dates]".

Three things changed relative to Phase 0:

1. **The open items closed without producing a corpus.** The Zero-Day corpus is template-
   generated; the DataPhish "companion" is PhishFuzzer itself; the Manual 300's provenance is
   now partly documented but its labelling protocol is still undocumented.
2. **Four new candidates were found, all synthetic.** NEST-Phish (n = 146), Zenodo validation
   v3 (n = 2,000, 95% template), irfanahammad 12k (method unstated), Dizzzy0x00 LLMGen
   (GPT-written, mixed-language). The most useful is the Zenodo v3 set: it is the only
   synthetic set designed as a held-out test set with template IDs for group-aware validation.
3. **The access gap is now the sharpest finding.** Park et al. (2026) proves 2.9M real-world
   modern phishing emails exist in APWG's hands (Jun 2025–Jun 2026) — the corpus the study
   wants exists, but it is not publicly releasable. The binding constraint on a real-world
   modern OOD set is access and privacy, not the absence of modern phishing mail.

**What would be needed to verify the best candidate (PhishFuzzer Manual 300):**

1. Email the DataPhish authors for the Manual-300 collection and labelling protocol
   (who submitted, how labels were assigned/checked, whether the 300 overlap the public
   Kaggle/SpamAssassin sources).
2. Download the seed file and re-count per-class totals (README says 100 each; Phase 0
   measured 103/102/95) and re-run the overlap audit with near-duplicate methods
   (MinHash / TF-IDF cosine), not exact-hash only.
3. Confirm the CC BY-NC 4.0 terms permit this benchmarking use (non-commercial research —
   yes on its face, but record the check).

**What would be needed to verify the best synthetic-track candidate (Zenodo v3):**

1. Download and inspect: confirm the licence on the record, confirm the 100 real rows are
   identifiable via the metadata file, and measure template duplication and overlap vs
   training (exact + near-duplicate).
2. Use it only as a synthetic-track set with group-aware splits by template ID — never as
   "real-world" evidence.

**Recommended Phase 2 OOD design (for config P2-03):** keep PhishNChips v5.2 as the primary
set (honestly labelled); add the Manual 300 as a small real-human secondary check; add Zenodo
v3 and the Zero-Day corpus as a synthetic track; keep Frontiers LLM + BEC as the existing
synthetic track. Do not add NEST-Phish to the primary analysis (n = 146); use it only for
the XAI cue-annotation comparison if at all.

---

## 6. Limitations of this search (stated, not hidden)

- **No file was downloaded.** Counts, splits, and generation methods for #22 and #23, and the
  licence for #5 and #6, are unknown from page text alone. A download-and-inspect step is
  required before any of them is used.
- **Kaggle/HF listing APIs were not queried exhaustively.** Kaggle was searched via web
  search + known pages, not via `kaggle datasets list --search` (that would need the CLI,
  and listing is not downloading — but it was not run here; a Phase 2 follow-up could run
  the CLI listing queries for completeness). HF API search returned a truncated result set
  (the `?search=phishing%20email` call rendered only the first record in the fetched text);
  the HF coverage here therefore rests on web search + per-dataset API calls, not a full
  listing.
- **Upload date vs collection date.** Several candidates were rejected on the grounds that
  their underlying corpora predate 2023 even though their upload dates are 2023–2026. That
  reasoning is correct for leakage purposes, but it means a genuinely recent re-collection
  of old-style mail would have been missed if its provenance statement was absent — the
  search can only judge what sources state.
- **Language scope.** Only English-language corpora were assessed for suitability; the
  Vietnamese PhishVN set was recorded but not evaluated as an English OOD candidate.
- **Time-box.** The three tiny Phase 0 §14 items listed in §1.3 were not re-checked.

---

*Search conducted 3 December 2026 by an independent preparation worker (no GPU, no downloads,
no repo modifications). Sources are quoted from the live pages/APIs listed above; every date,
count, and licence in §2–§4 comes from those sources or is marked unknown. This file is a
preparation artifact for Phase 2 decision-making, not a publication claim.*
