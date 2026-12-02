# Task 7 — Literature and novelty-claims audit (Worker 4, final scientific audit)

Scope: `phishing_xai_ieee/build_report.py` (Section III, §I, §IV.G, §VI.E,
§VII), the regenerated DOCX at
`~/workspace/your_files/Phishing_XAI_IEEE_Report.docx`, and the OOD
corpus-search record in
`experiments/modern_phishing_ood/reports/dataset_provenance.md` (the hunt
report, 2026-11-19/20) plus `results/RESULTS.md` §11/§11.6. No file was
modified. No literature citation was invented. DOCX cross-check (paragraph
text): "No verified real-world" 2x, "no prior study combines" 1x,
"addresses all four" 1x — the DOCX carries the same sentences audited
below.

## 1. What was ACTUALLY searched — the evidence base for claim (a)

The only documented corpus search in the repo is the OOD dataset hunt of
**2026-11-19/20 (PKT)**, recorded in
`experiments/modern_phishing_ood/reports/dataset_provenance.md`. There is
no separate literature/corpus search for the paper's Related Work section:
§III names 10 core papers (2024+, 1 survey + 3 conference + 6 journal)
and a second set of 10 studies (2025–2026, journals with impact factor
≥ 4.7) with **no databases, search strings, search dates, or
inclusion/exclusion criteria documented anywhere in `build_report.py`**.

### 1.1 The hunt as documented (dataset_provenance.md, "Methods note" + §8 + §14)

- **When:** 2026-11-19/20.
- **Sources / methods used:** `browser.search` (Hugging Face / Kaggle /
  web); Hugging Face API (`huggingface.co/api/datasets?search=…` and
  per-dataset API); Kaggle CLI (`kaggle datasets list --search …`,
  `datasets files`, `datasets download`); GitHub API (DataPhish org/repos);
  Zenodo API (record 20250116); Kaggle dataset pages via `browser.open`.
  No file larger than 500 MB was downloaded (largest 63.7 MB).
- **Search terms actually recorded:** only the four Kaggle CLI terms used
  for the Opara set (§8): "Opara phishing", "styloai", "ai-generated
  phishing emails", "AI generated phishing". **No other search terms are
  recorded anywhere in the hunt report.** The HF-API and browser-search
  query strings are not logged.
- **Overlap method:** normalised-text MD5 (lowercase, strip
  non-alphanumerics, collapse whitespace) against all 17,487 unique
  normalised hashes of the 18,650 training rows. Exact-duplicate
  detection only; near-duplicates (paraphrases, re-wrapped bodies) were
  NOT checked (provenance §0).
- **Candidates examined:** 14 numbered candidates (§§1–14), of which 13
  were inspected and 1 was not inspected at all (see §1.3).

### 1.2 The 14 candidates (provenance §§1–14, summary table)

| # | Candidate | Verdict in hunt | Why it fails the "verified real-world 2023+ phishing+legit email-body corpus" test |
|---|---|---|---|
| 1 | PhishNChips v5.2 (HF, Apr 2026, n=2,000) | ACCEPTED as primary OOD | Synthetic email bodies built around real verified URLs (PhishTank/OpenPhish/GitHub DB); prose is synthetic stimuli, not real inbox mail. |
| 2 | PhishFuzzer seeds, "Manual" 300 (GitHub, 2024–2026; 103 phish / 102 valid) | NEEDS WORK, small secondary check | Real human-collected per README, but **collection/labelling method not verified** from creation docs or paper — so it cannot count as a *verified* corpus. Full 3,300 seeds are mostly pre-2023 and 85 overlap training exactly. |
| 3 | Frontiers 2026 multi-LLM corpus (Zenodo 20250116, n=9,986) | ACCEPTED, synthetic track only | Phishing-only (no legit class); LLM side generated, human side 2007–2008 corpora. |
| 4 | Adversarial BEC dataset (Kaggle yoadjei, 2025-11-21, n=4,211) | ACCEPTED, synthetic track only | Fully synthetic (Gemini Flash 2.5); phishing-only; 30 NaN labels. |
| 5 | isuranga SPAM+Genuine 100k (Kaggle, 2025-09-27) | REJECTED | Template-simulated, not real mail (uniform dates, repeated template bodies, Microsoft sample domains). |
| 6 | ethancratchley Email Phishing Dataset (Kaggle, 2025-04-01) | REJECTED | Engineered features only, no raw text; sources are the training set's own sources. |
| 7 | francescogreco97 Human-LLM Generated (Kaggle, 2024-04-10) | REJECTED | Human side 2007–2022 (pre-2023); LLM side mislabelled/malformed files. |
| 8 | Opara et al. 2025 GPT-4o set (63+63, ESWA 2025) | NOT LOCATED | Kaggle link not found despite the four recorded searches; n=126 in any case. |
| 9 | Zenodo Phishing Email Curated Datasets (2024-09-25) | REJECTED | "11 datasets spanning from 1995 to 2022" — pre-2023 by construction. |
| 10 | Legacy compilations (naserabdullahalam / zefang-liu / subhajournal / puyang "seven-phishing", etc.) | REJECTED — leakage | Same legacy corpora (Enron, Ling, CEAS, Nazario, Nigerian, SpamAssassin, TREC) as the training set; 2023–2026 dates are republication dates, not collection dates. |
| 11 | PhreshPhish (HF, v1.0.0 2025-05-14; v1.0.1 2026-02-07) | REJECTED (not email) | Real, modern, well-labelled — but phishing *webpages* (HTML+URL), no email bodies. |
| 12 | PhishTank / OpenPhish / APWG feeds | REJECTED as email source | URL indicators only, no email bodies (they are the label-verification layer behind PhishNChips). |
| 13 | RSB-1000 (HF, Oct 2026, n=1,000) | REJECTED for email task | Fully synthetic SMS-style short messages, not emails. |
| 14 | mutahirshaukat Zero-Day Phishing Emails Corpus (Kaggle, updated 2026-05-11, 31.4 MB) | **NOT INSPECTED** | Name suggests modern phishing emails; provenance, labels and date coverage were never checked. |

Plus §14 lists further uninspected leads: tommyf1/phishing-email-dataset
and prince7489/phishing-email-detection-2026-dataset (tiny, tens of KB);
Dizzzy0x00/LLMGen-Phishing-Email-Dataset (HF, 2025-12-13, synthetic,
mixed-language); luongnv89/phishing-email (832 rows),
nosadaniel/phishing-email-training-dataset,
cybersectony/PhishingEmailDetectionv2.0 (small, no dates/provenance
checked); and the DataPhish companion dataset (arXiv:2511.21448, claiming
"recent real-world emails"), whose repo was not located.

### 1.3 What was NOT searched (limits that bound the claim)

- No systematic bibliographic-database search for corpora was run: no
  IEEE Xplore, Scopus, ScienceDirect, ACM Digital Library, or Google
  Scholar query is documented for the corpus hunt (those databases appear
  only in the *separate* Research Methodology Assignment 2 SLR protocol —
  4 databases searched 21 Nov 2026, PRISMA 934 → 787 → 12 — which is a
  methodology exercise on a different question, **not** this paper's
  corpus search, and must not be cited as evidence for claim (a)).
- No search-term log exists except the four Opara terms; the HF-API and
  web queries cannot be reproduced from the record.
- Candidate #14 (the "Zero-Day Phishing Emails Corpus", updated
  2026-05-11) was never inspected, and the DataPhish companion dataset
  claiming recent real-world emails was never located. Either could in
  principle be a real-world 2023+ corpus; the hunt report itself lists
  checking #14 as the first next step.
- Overlap checking was exact-hash only; a near-duplicate real-world
  corpus would not have been detected as overlapping, and no
  MinHash/TF-IDF near-duplicate check was run on the chosen set before
  the experiment (hunt §"Exact next steps", item 5).

## 2. Verdicts on the three claims

### 2.1 Claim (a) — "No verified real-world 2023+ phishing-plus-legitimate email-body corpus exists."

- Locations: §IV.G, line 369; §VII Threats to Validity, line 486 (identical
  sentence); `results/RESULTS.md` §11 (intro), §11.6 item 6, §9.
- Verdict: **UNSUPPORTABLE as a universal claim; supportable only as a
  scoped finding about the hunt that was actually done.** The hunt is a
  real, documented, 14-candidate search with measured sizes, dates and
  overlap figures — that part is solid. But a universal negative ("no
  … corpus exists") cannot rest on: an unlogged set of search terms, no
  bibliographic-database search, one directly-on-point candidate never
  inspected (#14), a second claiming recent real-world emails never
  located (DataPhish companion), and a near-miss (#2 PhishFuzzer Manual
  300) that is real and modern but unverified rather than non-existent.
  The word "verified" does genuine work — PhishFuzzer fails on
  verification, not on reality — but the paper never says that, so a
  reader can fairly cite PhishFuzzer as a counterexample.
- Exact corrected wording (§IV.G, line 369 — replace the whole sentence;
  same replacement at §VII, line 486):
  > "No verified real-world 2023+ phishing-plus-legitimate email-body
  > corpus was found among the sources searched for this study (a
  > 2026-11-19/20 search of Hugging Face, Kaggle, GitHub and Zenodo
  > covering 14 candidate datasets, of which 13 were inspected; see
  > §VII). The closest real modern candidate, the PhishFuzzer 'Manual'
  > 300 (103 phishing / 102 valid emails, 2024–2026), could not be
  > counted as verified because its collection and labelling method was
  > not verified, and one further candidate (the 'Zero-Day Phishing
  > Emails Corpus', Kaggle, updated 2026-05-11) was not inspected. The
  > out-of-distribution test therefore uses the best available proxies."
- And the second sentence of §IV.G must stay, unchanged in substance
  ("The primary set is PhishNChips v5.2 … synthetic stimuli built around
  real verified URLs, not real inbox mail"), because that qualification
  is accurate and is the honest label the hunt report mandates ("modern
  URL-grounded synthetic-stimuli OOD test, not real-world inbox mail").

### 2.2 Claim (b) — "To our knowledge no prior study combines a replication with leakage measurement, a faithfulness benchmark with an alpha ablation, a paired baseline ladder with a complexity verdict, a modern out-of-distribution test and a multimodal layer in one implementation."

- Location: §III Related Work, line 331 (final sentence of the second-set
  paragraph).
- Verdict: **NOT SUPPORTABLE as written; narrow it to the surveyed
  literature and to the combination as implemented.** Reasons, all from
  the paper's own text:
  1. **The paper never checks the combination against the literature it
     surveys.** Table I (line 332) covers only 4 prior studies
     (Uddin [1], Melendez [6], Bustio-Martínez [12], Aljofey [11]) on
     only 5 dimensions (Email, Faithfulness measured, OOD test,
     Multimodal, Latency). It does not assess any prior study on
     replication, leakage measurement, alpha ablation, paired baseline
     ladder, or complexity verdict — five of the six combined elements
     are absent from the table. The other 16 surveyed studies ([2]–[5],
     [7]–[10], [13]–[19]) are not in the table at all; [13]–[19] are
     covered by a single descriptive sentence each, with no
     combination check.
  2. **The closest prior work is not excluded by the evidence given.**
     Bustio-Martínez et al. [12] is described as "the closest prior work
     to the multimodal layer", with Table I marking its faithfulness and
     OOD columns "NR" (not reported) — "not reported" in this paper's
     reading is not evidence that the study lacks those elements, and
     the paper gives no basis for ruling out that it (or any of
     [13]–[19]) combines several of the elements.
  3. **"To our knowledge" does not cure an unchecked universal.** The
     knowledge base is 20 papers selected with no documented search
     (see §1 above): no databases, strings, dates or inclusion criteria.
     A combination claim over "no prior study" needs a search to be
     "our knowledge"; here the search is undocumented, so the claim
     overreaches even in its hedged form.
  4. **A stray sentence in the same paragraph undermines it.** Line 331
     also says: "Generator studies compare outputs and stop before the
     scanner in the SBOM literature; the same pattern holds here."
     SBOM (software bill of materials) literature has nothing to do
     with phishing detection and no SBOM study is cited; the sentence
     appears to be leftover template text and should be deleted, not
     defended.
- Exact corrected wording (§III, line 331 — replace the final two
  sentences, i.e. delete the SBOM sentence and replace the novelty
  sentence):
  > "Among the twenty studies surveyed in this section, none combines
  > all six elements of this implementation — a replication with
  > leakage measurement, a faithfulness benchmark with an alpha
  > ablation, a paired baseline ladder with a complexity verdict, a
  > modern out-of-distribution test, and a multimodal layer — as
  > summarised in Table I. That is a claim about the surveyed
  > literature, not a systematic-review finding: no bibliographic
  > database search with recorded strings and inclusion criteria was
  > run for this section, so a study outside the surveyed set could
  > combine elements of this programme."
- Consequential fix: Table I must be extended (or its caption qualified)
  so the claim is checkable: add columns for replication/leakage,
  alpha ablation, and paired ladder/complexity verdict, and either add
  rows for the remaining surveyed studies or state in the caption that
  only the four closest studies were compared. As it stands the table
  cannot support even the narrowed sentence. (Table edit is a paper
  change, not done here — flagged for the parent.)

### 2.3 Claim (c) — "Four gaps … This paper addresses all four gaps" / "Those are the four gaps this study closes."

- Locations: §I, line 300 ("This paper addresses all four gaps with a
  single reimplementation and evaluation programme"); §II.D, line 318
  ("Those are the four gaps this study closes"); §VI.E, line 483 ("We
  extend it in four directions: …").
- Verdict: **"addresses" is defensible for gaps 1, 3 and 4 and partial
  for gap 2; "closes" (line 318) is not defensible for any of the four.**
  "Closes" implies the gap is resolved; in every case the paper
  *measures or tests* the missing thing and finds the underlying problem
  still open (low faithfulness, unverified leakage figure, OOD collapse).
  Per-gap verdicts:

| Gap (as stated §I, line 300) | What the paper actually did (evidence) | Verdict | Correct verb |
|---|---|---|---|
| (1) Faithfulness never measured; explanations shown on 2 emails only | Measured: faithfulness benchmark at k=5, n=97 emails, 3 models (RoBERTa LITA comp 0.1055 / suff 0.0809; BiLSTM 0.0950; DistilBERT 0.0498); alpha ablation n=49; cross-model agreement n=10 (Jaccard 0.1004). But absolute scores are low (best comp 0.1115, LIME on RoBERTa), DistilBERT — the deployment pick — is least faithful, and faithfulness on 3 of 100 emails is NOT RUN (CUDA OOM). | **Addresses / measures; does not resolve.** The measurement gap is closed; faithful *explanation* is not achieved. | "measures" |
| (2) Evaluation hygiene weak; no leakage audit; reported 288/3,727 (7.7%) UNVERIFIED | Clean protocol enforces zero train–test overlap **by construction** (first-200-alphanumeric-char MD5 grouping + assertion). But: no group counts are ever logged, so the enforcement is unevidenced as a counted measurement (`LEAKAGE_RECONCILIATION.md`); the 288/3,727 figure remains UNVERIFIED with no replacement estimate; template/campaign/source leakage **cannot be established** (no source-corpus, campaign or sender IDs, no timestamps); OOD overlap was checked by exact hash only, near-duplicates not checked. | **Partially addresses.** The clean split is a genuine hygiene improvement; leakage *measurement* as a finding is still missing. | "partially addresses" |
| (3) No per-email latency reported; cost of model and explanations unknown | Measured: inference latency, median of 200 emails, batch 1, Tesla T4 — RoBERTa GPU 15.50 / CPU 242.50 ms, DistilBERT GPU 9.07 / CPU 118.62 ms, BiLSTM GPU 8.37 / CPU 19.90 ms, TF-IDF+LR CPU 1.09 ms, TF-IDF+SVC CPU 8.47 ms, CNN GPU 1.33 / CPU 1.65 ms; LITA explanation time RoBERTa 30.87 s, DistilBERT 15.69 s, BiLSTM 1.87 s/email. Caveats: TF-IDF GPU latency NOT MEASURED (no GPU implementation); two earlier CPU figures were mislabelled second GPU measurements and are excluded; no corrected re-benchmark has been run (no checkpoint in repo, no GPU on this machine); full-pipeline latency including OCR/QR/PDF extraction NOT measured (listed as future work). | **Addresses / measures for inference + explanation under the stated protocol; does not close** end-to-end deployment cost. | "measures" |
| (4) Robustness untested: no adversarial, homoglyph, image-hidden or second-dataset test | Tested: in-distribution perturbations (truncation, URL removal, typo/synonym) on 6 models (worst drop ~1.7 F1 points); OOD test on 6 modern sets, all 5 models; BEC-poisoned set (homoglyph/invisible-Unicode; RoBERTa R 0.4303 vs clean BEC 0.3772); multimodal layer for image-hidden phishing (synthetic n=96). But: no gradient-based / white-box adversarial attack was run; OOD perturbations were run only for RoBERTa/BiLSTM on the primary set, not all models/sets; and the substantive finding is failure, not robustness — best primary-OOD F1 0.3112, no model meets recall floor 0.85. | **Tests; does not resolve.** Robustness is now *evaluated*, and the evaluation shows the models are not robust to modern phishing. | "tests" |

- Exact corrected wording:
  - §I, line 300 — replace "This paper addresses all four gaps with a
    single reimplementation and evaluation programme, carried out as both
    implementer and researcher." with:
    > "This paper addresses the four gaps with a single reimplementation
    > and evaluation programme, carried out as both implementer and
    > researcher: it measures faithfulness (gap 1), enforces a clean
    > split while leaving the reported leakage figure unverified
    > (gap 2, partially addressed), measures per-email inference and
    > explanation latency (gap 3), and tests robustness and
    > out-of-distribution generalisation (gap 4). Measuring a gap is not
    > closing it: faithfulness remains low in absolute terms and no
    > model survives modern phishing."
  - §II.D, line 318 — replace "Those are the four gaps this study
    closes." with:
    > "Those are the four gaps this study addresses — by measuring
    > faithfulness, by enforcing a clean split, by measuring latency,
    > and by testing robustness — without claiming to close them: the
    > measurements show low faithfulness and a collapse on modern
    > phishing."
  - §VI.E, line 483 — replace "We extend it in four directions: a
    leakage audit of the clean protocol, which enforces zero train-test
    overlap by construction; …" (the four-direction list) with:
    > "We extend it in four directions: a clean-protocol split that
    > enforces zero train–test overlap by construction under the
    > first-200-character hash definition — the reported paper-protocol
    > figure of 288 of 3,727 test emails (7.7%) remains UNVERIFIED in
    > this repository and is not used as a finding, and campaign- or
    > source-level leakage cannot be established from this data; a
    > faithfulness benchmark that shows LITA beating random but scoring
    > low in absolute terms, with α = 0.5 confirmed as the best balance;
    > a baseline ladder with paired tests and a complexity verdict that
    > shows RoBERTa's complexity is not justified by a precision gain on
    > this dataset (see the deployment audit — this verdict is
    > RoBERTa-specific, not a verdict on transformers in general); and
    > a modern out-of-distribution test, a robustness test, a multimodal
    > layer and a latency measurement that the base paper does not
    > contain."

## 3. Search-strategy / limitations paragraph (for §IV or §VII — new text, not yet in the paper)

> "Literature and corpus search: the Related Work section (§III) surveys
> twenty studies — ten core papers from 2024 onwards (one survey, three
> conference papers, six journal articles) and ten further detection
> studies from 2025–2026 in journals with impact factors of 4.7 or
> higher — selected by the author without a recorded bibliographic
> database search: no databases, search strings, search dates, or
> inclusion and exclusion criteria were documented, so the novelty claim
> in §III is a claim about the surveyed literature, not a
> systematic-review finding. The search for a modern out-of-distribution
> corpus was separate and is documented in
> `experiments/modern_phishing_ood/reports/dataset_provenance.md`: on
> 2026-11-19/20, Hugging Face (API and web search), Kaggle (CLI search,
> file listing and download), GitHub (API) and Zenodo (API) were searched
> and fourteen candidate datasets were examined, thirteen of them
> inspected in full with measured sizes, dates, licences and exact-hash
> overlap against the training set; the only search terms recorded are
> the four Kaggle queries used for one candidate ('Opara phishing',
> 'styloai', 'ai-generated phishing emails', 'AI generated phishing').
> No systematic search of IEEE Xplore, Scopus, ScienceDirect or ACM
> Digital Library was run for corpora, one candidate (the 'Zero-Day
> Phishing Emails Corpus', Kaggle, updated 2026-05-11) was not inspected,
> and a further dataset claiming recent real-world emails (DataPhish,
> arXiv:2511.21448) was not located, so the statement that no verified
> real-world 2023+ phishing-plus-legitimate email-body corpus was found
> is scoped to the sources searched. Overlap checking throughout was by
> exact normalised-text hash only; near-duplicates were not checked.
> These limits bound both the novelty claim and the
> out-of-distribution conclusions: the primary OOD set is synthetic
> stimuli around real verified URLs, not real inbox mail, and a verified
> modern corpus remains the field's missing resource."

## 4. What was checked and what was not

- Checked: all three claims verbatim in `build_report.py` (lines 300,
  318, 331, 369, 483, 486) and in the regenerated DOCX paragraph text;
  the full hunt record (`dataset_provenance.md`, §§0–14 + methods note +
  ranked recommendation + next steps); the four-gap evidence in
  `results/RESULTS.md` (§§5, 6, 8, 10, 11) and
  `LEAKAGE_RECONCILIATION.md` (first-200-char hash, no group counts,
  campaign/source leakage unestablishable); Table I contents (line 332).
- Deliberately not conflated: the RM Assignment 2 SLR protocol (4
  databases, PRISMA 934 → 787 → 12, 21 Nov 2026) is a separate
  methodology exercise and is not evidence for any claim in this paper.
- Not checked (other workers' tasks): whether the 20 surveyed papers'
  bibliographic details (venues, impact factors, accuracies) are correct;
  the leakage figure itself; the OOD numbers beyond the corpus-search
  scope.
- Open item for the parent: Table I needs new columns (replication/
  leakage, alpha ablation, paired ladder/complexity verdict) or a
  qualifying caption before even the narrowed claim (b) is checkable
  from the paper itself.
