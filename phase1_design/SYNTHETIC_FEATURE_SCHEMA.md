# 05 — Synthetic Feature Schema and Augmentation Experiment Design (Phase 1 design, DRAFT)

**Project:** Phishing Email Detection with XAI (`phishing_xai_impl`)
**Branch:** `feature/multimodal-baselines`, HEAD `6a23709`
**Status:** DRAFT — design only. No feature table was built, no synthesiser
was trained, no augmentation run was executed, no GPU or quota was used, no
existing file was modified to produce this document.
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
| `src/phishing_xai/data.py` | `clean_text` (lowercases, strips HTML via BeautifulSoup, collapses whitespace), `deduplicate_data`, `create_stratified_splits` | The schema is two columns only. `clean_text` **destroys** case and HTML, so any feature that needs case or markup must be derived from the raw `"Email Text"`, not from `clean_text`. Splits: train 11,215 / val 2,803 / test 3,495 |
| `src/phishing_xai/url_risk.py` | `score_url`, `UrlRiskConfig`, `SUSPICIOUS_TLDS`, `URL_SHORTENERS`, `BRAND_DOMAINS`, `registered_domain` | A vetted static URL scorer already exists. URL lexical features are DERIVABLE by reusing it, not by writing a new scorer |
| `src/phishing_xai/extract.py` | `.eml` part kinds, `_extract_headers` (Subject, From, Reply-To, Return-Path, Message-ID, SPF/DKIM/DMARC from Authentication-Results), safety caps | Headers, attachments, QR and PDF features exist **only** in the `.eml` track. The CSV has none of them, so they are UNAVAILABLE for the CSV feature table (§3) and real only in the 120-file multimodal set (§4) |
| `src/phishing_xai/multimodal.py` | Fusion weights, flag contributions, corroboration gate | The downstream consumer already combines text, URL and flag evidence; the feature table's URL and flag features are the tabular mirror of those channels |
| `src/phishing_xai/augment.py` | WordNet synonym replacement, train-only, +2,863 phishing examples | The only existing augmentation. It is the control arm (track T4, §6) against which LLM and GAN augmentation must be compared |
| `DATASET_PROVENANCE.md` | Primary-set detail; 533 "empty"-word conflicting rows dropped; no per-email dates, source IDs, or licence | Provenance gaps bound what the feature table can claim: no temporal feature is possible, and no source-corpus feature exists |
| `results/RESULTS.md` §11 | OOD results for all five models | Primary OOD (PhishNChips n=2,000): best F1 TF-IDF+LR 0.3112; no model meets the 0.85 recall floor. Synthetic-shift evaluation (§6.5) must never be labelled real-world OOD |
| `results/reproducibility_phase1/MODERN_OOD_SEARCH.md` | Independent modern-OOD search, 3 Dec 2026 | No verified real-world 2023+ phishing+legit email-body corpus was found in two searches; the augmentation experiment therefore measures *synthetic-shift* robustness, not real-world generalisation |
| `data/Phishing_Email.csv` via `data.py` (read-only measurement, 10 Dec 2026) | Retained 17,513 rows (Safe 10,977 / Phishing 6,536); per-label rates for the features marked "measured" in §2 | Every "measured" figure in §2 comes from this run, on the retained set after `load_data` + `deduplicate_data`. Figures marked "not measured" were not computed in this round and must not be quoted as data |

### 0.1 Availability counts (summary)

| Status | Count | Meaning |
|---|---|---|
| **AVAILABLE** | 13 | Directly computable from the email text with a regex or a count, right now |
| **DERIVABLE** | 15 | Computable with a parser (URL scorer, HTML parser, first-line heuristic), with stated coverage limits |
| **UNAVAILABLE** | 13 | No column, no header, no attachment, no date exists in the CSV; cannot be derived without inventing data |
| **Total candidate features** | **41** | Full table in §2–§3 |

The headline finding of this schema is the third row: **13 of 41 candidate
features — including every sender, header, authentication, date, and
attachment feature — are unavailable in the primary dataset.** Any design
that assumes those features exist for the CSV track is designing for a
dataset this project does not have.

---

## 1. Derivation rules (apply to every feature in §2)

1. **Two text sources, never mixed silently.** Features marked `raw` are
   derived from the raw `"Email Text"` *before* `clean_text`. Features
   marked `clean` are derived from `clean_text`. A feature that needs case
   (uppercase ratio) or markup (HTML indicators) and is computed on
   `clean_text` is wrong by construction, because `clean_text` lowercases
   and strips HTML.
2. **Train-only fitting.** Any constant fitted to data (winsorising caps,
   bin edges, categorical vocabularies, entropy thresholds) is fitted on
   the training partition only (11,215 rows) and recorded in the derivation
   manifest. A cap fitted on all 17,513 rows leaks validation/test
   information.
3. **Missingness is a value, not a gap to fill silently.** A feature that
   cannot be computed for a row (e.g. no URL present, so no URL lexical
   features) is recorded as missing with a stated missingness code, and the
   synthesiser configuration must say how missingness is handled (a
   separate "absent" category for categorical features; a sentinel plus an
   indicator column for continuous ones). Imputing a "typical" URL shape
   for a URL-less email would fabricate evidence.
4. **Outliers are capped, not deleted, and the cap is recorded.** Word
   counts are extreme (safe max >3.5M words; see §2, F01). The proposed
   cap is the training p99.5 per class, recorded in the manifest; the
   uncapped values are kept in a separate audit column, never fed to the
   synthesiser.
5. **Label is a column, not a feature.** `label` (0 Safe / 1 Phishing) is
   carried in the table as the conditional variable for CTGAN/TVAE and the
   target for efficacy checks. It is not a "feature" the synthesiser is
   free to invent independently of the other columns.
6. **Derivation code is versioned.** The derivation script, its version,
   and the per-column source function are part of the manifest (file 03
   §6 pattern). If the derivation changes, synthetic rows built under the
   old version are stale.

---

## 2. Feature table (CSV track — derived from `data/Phishing_Email.csv`)

Label rates below are measured on the retained 17,513 rows (Safe 10,977 /
Phishing 6,536) unless the row says "not measured". Rates are the fraction
of rows in that class with the feature present (binary features) or the
stated summary (continuous features).

### 2.1 AVAILABLE — directly computable from the text (13 features)

| # | Feature | Source | Type | Missingness | Label relationship (measured 10 Dec 2026) | Leakage / privacy risk | Suitability for generation |
|---|---|---|---|---|---|---|---|
| F01 | `email_word_count` | clean (whitespace split) | int | 0% (empty rows already dropped) | Median Safe 183 / Phish 145; mean Safe 698 / Phish 318 (outlier-skewed); p90 Safe 794 / Phish 670; max Safe >3.5M words / Phish 11,625 | Low. Counts carry no identity, but the >3.5M-word outlier is a fingerprint of one real row; cap it (rule 4) | **Yes — core.** Primary length feature for CTGAN/TVAE; needs mode-specific normalisation (skewed, multimodal) |
| F02 | `email_char_count` | clean | int | 0% | Median Safe 1,010 / Phish 752 chars | Low | **Yes — core.** Strongly correlated with F01; keep both and let the pair-trend check (§5 of file 04) judge whether the synthesiser preserves the correlation |
| F03 | `n_urls` | clean (URL regex, as in `url_risk.extract_urls`) | int | 0% (0 = no URL) | Mean Safe 1.02 / Phish 0.28; max 3,131 (outlier row); ≥1 URL: Safe 30.1% / Phish 11.1% | Low | **Yes — core.** But note the direction: URL presence is *anti*-correlated with phishing here. A synthesiser that "helpfully" gives phishing rows more URLs would be unfaithful to the data |
| F04 | `has_url` | clean (F03 > 0) | binary | 0% | Safe 30.1% / Phish 11.1% | Low | **Yes.** The binary companion to F03; the pair (F03, F04) is a consistency check (F04=0 ⟺ F03=0) |
| F05 | `urgency_indicator` | clean (regex: `urgent`, `immediately`, `act now`, `verify your|now`) | binary | 0% | Safe 4.2% / Phish 10.3% | Low | **Yes.** Weak separator; prompts/templates must not over-use urgency (file 03 §1.2) |
| F06 | `click_lure_indicator` | clean (regex: `click here`, `click (the )?link`) | binary | 0% | Safe 1.0% / Phish 17.2% | Low | **Yes.** Strongest single cue measured, still only 1 in 6 phishing rows |
| F07 | `account_threat_indicator` | clean (regex: `password`, `account suspend|verif|clos`, `suspended`) | binary | 0% | Safe 1.2% / Phish 1.3% — no separation | Low | **Marginal.** Keep for completeness; a synthesiser that invents a strong association here is hallucinating one |
| F08 | `generic_greeting_indicator` | clean (regex: `dear customer`, `dear user|valued`) | binary | 0% | Safe 0.0% / Phish 0.4% | Low | **Yes, as a canary.** Rare value; if CTGAN/TVAE drops it entirely, that is mode collapse (file 04 §5.3) |
| F09 | `has_at_sign` | clean (`@` present) | binary | 0% | Safe 49.7% / Phish 28.4% | Low–medium. `@` strings are mostly addresses inside bodies; they are not sender evidence, and must never be presented as such | **Yes, with the caveat in the label column.** Do not rename it to anything sender-related |
| F10 | `has_long_number` | clean (regex: a digit run ≥4) | binary | 0% | Safe 73.7% / Phish 42.7% | Low | **Yes.** A proxy for order/invoice/account numbers; the class gap is large and unexplained — report it, do not explain it away |
| F11 | `benign_business_indicator` | clean (regex: `unsubscribe`, `newsletter`, `meeting`, `invoice`, `receipt`, `order confirm|ship`) | binary | 0% | Safe 14.5% / Phish 14.0% — no separation | Low | **Marginal.** No label signal, but useful as a *negative* control: a synthesiser that makes this phishing-associated is wrong |
| F12 | `n_exclamation_marks` | raw (count of `!`) | int | 0% | **Not measured** — distribution UNVERIFIED | Low | **Yes, pending measurement.** Cheap to compute; measure before the pilot and add the rates to this table |
| F13 | `uppercase_ratio` | raw (fraction of cased characters that are uppercase) | float [0,1] | 0% | **Not measured** — distribution UNVERIFIED; must be raw-text, since `clean_text` lowercases | Low | **Yes, pending measurement.** A classic phishing cue whose real rate in this dataset is unknown; do not assume it separates the classes |

### 2.2 DERIVABLE — computable with a parser, with coverage limits (15 features)

| # | Feature | Source | Type | Missingness | Label relationship | Leakage / privacy risk | Suitability for generation |
|---|---|---|---|---|---|---|---|
| F14 | `subject_present` | raw (first-line / leading-line heuristic) | binary | Heuristic: the CSV has no subject field; "subject" is whatever the first line looks like. Coverage and accuracy UNVERIFIED | **Not measured** | Low | **With caution.** The heuristic is the weak point: if the first line is not a subject, every downstream subject feature inherits the error. Validate the heuristic on a 200-row human sample before the pilot |
| F15 | `subject_word_count` | raw (words in the derived subject, F14) | int | Missing when F14=0 | **Not measured** | Low | **With caution** (same heuristic dependency as F14). Generation suitability is conditional on the heuristic validation |
| F16 | `subject_urgency` | raw (urgency regex on the derived subject) | binary | Missing when F14=0 | **Not measured** | Low | **With caution** (same as F14/F15) |
| F17 | `sender_domain_category` | clean (email-address pattern in body text, domain mapped to a category: freemail / corporate / placeholder / other) | categorical | High: only rows containing an address-like string yield a value (has_@ is 49.7% Safe / 28.4% Phish, and most of those are *not* sender addresses) | **Not measured** | **Medium.** Body addresses may be real addresses from real mail. Categories only — never store the raw address in the feature table, and never generate a real domain | **Marginal.** Low coverage and high misinterpretation risk. If used, the category set must be coarse (freemail / corporate / other / absent) and the "absent" rate reported prominently |
| F18 | `url_scheme` | `url_risk.score_url` on the first/worst URL (per email) | categorical (`https` / `http` / `other` / `absent`) | Absent when F04=0 (69.9% Safe / 88.9% Phish) | **Not measured** (per-scheme rates) | Low | **Yes.** Reuses vetted in-repo code; the `http` (non-HTTPS) signal carries a +0.10 weight in `UrlRiskConfig` |
| F19 | `url_tld_class` | `url_risk` (`SUSPICIOUS_TLDS` vs common vs other) | categorical | Absent when F04=0 | **Not measured** | Low | **Yes.** Suspicious-TLD signal is +0.20 in `UrlRiskConfig`; keep the class coarse so the synthesiser is not asked to reproduce a 100-way TLD distribution |
| F20 | `url_subdomain_count` | `url_risk` (labels left of the registered domain) | int | Absent when F04=0 | **Not measured** | Low | **Yes.** 3+ subdomains is +0.15 in `UrlRiskConfig`; a key pairing constraint (file 04 §6.2) |
| F21 | `url_hyphen_count` | `url_risk` (hyphens in host) | int | Absent when F04=0 | **Not measured** | Low | **Yes.** 5+ hyphens is +0.15; same pairing role as F20 |
| F22 | `url_is_ip_host` | `url_risk` (host parses as an IP address) | binary | Absent when F04=0 | **Not measured** | Low | **Yes.** IP host is +0.30, the largest single URL weight; rare in real data, so it is a mode-collapse canary like F08 |
| F23 | `url_is_shortener` | `url_risk` (`URL_SHORTENERS` set) | binary | Absent when F04=0 | **Not measured** | Low | **Yes.** +0.25 in `UrlRiskConfig` |
| F24 | `url_brand_mismatch` | `url_risk` (brand keyword in subdomain/path, registered domain differs from `BRAND_DOMAINS`) | binary | Absent when F04=0 | **Not measured** | Low | **Yes, with a caveat.** The brand list in `url_risk.py` is a fixed heuristic set (20 brands); the feature inherits its coverage limits and must not be read as "all brand impersonation" |
| F25 | `url_max_token_entropy` | `url_risk` (Shannon entropy of the longest host/path token, ≥16 chars) | float | Absent when F04=0, or when no token reaches 16 chars | **Not measured** | Low | **Yes.** High-entropy token (≥4.0 bits/char) is +0.15; the pairing hypothesis H-GAN-3 (file 04) says this is the feature LLMs will struggle most to realise |
| F26 | `url_risk_score` | `url_risk.score_url` (worst URL per email, clamped [0,1]) | float | 0.0 when F04=0 (a real value, not missing) | **Not measured** as a distribution; the scorer's calibration (benign URLs <0.35, stacked-signal URLs >0.7) is documented in `url_risk.py` | Low | **Yes, as a derived summary.** It collapses F18–F25 into one number, so it must never be the *only* URL feature in the table — keep the components, or the synthesiser cannot learn which signal drives the score |
| F27 | `html_tag_present` | raw (regex for `<a|img|table|div|html|body|br|font|span`, `href=`) | binary | 0% on raw text | Safe 40.2% / Phish 36.0% (measured as "html-ish" on clean text — an approximation; the raw-text rate is UNVERIFIED and may differ) | Low | **Yes — raw text only.** The single most important derivation-rule consequence in this document: computed on `clean_text`, this feature is always 0, because `clean_text` strips HTML |
| F28 | `html_anchor_count` | raw (count of `<a ... href=` occurrences) | int | 0 when F27=0 | **Not measured** | Low | **Yes, pending measurement** (raw text only) |
| F29 | `hidden_text_present` | raw (HTML hidden-style patterns: `display:none`, `visibility:hidden`, `font-size:0`, white-on-white — same patterns as `extract.py`) | binary | 0% on raw text; effectively 0 in the CSV, since the CSV's HTML is fragmentary | **Not measured**; expected near-zero in the CSV | Low | **No for the CSV track** (near-constant column; a synthesiser cannot learn from it). **Yes for the `.eml` track** (§4), where hidden text is a real, extracted part |

**Note on F18–F26 (the URL block):** these nine features are missing for
most phishing rows (88.9% have no URL at all). That missingness is
structural and informative — it is the single biggest modelling fact about
the URL block. The synthesiser must model "URL absent" as a first-class
outcome, not as a missing value to impute. Any configuration that imputes
URL features for URL-less rows is rejected at design review.

### 2.3 UNAVAILABLE — no column exists; do not invent (13 features)

| # | Feature | Why it is unavailable | What would be needed | Generation suitability |
|---|---|---|---|---|
| F30 | `sender_address` | No sender column; no From header in the CSV | The original `.eml` files, which the project does not have for the primary set | **No (CSV track).** Synthetic sender addresses may only appear inside LLM-generated *text* (file 03) or in the synthetic `.eml` track (§4), never as a CSV column |
| F31 | `sender_domain` (true) | Same as F30 | Same as F30 | **No (CSV track).** F17 is the only sender-adjacent feature, and it is a body-text heuristic, not a sender domain |
| F32 | `reply_to_domain` / `reply_to_mismatch` | No Reply-To header in the CSV | Original headers | **No (CSV track).** Real in the `.eml` track only, where `extract.py` parses it |
| F33 | `spf_verdict` | No Authentication-Results header in the CSV | Original headers | **No (CSV track).** Real in the `.eml` track only |
| F34 | `dkim_verdict` | Same as F33 | Same as F33 | **No (CSV track).** Real in the `.eml` track only |
| F35 | `dmarc_verdict` | Same as F33 | Same as F33 | **No (CSV track).** Real in the `.eml` track only |
| F36 | `message_id_domain` | No Message-ID in the CSV | Original headers | **No (CSV track).** Real in the `.eml` track only |
| F37 | `email_date` / `days_since_...` (any temporal feature) | No date column; Kaggle upload date (2023-07-06) is the only date, and it is a property of the file, not of any email | Per-email dates, which do not exist | **No.** No temporal split, no trend feature, no "modern vs legacy" feature is possible on this dataset. The OOD temporal analysis in RESULTS.md §11 was correctly recorded as NOT RUN for this reason |
| F38 | `attachment_count` | No attachment column; attachments are not in the CSV at all | Original `.eml` files | **No (CSV track).** Real in the `.eml` track only (120 files) |
| F39 | `attachment_types` / `attachment_filenames` | Same as F38 | Same as F38 | **No (CSV track).** Real in the `.eml` track only |
| F40 | `mime_part_count` / `mime_structure` | No MIME structure in a two-column CSV | Original `.eml` files | **No (CSV track).** Real in the `.eml` track only |
| F41 | `qr_present` / `qr_url` | No QR information in the CSV | Image/QR extraction on original mail | **No (CSV track).** Real in the `.eml` track only; QR payloads in generated mail must be placeholder URLs (file 03 §4.4) |
| F42 | `pdf_attachment_present` / `ocr_text_present` | Same as F38–F41 | Same as F38–F41 | **No (CSV track).** Real in the `.eml` track only |

**The rule, restated:** a feature marked UNAVAILABLE is not a feature with
missing values. It is a feature that does not exist for this dataset, and
filling it with invented values would manufacture the very signal the study
is trying to measure. The CSV tabular track uses F01–F29 only (with F29
effectively constant and F14–F16 conditional on a heuristic validation).
The `.eml` track (§4) is where F32–F42 live.

---

## 3. Leakage and privacy notes for the feature table

| Risk | Assessment |
|---|---|
| **Re-identification via rare feature combinations** | A row with an extreme word count (>3.5M words) or an extreme URL count (3,131 URLs) is identifiable as a single real email. Mitigation: winsorising caps (rule 4), and the memorisation checks in file 04 §5.2. The feature table must never be published row-for-row alongside the raw text |
| **Label leakage through derivation** | None of F01–F29 is derived using the label. The label is carried as a column, not used to compute any feature. (The *rates* in §2 differ by label — that is the signal, not leakage.) |
| **Near-duplicate leakage into synthetic rows** | The synthesiser is trained on train only, but a synthetic row could still coincide with a validation/test row's feature vector by chance in a coarse feature space. Mitigation: the exact-match check vs val/test (file 04 §3.3) and the bootstrap-null memorisation test (file 04 §5.2) |
| **Contamination via the LLM track** | LLM prompts must be built from *aggregate* statistics (the rates in §2) and templates, never by pasting real training emails into a prompt as few-shot examples. Pasting real rows into a hosted-API prompt would expose real mail to a provider and would let the generator memorise and regurgitate it. Few-shot examples, if used at all, must be synthetic examples written for the purpose, and their use must be recorded in the prompt manifest |
| **Privacy of the `.eml` track** | The 120-file multimodal set is synthetic by construction (template-generated, seed 42); it contains no real personal data. Any extension of that set must keep it that way: synthetic identities only |

---

## 4. The `.eml` track (where the UNAVAILABLE features are real)

The multimodal eval set (`data/multimodal_eval/`, 120 `.eml`, 60 phishing /
60 benign, 24 val / 96 test) is the only place in the project where
header, attachment, QR and PDF features exist as real, extracted values.
Its feature table is a *different* table from §2, with different rows and a
different purpose (evaluating the fusion pipeline, not training the text
models). It is specified here only so that the two tables are not confused:

| Feature (`.eml` track) | Source | Status |
|---|---|---|
| Subject, From, Reply-To, Return-Path, Message-ID (+ domain) | `extract.py::_extract_headers` | Real, per file |
| SPF / DKIM / DMARC verdicts | `extract.py::_parse_auth_results` | Real, but only where the synthetic file carries an Authentication-Results header; coverage to be measured, not assumed |
| Part kinds and counts (body, image, pdf_text, pdf_ocr, qr, docx, zip_listing, svg_text, hidden_text) | `extract.py::extract_eml` | Real, per file |
| Link list + anchor/href mismatch flags | `extract.py::_parse_html` | Real, per file |
| URL risk scores (worst URL, QR vs non-QR) | `multimodal.py::score_urls_for_email` | Real, per file |
| Flag score and contributions | `multimodal.py::score_flags` | Real, per file |
| OCR word boxes, QR payloads | `extract.py::ocr_image`, `decode_qr` | Real, per file |

**Constraint:** n=120 is too small to train a tabular synthesiser on. The
`.eml` feature table is for evaluation and for *pairing validation* (file 04
§6), not for CTGAN/TVAE training. Extending it is a generation task for the
LLM track (template M-1, file 03 §5.5), not a tabular-synthesis task.

---

## 5. Quality, diversity, memorisation, mode-collapse and distribution-similarity checks

These checks are defined here (they belong to the schema, because they are
computed on the feature table) and executed as specified in file 04 §5.
Each check names its input (real train table vs synthetic table), its
metric, and its proposed gate. Gates marked "proposed" are proposals
awaiting pilot numbers; they are not measured values.

| Check family | Metric | Gate (proposed) |
|---|---|---|
| **Quality — column shapes** | SDMetrics `QualityReport` per-column KS (continuous) / TVD (categorical), per class | Report per column; a column whose synthetic shape diverges is named, not averaged away. No single-number gate |
| **Quality — pair trends** | SDMetrics correlation / contingency similarity, with explicit reporting for (word count × URL count), (urgency × click-lure), (length × has_url) | Same as above: report the named pairs explicitly |
| **Quality — boundary adherence** | SDMetrics `DiagnosticReport`; synthetic values outside real [min, max] | Zero violations accepted (a violation is a rejected row) |
| **Diversity** | Per-column entropy (categorical) and inter-quartile range (continuous) of synthetic vs real; distinct-value counts | Synthetic entropy within 20% of real entropy per column (proposed); a column with zero synthetic variance where real variance exists is a failure |
| **Memorisation** | Exact feature-vector match rate vs train; nearest-neighbour (Gower) distance distribution vs the held-out-real baseline; 13-gram overlap for paired text | Exact-match rate at or below the bootstrap null (file 04 §5.2); any exact match vs val/test rejects the row |
| **Mode collapse** | Per-column mode counts (continuous, histogram-based) and per-value rates (categorical) | Every categorical value at ≥1% in real train data appears in synthetic data within 2× of its real rate; continuous columns retain their real mode count (proposed, pilot to confirm measurability) |
| **Distribution similarity** | Per-feature KS / chi-square tests, synthetic vs real-train, per class; plus the ML-efficacy check (file 04 §5.1) | Reported per feature with p-values / effect sizes; no global gate before the pilot |
| **Artefacts** | Impossible-combination rate (e.g. F04=0 with F03>0; URL lexical features populated when F04=0) | ≤1% of rows (proposed); above that, the synthesiser configuration is revised, not the check |

---

## 6. Augmentation experiment design (brief section H)

### 6.1 Question and hypotheses

**Question:** does adding synthetic data (LLM-generated text, CTGAN/TVAE
structured rows, or their paired combination) to the training set improve
the classifiers' *generalised* performance — across accuracy, precision,
recall, F1, ROC-AUC, OOD (synthetic-shift), robustness, and latency — or
does it merely improve in-distribution fit?

**Hypotheses (to test, not assumed):**

- **H-AUG-1:** LLM-only augmentation at low ratios (10–25%) improves
  phishing recall on the synthetic-shift sets without harming precision,
  because it adds linguistic diversity the WordNet baseline cannot.
- **H-AUG-2:** LLM-only augmentation at high ratios (50–100%) harms
  precision, because the difficult-benign templates (file 03, B-1/B-3) are
  genuinely confusable and the model trades precision for recall.
- **H-AUG-3:** CTGAN/TVAE-only augmentation does not improve the *text*
  models at all (it produces no text); it improves only tabular/lexical
  baselines. Any text-model gain attributed to the tabular track without
  pairing is a measurement error.
- **H-AUG-4:** the paired combination (structured row + LLM body that
  passes the pairing check) beats either track alone on the synthetic-shift
  sets, because it adds both linguistic and structural diversity that is
  internally consistent.
- **H-AUG-5:** no augmentation track closes the primary-OOD gap (best F1
  0.3112, RESULTS.md §11), because the gap is a real distribution shift,
  not a data-scarcity problem. A claim to the contrary would need
  OOD-set evidence, and the OOD sets are synthetic stimuli, not real mail.

### 6.2 Tracks

| Track | Training data | What it tests |
|---|---|---|
| **T0 — original only** | Train 11,215 as-is | Baseline. Every other track is compared against this, with paired statistics, not against each other alone |
| **T1 — LLM-only** | Train + LLM-generated bodies (file 03), at ratios §6.3 | Whether LLM text diversity helps, and at what ratio precision starts to fall (H-AUG-2) |
| **T2 — CTGAN/TVAE-only (tabular)** | Train derived table + synthetic structured rows; downstream model is a *tabular* classifier (logistic regression / random forest on F01–F29), not a text model | Whether structured synthesis helps a tabular baseline (H-AUG-3). This track has no text-model result by construction |
| **T2p — CTGAN/TVAE paired** | Train + paired examples (file 04 §6): synthetic structured row + LLM body that passed the pairing check | Whether *consistent* structured+text augmentation beats LLM-only (H-AUG-4) |
| **T3 — combined** | Train + LLM bodies + paired examples (T1 + T2p at the same ratio) | Whether the two sources of diversity stack or interfere |
| **T4 — controlled NLP** | Train + WordNet synonym augmentation (existing `augment.py`, +2,863 phishing examples to balance) | Control arm: the augmentation the project already has. Any new track must beat T4, not just T0, to be worth its cost |

### 6.3 Ratios (configurations)

Ratios are synthetic rows added as a percentage of the original training
size (11,215). Each ratio is a separate configuration, run for each
applicable track:

| Ratio | Synthetic rows added | Train size after augmentation |
|---|---|---|
| 10% | 1,122 | 12,337 |
| 25% | 2,804 | 14,019 |
| 50% | 5,608 | 16,823 |
| 100% | 11,215 | 22,430 |

Class balance within the added rows is a second factor: (a) match the
training balance (62.6% safe / 37.4% phishing); (b) balanced 50/50. The
default is (a); (b) is a separate configuration, not a silent choice.
The full matrix is therefore tracks × ratios × balance options; the pilot
runs the 10% and 25% ratios only, and the 50%/100% ratios are scheduled
after the pilot's precision numbers are known (H-AUG-2 says precision may
fall at high ratios — spending quota to generate 11,215 rows before knowing
that would be wasteful).

### 6.4 Models and evaluation protocol (per configuration)

- **Models:** all five existing models (RoBERTa, BiLSTM, CNN, TF-IDF+LR,
  TF-IDF+SVC, DistilBERT — the five in RESULTS.md §11 plus CNN where it
  exists). In the pilot, the cheap models (TF-IDF+LR/SVC, DistilBERT seed
  42) run first; RoBERTa/BiLSTM run only on configurations the pilot
  shortlists, to conserve GPU quota.
- **Thresholds:** fitted on validation only, never test, never OOD — the
  same rule as the rest of the project. Report at threshold 0.5 and at the
  validation-fitted threshold (precision-maximising subject to recall
  ≥ 0.85, the project ladder rule).
- **Seeds:** 42 / 1 / 7 throughout. RoBERTa is seed-42-only until its
  seeds 1/7 run is approved and executed (a separate, pre-existing open
  decision, not part of this design).
- **Statistics:** paired bootstrap 95% CIs on the difference vs T0 for
  precision, recall, F1 and ROC-AUC (1,000 resamples, seed 42); McNemar
  exact two-sided on paired errors vs T0. Report CIs, not point
  differences alone. A track "wins" only when its paired CI excludes zero
  *and* the precision condition in §6.6 holds.
- **Splits:** `results/splits.json` (train 11,215 / val 2,803 / test
  3,495) throughout. Synthetic rows are added to train only. Validation
  and test are never augmented, never used for generation, and never
  decontaminated-against in the loose sense — the exact-match check (file
  04 §3.3) applies to them.

### 6.5 Evaluation sets (what each one can and cannot show)

| Set | What it measures | What it must never be called |
|---|---|---|
| Text test (n=3,495) | In-distribution performance | — (this is the honest in-distribution claim) |
| Validation (n=2,803) | Threshold fitting and generator/synthesiser selection | Not a test set; do not report it as one |
| PhishNChips v5.2 (n=2,000) | Synthetic-shift ranking and calibration (URL-grounded synthetic stimuli) | Real-world OOD. It is synthetic stimuli around real URLs, not inbox mail |
| Frontiers LLM (n=5,986), Frontiers human (n=6,000), BEC (n=5,181), BEC-poisoned, PhishFuzzer (n=205) | Secondary synthetic-shift / legacy checks, with the shared-legit-1,000 caveat (5 of 6 sets share the same legit sample) | Independent OOD evidence. Their FPRs are not independent measurements |
| Multimodal eval test (n=96) | Fusion-pipeline behaviour on paired synthetic `.eml` | Real-world multimodal performance |
| Robustness sets (truncation / URL-removed / typo, per RESULTS.md §8) | Sensitivity to surface perturbations | Adversarial robustness in general |

### 6.6 Decision rules (how the experiment's verdict is reached)

1. **Precision-first, with the recall floor.** The deployment-relevant
   verdict for each configuration is the precision-first ladder: highest
   phishing-class precision subject to recall ≥ 0.85 (the project rule).
   A configuration that raises F1 while lowering precision below the T0
   precision (with a paired CI excluding zero) is reported as a precision
   regression, not a win — even if its F1 is higher.
2. **Generalised picture, not a single metric.** The final verdict for
   each track reports accuracy, precision, recall, F1, ROC-AUC, OOD
   (synthetic-shift) F1 and ROC-AUC, robustness drops, ECE, and latency
   together. No track is recommended on one metric.
3. **Cost accounting.** Every configuration reports its generation cost
   (hosted-API spend and/or GPU-hours consumed) alongside its metrics, so
   the owner can judge whether a 0.5-point gain was worth the quota.
4. **Negative results are results.** If no track beats T0 on the paired
   criteria, the finding is "synthetic augmentation did not improve
   generalised performance at these ratios", and the design's
   recommendation is to stop, not to try a higher ratio in the hope that
   more of the same helps.

### 6.7 Assumptions (explicit)

1. The LLM generation pipeline (file 03) and the tabular pipeline
   (file 04) both pass their pilot gates before the augmentation matrix
   runs. The matrix does not rescue a failed generator.
2. The pairing check (file 04 §6) is operational before track T2p runs;
   without it, T2p does not exist.
3. GPU quota exists for the shortlisted configurations (UNVERIFIED for
   this account); the pilot's cheap-model runs are CPU-feasible for the
   TF-IDF arms.
4. The WordNet control arm (T4) is reproducible from `augment.py` as it
   stands (+2,863 examples); if its count differs on re-run, the
   difference is investigated before any comparison is drawn.

---

## 7. What is UNVERIFIED / NOT RUN YET

- No feature table has been built. The "not measured" cells in §2 (F12,
  F13, F14–F16, F17–F28 rates) are unmeasured until the derivation script
  runs on the training partition.
- The subject heuristic (F14–F16) is unvalidated; a 200-row human sample
  is required before those features are used.
- The "html-ish" rate (F27, 40.2% / 36.0%) was measured on `clean_text`
  as an approximation; the raw-text rate is UNVERIFIED and may differ.
- No synthesiser has been trained; no distribution-similarity,
  memorisation, or efficacy number exists.
- No augmentation configuration has been run; every hypothesis in §6.1 is
  untested.
- SDMetrics / SDV exact versions at execution time (see file 04 §0.1).
- Kaggle GPU quota for this account; hosted-API prices beyond the
  secondary sources in file 03 §0.1.

---

## 8. Owner decisions needed

1. **Approve the feature table** (§2–§3), including the UNAVAILABLE
   ruling for all sender/header/date/attachment features on the CSV track.
2. **Approve the derivation rules** (§1), in particular raw-vs-clean
   sourcing and the train-only fitting rule.
3. **Commission the subject-heuristic validation** (200-row human sample)
   before F14–F16 are used, or drop the subject features from the pilot.
4. **Approve the experiment matrix** (§6): tracks T0–T4, ratios
   10/25/50/100%, balance options (a)/(b), and the pilot scope (10% and
   25% only).
5. **Approve the decision rules** (§6.6), in particular the
   precision-first ladder with the recall ≥ 0.85 floor as the deployment
   verdict.
6. **Confirm the evaluation-set labelling rule** (§6.5): synthetic-shift
   sets are never described as real-world OOD evidence, in the report or
   the paper.

---

## 9. Sources

- Repo files listed in §0 (paths relative to `~/workspace/phishing_xai_impl`).
- Measured figures in §2: read-only computation on
  `data/Phishing_Email.csv` via `src/phishing_xai/data.py`
  (`load_data` + `deduplicate_data`), run 10 Dec 2026 on the retained
  17,513 rows. The computation script was ad hoc and is not a repo file;
  the figures should be re-derived by the derivation script (§1) and
  confirmed before they are quoted in the paper.
- Web verification, 10 Dec 2026: as cited in file 03 §0.1 and file 04
  §0.1 (SDV/CTGAN/SDMetrics versions and licences; Kaggle T4 x2 quota).
