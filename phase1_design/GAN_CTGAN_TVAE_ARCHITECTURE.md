# 04 — GAN / CTGAN / TVAE Architecture (Phase 1 design, DRAFT)

**Project:** Phishing Email Detection with XAI (`phishing_xai_impl`)
**Branch:** `feature/multimodal-baselines`, HEAD `6a23709`
**Status:** DRAFT — design only. No model was trained, no synthetic row was
generated, no GPU or quota was used, no existing file was modified to produce
this document.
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
| `src/phishing_xai/data.py` | `clean_text`, `deduplicate_data`, `create_stratified_splits`, `compute_near_dup_hash` | The schema is two columns (`"Email Text"`, `"Email Type"`). There is no subject, sender, header, date or attachment column. Any tabular synthesiser therefore has **no native tabular columns to learn from** — its input must be a *derived* feature table (§2), and the derivation is itself a design decision with failure modes |
| `src/phishing_xai/url_risk.py` | `score_url`, `UrlRiskConfig`, `registered_domain`, `extract_urls` | A vetted, in-repo static URL scorer already exists, with 20+ lexical signals (scheme, IP host, punycode, suspicious TLD, shortener, subdomain/hyphen counts, brand mismatch, high-entropy token, QR-only). Derived URL features for the tabular model should reuse these signals, not re-invent them |
| `src/phishing_xai/extract.py` | `.eml` part kinds, header parsing, safety caps (`MAX_ATTACHMENT_BYTES`, `MAX_PDF_PAGES`, `MAX_PARTS_PER_EMAIL`) | The only place headers, attachments, QR codes and PDFs exist in this project is the multimodal `.eml` track (120 synthetic files). The tabular track cannot learn header/attachment behaviour from the CSV, because the CSV never had it |
| `src/phishing_xai/multimodal.py` | Fusion weights (0.45 context / 0.20 max part / 0.20 URL / 0.15 flags), corroboration gate | The downstream consumer of any paired structured+text record is a fusion rule that already combines text, URL and flag evidence. A paired record that contradicts itself across those channels will be scored inconsistently, which is why the pairing check (§6) is a hard gate, not a nicety |
| `DATASET_PROVENANCE.md` | Primary-set detail, OOD record, leakage record | Retained 17,513 rows; the 533 "empty"-word conflicting rows are dropped, not real mail; PhishNChips is synthetic stimuli, not inbox mail; the 288/3,727 leakage figure is UNVERIFIED |
| `results/RESULTS.md` §11 | OOD results | No model meets the 0.85 recall floor on the primary OOD set; synthetic *structured* data is a training-diversity intervention, and must never be presented as real-world OOD evidence |
| `results/reproducibility_phase1/MODERN_OOD_SEARCH.md` | Independent modern-OOD search, 3 Dec 2026 | No verified real-world 2023+ phishing+legit email-body corpus was found; this is the reason the synthetic track exists at all, and the reason its evaluation must be labelled synthetic-shift, not OOD |
| `data/Phishing_Email.csv` via `data.py` (read-only measurement, 10 Dec 2026) | Retained 17,513 rows; URL counts, cue phrases, length distribution by label | Measured grounding in §1.2 and in file 05: safe mail has *more* URLs than phishing (30.1% vs 11.1% with ≥1 URL); urgency/click cues are weak separators. A tabular model trained on derived features will learn these (possibly misleading) associations, and the design must not pretend otherwise |

### 0.1 External claims verified for this document (10 December 2026)

| Claim | Source (checked 10 Dec 2026) | Status |
|---|---|---|
| CTGAN standalone package: latest release **0.12.1 (2026-02-13)**, PyPI `ctgan`; implements CTGAN and TVAE (NeurIPS 2019 paper); requires Python ≥3.9, <3.15, torch, `rdt>=1.14`; development status Pre-Alpha | PyPI `ctgan` page; HiveBook CTGAN card (verified 1 Oct 2026); SkillFed `ctgan` card (v0.12.1, released 2026-02-13) | VERIFIED |
| SDV (Synthetic Data Vault): latest stable **1.38.5 (2026-09-28)**; single-table synthesizers `GaussianCopulaSynthesizer`, `CTGANSynthesizer`, `TVAESynthesizer`, `CopulaGANSynthesizer`; requires Python ≥3.9, <3.15 | HiveBook SDV card (verified 1 Oct 2026) | VERIFIED (secondary source) — re-check PyPI at execution; a newer 1.3x may exist by then |
| SDV / CTGAN / RDT / Copulas / DeepEcho licence: **Business Source License 1.1 (BUSL-1.1)**, licensor DataCebo, Inc.; converts to MIT four years after each release; additional-use grant excludes offering a Synthetic Data Creation Service to third parties. SDMetrics is MIT | HiveBook SDV and CTGAN cards (verified 1 Oct 2026); EveryDev.ai CTGAN card (Nov 2026) | VERIFIED (secondary sources) — **licence consequence in §1.3** |
| SDMetrics: latest version reported as **0.33.1 (25 Nov 2026)** by pepy.tech, and as 0.28.2 (24 Jul 2026) by SkillFed | pepy.tech project page; SkillFed `sdmetrics` card | **CONFLICTING secondary sources** — treat the version as UNVERIFIED until `pip index versions sdmetrics` is run at execution. The library's existence, MIT licence, and QualityReport/DiagnosticReport API are consistent across sources |
| SDMetrics scope: column shapes, column-pair trends, boundary adherence, row novelty, privacy and ML-efficacy metrics; model-agnostic | PyPI `sdmetrics` page; SDMetrics docs via PyPI | VERIFIED (scope, not version) |

**Deliberately not named as fact:** TabDDPM, CTAB-GAN / CTAB-GAN+, and
`ydata-synthetic` were considered as alternatives but their current versions
and maintenance status were **not verified** in this round; they appear in
§5 as UNVERIFIED candidates only. No throughput, convergence, or quality
figure is quoted for any synthesiser — nothing has been trained.

---

## 1. The core problem: there is no tabular data

### 1.1 What the synthesiser would actually learn from

The primary dataset has two columns. A tabular GAN cannot generate an email;
it can only generate rows of a feature table that *we* derive from the text.
That derivation is the entire design. The feature table is specified in full
in `05_SYNTHETIC_FEATURE_SCHEMA.md`; this document designs the synthesiser
that learns it. The two documents must be read together: file 05 defines the
columns, this file defines how a model learns their joint distribution.

Key facts about the derived table (measured 10 Dec 2026 where stated,
otherwise derived from the inspected code):

- **Rows:** 11,215 training rows only (§3.1). The derived table is built
  from the training partition, never from validation or test.
- **Columns:** ≈30 candidate features (file 05). Roughly a third are
  AVAILABLE (directly computable from text), a third DERIVABLE (computable
  with a parser, with coverage limits), and a third UNAVAILABLE (no header,
  sender, date, or attachment column exists, so these can only be
  *invented* — which the design forbids for the CSV track; see §1.2).
- **Label relationship:** the derived features are *weakly* label-informative
  in the real data. Measured: URL presence is anti-correlated with phishing
  (30.1% safe vs 11.1% phishing have ≥1 URL); urgency 4.2% vs 10.3%;
  click-lure 1.0% vs 17.2%; account-threat 1.2% vs 1.3% (no separation).
  A tabular model will faithfully reproduce these weak, partly
  counter-intuitive associations. That is correct behaviour for a
  distribution-matching synthesiser and a trap for anyone who expects the
  synthetic rows to be "more phishing-like" than the real ones.
- **Skew:** word counts are heavily right-skewed (safe mean 698 vs median
  183; one safe row exceeds 3.5M words). Continuous features need the
  mode-specific normalisation CTGAN was built for (§4.1), or explicit
  clipping/winsorising decided before training and recorded in the manifest.

### 1.2 What the tabular track must not do

1. **Do not invent header/sender/date/attachment columns for the CSV
   track.** A CTGAN trained on a table where half the columns are filled
   with plausible-looking invented values would learn the *inventor's*
   assumptions, not the data. Header and attachment features belong to the
   `.eml` track (120 synthetic files, file 05 §4), where they are real by
   construction, or to the LLM track (file 03), where they are generated as
   text. The CSV tabular track uses AVAILABLE and DERIVABLE features only.
2. **Do not treat the derived table as the email.** A synthetic tabular row
   is not an email and cannot be fed to RoBERTa, BiLSTM or DistilBERT. Its
   consumers are: (a) tabular/lexical baselines and feature-importance
   analysis; (b) the *pairing* step (§6), where a structured row is joined
   to an LLM-generated body; (c) distribution-similarity evaluation. Any
   claim that tabular synthesis "augments the training set" for the text
   models is false unless it goes through the pairing step and the pairing
   check passes.
3. **Do not condition on the test set.** The synthesiser's condition is the
   label (and, for CTGAN, the label is the natural conditional variable).
   Conditioning on anything derived from validation or test rows is
   leakage by construction.

### 1.3 Licence consequence (owner decision required)

SDV and the standalone `ctgan` package are **BUSL-1.1, not an OSI-approved
open-source licence** (verified §0.1). The additional-use grant excludes
offering a Synthetic Data Creation Service to third parties, and the licence
converts to MIT four years after each release date. For this academic,
non-commercial research use, BUSL-1.1 is very likely acceptable — but
"likely" is not a clearance. The owner must confirm with the institution
that BUSL-1.1 is acceptable for this project *before* the package is
installed, and the decision must be recorded. If it is not acceptable, the
fallback is the classical route: `GaussianCopulaSynthesizer` is part of the
same BUSL-1.1 SDV package, so it does not escape the licence; the true
fallback is a hand-rolled copula / bootstrap sampler over the derived
features (no SDV dependency), or `SDMetrics`-only evaluation of
LLM-generated structured records. SDMetrics itself is MIT and is unaffected.

---

## 2. Architecture

### 2.1 Pipeline

```
training partition (11,215 rows, results/splits.json)
  -> derivation (file 05 schema; deterministic functions over raw "Email Text"
     for HTML features, clean_text for the rest; url_risk.score_url for URL
     lexical features; derivation code versioned, derivation manifest kept)
  -> derived feature table (parquet/CSV, train-only, with per-column metadata:
     dtype, missingness, source function + version)
  -> synthesiser training (CTGAN / TVAE / GaussianCopula baseline, §4)
     [GPU: Kaggle T4 x2, quota UNVERIFIED; CTGAN/TVAE also run on CPU, slowly]
  -> synthetic feature table (same schema, same dtypes, label column included)
  -> evaluation (§5: distribution similarity, memorisation, mode collapse,
     artefacts, ML efficacy)
  -> pairing with LLM bodies (§6) OR direct use for tabular baselines
  -> augmentation experiment input (file 05, §6)
```

### 2.2 Where this runs

- **Derivation:** CPU-only, local. It is pure pandas/regex over 11,215
  rows; no GPU needed. The derivation script must be runnable from the repo
  root with the existing `.venv` (pandas, scikit-learn already present).
- **Synthesiser training:** Kaggle T4 x2 (UNVERIFIED quota) or local CPU.
  CTGAN on 11k rows × ~30 columns is a small tabular job; the risk is not
  scale but convergence and mode collapse (§5.3). CPU training is viable
  for the GaussianCopula baseline and for short CTGAN/TVAE pilot runs
  (epochs ≈ 50–100); full runs (epochs 300, the `ctgan` default) belong on
  the GPU.
- **Evaluation:** CPU-only, local, using SDMetrics (MIT) plus the bespoke
  checks in §5.

### 2.3 The label column

The derived table carries the binary label (`label`, 0 Safe / 1 Phishing)
as a categorical column, and all three synthesisers are trained
**conditionally on the label**: CTGAN's conditional vector, TVAE's
conditional sampling, and the GaussianCopula's per-class fit (or a single
fit with the label as a categorical column — the per-class fit is preferred,
because a single copula fit would smooth away the class-conditional
differences the study cares about). The label balance of the synthetic
output is a *design parameter* (default: match the training balance
62.6% safe / 37.4% phishing; balanced 50/50 is a separate configuration in
the experiment matrix), not something the synthesiser decides.

---

## 3. Training partition discipline

1. **Fit on train only.** The derivation and the synthesiser see
   `results/splits.json` train indices (11,215 rows) and nothing else.
   Validation is the selection set (which synthesiser, which epoch count,
   which hyperparameters); test is untouched until the augmentation
   experiment (file 05, §6) evaluates a downstream classifier.
2. **No peeking via feature engineering.** Any derivation constant fitted to
   data (e.g. a winsorising cap, a bin edge, a vocabulary for a categorical
   feature) is fitted on train only and recorded in the derivation manifest.
   A cap fitted on the full 17,513 rows would leak validation/test
   information into the synthetic data.
3. **Decontamination.** Synthetic rows are checked against validation and
   test *derived* rows (exact match on the full feature vector, and
   near-duplicate by the same first-200-char MD5 rule applied to the
   *paired* LLM body where pairing is used). A synthetic row that exactly
   reproduces a validation/test feature vector is rejected
   (`matches_held_out_row`). Note the asymmetry: a synthetic *tabular* row
   can match a real row's feature vector by chance (the feature space is
   coarse); the check is a tripwire for memorisation, not a proof of
   copying — see §5.2 for how to interpret it.
4. **Seeds.** 42 / 1 / 7 throughout, matching the repo convention. The
   synthesiser seed, the derivation seed (if any sampling is involved), and
   the sampling seed are recorded separately in the manifest.

---

## 4. Synthesisers

### 4.1 CTGAN (primary)

- **Library:** `ctgan` 0.12.1 (verified §0.1), class `CTGAN`, or SDV
  1.38.5 `CTGANSynthesizer` if the SDV wrapper's metadata/constraints
  handling is needed. The standalone package is preferred for the pilot:
  fewer moving parts, and the licence question (§1.3) is the same either
  way.
- **Why it fits:** CTGAN was designed for exactly this table's problems —
  mixed continuous/categorical columns, multimodal continuous
  distributions (word counts are skewed and multi-peaked), and severe class
  imbalance in categorical columns. Its mode-specific normalisation
  (variational Gaussian mixture per continuous column) is the right tool
  for the length features; its conditional generator with training-by-
  sampling is the right tool for the imbalanced label and for rare
  categorical values (e.g. the 0.4% generic-greeting rate).
- **Proposed configuration (pilot; owner to confirm):**
  `epochs=300` (package default), `batch_size=500`,
  `generator_dim=(256, 256)`, `discriminator_dim=(256, 256)`,
  `generator_lr=2e-4`, `discriminator_lr=2e-4`, `embedding_dim=128`,
  `pac=10` (package default). These are the package defaults except where
  noted; no tuning claim is made before the pilot. A short pilot
  (`epochs=50`) on CPU establishes that the pipeline runs end-to-end before
  GPU quota is spent.
- **Known risks:** GAN training instability and mode collapse (§5.3);
  slow convergence on CPU (the `ctgan` default of 300 epochs on 11k rows
  is a GPU job in practice, not a laptop job); discrete-column handling
  depends on `rdt` transformers, whose versions must be pinned in the
  lockfile (the `ctgan` 0.12.1 floor is `rdt>=1.14`, Python ≥3.9 <3.15).

### 4.2 TVAE (co-primary)

- **Library:** same `ctgan` 0.12.1 package, class `TVAE` (or SDV
  `TVAESynthesizer`).
- **Why it fits:** a variational autoencoder is typically more stable to
  train than a GAN on small tabular data, and its latent space gives a
  natural knob for interpolation and for measuring how far a synthetic row
  sits from the training manifold (useful for the memorisation check,
  §5.2). It is the right comparator for CTGAN: if TVAE matches CTGAN on
  distribution similarity with fewer artefacts, the design's recommendation
  will be TVAE, not CTGAN.
- **Proposed configuration (pilot):** `epochs=300` (package default),
  `batch_size=500`, `embedding_dim=128`, `compress_dims=(128, 128)`,
  `decompress_dims=(128, 128)`, `l2scale=1e-5`, `loss_factor=2`. Again,
  package defaults as the starting point; the pilot decides.
- **Known risks:** posterior collapse (the decoder ignores the latent
  code and the output becomes a smoothed average); blurry categorical
  distributions (rare categories washed out); the same `rdt` and
  Python-version pinning as CTGAN.

### 4.3 GaussianCopula (baseline — always run)

- **Library:** SDV 1.38.5 `GaussianCopulaSynthesizer` (same BUSL-1.1
  licence question as §1.3), or a hand-rolled Gaussian-copula sampler if
  the licence decision goes against SDV.
- **Why it is mandatory:** it is fast, stable, CPU-friendly, and it sets
  the floor. If CTGAN/TVAE cannot beat a Gaussian copula on distribution
  similarity *and* on ML efficacy, the deep models are not earning their
  complexity — the same "complexity must justify itself" logic the project
  already applies to RoBERTa vs TF-IDF+SVC (RESULTS.md §1). It also
  provides the fallback if GAN training fails outright.
- **Known limits:** a Gaussian copula cannot represent multimodal
  continuous distributions well (it will smooth the word-count modes) and
  cannot represent complex categorical interactions; that is precisely what
  the comparison is meant to expose.

### 4.4 CopulaGAN (secondary candidate)

- **Library:** SDV `CopulaGANSynthesizer` — a CTGAN variant whose
  continuous columns are first transformed by a Gaussian copula.
- **Role:** a fourth arm only if the pilot shows CTGAN struggling with the
  skewed continuous columns. Not a co-primary; it shares CTGAN's failure
  modes and adds a transformation step whose artefacts would need their own
  check.

### 4.5 Alternatives considered (UNVERIFIED — not designed here)

| Alternative | Status |
|---|---|
| TabDDPM (diffusion for tabular data) | Not verified in this round (no version, maintenance, or install check). Diffusion models are a credible modern alternative to GANs for tabular data, but adopting one without verification would violate the design's own rule. Owner may commission a verification round |
| CTAB-GAN / CTAB-GAN+ | Same status as TabDDPM: named, not verified, not designed |
| `ydata-synthetic` | Same status; also a different licence/maintenance lineage to check |
| Hand-rolled bootstrap / jitter sampler | The licence fallback (§1.3): resample training rows with small jitter on continuous columns and resampling of categorical values from their conditional distributions. No GAN, no licence question, but no new combinations either — it is a floor, not a synthesiser |
| LLM-only structured records (ask an LLM to emit the feature row as JSON) | Rejected as a *tabular* method: it duplicates file 03's track, inherits the LLM's (unknown) idea of the joint distribution, and cannot be evaluated for distribution similarity independently of the LLM. The LLM track generates *text*; this track generates *structure* |

**Research hypothesis H-GAN-1:** CTGAN will beat the GaussianCopula baseline
on column-pair trends (correlations between features, e.g. word count vs
URL count) but will show more mode collapse on rare categorical values;
TVAE will sit between the two on both axes. **H-GAN-2:** no tabular
synthesiser will improve the *text* classifiers on its own (it cannot — it
produces no text); any downstream gain must come through the pairing step
(§6), and the pairing check, not the synthesiser, will be the binding
constraint.

---

## 5. Evaluation

Evaluation is split into four families of checks. All four are run on every
synthesiser and every configuration; no synthesiser is selected on a single
score. SDMetrics (MIT) supplies the standard reports; the bespoke checks
are specified here because SDMetrics does not cover memorisation against a
held-out set or the pairing consistency in §6.

### 5.1 Distribution similarity (SDMetrics + bespoke)

| Check | Tool / metric | Notes |
|---|---|---|
| Column shapes | SDMetrics `QualityReport`: per-column KS test (continuous) / chi-square / TVD (categorical) | Report per column, per class. A column whose synthetic shape diverges (e.g. word count's long tail clipped) is named in the report, not averaged away |
| Column-pair trends | SDMetrics `QualityReport`: correlation similarity (continuous pairs), contingency similarity (categorical pairs) | The pairs that matter are the ones with a label relationship (length × URL count, urgency × click-lure). Report those pairs explicitly |
| Boundary adherence | SDMetrics `DiagnosticReport` | Synthetic values outside the real min/max (e.g. negative word counts, URL counts above the real max of 3,131) are artefacts, not diversity |
| Overall quality score | SDMetrics `QualityReport` overall score | Reported, never used as the sole selection criterion: a high overall score can hide a collapsed rare category |
| ML efficacy (tabular) | Train a simple classifier (logistic regression / random forest — NOT RoBERTa) on synthetic rows, test on real validation rows; and the reverse (train on real, test on synthetic) | The standard efficacy check. Report precision/recall/F1, not accuracy alone, and report the *gap* between synthetic-trained and real-trained performance |

### 5.2 Memorisation risk

| Check | Method | Gate (proposed) |
|---|---|---|
| Exact feature-vector match vs train | Count synthetic rows whose full derived feature vector exactly equals a training row's vector | Reported as a rate. A rate above the *expected* collision rate (computed by a bootstrap null: resample the real train table and count its own self-collisions) is evidence of memorisation; a rate at or below the null is consistent with a coarse feature space |
| Exact match vs val/test | Same check against held-out rows | Any match is a rejection of that row (§3.3); a match *rate* above zero across a batch stops the batch |
| Near-duplicate (distance-based) | For each synthetic row, distance to its nearest real training row (Gower distance for mixed types, or per-column normalised L1 after one-hot encoding); compare the distribution of nearest-neighbour distances for synthetic rows against the same distribution for held-out real rows | If synthetic rows sit systematically *closer* to training rows than real held-out rows do, the synthesiser is copying, not generalising |
| Longest common n-gram (paired text only) | §6.3: 13-gram verbatim match between a paired LLM body and any training email is a rejection | Applies to the paired artefact, not the tabular row alone |

### 5.3 Mode collapse and generator artefacts

| Failure | How it is detected | What happens |
|---|---|---|
| Mode collapse (continuous) | Per-column histogram comparison; a synthetic column with fewer modes than the real column (e.g. word count collapses to one peak) | Flagged; the synthesiser configuration is revised (more epochs, different `embedding_dim`, or TVAE instead of CTGAN). No silent acceptance |
| Mode collapse (categorical) | A categorical value present in real train data at ≥1% is absent from synthetic data, or its rate differs by >2× | Flagged per value. Rare categories (e.g. generic-greeting at 0.4% of phishing) are the canary: if the synthesiser drops them, it has collapsed, even if the overall quality score is high |
| Impossible combinations | Rule-based: e.g. `has_url=0` but `n_urls>0`; `subject_length>0` but `subject_present=0`; a URL lexical feature populated when `n_urls=0` | Rejection of the row (`contradictory_features`). The *rate* of such rows is a synthesiser-quality metric in its own right |
| Boundary violations | `DiagnosticReport` boundary check (§5.1) | Rejection of the row |
| Constant columns | A synthetic column with zero variance where the real column varies | Flagged; usually a training failure, not a data property |
| Label-balance drift | Synthetic label rate vs the requested rate | If the synthesiser cannot honour the requested balance (a known CTGAN failure when the conditional vector is weak), the batch is re-sampled with rejection sampling on the label, and the fact is recorded — not hidden by post-hoc relabelling |

### 5.4 What "good" looks like (decision rule, proposed)

A synthesiser configuration is accepted for the augmentation experiment
when **all** of: (a) no boundary violations; (b) no impossible
combinations above a 1% row rate; (c) every categorical value at ≥1% in
real train data appears in synthetic data within 2× of its real rate;
(d) ML efficacy gap (synthetic-trained vs real-trained classifier on real
validation) is reported and the owner judges it acceptable — no numeric
gate is set before the pilot, because no efficacy number exists yet;
(e) memorisation rate at or below the bootstrap null. If no configuration
meets (a)–(c), the tabular track does not proceed to augmentation, and the
finding is reported as a negative result, not worked around by loosening
the checks.

---

## 6. Pairing structured records with LLM bodies

This is the step that turns a synthetic *row* into a synthetic *training
example* for the text models. It is also the step most likely to fail
silently, so it is specified as a contract with rejection criteria.

### 6.1 Pairing procedure

1. Sample a synthetic structured row (label L, features F).
2. Render F into a *generation brief*: a short, factual constraint list
   (e.g. "write a 120–400 word phishing email; it must contain exactly one
   link; the link must be a placeholder domain with 2 subdomains and 3
   hyphens; tone: no urgency language"). The brief is derived from F by a
   deterministic mapping (specified in the pairing code, versioned), not by
   an LLM paraphrasing F.
3. Generate the body with one of the file-03 generator families, using the
   brief as an additional constraint on the template prompt.
4. Derive the feature vector F′ from the generated body with the *same*
   derivation code used in §2.1.
5. Run the consistency check (§6.2) between F and F′. Accept the pair only
   if it passes.

### 6.2 Consistency rules and rejection criteria

| Rule | Check | Rejection if |
|---|---|---|
| Length | Generated word count within the band implied by F's `email_word_count` (±25% or the template band, whichever is wider) | Outside the band (`length_mismatch`) |
| URL count | Number of URLs in the generated body equals F's `n_urls` | Differs (`url_count_mismatch`) |
| URL lexical | The generated URL's lexical signals (scheme, TLD class, subdomain count, hyphen count, shortener, IP host) match F's URL features within tolerance (exact match on categorical signals; ±1 on counts) | Any categorical mismatch, or count off by >1 (`url_lexical_mismatch`) |
| Label cues | The generated body contains the cue features F asserts (e.g. F says `urgency=1` but the body has no urgency cue) | Missing asserted cue (`cue_missing`). Note: the reverse (body has a cue F does not assert) is *not* a rejection on its own — it is recorded as `cue_extra` and counted; a high `cue_extra` rate means the mapping in §6.1 is too weak |
| Label | The independent judge (file 03, §7) labels the body as L | Judge disagrees and human review does not uphold L (`label_inconsistent`) |
| Contradiction | F asserts mutually exclusive features (should have been caught in §5.3) | Any (`contradictory_features`) |
| Placeholder domains | Every URL in the body is a placeholder domain (file 03, §4.4) | Any real domain (`non_placeholder_domain`) |
| Memorisation | 13-gram overlap with any training email (§5.2) | Any (`memorised_fragment`) |

### 6.3 Expected outcome (honest)

The pairing check is expected to reject a substantial fraction of pairs on
the first attempt — the LLM is being asked to hit a numeric target (URL
lexical shape, word count) that it does not natively control. A 30–50%
first-pass rejection rate would be unsurprising and is not a failure of the
design; it is the price of consistency. Two responses are legitimate:
(a) accept the rejection rate and generate more pairs (costs quota/budget);
(b) loosen the tolerance on count features (±1 on subdomain count, ±25%
on length) and record the loosening as a design change. What is *not*
legitimate is to drop the check and pair rows with bodies that contradict
them: a training set in which the structured features say one thing and
the text says another teaches the model that the features are noise.

**Research hypothesis H-GAN-3:** the pairing rejection rate will be
highest for rows whose URL lexical features are extreme (many subdomains,
many hyphens, high-entropy tokens), because those are the features an LLM
cannot reliably realise in a natural-looking URL. If that hypothesis holds,
the design's recommendation is to *cap* the URL lexical extremes in the
sampling step (sample F from the central part of the distribution for
pairing, and keep the extremes for the tabular-only track), not to force
the LLM to produce unnatural URLs.

### 6.4 What the paired artefact is

A paired example is stored as: the LLM body text (the training input for
the text models), the structured row F (the features the tabular model
sees), the derived row F′ (what the body actually contains), the
consistency report (which rules passed, with margins), and the full
provenance chain (generator family + model id, template id + version,
synthesiser + configuration, pairing code version, seeds). The *difference*
between F and F′ is itself data: it measures how faithfully an LLM can
realise a structured specification, and it is reported in the design's
final evaluation.

---

## 7. Assumptions (explicit)

1. The derived feature table (file 05) is a faithful, deterministic
   function of the raw email text, versioned alongside the synthesiser
   configuration. If the derivation changes, every synthetic row derived
   under the old version is stale.
2. 11,215 training rows are enough for CTGAN/TVAE to learn a ~30-column
   joint distribution. This is an assumption, not a fact: it is the pilot's
   job to test it, and the GaussianCopula baseline is the control that
   shows whether the deep models add anything at this scale.
3. Kaggle T4 x2 (or local CPU for the pilot) is available when the pilot is
   scheduled; quota is UNVERIFIED.
4. The BUSL-1.1 licence is acceptable to the owner's institution (§1.3),
   or the hand-rolled fallback is used instead.
5. The pairing step's deterministic brief mapping (§6.1) can be written
   without an LLM in the loop. If it cannot — if the mapping itself needs
   judgement — then the pairing step inherits the LLM's biases and the
   consistency check becomes circular; that would be a design failure to
   report, not a detail to smooth over.

---

## 8. What is UNVERIFIED / NOT RUN YET

- No synthesiser has been trained; no synthetic row has been generated;
  no distribution-similarity, memorisation, or efficacy number exists.
- SDMetrics exact version (conflicting secondary sources: 0.33.1 vs
  0.28.2); SDV exact version at execution time (1.38.5 verified 1 Oct
  2026, may have moved).
- Whether CTGAN/TVAE converge on 11,215 rows × ~30 columns, and at what
  epoch count; whether the pilot fits on CPU or needs the GPU.
- Whether Qwen/LLM generation can realise structured URL lexical
  constraints (H-GAN-3 is a hypothesis, not a finding).
- TabDDPM, CTAB-GAN, `ydata-synthetic`: named only, versions and
  maintenance not verified.
- Kaggle GPU quota for this account; vLLM fit for the paired LLM step
  (file 03, §3.3).
- All numeric gates in §5.4 except the stated 1% / 2× rules are proposals
  awaiting pilot numbers.

---

## 9. Owner decisions needed

1. **Licence:** confirm BUSL-1.1 (SDV / `ctgan`) is acceptable for this
   project, or direct the hand-rolled fallback (§1.3).
2. **Approve the three synthesisers** (CTGAN primary, TVAE co-primary,
   GaussianCopula mandatory baseline) and the pilot configurations (§4),
   or substitute.
3. **Approve the pairing contract** (§6), including the rejection criteria
   and the expectation of a substantial first-pass rejection rate.
4. **Approve the acceptance rule** (§5.4), including the 1% impossible-
   combination rate and the 2× categorical-rate rule.
5. **Confirm the compute plan:** pilot on CPU, full runs on Kaggle T4 x2,
   with a quota check before any GPU run.
6. **Decide whether to commission a verification round** for TabDDPM /
   CTAB-GAN as a fourth arm, or to proceed with the three designed arms.

---

## 10. Sources

- Repo files listed in §0 (paths relative to `~/workspace/phishing_xai_impl`).
- Web verification, 10 Dec 2026: PyPI `ctgan` page; HiveBook SDV and CTGAN
  cards (verified 1 Oct 2026); SkillFed `ctgan` and `sdmetrics` cards;
  EveryDev.ai CTGAN card (Nov 2026); pepy.tech `sdmetrics` page;
  PyPI `sdmetrics` page; fastero.com Kaggle GPU guide (checked 20 Nov
  2026, updated 2 Dec 2026).
- All versions and licence claims above are as reported by those secondary
  sources on 10 Dec 2026 and must be re-checked (`pip index versions`,
  PyPI, the licence files in the installed packages) at execution time.
