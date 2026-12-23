# CTGAN structured-synthetic-data component

Date: 20 December 2026. CPU-only run. Implements the tabular synthesiser
designed in `phase1_design/SYNTHETIC_FEATURE_SCHEMA.md` (file 05) and
`phase1_design/GAN_CTGAN_TVAE_ARCHITECTURE.md` (file 04).

## What these records are

`synthetic_ctgan_2000.csv` contains 2,000 **structured feature records**
(one row = one derived feature vector + label). They are **not email
bodies** and cannot be fed to RoBERTa/BiLSTM/DistilBERT. Their consumers
are (a) tabular/lexical baselines and (b) the pairing step in file 04 §6:
each structured row is rendered into a deterministic generation brief
(length band, URL count and lexical shape, asserted cue indicators, label),
an LLM generates a body under that brief, features F′ are re-derived from
the body with the same derivation code, and the pair is accepted only if
F′ matches F within the §6.2 tolerances. **That pairing check has not been
run** — it comes later, once LLM-generated bodies exist. Nothing here is
evidence about real-world OOD performance; at most it is a
synthetic-shift / training-diversity intervention.

## Licence note (important)

The standalone `ctgan` package installed here is **ctgan 0.13.0,
BUSL-1.1** (DataCebo, Inc.), verified from the installed package metadata
(`License-Expression: BUSL-1.1`) and its bundled LICENSE file — the same
licence family as SDV, **not MIT**. This matches file 04 §1.3. The
Additional Use Grant permits use provided the work is not used for a
"Synthetic Data Creation Service" (a commercial offering letting third
parties use the synthetic-data features); the licence converts to MIT four
years after each release. SDV itself was **not** installed. Whether
BUSL-1.1 is acceptable for this project remains the owner's/institution's
decision (file 04 §9.1); this run proceeded on the commissioning
instruction, and the records should not be redistributed as a service.
Installing ctgan also pulled `rdt 2.1.0` (BUSL-1.1), `Faker 40.83.0`, and
**downgraded pandas in the shared venv from 3.1.1 to 2.3.3** (ctgan's
constraint). Other work using this venv should be aware of that change.

## Features (24 + label)

Implemented from file 05: **F01–F13** (AVAILABLE: word/char counts,
n_urls, has_url, urgency / click-lure / account-threat / generic-greeting
/ benign-business indicators, has_at_sign, has_long_number, exclamation
count, uppercase ratio) and **F18–F28** (DERIVABLE: url_scheme,
url_tld_class, url_subdomain_count, url_hyphen_count, url_is_ip_host,
url_is_shortener, url_brand_mismatch, url_max_token_entropy,
url_risk_score, html_tag_present, html_anchor_count), reusing
`url_risk.extract_urls` / `score_url` on the worst (highest-risk) URL.

Excluded, per the schema's own rulings: **F14–F16** subject features
(first-line heuristic unvalidated), **F17** sender-domain body heuristic
(marginal, high misinterpretation risk), **F29** hidden_text (near-constant
in the CSV track). No UNAVAILABLE feature (F30–F42: sender, headers, dates,
attachments) was invented.

Derivation rules followed: raw text for case/HTML features
(`n_exclamation_marks`, `uppercase_ratio`, `html_*`), `clean_text` (the
models' preprocessing) for everything else. URL-absent is a first-class
value: `"absent"` category for categorical URL features, `-1` sentinel for
`url_subdomain_count` / `url_hyphen_count` / `url_max_token_entropy`, and
`url_risk_score = 0.0`. Skewed counts were winsorised at the train-only,
per-class p99.5 (caps in `training_config.json`; e.g. word count cap
4,046 safe / 3,707 phishing, n_urls cap 17 / 8). One real-corpus quirk:
`score_url` raises `ValueError: Invalid IPv6 URL` on a malformed URL in the
training data; such URLs are treated as unparseable/other with score 0.

Training partition only: `results/splits.json` train indices over
`load_data` + `deduplicate_data` (retained 17,513; train 11,215 =
7,039 safe / 4,176 phishing). Validation/test were never touched.

Two schema expectations did **not** hold on the training partition and are
recorded here rather than smoothed over: `html_tag_present` is 1 for only
3 of 11,215 train rows (0.03%, not the ~40% "html-ish" approximation in
file 05) and `html_anchor_count` is constant 0 — the CSV bodies carry
essentially no raw HTML. `url_is_shortener` is never 1 in train.
`uppercase_ratio` is exactly 0 for 69.6% of train rows (most raw text is
already lowercased).

## Configuration and timing

`run_ctgan.py`, seed 42 (random/NumPy/torch), epochs 200, batch_size 500,
pac 10, embedding_dim 128, generator/discriminator dim (256, 256),
lr 2e-4 both, `enable_gpu=False`, torch threads limited to 2.
Feature extraction 11.2 s; **CTGAN fit 781.0 s (~13.0 min)** on CPU under
concurrent load; sampling 2,000 rows 0.2 s. Full config in
`training_config.json`, log in `run_ctgan.log`.

Delivered CSV post-processing (minimal, documented): count columns rounded
to integers and clipped at 0 (sentinel counts clipped at −1),
`uppercase_ratio` / `url_risk_score` clipped to [0, 1],
`url_max_token_entropy` clipped at −1. Impossible combinations were
**measured, not repaired**. The unprocessed sample is kept as
`synthetic_ctgan_2000_raw.csv`.

## Quality checks (computed; `quality_checks.py`, `quality_report.json`)

- **Label balance drift:** real train 37.2% phishing → synthetic **51.6%**
  (1,032/2,000). CTGAN's training-by-sampling balances the discrete label;
  the requested balance is not honoured by unconditional sampling. Any
  downstream use must either accept a ~50/50 synthetic mix as a deliberate
  configuration or rejection-sample to the train balance and record it.
- **Marginals:** mean KS (10 continuous) 0.246, max 0.620
  (`url_risk_score`); mean TVD (15 discrete) 0.074, max 0.144 (label).
  Best: `email_word_count` KS 0.068 (median 167 real / 170 synth),
  `click_lure_indicator` TVD 0.001, `has_at_sign` TVD 0.001,
  `urgency_indicator` TVD 0.007. Worst continuous: `url_risk_score`
  KS 0.620, `url_max_token_entropy` KS 0.590, `uppercase_ratio` KS 0.486 —
  all three are point-mass columns in real data (78.3% exactly 0;
  99.3% sentinel −1; 69.6% exactly 0) and CTGAN smears the point mass into
  small continuous values (synthetic exactly-0 rates 16.4% / — / 21.0%).
  URL-presence block is over-generated: `has_url` 23.3% real → 36.7%
  synthetic (by label: safe 30.0%→41.6%, phishing 12.0%→32.1%), which also
  inflates every URL categorical (TVD ≈ 0.13 each).
- **By-label cue rates:** urgency preserved well (safe 3.3%→3.7%,
  phishing 8.7%→8.1%); click-lure attenuated (phishing 17.9%→10.5%,
  safe 1.1%→4.2%); the rare generic-greeting canary is **not** dropped but
  over-generated ~7× (phishing 0.43%→2.91%, overall 0.17%→2.0%) — the
  opposite failure from mode collapse, consistent with
  training-by-sampling up-weighting rare categories.
- **Correlations (Spearman, numeric columns):** mean |Δρ| 0.065, median
  0.041, but the most important pair is badly broken:
  word_count × char_count ρ = 0.975 real → **0.281 synthetic**
  (|Δ| 0.694). Named pairs: word_count × n_urls −0.101 → −0.012;
  urgency × click-lure 0.026 → 0.041; has_url × label −0.205 → −0.099
  (the anti-correlation of URL presence with phishing is halved).
- **Mode collapse / coverage:** no duplicated synthetic rows
  (unique-row fraction 1.000 vs 0.969 real); every discrete value present
  in real data appears in synthetic data; all values ≥1% in real data are
  present, worst ratio `account_threat_indicator=1` at 2.90× its real rate
  (outside file 04's proposed 2× gate), then `url_tld_class=other` 2.36×.
  Distinct values: word count 724 synth vs 1,468 real (2,000 vs 11,215
  rows, so not directly comparable); entropy/risk distinct counts explode
  (1,196 / 1,674 vs 43 / 15) because of point-mass smearing.
- **Artefacts:** 278/2,000 delivered rows (13.9%) carry at least one
  impossible combination — well above file 04's proposed ≤1% gate.
  Largest: char_count < word_count 158 rows; url_scheme "absent" xor
  has_url=0 73; url_tld_class absent mismatch 67; has_url vs n_urls
  mismatch 32 + 32. Boundary violations vs real [min, max] after
  post-processing: char_count 13 rows, word_count 2, all other continuous
  columns 0. (Raw sample before post-processing: 703 rows with negative
  counts, 420 with uppercase_ratio outside [0,1].)
- **Memorisation:** 0 exact feature-vector matches against train.
  Nearest-neighbour distance (z-scored continuous + one-hot discrete):
  synthetic→real median 0.735, mean 1.108, p5 0.023, vs real-holdout→real
  baseline (2,000 held-out-style train rows vs remaining 9,215) median
  0.026, mean 0.208, p5 0.0004. Synthetic rows sit systematically
  **farther** from train rows than real rows do — no memorisation signal;
  if anything they are off-manifold, consistent with the artefact rate.

## Verdict and limitations

Against file 04 §5.4's proposed acceptance rule this configuration does
**not** pass: artefact rate 13.9% ≫ 1%, one ≥1% category at 2.90× its real
rate, label balance not honoured, and the word/char-count correlation —
the strongest structure in the table — is largely lost. What it does show:
the pipeline runs end-to-end on CPU, length and several cue marginals are
close, rare categories are retained (over-generated rather than collapsed),
and there is no memorisation. These 2,000 records are suitable as a pilot
artefact for building the pairing step and the tabular baseline, not yet
as augmentation input.

Known limitations / next levers, in likely order of value: (1) treat
point-mass columns (`url_risk_score`, `url_max_token_entropy`,
`uppercase_ratio`) as discrete/binned or drop `url_risk_score` in favour of
its components, since continuous smearing drives the worst KS values;
(2) derive `email_char_count` from word count (or drop one) instead of
asking the GAN to learn a near-deterministic relation; (3) conditional /
rejection sampling to fix label balance and `has_url` over-generation;
(4) more epochs (300 default) or TVAE comparison per file 04 §4.2;
(5) the p99.5 cap on sentinel counts (`url_hyphen_count` capped at 1,
uncapped max 55) destroys hyphen-tail signal — cap only where the sentinel
mass does not dominate. `html_anchor_count` (constant 0) and
`html_tag_present` (3 positives) carry no learnable signal in the CSV
track and should be dropped from the table.

## Files

- `run_ctgan.py` — derivation + training + sampling (reproducible, seed 42)
- `quality_checks.py` — all checks above
- `real_train_features.csv` — derived train feature table (11,215 × 25)
- `synthetic_ctgan_2000.csv` — delivered synthetic records (post-processed)
- `synthetic_ctgan_2000_raw.csv` — raw CTGAN sample before post-processing
- `training_config.json`, `quality_report.json`, `quality_tables.csv`
- `run_ctgan.log`, `quality_checks.log`
