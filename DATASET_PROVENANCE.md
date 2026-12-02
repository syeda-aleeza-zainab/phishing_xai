# DATASET_PROVENANCE.md — Phase 0 Repository Audit

**Repository:** `phishing_xai_impl` (GitHub: `syeda-aleeza-zainab/phishing_xai`)
**Audit date:** 2 December 2026 — audited checkout: branch `feature/multimodal-baselines`,
local HEAD `6a23709`, clean tree.
**Scope:** every dataset in the repo (used, evaluated, or rejected-but-retained), its provenance,
and the leakage record. Companion documents: `RESEARCH_AUDIT.md`, `EXPERIMENT_INVENTORY.md`,
`IMPLEMENTATION_PLAN.md`.

**Key facts established by this audit:** the primary training file is present locally but
untracked/gitignored; the OOD sets are evaluation-only; the shared PhishNChips legit 1,000 is
reused by 5 of 6 OOD sets; the canonical leakage figure 288/3,727 (7.7%) is **UNVERIFIED**
in-repo; two dataset licences are unknown; there is no `LICENSE` file at repo root.

---

## 1. Dataset manifest

| Dataset | Path in repo | Rows (measured) | Original source | Collection / generation date | Label provenance | Email category | Human / LLM | Generator + version | Campaign / source ID | Licence | Duplicate-group ID |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Primary Kaggle emails | `data/Phishing_Email.csv` (untracked, gitignored, 52 MB) | 18,650 (11,322 Safe / 7,328 Phishing); retained 17,513 | Kaggle `subhajournal/phishingemails`; HF mirror `zefang-liu/phishing-email-dataset` | Kaggle upload 2023-07-06; underlying corpora 1995–2022 | Not documented (who labelled, by what rule — unknown) | Mixed phishing + legit email | Human (legacy corpora) | N/A | **None** (no per-email source-corpus or campaign IDs) | **Not stated** on Kaggle; HF mirror LGPL-3.0 | **None shipped** (groups exist only transiently in `data.py` at split time, never logged) |
| Multimodal eval set | `data/multimodal_eval/` (120 `.eml` + `labels.csv` + `manifest.json`, ~15 MB, tracked) | 120 (60 phish / 60 benign; 24 val / 96 test) | Synthetic, generated in-repo | Generated 2026-11 (script dated 19 Nov 2026) | Generator-assigned (by template category) | 11 template categories (see §3) | Synthetic (template-generated; some parts LLM-assisted per manifest caveat) | `scripts/make_multimodal_eval_set.py`, seed 42 | Category name per file (e.g. `image_only_phishing`, `qr_body_image`) | N/A (own synthetic data) | Category only; no per-template-variant IDs |
| Multimodal demo samples | `samples/multimodal/` (6 `.eml` + 3 explained `.png`) | 6 | Synthetic, generated in-repo | 12 Nov 2026 | Generator-assigned | Demo cases (image-only, button, QR, PDF invoice, scanned PDF, benign) | Synthetic | `scripts/make_multimodal_samples.py` | Sample number (1–6) | N/A (own) | Sample number |
| PhishNChips v5.2 (primary OOD) | `experiments/modern_phishing_ood/datasets/phishnchips_core_emails.csv` + `phishnchips_README.md` (untracked, gitignored) | 2,000 (1,000 phish / 1,000 legit) | HF `AreLit/PhishNChips` (created 2026-04-04) | Release 2026-04 (v5.2); no per-email dates | Labels grounded in the URL (PhishTank 700 / GitHub phishing DB 234 / OpenPhish 66; Tranco 662 + cross-domain 333 legit), **not** in the prose | Synthetic stimuli around real verified URLs; legit = workplace emails | Synthetic prose (human-template + model repair) | `model_used` per row (primary / template_repair_v1 / v5.2_release) | `email_id`; URL source per row | MIT (code + synthetic content); URL indicators redistributed for academic research; `SOURCE_LICENSES.md` referenced but **not vendored** | None |
| Frontiers 2026 human | `.../datasets/zenodo_frontiers/data/human_corpus_sampled.csv` (untracked, gitignored) | 5,000 (all label 1 = phishing; **no legit class**) | Zenodo doi:10.5281/zenodo.20250116; Front. Big Data 9:1883452 (Gutierrez et al. 2026) | Corpora 2007–2008 (TREC-07 1,500 / CEAS-08 1,500 / Nazario 1,000 / Nigerian_Fraud 750 / Enron 250); Zenodo record published 2026-05-16 | Source-corpus labels | Legacy phishing corpora | Human | N/A | Source corpus per row | CC-BY-4.0 (per LICENSES.md); vendored `LICENSE` header says "MIT (code) + CC BY 4.0 (data)" — minor inconsistency | Source corpus |
| Frontiers 2026 LLM | `.../datasets/zenodo_frontiers/data/llm_corpus_sampled.csv` (untracked, gitignored) | 4,986 (all label 1 = phishing; **no legit class**) | Same Zenodo record | Generated 2026 (pre-publication) | Generator-assigned | LLM-generated phishing | LLM | GPT-4.1 (1,665) / DeepSeek 3.2 (1,665) / Llama 3.3 70B (1,656); prompts in vendored `code/prompts.py` (not cross-checked) | Model per row (`model` column) | CC-BY-4.0 | Model per row |
| Adversarial BEC | `.../datasets/yoadjei_bec/synthetic_emails.csv` + `synthetic_emails_poisoned.csv` (untracked, gitignored) | 4,211 each | Kaggle `yoadjei/adversarial-bec-email-dataset` | Generated 2026 | Generator-assigned (all "1" except 30 blank-label rows per file) | Synthetic BEC phishing | LLM | Gemini Flash 2.5 (`genai.GenerativeModel('gemini-2.5-flash')`); random scenario/tone/amount sampling; poison via `poison_emails.py` (`apply_homoglyphs`, `inject_invisible_noise`, `POISON_RATE`) | None per row (no seed/temperature recorded) | CC-BY-4.0 | None (no per-row poison flag; poison status only by diffing against clean) |
| PhishFuzzer seeds | `.../datasets/phishfuzzer_seeds.json` (untracked, gitignored) | 3,300 entries; "Manual" subset 300 (103 Phish / 102 Valid / 95 Spam); binary eval subset **205** | GitHub `DataPhish/PhishFuzzer` | Not recorded | "Manual" = privately collected (method **not verified** from the `DataSet_Creation` docs/paper; provenance §2 flags this as a precondition) | Mixed (phishing / valid / spam) | Human (Manual) + generated (other sources) | Source per row | `Source` per row | CC BY-NC 4.0 | None |
| Ethancratchley (REJECTED) | `.../datasets/ethancratchley/email_phishing_data.csv` (untracked, gitignored) | 524,847 lines; **features only** (9 numeric cols, no raw text/headers) | Kaggle `ethancratchley/email-phishing-dataset` | Not recorded | Feature-based | N/A (no email text) | N/A | N/A | None | Apache 2.0 | N/A |
| Human–LLM Kaggle (REJECTED) | `.../datasets/human_llm_kaggle/` (4 files, untracked, gitignored) | human legit 1,000 (label 0); human phishing 1,000 (label 1); llm legit 1,000 (**all label 1 — mislabeled**); llm phishing 1,000 rows but **malformed CSV** (body text spills into label column) | Kaggle `francescogreco97/human-llm-generated-phishing-legitimate-emails` | Not recorded | Broken (see counts) | Mixed human/LLM phishing + legit | Human + LLM | Not recorded | None | **Unknown — not recorded** | None |
| RSB-1000 (REJECTED) | `.../datasets/rsb-1000.jsonl` (untracked, gitignored) | 1,000 rows (780 scam / 220 legit per provenance) | HF `RevealWire/rsb-1000` | Not recorded | Source labels | **SMS-style, not email** — wrong modality | Human | N/A | None | CC-BY-4.0 | None |
| Isuranga 100k (REJECTED) | **Not in repo** (only in `~/workspace/kaggle_downloads/`) | 100,000 rows per provenance doc | Kaggle `isuranga/spam-genuine-mail-contents-dataset` | Not recorded | Not inspected | Email | Human | N/A | None | **Not stated** | None |
| Opara 2025 GPT-4o set (126) / mutahirshaukat zero-day corpus | **Not in repo — not located / not inspected** | — | — | — | — | — | — | — | — | — | — |

**Licence record:** `experiments/modern_phishing_ood/datasets/LICENSES.md` exists and is
thorough; there is **no root-level copy and no `LICENSE` file at repo root**. The OOD Kaggle
dataset (`phishing-xai-ood-modern`) referenced in LICENSES.md is external and not verifiable
from this checkout. No dataset has a DOI/version pin recorded in-repo except Frontiers
(Zenodo DOI) and PhishNChips v5.2.

## 2. Primary training set — detail

- **File:** `data/Phishing_Email.csv`, 52 MB, present locally, untracked, gitignored
  (`.gitignore` `data/*.csv`; `git check-ignore` confirms). Download route:
  `scripts/download_data.py` (HF mirror URL).
- **Counts VERIFIED:** 18,650 rows by CSV parse (`wc -l` = 175,088 lines is misleading —
  bodies contain embedded newlines); labels 11,322 Safe / 7,328 Phishing.
- **Cleaning (VERIFIED):** `results/splits.json` — raw 18,650; retained 17,513; splits train
  11,215 (7,039 safe / 4,176 phish) / val 2,803 / test 3,495. Arithmetic: 18,650 − 16 nulls
  − 3 empty-after-clean − 533 conflicting − 585 exact-dup = 17,513. Index-list lengths
  independently re-counted as 11,215/2,803/3,495. Script: `scripts/make_splits.py`
  (seed 42, test 0.2, val 0.2 of train+val).
- **Data-quality defect:** 533 rows are literally the word "empty" as the email text
  (335 phishing / 198 safe). They are dropped as conflicting-label duplicates, but the
  defect is not documented in `RESULTS.md`.
- **Provenance gaps:** no collection date in the file (Kaggle upload 2023-07-06 is the only
  date); no per-email dates, source-corpus IDs, or campaign IDs; no label-provenance
  documentation; licence not stated on Kaggle; no duplicate-group IDs shipped.

## 3. Multimodal eval set — detail

- **Files:** `data/multimodal_eval/` — exactly **120 `.eml`** + `labels.csv` (120 rows) +
  `manifest.json` = 122 files, ~15 MB. Tracked in git (commit `1ab597e`); **zero of the 122
  files are on the remote branch tip or on main** (local-only).
- **Counts VERIFIED:** 60 phishing / 60 benign; 24 validation / 96 test (12+12 val, 48+48
  test). Per-category counts match disk: newsletter_logo_qr 20, real_invoice 20,
  meeting_agenda 20, image_only_phishing 10, text_button_image 8, qr_body_image 8,
  qr_in_text_pdf 7, scanned_pdf 7, html_link_mismatch 7, fake_invoice_pdf 7,
  html_attachment_phishing 6.
- **Generator:** `scripts/make_multimodal_eval_set.py` (seed default 42, deterministic).
  `manifest.json` carries an explicit synthetic caveat; threshold 0.5 is a placeholder.
- **Gaps:** no record of which template variants map to which file beyond category names;
  no real-world adversary variation (stated in the manifest caveat). **Do not make real-world
  multimodal performance claims using this small synthetic corpus** (brief §4 rule).

## 4. OOD sets — detail

- **PhishNChips v5.2 (primary OOD) — VERIFIED:** `phishnchips_README.md`: "1,000 phishing
  emails (grounded in real malicious URLs) and 1,000 legitimate workplace emails"; datasource
  table (PhishTank 700, GitHub phishing DB 234, OpenPhish 66; Tranco 662 + cross-domain 333
  legit). Provenance §1: "Email bodies are synthetic stimuli for LLM-agent evaluation, not
  real inbox mail… labels are grounded in the URL, not the prose". Local file: 2,000 rows,
  1,000/1,000 labels, 0 duplicate bodies per provenance. Median body ~400 chars vs ~880
  training (distribution shift, documented). No per-email collection dates (2026-04 release
  date only). `SOURCE_LICENSES.md` not vendored.
- **Shared legit reuse — VERIFIED (design fact):** `reports/ood_table_full.md:75`: "The legit
  side is the SAME shared 1,000 PhishNChips legit emails in five of the six sets (verified:
  identical `email_id` sets for the legit class in PhishNChips, Frontiers human, Frontiers
  LLM, BEC and BEC-poisoned)." `scripts/run_ood_eval.py:565` pairs phishing-only sets with
  "the PhishNChips legit 1,000". PhishFuzzer is the exception (own 102 legit). Consequence:
  FPR / mean P(legit) are identical across those five sets within a model — not independent
  legit evidence — and any contamination in that legit sample would propagate across five
  reported sets at once.
- **Frontiers 2026 — VERIFIED:** human side 2007–2008 corpora — must not be presented as
  modern; no legit class; per-row model/category present on the LLM side, but no generation
  prompts/parameters per row in the CSVs (prompts live in vendored `code/prompts.py`, not
  cross-checked). `corpus_features.csv` 9,986 rows = 5,000 + 4,986.
- **BEC — VERIFIED (with defects):** `yoadjei_bec/README.md`: "4,211 synthetic Business Email
  Compromise (BEC) phishing emails I generated using Gemini Flash 2.5"; 30% "poisoned" with
  homoglyphs/invisible Unicode. Measured: 4,211 rows each file; clean labels 4,181 × "1" +
  **30 blank-label rows** (same in poisoned). Only **1,187/4,211 poisoned rows actually differ
  from clean (71.8% byte-identical)**, so the advertised 30% poison rate overstates the
  effective contrast. No per-row poison flag; no per-row generation metadata (seed,
  temperature). **Treat as a controlled synthetic stress test, not proof of real-world BEC
  performance** (brief §4 rule).
- **PhishFuzzer — VERIFIED:** 3,300 entries; Manual subset 300 (103 Phish / 102 Valid /
  95 Spam); binary eval subset 103 + 102 = **205**. Collection/labelling method for "Manual"
  rows not verified from the `DataSet_Creation` docs/paper. **85/3,300 full-seed rows overlap
  training exactly (body-only)** — see §5.
- **OOD model predictions (outputs, not datasets):**
  `experiments/modern_phishing_ood/predictions/` — 30 `*_predictions.csv` (6 sets × 5 models),
  generated by `run_ood_eval.py`.

## 5. Leakage record

1. **Paper-protocol 288/3,727 (7.7%) — UNVERIFIED in-repo.** Arithmetic is correct
   (288/3,727 = 7.73%), but **no script, JSON, or log in this checkout computes or stores a
   288 overlap count**. Both `experiments/modern_phishing_ood/reports/leakage_audit.md` and
   `logs/inspection.md §9.2` state explicitly it is "brief-supplied and NOT verified in this
   repo". The 3,727 test size belongs to the *paper protocol* (val 2,982 / test 3,727;
   balancing +2,565 → 14,490), distinct from the clean protocol. Method (exact vs
   near-dup, which fields) therefore cannot be verified from repo files; the figure's
   original source would be the Phase 3 replication log / Kaggle results dataset v7, neither
   in this checkout. **Do not cite as established without its external source.** (This is a
   headline number in the IEEE report, Fig. 1 and §II.)
2. **Clean protocol is leakage-controlled by construction, not by measurement.**
   `src/phishing_xai/data.py` — `clean_text`; `deduplicate_data` (533 conflicting + 585
   exact-dup); `create_stratified_splits` groups by `compute_near_dup_hash` (MD5 of first 200
   alphanumeric chars) via `StratifiedGroupKFold` and **raises on any exact-text or
   near-dup-group overlap across train/val/test** (`data.py:282-307`). Zero leakage is
   therefore enforced, but **no group counts are ever logged** — the enforcement is not
   evidenced in any output file.
3. **Near-dup detection gap:** the only near-dup notion is the first-200-char MD5 hash.
   Template variants differing inside the first 200 chars, or only after it, are not grouped;
   there is no TF-IDF-cosine / MinHash / edit-distance check in the training pipeline, and
   no cross-dataset decontamination helper. The old "796 near-dup groups" figure was
   unverified and removed — do not reuse it.
4. **Duplicate accounting is inconsistent across docs:** provenance §0 says "1,112
   exact-duplicate texts" and "17,487 unique normalized hashes" of 18,650 rows, while
   `splits.json` implies 17,513 retained after removing 16 nulls + 3 empty-after-clean +
   533 conflicting + 585 exact-dups. The numbers come from different normalisations (MD5 of
   normalised body vs `clean_text` groupby) and are never reconciled in one place. The
   `splits.json` arithmetic itself reconciles exactly.
5. **OOD-vs-training leakage audit exists as a markdown table backed by JSONs (see correction below):**
   `reports/leakage_audit.md` (local run 2026-11-20, CPU) reports PhishNChips 0 overlap on
   all checks (exact, body-only, near-dup-hash, MinHash ≥0.9/≥0.5, URLs); PhishFuzzer
   Manual-300 **1 body-only overlap** (row No. 37, kept in eval, flagged); Frontiers human
   **1 exact + 1 near-dup + 6 MinHash ≥0.9 + 3 shared URLs / 5,000** (legacy TREC/CEAS/
   Nazario/Enron rows); Frontiers LLM and BEC 0 on all checks. **Correction 2026-12-02
   (Phase 0 follow-up): the underlying JSONs DO exist in this checkout, at
   `experiments/modern_phishing_ood/results/leakage_audit_local.json` (local run, tracked)
   and `leakage_audit_kernel1.json` / `leakage_audit_kernel2.json` (Kaggle runs) — the
   audit's "absent" wording referred to the repo-root paths
   `results/leakage_audit_local.json` / `results/leakage_audit.json` cited in
   `reports/leakage_audit.md`, which do not exist. Spot-checked 2026-12-02: the table
   matches `leakage_audit_local.json` exactly (Frontiers human 1 exact / 1 near-dup /
   6 MinHash ≥0.9 / 54 MinHash ≥0.5 / 3 shared URLs; PhishFuzzer 1 body-only; all other
   sets 0 on every check). So the OOD-vs-training leakage table is re-checkable and
   verified against its data; only the 288/3,727 paper-protocol figure (item 1 above)
   remains UNVERIFIED.**
6. **Shared-legit reuse compounds the OOD picture** (§4): because 5 of 6 OOD sets share the
   identical PhishNChips legit 1,000, their FPR/legit-side metrics are not independent
   measurements.

## 6. Provenance gaps (summary)

- **Primary set:** no collection date in-file; no per-email dates, source-corpus IDs, or
  campaign IDs; no label-provenance documentation; licence not stated; no duplicate-group IDs
  shipped; 533 "empty"-word rows.
- **Multimodal eval set:** fully synthetic by design; no per-template-variant IDs; no
  real-world adversary variation.
- **PhishNChips:** no per-email dates; prose synthetic; no author/generator ID per row beyond
  `model_used`; `SOURCE_LICENSES.md` not vendored.
- **PhishFuzzer Manual-300:** collection/labelling method not verified; 85/3,300 rows overlap
  training exactly.
- **Frontiers:** human side 2007–2008 (not modern); no legit class; no per-row generation
  prompts/parameters in the CSVs.
- **BEC:** 30 blank-label rows per file; only 1,187/4,211 poisoned rows actually changed; no
  per-row poison flag; no per-row generation metadata.
- **Human–LLM Kaggle / Isuranga:** licences unknown/not stated; human–LLM files broken
  (mislabeled + malformed).
- **General:** no DOI/version pin in-repo except Frontiers (Zenodo DOI) and PhishNChips v5.2;
  the OOD Kaggle dataset (`phishing-xai-ood-modern`) is external and not verifiable from this
  checkout; the Isuranga 100k and Opara sets exist only as uninspected leads.

## 7. Rules for Phase 1 (from the brief, grounded in this audit)

- Use the existing primary Kaggle email dataset for the initial in-distribution experiment,
  subject to provenance and leakage auditing (this document + RESEARCH_AUDIT.md §4).
- Evaluate PhishNChips as an external benchmark, documenting that it was designed for LLM
  email-agent security evaluation rather than being a representative inbox sample.
- Use human/LLM-generated phishing data for generator-shift experiments where compatible
  labels and task definitions exist (Frontiers LLM qualifies; the human–LLM Kaggle set does
  NOT — broken labels/files — until repaired and re-validated).
- Treat the BEC dataset as a controlled synthetic stress test, not proof of real-world BEC
  performance (and fix the 30 blank-label rows first).
- Do not combine phishing-only datasets with binary classification datasets without an
  independently justified benign comparison set (Frontiers sets are phishing-only; their
  legit side is the borrowed PhishNChips 1,000 — record that dependency explicitly).
- Keep SMS datasets separate from email classification (RSB-1000 stays out).
- Do not make real-world multimodal performance claims using the small synthetic corpus.
- Never randomly pool all datasets and then perform a standard 80/20 split. Implement
  group-aware and source-aware splitting; run exact and near-duplicate checks before
  splitting; log the group counts that the current pipeline never logs.

## 8. VERIFIED / UNVERIFIED / MISSING (provenance-specific)

**VERIFIED:** primary counts and splits arithmetic; augmentation arithmetic; multimodal
eval-set counts and generator; PhishNChips design and shared-legit reuse; BEC synthetic
design and its defects; Frontiers human/LLM counts and dates; PhishFuzzer n=205; `.gitignore`
coverage; working-tree key file sanitised; `generate_emails.py` env-based; licence statuses
as tabulated (including the two unknowns).

**UNVERIFIED:** canonical leakage 288/3,727 (7.7%); duplicate-accounting reconciliation
(1,112 / 17,487 vs 17,513); PhishFuzzer Manual collection/labelling method; "synthetic
track" claims beyond Frontiers LLM; the 25 remote-only OOD dataset files on local disk
(not hash-compared with remote copies). **Correction 2026-12-02:** the OOD-vs-training
leakage-audit table is no longer UNVERIFIED — its JSONs exist at
`experiments/modern_phishing_ood/results/leakage_audit_local.json` (tracked) and the table
spot-checks exactly against it; see §5 above and `LEAKAGE_RECONCILIATION.md` §5.

**MISSING:** per-email dates / source-corpus IDs / campaign IDs (primary set); label
provenance (primary set); duplicate-group IDs shipped with any dataset; per-row poison flag
and generation metadata (BEC); per-row generation prompts/parameters in Frontiers CSVs;
`SOURCE_LICENSES.md` vendored copy; root `LICENSE` / root `LICENSES.md`; licences for the
primary Kaggle set and the human–LLM Kaggle set; DOI/version pins (except Frontiers and
PhishNChips); a dataset manifest file (this document is the first one — no manifest existed
before it).
