# Leakage Wording Audit — IEEE Phishing-XAI Paper (Tasks 2)

**Date:** 2 December 2026
**Repo:** `phishing_xai_impl`, HEAD `6a23709`
**Paper source audited:** `/home/hatch/workspace/phishing_xai_ieee/build_report.py`
**Built report verified against:** `~/workspace/your_files/Phishing_XAI_IEEE_Report.docx` (via python-docx)
and `~/workspace/your_files/Phishing_XAI_IEEE_Report.pdf` (via pdftotext)
**Prior doc:** `LEAKAGE_RECONCILIATION.md` (2 Dec 2026, Worker B) — this audit agrees with it
and extends it to the paper text, which that document did not correct line by line.

## 0. Verdict in one line

Every unqualified "zero leakage / zero train-test overlap by construction" claim in the
paper overstates what the code establishes. The split code guarantees exactly two narrow
things (exact-duplicate removal, and no shared first-200-alphanumeric-character MD5
group across splits, enforced by grouping plus hard assertions). It does **not**
establish the absence of broader near-duplicate leakage, campaign-level leakage, or
source-level leakage, and no near-duplicate group count was ever logged, so the
guarantee is enforcement by construction, not a counted measurement. All eight
zero-leakage claims in the paper (plus two borderline wordings) must be reworded to say
only what is established. The 288/3,727 (7.7%) paper-protocol figure is already
correctly labelled UNVERIFIED everywhere it appears in the paper and needs no change.

---

## 1. What the split implementation actually guarantees

Files inspected: `src/phishing_xai/data.py`, `scripts/make_splits.py`,
`results/splits.json` (keys and index lists only, read-only).

### 1.1 Exact-duplicate removal — ESTABLISHED

- `load_data` (`data.py:108-150`): drops 16 null rows (`data.py:126`), then drops rows
  whose text becomes empty after cleaning (`data.py:143-146`; 3 rows — see
  `cleaning_arithmetic.md`).
- `deduplicate_data` (`data.py:152-193`), called from `make_splits.py:59` before any
  splitting, on the `clean_text` column:
  1. Conflicting labels: every cleaned text carrying more than one distinct label has
     **all** its rows dropped — 533 rows, all the single text `"empty"`
     (335 phishing / 198 safe).
  2. Exact duplicates: remaining rows with an identical `clean_text` are collapsed,
     keeping the first — 585 rows dropped.
- `create_stratified_splits` (`data.py:210-320`) then asserts after splitting that no
  cleaned text appears in more than one split (`data.py:285-295`, raises
  `RuntimeError` otherwise). Because `make_splits.py` completed, these assertions
  passed for the canonical splits.
- Independent check (read-only, from the saved manifest): the `train_indices` /
  `val_indices` / `test_indices` lists in `results/splits.json` are pairwise disjoint
  (0 shared indices in all three pairs) and sum to 17,513 = the retained count.

### 1.2 First-200-character hash-group overlap prevention — ESTABLISHED, narrowly defined

- `compute_near_dup_hash` (`data.py:61-69`): MD5 of the first 200 characters of the
  cleaned text, alphanumeric characters only, lowercased. If the first 200 characters
  contain no alphanumerics it falls back to the full text. Note the hash input is
  `text[:200]` (raw character positions, not the first 200 alphanumeric characters);
  the alphanumeric filtering happens after the 200-character cut.
- `create_stratified_splits` (`data.py:234, 251-260`): assigns each row
  `near_dup_group` = that hash and splits with `StratifiedGroupKFold` (seed 42) —
  first train+val vs test (80/20), then train vs val (80/20 of train+val) — so all rows
  sharing a hash land in one split. Final sizes: train 11,215 / val 2,803 / test 3,495.
- Post-split group assertions (`data.py:299-307`) raise `RuntimeError` if any
  near-duplicate group appears in more than one split. These passed for the canonical
  splits.
- **Caveat on evidence:** no group count is ever logged. Neither `data.py` nor
  `make_splits.py` counts or saves how many near-duplicate groups exist, how many are
  multi-member, or their size distribution, and `results/splits.json` carries no group
  field. The "zero" therefore rests on assertions having passed in a run whose log is
  not saved in the repo — enforcement by construction, not a counted measurement. The
  old "796 near-dup groups" figure is unverified and must not be reused.
- **Caveat on the fallback path:** if there were no near-duplicate groups at all, or
  the minority class were too small for the fold count, the code silently falls back
  to plain stratified `train_test_split` (`data.py:261-279`) while the docstring still
  promises grouping. That fallback did **not** trigger for the canonical splits
  (groups exist), but a future caller with different data could silently lose the
  grouping.

### 1.3 What it does NOT guarantee

- **Broader near-duplicate leakage — NOT established.** The hash sees only the first
  200 characters. Two near-identical phishing templates that differ inside the first
  200 characters (different greeting, different sender line, different opening) land
  in different groups and can split across train/test undetected; templates identical
  in the first 200 characters but different afterwards are grouped, but that is the
  only direction covered. There is no TF-IDF-cosine, MinHash, edit-distance, or
  embedding-similarity check anywhere in the training pipeline. (`clean_text`,
  `data.py:45-59`, only lowercases, strips HTML, and collapses whitespace; it does not
  strip URLs, quoted/replied content, or normalise homoglyphs.)
- **Campaign-level leakage — CANNOT be established.** The dataset has no per-email
  campaign IDs, sender IDs, or timestamps. A campaign split cannot even be
  constructed from the shipped file.
- **Source-level leakage — CANNOT be established.** The underlying corpora
  (Enron / Ling / CEAS-08 / Nazario / Nigerian / SpamAssassin / TREC, 1995-2022) are
  pooled with no source label, so a source-aware split cannot be constructed.
- **Cross-dataset decontamination — NOT done by the training pipeline.** The OOD
  audit built its own checks (`experiments/modern_phishing_ood/`); the training
  pipeline has no equivalent. (That OOD table is a separate, verified result and is
  not the subject of this wording audit.)

### 1.4 The standard replacement sentence

Use this (or a close paraphrase fitted to the sentence) for every claim below:

> "The clean protocol removes exact duplicates and conflicting-label rows before
> splitting, then groups emails by the MD5 hash of the first 200 alphanumeric
> characters and splits with StratifiedGroupKFold, with hard assertions that no
> cleaned text and no hash group appears in more than one split; so no exact
> duplicate and no two emails sharing that first-200-character hash cross
> train, validation and test. Broader near-duplicate leakage (template variants
> differing inside the first 200 characters), campaign-level leakage and
> source-level leakage are not established: no similarity check beyond the
> 200-character hash exists, and the data carry no campaign, source or timestamp
> fields. No near-duplicate group count was logged."

Short form (captions, tables): "double stratified, with exact duplicates removed and
first-200-character hash groups kept in one split (broader near-duplicate, campaign
and source leakage not established)".

---

## 2. Inventory — every zero-leakage claim in the paper

Search method: case-insensitive grep of `build_report.py` for `leak`, `zero`,
`by construction`, `overlap`; every hit read in context. Each claim was then verified
present in the built DOCX (python-docx paragraph numbers) and PDF (pdftotext line
numbers). Locations are `build_report.py` line numbers.

### Claim P-1 — §I Introduction, contributions bullet (build_report.py:302)

- **Original:** "a replication of the base paper under its own protocol and under a
  cleaned protocol, with the clean protocol removing any train-test overlap by
  construction (the reported paper-protocol leakage figure is UNVERIFIED in this
  repository);"
- **Verified in:** DOCX P11 (List Bullet); PDF lines 71-72.
- **Problem:** "removing any train-test overlap" is unqualified — it claims all
  overlap is removed. Only exact-text and first-200-char-hash-group overlap are
  prevented.
- **Corrected:** "a replication of the base paper under its own protocol and under a
  cleaned protocol, with the clean protocol removing exact duplicates and keeping
  first-200-character hash groups in a single split, so no exact duplicate and no
  two emails sharing that hash cross train, validation and test (broader
  near-duplicate, campaign and source leakage are not established; the reported
  paper-protocol leakage figure is UNVERIFIED in this repository);"

### Claim P-2 — §II.E A motivating example (build_report.py:321)

- **Original:** "Under the clean protocol the split is double stratified with zero
  leakage by construction: 17,513 retained emails split into train 11,215, validation
  2,803 and test 3,495."
- **Verified in:** DOCX P27; PDF line 190.
- **Problem:** "zero leakage" without qualification.
- **Corrected:** "Under the clean protocol the split is double stratified: 17,513
  retained emails split into train 11,215, validation 2,803 and test 3,495, after
  exact duplicates and conflicting-label rows are removed and emails sharing the
  MD5 hash of the first 200 alphanumeric characters are grouped into a single split,
  with hard assertions that no cleaned text and no hash group appears in more than
  one split. That prevents exact-duplicate and same-hash-group overlap only; broader
  near-duplicate, campaign-level and source-level leakage are not established."

### Claim P-3 — Fig. 1 caption (build_report.py:322)

- **Original:** "Fig. 1. Clean-protocol split of the 17,513 retained emails: train
  11,215, validation 2,803, test 3,495. The split is double stratified with zero
  leakage by construction."
- **Verified in:** DOCX P29; PDF line 199.
- **Problem:** same as P-2, in a caption a reader may take as the paper's headline
  leakage statement.
- **Corrected:** "Fig. 1. Clean-protocol split of the 17,513 retained emails: train
  11,215, validation 2,803, test 3,495. The split is double stratified, with exact
  duplicates removed and first-200-character hash groups kept in one split (broader
  near-duplicate, campaign and source leakage not established)."

### Claim P-4 — §IV.C Dataset and splits (build_report.py:351)

- **Original:** "Raw rows number 18,650. Sixteen rows with null values, 533 rows with
  conflicting labels (all copies removed; texts recorded as 'empty') and 585 exact
  duplicate rows are dropped, leaving 17,513 unique cleaned emails. The split is
  double stratified with zero leakage by construction: train 11,215 (7,039 safe,
  4,176 phishing), validation 2,803 (1,765 safe, 1,038 phishing) and test 3,495
  (2,173 safe, 1,322 phishing)."
- **Verified in:** DOCX P47; PDF line 443.
- **Problem:** twofold — "zero leakage by construction" is unqualified, and the
  cleaning list omits the 3 rows dropped as empty after cleaning (see
  `cleaning_arithmetic.md`: 18,650 − 16 − 3 − 533 − 585 = 17,513; the stated list
  sums to 17,516). The dataset description must be corrected together with the
  leakage wording; corrected dataset wording is given in §4 below and in
  `cleaning_arithmetic.md`.
- **Corrected:** "Raw rows number 18,650. Sixteen rows with null values, 3 rows that
  became empty after text cleaning, 533 rows with conflicting labels (all copies
  removed; texts recorded as 'empty') and 585 exact duplicate rows are dropped,
  leaving 17,513 unique cleaned emails. The split is double stratified: train
  11,215 (7,039 safe, 4,176 phishing), validation 2,803 (1,765 safe, 1,038
  phishing) and test 3,495 (2,173 safe, 1,322 phishing). Emails sharing the MD5
  hash of the first 200 alphanumeric characters are grouped into a single split by
  StratifiedGroupKFold, with hard assertions that no cleaned text and no hash group
  appears in more than one split; that prevents exact-duplicate and same-hash-group
  overlap only. Broader near-duplicate, campaign-level and source-level leakage are
  not established, and no near-duplicate group count was logged."

### Claim P-5 — §IV.C leakage-audit paragraph (build_report.py:352)

- **Original:** "The leakage audit is a separate step. The clean protocol enforces
  zero train-test overlap by construction, grouping near-duplicates by the hash of the
  first 200 alphanumeric characters and raising on any overlap across train,
  validation and test."
- **Verified in:** DOCX P48; PDF lines 451-452.
- **Problem:** this is the paper's most detailed leakage sentence and still
  overstates: "enforces zero train-test overlap" (unqualified), and "grouping
  near-duplicates" without saying the grouping notion is only the first-200-char
  hash. It also calls the step a "leakage audit", but no overlap count was ever
  measured or logged — the evidence is the assertions passing, not an audit output.
- **Corrected:** "The leakage control is a separate step. The clean protocol groups
  emails by the MD5 hash of the first 200 alphanumeric characters, splits with
  StratifiedGroupKFold so that all emails sharing a hash land in one split, and
  raises on any cleaned text or hash group appearing in more than one of train,
  validation and test. That enforces zero exact-text and zero same-hash-group
  overlap across splits. It is a construction guarantee, not a measured audit: no
  near-duplicate group count was logged, and template variants differing inside
  the first 200 characters, campaign-level leakage and source-level leakage are
  not established — the data carry no campaign, source or timestamp fields."

### Claim P-6 — Table II caption (build_report.py:353)

- **Original:** "TABLE II. Dataset cleaning and splits (double stratified, zero leakage
  by construction)."
- **Verified in:** DOCX P49; PDF line 465 (rendered "ZERO LEAKAGE BY CONSTRUCTION").
- **Problem:** same unqualified claim, in a table title.
- **Corrected:** "TABLE II. Dataset cleaning and splits (double stratified; exact
  duplicates removed, first-200-character hash groups kept in one split)."

### Claim P-7 — §V.B RQ1 replication paragraph (build_report.py:380) — BORDERLINE

- **Original:** "The clean-protocol runs score higher, 98.57% for Phase 4 and 99.09%
  for the tuned Phase 1 run, but those numbers come from a different protocol with
  the leaked duplicates removed and a tuned configuration, so they are never compared
  directly with the paper's 98.45%."
- **Verified in:** DOCX P68; PDF line 653.
- **Problem:** "with the leaked duplicates removed" implies the clean protocol removed
  *the* leakage (all of it). What was removed is exact duplicates and
  conflicting-label rows; whether the paper protocol's test set was "leaked" at all
  is precisely the UNVERIFIED 288/3,727 figure, so the phrase also leans on an
  unverified claim.
- **Corrected:** "The clean-protocol runs score higher, 98.57% for Phase 4 and 99.09%
  for the tuned Phase 1 run, but those numbers come from a different protocol with
  exact duplicates and conflicting-label rows removed and first-200-character hash
  groups kept in one split, and a tuned configuration, so they are never compared
  directly with the paper's 98.45%."

### Claim P-8 — §VI.E Comparison with the base paper (build_report.py:483)

- **Original:** "We extend it in four directions: a leakage audit of the clean
  protocol, which enforces zero train-test overlap by construction; the reported
  paper-protocol figure of 288 of 3,727 test emails (7.7%) is UNVERIFIED in this
  repository and is not used as a finding; ..."
- **Verified in:** DOCX P116; PDF lines 1540-1541.
- **Problem:** unqualified "zero train-test overlap by construction" in the
  Discussion, where a reader takes stock of what was shown. Also "leakage audit"
  overstates a construction guarantee (see P-5).
- **Corrected:** "We extend it in four directions: a leakage control for the clean
  protocol, which prevents exact-duplicate and same-first-200-character-hash-group
  overlap across train, validation and test by construction (broader
  near-duplicate, campaign and source leakage not established; no group count
  logged); the reported paper-protocol figure of 288 of 3,727 test emails (7.7%)
  is UNVERIFIED in this repository and is not used as a finding; ..."

### Checked, no change needed

- **Abstract (build_report.py:273; DOCX P3; PDF line 10):** the 288/3,727 figure is
  already correctly labelled UNVERIFIED; no zero-leakage claim. No change.
- **§I gap statement (build_report.py:300; PDF line 59):** "the paper reports no
  leakage audit of its split, and a reported paper-protocol figure of 288 of 3,727
  test emails (7.7%) is UNVERIFIED" — accurate. No change.
- **§III closing (build_report.py:331; PDF line 295):** "no prior study combines a
  replication with leakage measurement, ..." — see borderline note B-1 below.
- **§IV pipeline paragraph (build_report.py:343; PDF line 380):** "adds the stages
  the base paper omits: a leakage audit of the split, ..." — see borderline note B-2.
- **Conclusion (build_report.py:492; DOCX P123; PDF line 1615):** the 288/3,727
  figure is correctly labelled UNVERIFIED; no zero-leakage claim. No change.
- **Module docstring (build_report.py:1-11):** states the 288/3,727 figure "is marked
  UNVERIFIED in-repo wherever it appears (no replacement estimate)". Accurate;
  no change (it is a build note, not paper text).

### Borderline wordings (recommend changing, lower priority than P-1–P-8)

- **B-1 — §III (build_report.py:331):** "combines a replication with leakage
  measurement" — the paper does not *measure* leakage anywhere: the paper-protocol
  figure is UNVERIFIED and the clean-protocol guarantee is construction, not a
  measurement. Corrected: "combines a replication with a leakage control and an
  explicit statement of what it does and does not establish".
- **B-2 — §IV intro (build_report.py:343):** "a leakage audit of the split" (also
  Fig. 2 pipeline, build_report.py:344, caption "Every stage reads and writes a
  manifest, so each result can be traced from its origin to its number" — the
  caption itself is fine). Corrected: "a leakage control for the split (exact
  duplicates removed, first-200-character hash groups kept in one split, with
  hard overlap assertions)". Note the pipeline figure (fig8_pipeline.png) itself
  should be checked for any "leakage audit" label it carries; the caption text in
  `build_report.py` does not contain one.
- **B-3 — §VII Threats to Validity** contains no leakage wording at all. That is
  itself a gap: the narrowness of the hash-group guarantee and the absence of
  campaign/source fields belong in §VII (internal validity). Recommended addition
  to §VII, internal validity: "(v) Leakage scope. The clean protocol prevents
  exact-duplicate and same-first-200-character-hash-group overlap across splits
  by construction; template variants differing inside the first 200 characters,
  campaign-level and source-level leakage are not established, because no
  similarity check beyond the 200-character hash exists and the data carry no
  campaign, source or timestamp fields."

---

## 3. Same discipline — README.md and results/RESULTS.md

### README.md

- **README.md:138 (data age and leakage notes) — ALREADY CORRECT, no change
  needed.** "Near-duplicate grouping uses the MD5 hash of the first 200
  alphanumeric characters to keep template variants in one split, but no script in
  the repo logs a near-duplicate group count, so no group figure is claimed here.
  The paper-protocol leakage figure of 288/3,727 test emails (7.7%) is UNVERIFIED
  in this repo — no script, JSON, or log in the checkout computes it; see
  `LEAKAGE_RECONCILIATION.md` for the investigation and what evidence is missing."
  This states the grouping honestly, states the missing group count, and labels the
  288 figure UNVERIFIED. Optional tightening only (not required): replace "to keep
  template variants in one split" with "to keep emails sharing that hash in one
  split", since only same-hash variants are kept together.
- **README.md:12** — states only the retained/split counts (17,513; 11,215 / 2,803 /
  3,495) and augmentation. No leakage claim. No change.
- **README.md:57** — step heading "Preprocess, deduplicate, group near-duplicates,
  and generate split manifest". Descriptive, not a claim. No change.
- No other zero-leakage wording in README.md (grep for `leak`, `zero`, `overlap`,
  `by construction` returns only :12, :57, :138).

### results/RESULTS.md

- **RESULTS.md:19 — heading — MUST CHANGE.**
  - Original: "### Split Partitions (Double Stratified, Zero Leakage)"
  - Corrected: "### Split Partitions (Double Stratified; Exact Duplicates Removed, First-200-Character Hash Groups Kept in One Split)"
  - Problem: the heading asserts "Zero Leakage" without qualification and
    contradicts the careful qualification in the bullet directly below it (:27).
- **RESULTS.md:27 — split-manifest bullet — ALREADY CORRECT, no change needed.**
  "Zero-overlap is enforced by construction: `create_stratified_splits`
  (`src/phishing_xai/data.py`) groups by the near-duplicate hash and raises if any
  exact text or near-duplicate group appears in more than one split. The
  near-duplicate notion is only the MD5 of the first 200 alphanumeric characters,
  and no group counts are ever logged, so the enforcement is not evidenced by a
  counted measurement in any output file; see `LEAKAGE_RECONCILIATION.md`."
  This is the correct wording discipline. Only the heading above it needs to match.
  (One optional tightening: "Zero-overlap" in the first clause would read more
  precisely as "Zero exact-text and zero same-hash-group overlap".)
- **RESULTS.md:11-16 — cleaning counts — MUST CHANGE (arithmetic, see
  `cleaning_arithmetic.md`).** The list omits the 3 empty-after-clean rows, so the
  stated removals do not sum to the retained count. Corrected list is given in
  `cleaning_arithmetic.md` §4.
- No other zero-leakage wording in RESULTS.md (grep for `zero`/`leak` returns only
  :19, :27 and unrelated OOD/leakage-audit mentions at :101, :150, which concern the
  OOD-vs-training audit, not the clean split).

### Out of scope for this task, noted for completeness

- `docs/PROJECT_LOG.md:108, :121, :202` and `decision.md:11` still carry unqualified
  "0% near-duplicate leakage" / "0 near-duplicate groups leak" phrasing. Per
  `LEAKAGE_RECONCILIATION.md` §3.6 these were deliberately left as historical log
  entries, with the qualification living in `PROJECT_LOG.md:51`, `RESULTS.md:27`,
  `README.md:138` and that document. No change made here; if the logs are ever
  regenerated, apply the §1.4 standard sentence.
- `LEAKAGE_RECONCILIATION.md` §6 notes the class presentation PPTX (slide 6 and
  slide 15) presents 288/3,727 as a measured finding ("with 7.7% leakage measured
  in the original split"). That is a separate downstream correction, not part of
  this paper-text audit.

---

## 4. Corrected dataset-description wording for the paper (Abstract, §II/§IV)

The Abstract (build_report.py:273) reports only the retained count and split sizes
("On 17,513 cleaned emails (train 11,215, validation 2,803, test 3,495)") — those
numbers are correct and need no change. The dataset description that needs
correction is §IV.C (P-4 above). The corrected §IV.C paragraph, combining the
leakage wording and the cleaning arithmetic (full derivation in
`cleaning_arithmetic.md`):

> "The dataset is the same Enron-style phishing email collection used by the base
> paper. Table II shows the cleaning and the split. Raw rows number 18,650.
> Sixteen rows with null values, 3 rows that became empty after text cleaning, 533
> rows with conflicting labels (all copies removed; texts recorded as 'empty') and
> 585 exact duplicate rows are dropped, leaving 17,513 unique cleaned emails. The
> split is double stratified: train 11,215 (7,039 safe, 4,176 phishing), validation
> 2,803 (1,765 safe, 1,038 phishing) and test 3,495 (2,173 safe, 1,322 phishing).
> Emails sharing the MD5 hash of the first 200 alphanumeric characters are grouped
> into a single split by StratifiedGroupKFold, with hard assertions that no cleaned
> text and no hash group appears in more than one split; that prevents
> exact-duplicate and same-hash-group overlap only. Broader near-duplicate,
> campaign-level and source-level leakage are not established, and no
> near-duplicate group count was logged. WordNet synonym augmentation adds 2,863
> examples to the training split only, giving a final balanced training set of
> 14,078. The split manifest is saved with row identifiers and was verified
> identical in every stage kernel. Thresholds are fitted on validation only, never
> on test."

Table II should also gain a cleaning-counts row or footnote recording the 3
empty-after-clean rows, so the table itself reconciles (18,650 − 16 − 3 − 533 − 585
= 17,513).

---

## 5. Method and limits

- Every `build_report.py` hit for `leak` / `zero` / `by construction` / `overlap`
  was read in context (15 hits: lines 8, 250, 273, 300, 302, 321, 322, 331, 343,
  351, 352, 353, 380, 483, 492). Lines 8 (module docstring), 250 (title), 273
  (Abstract), 300 (§I gaps), 492 (Conclusion) contain no zero-leakage claim.
- DOCX verification via python-docx (paragraphs P3, P11, P27, P29, P47, P48, P49,
  P68, P116, P123) and PDF verification via pdftotext (lines 10, 59, 71-72, 190,
  199, 295, 380, 443, 451-452, 465, 653, 1540-1541, 1615) confirm every claim above
  is present in the regenerated report as built, not only in the source script.
- No file was modified. No model was trained, no Git operation was run, no
  experiment script was re-run. The only computation was read-only inspection of
  saved files and the manifest (see `cleaning_arithmetic.md` for the one read-only
  in-memory re-derivation of the cleaning counts, which wrote nothing).
