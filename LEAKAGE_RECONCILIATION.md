# LEAKAGE_RECONCILIATION.md — Phase 0 Follow-up, Worker B (Task 3)

**Date:** 2 December 2026
**Repo:** `phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`
**Question:** is the canonical leakage figure — 288 of 3,727 test emails (7.7%) are
canonical duplicates of training emails under the paper protocol — supported by anything
in this repo, and what does the current split code actually establish?

**Verdict in one line:** the 288/3,727 (7.7%) figure is **UNVERIFIED in this repo**. No
script, JSON, notebook output, or log in this checkout computes or stores a 288 overlap
count. The figure's arithmetic is correct (288/3,727 = 7.73%), but its derivation is
missing. It must not be cited as an established finding. Separately, the clean protocol
used for all reported results enforces zero exact-text and zero near-duplicate-group
overlap **by construction** (assertions in the split code), but only for a narrow
first-200-character notion of "near-duplicate", and no group counts are ever logged — so
that enforcement is not evidenced by any counted measurement.

---

## 1. Searches performed (reproduced 2 December 2026)

### 1.1 Repo-wide grep for `288`

A repo-wide grep for `288` returns no leakage computation. The hits are:

- **Line numbers inside `results/splits.json`** — the integers 288, 1288, 2288, 3288 etc.
  appear as row indices in the index lists (e.g. `results/splits.json:2447` holds the
  value `3727` as an index). These are indices, not overlap counts.
- **Incidental content in `data/Phishing_Email.csv`** — phone numbers, message IDs,
  row numbers and other email-body text containing the digit string "288" (e.g. a
  "618-288-6661" phone number, "157288" deal numbers). Raw email text, not a count.
- **The figure itself, only where it is already labelled UNVERIFIED:**
  - `experiments/modern_phishing_ood/logs/inspection.md:302–310` (§9.2) — "Paper-protocol
    leakage 288/3,727 = 7.7% — UNVERIFIED IN THIS REPO".
  - `experiments/modern_phishing_ood/reports/leakage_audit.md:78–79` — "brief-supplied
    and NOT verified in this repo … it is not used as a leakage claim here."
  - `DATASET_PROVENANCE.md:116–121` (§5 item 1) and `:214` — already UNVERIFIED.
  - `RESEARCH_AUDIT.md:293` (C-10) and `:348` — already UNVERIFIED.
- **A coincidental `288` in `experiments/modern_phishing_ood/reports/
  statistical_comparison_expanded.md:588`** — the number 2887 inside a prediction
  agreement matrix `[[1047, 754], [493, 2887]]`. A confusion-style count, unrelated
  to leakage.

### 1.2 Repo-wide grep for `3727` (the test-set size in the figure)

- `README_SUBMISSION.md:22` — "on the paper's own test set (3,727 emails)" (the Phase 3
  replication headline) and `:82–84` — paper protocol: validation 2,982 / test 3,727,
  WordNet balancing +2,565 → 14,490. These state the paper-protocol **test size**, not a
  leakage count, and `README_SUBMISSION.md` contains no leakage computation.
- `RANDOM_SEARCH_HYPERPARAMETER_TUNING_(RoBERTa).ipynb` (root and `notebooks/legacy/`) —
  stored outputs print "Test size: 3727" / "Test: 3727". Again a split size, not an
  overlap count. I searched both notebooks for `leak` / `overlap` / `duplicat`: **no hits**.
  Their stored outputs contain no leakage analysis at all.
- `results/splits.json:2447` — the integer 3727 as a row index in the split manifest.
- Incidental content in `data/Phishing_Email.csv` and one base64-looking string in a
  `.eml` file. Not counts.

### 1.3 Searches for a derivation (script, log, notebook, dataset)

- No file named `*leakage*` at the repo root; `results/leakage_audit_local.json` and
  `results/leakage_audit.json` **do not exist** (the paths cited in
  `reports/leakage_audit.md:32`).
- No Python file, notebook, or shell log in the repo computes a paper-protocol overlap:
  grep for `leak` across `*.py` hits only the split/dedup machinery (`data.py`,
  `run_train.py`, `baselines.py`, `run_multimodal_eval.py`, `run_robustness_loaded.py`,
  `run_system_complexity_report.py`, `report.py`) and the OOD-vs-training audit
  (`experiments/modern_phishing_ood/scripts/audit_leakage_local.py`), none of which
  builds the paper protocol or counts 288.
- The Kaggle results dataset v7 (named as a possible source by the audit) is **not in
  this checkout**; the v8 staging copy at `~/workspace/kaggle_uploads/results_v8/` was
  checked for a leakage artefact and contains none (its `results/` tree holds
  `stage_a/b/c/e2/6b2`, `baselines/`, `bilstm/`, `multimodal_eval/`, rerun outputs and
  `splits.json` — no leakage file).
- The Phase 3 replication itself (3-seed mean test accuracy 97.80 ± 0.07%, recorded in
  `README_SUBMISSION.md:22`) is likewise not recomputable from files in this checkout;
  the inspection log notes the same.

### 1.4 What the audit said, and what I confirmed

The audit's C-10 finding is confirmed in full: the figure is brief-supplied, not
repo-verified, and the 3,727 test size belongs to the **paper protocol** (val 2,982 /
test 3,727; balancing +2,565 → 14,490), which is distinct from the **clean protocol**
(val 2,803 / test 3,495; augmentation +2,863 → 14,078) that produced every reported
result. There is one nuance the audit got wrong, corrected in this round (see §5):
the OOD-vs-training leakage *table* is re-checkable after all — its JSONs exist.

---

## 2. Verdict: 288/3,727 (7.7%) — UNVERIFIED

- **Arithmetic:** correct. 288 / 3,727 = 0.07727… = 7.73%.
- **Derivation:** missing. No script, JSON, log, notebook output, or dataset file in this
  checkout computes or stores a 288 overlap count, and no file states the method
  (exact-match vs near-duplicate, which fields — subject+body vs body-only — which
  normalisation, which split of the paper protocol).
- **Status applied:** the figure is **not replaced with another estimated number**. It is
  kept visible only as an unverified, brief-supplied claim, with the reason, wherever it
  was already labelled that way. No living doc presented it as a verified finding, so no
  living-doc sentence had to be demoted (see §4) — but a new explicit UNVERIFIED note
  was added to the most visible place (`README.md` leakage note).

### 2.1 Evidence that would be needed to verify (or replace) the figure

Any one of these would do; none exists in the checkout:

1. **The Phase 3 replication log** — the run that built the paper-protocol splits
   (no dedup, paper hyperparameters) and counted test/train overlap. Named by the audit
   as the likely original source; not in this checkout.
2. **Kaggle results dataset v7** (`syedaaleezazainab/phishing-xai-results`, the published
   results dataset) — if it contains a leakage count or the paper-protocol split
   manifest. Not downloadable from inside this checkout; v8 staging (checked) has none.
3. **A fresh recomputation from the saved data** — a script that (a) rebuilds the paper
   protocol exactly as the paper describes it (the protocol in
   `README_SUBMISSION.md:82–84`: train/val/test split with val 2,982 / test 3,727,
   WordNet balancing +2,565 → 14,490), (b) states the overlap definition (exact
   `clean_text` match? body-only? near-dup hash? which normalisation?), and (c) writes
   the overlap count and the overlapping row IDs to a JSON in `results/`. This is the
   reproducible route and the one I recommend: it settles the number instead of citing
   an external log. Note the paper-protocol split itself would have to be reconstructed
   — the repo has no saved paper-protocol manifest, only the clean-protocol
   `results/splits.json`.
4. **At minimum, a citation** — the external source (log, dataset version, or notebook)
   with a retrievable location, recorded in `DATASET_PROVENANCE.md` §5.

Until one of these exists, the correct statement is: *"the paper-protocol leakage figure
of 288/3,727 (7.7%) is brief-supplied and UNVERIFIED in this repo; it has not been
recomputed here."*

---

## 3. Split-implementation inspection — what the code actually does

Files inspected: `src/phishing_xai/data.py` (`clean_text`, `compute_near_dup_hash`,
`deduplicate_data`, `create_stratified_splits`), `scripts/make_splits.py`,
`results/splits.json` (manifest keys only — not modified).

### 3.1 Cleaning (`data.py:45–59`)

`clean_text` lowercases, strips HTML via BeautifulSoup, replaces carriage returns, and
collapses whitespace. That is the entire normalisation. It does **not** strip URLs,
remove quoted/replied content, normalise homoglyphs, or stem. Two emails that differ
only by a URL, a greeting, or quoted history are different texts after cleaning.

### 3.2 Deduplication (`data.py:152–…`, `deduplicate_data`; called from `make_splits.py`)

Applied to the cleaned frame **before** splitting, on the `clean_text` column:

1. **Conflicting labels:** every cleaned text carrying more than one distinct label has
   **all** its rows dropped (533 rows). The 533 are all the literal word `"empty"`
   (335 phishing / 198 safe) — a data-quality defect (not real emails) that is dropped
   as a side effect, not documented in `results/RESULTS.md`.
2. **Exact duplicates:** remaining rows with an identical `clean_text` are collapsed,
   keeping the first occurrence (585 rows dropped).

Result: 18,650 raw − 16 nulls − 3 empty-after-clean − 533 conflicting − 585 exact-dup
= **17,513 retained**, matching `results/splits.json` exactly (also independently
re-counted in the audit). `make_splits.py` recomputes the same counts from the frame
before calling the splitter, so the manifest is self-consistent.

### 3.3 Near-duplicate grouping and splitting (`data.py:61–69, 210–320`)

- `compute_near_dup_hash(text, n_chars=200)` takes the first 200 characters of the
  (cleaned) text, keeps only alphanumeric characters, lowercases, and returns the MD5.
  If the first 200 characters contain no alphanumerics it falls back to the full text.
- `create_stratified_splits` (seed 42) assigns each row a `near_dup_group` = that hash
  and splits with `StratifiedGroupKFold` — first train+val vs test (80/20), then train
  vs val (80/20 of train+val) — so all rows sharing a hash land in one split.
  Final sizes: train 11,215 (7,039 safe / 4,176 phishing), val 2,803, test 3,495.
- **Hard assertions (the enforcement):** after splitting, the function raises
  `RuntimeError` if any cleaned text appears in more than one split, and raises again
  if any near-duplicate group appears in more than one split (`data.py:281–307`).
  Because `make_splits.py` calls this function and the run completed, the assertions
  passed for the canonical splits — that is the entire evidence for "zero leakage".
- **Fallback path:** if there were no near-duplicate groups at all, or the minority
  class were too small for the fold count, the code silently falls back to plain
  stratified `train_test_split` (still with the exact-text assertions, and the group
  assertion still runs because the column exists). That fallback did not trigger for
  the canonical splits (groups exist), but a future caller with different data could
  silently lose the grouping while the docstring still promises it.

### 3.4 What the split code CAN establish

- **No exact-duplicate text crosses train/val/test** in the clean protocol — enforced by
  dedup *plus* the post-split assertion, and consistent with the manifest arithmetic.
- **No two rows sharing the same first-200-alphanumeric-char MD5 cross splits** — enforced
  by `StratifiedGroupKFold` plus the post-split group assertion. Template variants that
  share their first 200 alphanumeric characters are therefore kept together.
- **Stratification is preserved** (label ratios ~37% phishing in all three splits).

### 3.5 What the split code CANNOT establish

- **No group counts are ever logged.** `create_stratified_splits` and `make_splits.py`
  never count or save how many near-duplicate groups exist, how many are multi-member,
  or their size distribution, and `results/splits.json` carries no group field (its keys
  are only row counts, the dedup counts, the augmentation count, and the three index
  lists). The "zero leakage" claim therefore rests on the assertions having passed in a
  run whose log is not saved — it is enforcement by construction, not a counted
  measurement. The old "796 near-dup groups" figure was unverified and was already
  removed from `decision.md`; do not reuse it, and do not quote any group count until a
  script logs one.
- **Template variants differing inside the first 200 characters, or only after it, are
  not grouped.** The hash sees only the first 200 characters. Two near-identical
  phishing templates with different openings, or identical openings with different
  bodies, can land in different splits undetected. There is no TF-IDF-cosine, MinHash,
  edit-distance, or embedding-similarity check anywhere in the training pipeline.
- **No campaign-level claim is possible.** The primary dataset has no per-email
  source-corpus IDs, campaign IDs, sender IDs, or timestamps
  (`DATASET_PROVENANCE.md` §1–2). Campaign-level leakage can neither be detected nor
  ruled out by this code, and no statement in this document claims it is eliminated.
  The same applies to source overlap: the underlying corpora (Enron/Ling/CEAS-08/
  Nazario/Nigerian/SpamAssassin/TREC, 1995–2022) are pooled with no source label, so a
  source-aware split cannot even be constructed from the shipped file.
- **No cross-dataset decontamination.** There is no helper that checks an external
  dataset against the training set. The OOD audit built its own checks (see §5); the
  training pipeline has no equivalent.
- **Augmentation is train-only by construction** (+2,863 WordNet synonym rows,
  materialised at train time, no augmented CSV on disk) — but that is a training-script
  property, not something the split code verifies.

### 3.6 Wording applied in the living docs

- `results/RESULTS.md:19–21` (§2, Split Manifest): added that zero-overlap is enforced
  by construction via the assertions, that the near-duplicate notion is only the
  first-200-char MD5, and that no group counts are logged — pointing here.
- `docs/PROJECT_LOG.md:51` (near-dup grouping row): "0% near-dup leakage" qualified to
  "(by the first-200-char-hash definition only — variants differing inside the first 200
  chars, or only after it, are not grouped; see `LEAKAGE_RECONCILIATION.md`)".
- Historical log rows in `docs/PROJECT_LOG.md` (`:108`, `:121`, `:202`) and
  `decision.md:11` still carry the unqualified "0% near-dup leakage" / "0 near-duplicate
  groups leak" phrasing. They were deliberately left as historical entries; the
  qualification now lives in the two places above and in this document. The
  `decision.md:11` line already notes the 796 figure as unverified.
- `README.md:138` (data age and leakage notes) already stated the grouping honestly
  ("no script in the repo logs a near-duplicate group count, so no group figure is
  claimed here"); no change was needed there beyond the 288 note in §4.

---

## 4. Rewording applied in the living docs (288/3,727)

No sentence in the editable living docs (`results/RESULTS.md`, `README.md`,
`decision.md`, `docs/*.md`) presented 288/3,727 as a verified finding — the figure does
not appear in any of them. The rewording applied is therefore additive, not corrective:

- `README.md:138` — appended: "The paper-protocol leakage figure of 288/3,727 test
  emails (7.7%) is **UNVERIFIED in this repo** — no script, JSON, or log in the checkout
  computes it; see `LEAKAGE_RECONCILIATION.md` for the investigation and what evidence
  is missing."

Places where the figure already appears **correctly labelled UNVERIFIED** (no change):
`experiments/modern_phishing_ood/logs/inspection.md:302–310` (§9.2),
`experiments/modern_phishing_ood/reports/leakage_audit.md:78–79`,
`DATASET_PROVENANCE.md:116–121` and `:214`, `RESEARCH_AUDIT.md:293` (C-10).

---

## 5. The OOD-vs-training leakage audit — a correction to the audit record

This is a *different* leakage question from §2 (OOD sets vs training data, not the paper
protocol), and here the audit's wording was wrong in a way that matters. The audit
(`RESEARCH_AUDIT.md` §11, `DATASET_PROVENANCE.md` §5 item 5,
`EXPERIMENT_INVENTORY.md` O-7) states the underlying JSONs
(`results/leakage_audit_local.json`, `results/leakage_audit.json`) are "absent from this
checkout" and the table therefore cannot be re-checked. That is true only of the
**repo-root** paths cited in `reports/leakage_audit.md:32`. The actual files exist:

- `experiments/modern_phishing_ood/results/leakage_audit_local.json` — local CPU run,
  2026-11-20, **tracked in git** (confirmed via `git ls-files`).
- `experiments/modern_phishing_ood/results/leakage_audit_kernel1.json` and
  `leakage_audit_kernel2.json` — Kaggle runs (deduped 17,513-row train frame).

I spot-checked the markdown table against `leakage_audit_local.json` (local run:
18,634 non-null train texts, 17,486 unique normalized hashes). It matches exactly:

| Set | n | Exact | Body-only | Near-dup-hash | MinHash ≥0.9 | MinHash ≥0.5 | Shared URLs |
|---|---|---|---|---|---|---|---|
| PhishNChips | 2,000 | 0 | 0 | 0 | 0 | 0 | 0 / 943 |
| PhishFuzzer (Manual-300) | 300 | 0 | **1** | 0 | 0 | 0 | 0 / 9 |
| Frontiers LLM | 4,986 | 0 | 0 | 0 | 0 | 0 | 0 / 2,241 |
| Frontiers human | 5,000 | **1** | 0 | **1** | **6** | 54 | **3** / 1,998 |
| BEC (clean) | 4,181 | 0 | 0 | 0 | 0 | 0 | 0 / 92 |
| BEC-poisoned | 4,181 | 0 | 0 | 0 | 0 | 0 | 0 / 89 |

Method (from `reports/leakage_audit.md` and `audit_leakage_local.py`): exact = MD5 of
normalised text (subject+body); body-only = same hash on the body alone; near-dup-hash =
the repo's first-200-char rule; MinHash = word 5-shingles, 64 permutations, seed 42,
per-OOD-text maximum estimated Jaccard vs any training text; URLs = OOD phishing URLs vs
training phishing URLs (986 unique locally; 979 in the Kaggle runs).

Notes on the results:
- The single PhishFuzzer body-only overlap is Manual row No. 37 (phishing, 2025); its
  body exactly matches a training body while its subject differs. It was kept in the
  eval (1 of the 205 binary rows) and flagged — removing it cannot move any metric
  materially.
- The Frontiers-human overlaps (1 exact, 1 near-dup, 6 MinHash ≥0.9, 3 shared URLs) are
  the expected legacy-corpus rows (TREC-07 / CEAS-08 / Nazario / Enron) that also fed
  the training corpora. That slice is a comparison slice, not a modern claim.
- The local run used the non-deduplicated frame (18,634 texts) via a pandas fallback
  while the Kaggle runs used the deduplicated 17,513-row frame; counts are set
  intersections, so duplicates do not change them (the one-hash difference in
  unique-hash totals, 17,486 local vs 17,487 in the provenance hunt, comes from the
  16 null rows).
- The same audit also found 85/3,300 PhishFuzzer full-seed rows overlap training exactly
  (body-only) — outside the Manual-300 eval subset, recorded in
  `DATASET_PROVENANCE.md` §4.

**Correction applied:** `DATASET_PROVENANCE.md` §5 item 5 and §8 list, and
`EXPERIMENT_INVENTORY.md` O-7 row and §8 list, were corrected to record that the JSONs
exist and the table spot-checks exactly (see `CORRECTION_LOG.md` §6).
`RESEARCH_AUDIT.md` was **not** edited (task constraint) — the coordinator should carry
this correction into synthesis, since the audit's §11 "UNVERIFIED — leakage-audit table
(JSONs absent)" line is now superseded for the OOD table. This correction does not touch
the §2 verdict: the 288/3,727 paper-protocol figure remains UNVERIFIED.

---

## 6. Where the 288/3,727 figure appears downstream (needs correction, owner approval)

Do not edit these files in this phase. Both present the figure as an established,
measured finding and both need regeneration from the corrected living docs with the
owner's approval. Full inventory is in `CORRECTION_LOG.md` §7; summary:

### 6.1 IEEE report — `~/workspace/your_files/Phishing_XAI_IEEE_Report.docx` / `.pdf` (13 pp.)

- Abstract: "the paper's protocol leaks 288 of 3,727 test emails (7.7%) through canonical
  duplicates."
- §II and Fig. 1: "3,727 test emails, 288 (7.7%) are canonical duplicates of training
  emails" (Fig. 1 caption repeats it).
- §VII / conclusion: "reported 98.45% under the same protocol, and found 7.7% [leakage]"
  and "a leakage audit that finds 7.7% canonical [duplicates]".
- The same report also carries the wrong SVC/LR 4-dp values (F1 0.9856, ROC-AUC 0.9993,
  LR P 0.9702 / F1 0.9767, R 0.9892/0.9834) — see `CORRECTION_LOG.md` §7.1.

### 6.2 Class presentation — `~/workspace/goals/phishing-xai-research-paper-and-linkedin-post/files/phishing-xai-presentation/phishing-xai-presentation.pptx`

- Slide 6 ("Four gaps in the base paper"): "288 of 3,727 test emails (7.7%) are
  canonical duplicates of training emails: the model is scored on mail it has
  effectively seen."
- Slide 15 (Conclusion): "with 7.7% leakage measured in the original split" — the word
  "measured" is the specific problem: nothing in this repo measured it.
- Slide 11 also carries SVC F1 0.9856 (correct to 0.9854).

---

## 7. Summary of findings

| Item | Verdict |
|---|---|
| 288/3,727 (7.7%) paper-protocol leakage | **UNVERIFIED** — no derivation in the repo; arithmetic correct; do not cite as established; do not replace with an estimate. Evidence needed: Phase 3 replication log, Kaggle results dataset v7, or a fresh recomputation from a rebuilt paper-protocol split (§2.1). |
| Clean-protocol exact-text leakage | Enforced to zero by dedup + post-split assertion; consistent with `results/splits.json`. |
| Clean-protocol near-dup leakage | Zero **only under the first-200-char MD5 definition**, enforced by grouping + assertion; no group counts logged, so unevidenced as a measurement. |
| Template/campaign/source leakage | **Cannot be established** — no similarity check beyond the 200-char hash; no campaign/source IDs or timestamps in the data. |
| OOD-vs-training leakage table | **Verified** — spot-checked exactly against `experiments/modern_phishing_ood/results/leakage_audit_local.json`; the audit's "JSONs absent" wording was wrong for that path (corrected in the audit docs). |
| Downstream | IEEE report and presentation PPTX both present 288/3,727 as a measured finding — listed for regeneration with owner approval (§6). |
