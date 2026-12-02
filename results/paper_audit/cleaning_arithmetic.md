# Dataset Cleaning Arithmetic — the 3-Row Discrepancy (Task 3)

**Date:** 2 December 2026
**Repo:** `phishing_xai_impl`, HEAD `6a23709`
**Question:** raw 18,650; null 16; conflicting-label 533; exact duplicates 585;
retained 17,513. But 18,650 − 16 − 533 − 585 = 17,516, not 17,513. Where do the
other 3 rows go?

## 0. Verdict in one line

**Resolved — no rows are missing and nothing was invented.** The 3 rows are the
"empty after cleaning" step in `load_data` (`src/phishing_xai/data.py:143-146`):
rows whose text becomes empty once HTML is stripped and whitespace collapsed.
That step sits between the null drop and the dedup, it is not listed in
`results/RESULTS.md` §1 or in `results/splits.json`, and it is not a separate
manifest field — which is exactly why the published four numbers do not add up.
The full sequential chain is 18,650 − 16 − **3** − 533 − 585 = 17,513.

---

## 1. The sequential counts (in execution order)

| Step | Operation | Code location | Rows in | Rows removed | Rows out |
|---|---|---|---|---|---|
| 0 | Raw rows loaded from `data/Phishing_Email.csv` | `make_splits.py:47`, `load_data` (`data.py:108-122`) | — | — | 18,650 |
| 1 | Drop rows with null `Email Text` or `Email Type` | `data.py:124-126` (`dropna`) | 18,650 | **16** | 18,634 |
| 2 | Drop rows whose text becomes empty after cleaning | `data.py:142-146` (`clean_text` then length-0 filter) | 18,634 | **3** | 18,631 |
| 3 | Drop ALL rows of texts carrying conflicting labels | `data.py:164-179` via `deduplicate_data`, called from `make_splits.py:59`; counted in `make_splits.py:54-56` | 18,631 | **533** | 18,098 |
| 4 | Drop remaining exact duplicates on `clean_text`, keep first | `data.py:182-187` via `deduplicate_data`; counted in `make_splits.py:60` | 18,098 | **585** | **17,513** |
| 5 | Split (double stratified, seed 42) | `data.py:210-320` via `make_splits.py:63-69` | 17,513 | — | train 11,215 + val 2,803 + test 3,495 = 17,513 |

Arithmetic check: 18,650 − 16 − 3 − 533 − 585 = 17,513. ✓
Split check: 11,215 + 2,803 + 3,495 = 17,513. ✓
Label check after dedup: Safe 10,977 + Phishing 6,536 = 17,513. ✓

### Why the categories cannot overlap (so no double counting)

The steps run in strict sequence on a shrinking frame, and each step's count is
computed on the frame that survived the previous steps:

- **Step 1 vs Step 2:** null rows are dropped by `dropna` before `clean_text` is
  even applied (`data.py:126` precedes `data.py:140`), so a null row can never be
  counted as empty-after-clean.
- **Step 2 vs Steps 3-4:** the empty-after-clean rows are removed inside `load_data`
  (`data.py:146`), before `deduplicate_data` ever sees the frame. They therefore
  cannot appear in the conflicting-label count or the exact-duplicate count.
  (Note also that the conflicting text is the literal string `"empty"`, which is
  non-empty after cleaning — it is a different thing from the 3 empty strings.)
- **Step 3 vs Step 4:** `deduplicate_data` drops conflicting-label rows first, then
  counts exact duplicates only on the surviving frame (`data.py:182`). And
  `make_splits.py:60` derives the exact-duplicate count arithmetically as
  `(cleaned_rows − conflicting_rows) − final_unique_rows`, i.e. on the post-conflict
  frame — so by construction the two counts are disjoint.
- **Why `make_splits.py` hides Step 2:** `make_splits.py:50-51` calls `load_data`
  and records only `cleaned_rows = len(df)` = 18,631. It never records the
  intermediate 18,634 (post-null) or the 3-row difference. The manifest
  (`results/splits.json`) therefore contains `raw_rows` 18,650, `nulls_dropped` 16,
  `conflicting_rows_dropped` 533, `exact_duplicates_dropped` 585 and
  `total_unique_retained` 17,513 — but **no `empty_after_clean` field at all**.
  Anyone adding the four manifest counts gets 17,516 and concludes 3 rows are
  missing. They are not missing; they were dropped by a step the manifest does not
  record.

---

## 2. Evidence

### 2.1 Code (read-only inspection)

- `src/phishing_xai/data.py:108-150` (`load_data`):
  - `:124-126` — `null_count = df[["Email Text", "Email Type"]].isnull().any(axis=1).sum()`,
    then `dropna`. Log line: "Dropping {null_count} rows with null values".
  - `:140` — `df["clean_text"] = df["Email Text"].apply(clean_text)`.
  - `:142-146` — `empty_after_clean = (df["clean_text"].str.len() == 0).sum()`;
    if > 0, drop those rows. Log line: "Dropping {empty_after_clean} rows that
    became empty after text cleaning."
  - `:148` — logs "Loaded and cleaned {len(df)} emails".
- `src/phishing_xai/data.py:152-193` (`deduplicate_data`): conflicting-label drop
  (`:164-179`, all copies) then exact-duplicate drop (`:182-187`, keep first).
- `scripts/make_splits.py:46-60`: `raw_rows` and `null_rows` are computed on the raw
  frame; `load_data` is called; `cleaned_rows = len(df)` (post-null **and**
  post-empty, 18,631); `conflicting_rows` is counted on the cleaned frame;
  `exact_duplicates_dropped = (cleaned_rows − conflicting_rows) − final_unique_rows`.
- `scripts/make_splits.py:77-88`: the manifest records `raw_rows`, `nulls_dropped`,
  `conflicting_rows_dropped`, `conflicting_unique_texts`, `exact_duplicates_dropped`,
  `total_unique_retained` — no empty-after-clean field. This is the root cause of
  the apparent discrepancy in every downstream document that quotes the manifest.

### 2.2 Saved manifest (read-only inspection)

`results/splits.json` top-level fields (index lists excluded):

```json
{
  "raw_rows": 18650,
  "nulls_dropped": 16,
  "conflicting_rows_dropped": 533,
  "conflicting_unique_texts": ["empty"],
  "exact_duplicates_dropped": 585,
  "total_unique_retained": 17513,
  "augmentation_samples_added_to_train": 2863,
  "final_balanced_train_size": 14078,
  "summary": {
    "train_size": 11215, "train_label_dist": {"0": 7039, "1": 4176},
    "val_size": 2803,   "val_label_dist":   {"0": 1765, "1": 1038},
    "test_size": 3495,  "test_label_dist":  {"0": 2173, "1": 1322}
  }
}
```

- The manifest's own numbers are internally consistent for the split
  (11,215 + 2,803 + 3,495 = 17,513; label distributions sum correctly), and the
  index lists are pairwise disjoint (0 shared indices in all three pairs, checked
  read-only from the saved lists).
- The manifest does **not** by itself resolve the 3-row gap: it contains no
  empty-after-clean count and no intermediate row count (18,634 / 18,631). The gap
  is resolved only by combining the manifest with the code (`data.py:142-146`) and
  the re-derivation in §2.3.
- `LEAKAGE_RECONCILIATION.md` §3.2 already stated the same resolution
  ("18,650 raw − 16 nulls − 3 empty-after-clean − 533 conflicting − 585 exact-dup
  = 17,513 retained"); this audit independently re-derives it below rather than
  taking that statement on trust.

### 2.3 Read-only re-derivation (no files written, no experiment re-run)

On 2 Dec 2026 I ran the repo's own `load_data` and `deduplicate_data` in memory
only (read-only import, `PYTHONDONTWRITEBYTECODE=1`, no output files, no Git, no
training) against the saved `data/Phishing_Email.csv`. Output (log lines verbatim):

```
raw rows: 18650
null rows (Email Text/Type): 16
Dropping 16 rows with null values (from 18650 total).
Dropping 3 rows that became empty after text cleaning.
Loaded and cleaned 18631 emails (Safe: 11322, Phishing: 7309).
after load_data (nulls + empty-after-clean dropped): 18631
implied empty-after-clean dropped: 3
empty clean_text remaining: 0
conflicting unique texts: ['empty']
conflicting rows: 533
Conflicting duplicates: identified 1 unique text(s) across 533 total rows ...
Deduplication: removed 585 duplicate emails from remaining pool.
Deduplication summary: removed 1118 rows total (18631 -> 17513).
  Retained unique emails: Safe=10977, Phishing=6536.
after dedup: 17513
exact dups dropped: 585
check 18650-16-3-533-585 = 17513
```

Every number reproduces the manifest exactly: raw 18,650; nulls 16; cleaned
18,631; conflicting 533 (single text `"empty"`); exact dups 585; retained 17,513.
The 3 empty-after-clean rows are therefore confirmed as a real, counted step, not
an inferred plug figure. (What the 3 rows contained — e.g. HTML-only or
whitespace-only bodies — was not recorded; see §3.)

### 2.4 What the 3 rows are, and what is not known about them

- They are rows whose `Email Text` was non-null but reduced to an empty string by
  `clean_text` (`data.py:45-59`: lowercasing, HTML stripping via BeautifulSoup,
  carriage-return replacement, whitespace collapsing). Typical causes: a body
  consisting only of HTML tags, or only whitespace/punctuation that collapses away.
- Their labels, original texts and row positions were **not** recorded anywhere:
  no manifest field, no log file saved in the repo (the "Dropping 3 rows" line
  exists only in a live run's stdout, not in any saved log), and no cleaning log or
  manifest beyond `splits.json` exists. The re-derivation above confirms the count
  (3) but not the identity of the rows. That identity is not needed for the
  arithmetic, but it is a small provenance gap: if anyone wants the 3 rows named,
  they would have to re-run `load_data` and capture the row indices before the
  drop (see §3).

---

## 3. What is resolved, what is still missing, what would resolve it

**Resolved:** the 3-row discrepancy. It is the empty-after-clean step, confirmed
by code, by the manifest's internal consistency, and by an independent read-only
re-derivation that reproduces every count exactly. No rows need to be invented, no
dataset needs to be altered, and the retained set of 17,513 is correct as it stands.

**Still missing (minor provenance gap, does not affect the arithmetic):**

1. No saved record of **which** 3 rows were dropped as empty after cleaning (no
   row indices, labels, or original texts in any manifest or log).
2. No saved run log of the canonical `make_splits.py` execution (the "Dropping 3
   rows" log line is emitted by `load_data` but no log file from that run is in
   the repo).
3. `results/splits.json` has no `empty_after_clean` field and no intermediate
   counts, so any reader adding its four drop counts will keep hitting the same
   apparent 3-row gap.

**What would resolve the remaining gap (no dataset change needed):**

- Add `"empty_after_clean_dropped": 3` (and ideally `"rows_after_null_drop": 18634`
  and `"rows_after_cleaning": 18631`) to the manifest the next time splits are
  regenerated — or, without regenerating anything, record the three numbers in
  `results/RESULTS.md` §1 alongside the existing counts (see §4). That is a
  documentation fix, not a data fix.
- Optionally, a one-off read-only script that loads the CSV, applies `clean_text`,
  and prints the indices/labels/raw texts of the 3 empty rows would identify them
  for the record. It must write its output to a new file under
  `results/paper_audit/` (or a cleaning log), never modify the dataset or the
  manifest in place.

**Do NOT do:** do not invent 3 additional removed rows, do not alter the retained
dataset to force agreement, do not change any manifest count. The retained
17,513 and the split sizes are correct and verified.

---

## 4. Corrected wording

### 4.1 results/RESULTS.md §1 (lines 11-16) — the list that does not add up

Original:

```
- **Raw Rows Loaded**: 18650
- **Null Rows Dropped**: 16
- **Conflicting-Label Rows Dropped**: 533 (all copies removed; texts: `['empty']`)
- **Exact Duplicate Rows Dropped**: 585
- **Total Unique Cleaned Emails Retained**: 17513
```

Corrected:

```
- **Raw Rows Loaded**: 18650
- **Null Rows Dropped**: 16
- **Rows Dropped as Empty After Text Cleaning**: 3 (non-null rows whose text became empty once HTML was stripped and whitespace collapsed; `src/phishing_xai/data.py:142-146`)
- **Conflicting-Label Rows Dropped**: 533 (all copies removed; texts: `['empty']`)
- **Exact Duplicate Rows Dropped**: 585
- **Total Unique Cleaned Emails Retained**: 17513
```

i.e. 18,650 − 16 − 3 − 533 − 585 = 17,513. A footnote should add that the three
empty-after-clean rows are not recorded in `results/splits.json` (which has no
field for them), and that the step order is nulls → empty-after-clean →
conflicting-label → exact-duplicate, each counted on the frame surviving the
previous step, so no row is counted twice.

### 4.2 Paper — Abstract, §II/§IV dataset description

The Abstract (build_report.py:273) states only "On 17,513 cleaned emails (train
11,215, validation 2,803, test 3,495)" — correct, no change needed.

§IV.C (build_report.py:351) must be corrected; the full corrected paragraph,
including the leakage wording (see `leakage_wording.md` P-4), is:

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

Table II (build_report.py:353) should gain a cleaning-counts row or footnote
recording the 3 empty-after-clean rows, so the table itself reconciles.

### 4.3 README.md

README.md:12 quotes only the retained/split counts (17,513; 11,215 / 2,803 /
3,495) — correct, no change needed. No cleaning-count list appears in README.md,
so the 3-row gap does not surface there. If a cleaning list is ever added to the
README, it must include the 3 empty-after-clean rows in the order above.

### 4.4 Other places quoting the cleaning counts (for the parent to carry)

- `docs/PROJECT_LOG.md:32` quotes "585 exact duplicate rows and 533 conflicting
  rows" without the null or empty counts — incomplete but not arithmetically
  wrong as stated; add the 16 nulls and 3 empty-after-clean rows if that line is
  ever revised.
- `DATASET_PROVENANCE.md` should be checked by the parent for the same four-number
  list; any occurrence needs the 3-row insertion in the same order.

---

## 5. Method and limits

- No existing file was modified, overwritten or deleted. No model was trained, no
  Git operation was run, no experiment script was re-run.
- The only computation was read-only: inspection of `data.py`, `make_splits.py`
  and `splits.json`, plus one in-memory-only run of the repo's own `load_data` /
  `deduplicate_data` against the saved CSV (`PYTHONDONTWRITEBYTECODE=1`, no output
  files written, no manifest touched). That run is a re-derivation from saved
  evidence, not a re-run of an experiment script.
- The retained dataset (17,513 rows) and all split sizes are confirmed correct;
  nothing in this audit calls for any change to the data, the manifest counts, or
  any result computed from the splits.
