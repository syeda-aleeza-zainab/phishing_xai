# RECONCILIATION_PREVIEW.md — Phase 0 final reconciliation (PREVIEW ONLY)

**Status: NOT APPROVED, NOT MERGED, NOT PUSHED.** This file previews the merge that
reconciles the local `feature/multimodal-baselines` work (HEAD `6a23709`) into GitHub
`main` (`8925a58`). Nothing in this preview has been committed, merged, or pushed in the
real repo. The owner reviews this file first; the merge runs only on her explicit
go-ahead, using the exact commands in §4.

**Prepared:** 2 December 2026, by Worker E (final validation).
**Repo:** `/home/hatch/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`.
**GitHub:** `syeda-aleeza-zainab/phishing_xai`.

## 1. Starting points (all verified 2 Dec 2026)

| Ref | SHA (full) | Note |
|---|---|---|
| Local HEAD (`feature/multimodal-baselines`) | `6a237096b72d9a3f92f421328f2f7b88be35e543` | "Add DistilBERT full run + OOD completeness (Tasks 2–4)" |
| Remote `main` tip | `8925a58e8e4d5e19884e0f481dafe1716b281f96` | Remote HEAD; PR #3 merge (21 Nov 2026) |
| Remote `feature/multimodal-baselines` tip | `698eb120b6ebdce13f57534261b682b2f4482314` | "Add DistilBERT binary outputs (plots/predictions)" |
| Merge base (local HEAD vs remote main) | `5d86e95d0484e528f357aa89239a66c4a913449e` | Base tree: 61 files only |

Two facts that change how the commands below must be run:

- **The local `main` branch is stale and must not be used as the merge target.**
  It sits at `1ab597e` ("Sections A–H + precision-first"), reported as ahead 1 / behind 26
  against `origin/main`. The merge target is `origin/main` at `8925a58`, never the local
  `main` branch as it stands. §4 backs the stale local branch up first and recreates it
  at `origin/main`. The stale commit `1ab597e` is an ancestor of the feature branch, so
  recreating local `main` loses no commit.
- **The remote feature tip `698eb12` is already an ancestor of remote main `8925a58`**
  (merge base of the two is `698eb12` itself, via the 21 Nov PR #3 merge). The new merge
  therefore brings in only what local HEAD `6a23709` adds on top of `698eb12` plus the
  working-tree finalization and the re-tracked files — not the whole feature branch.

## 2. Backup record (verify before any merge step)

**Tarball (verified by listing only; never extracted):**
`/home/hatch/workspace/backups/phishing_xai_phase0_20261202.tar.gz` —
696,742,259 bytes, SHA-256
`266488c46600e42dadea5fc2cd310b992fb974c5a72bdcca9aee2a6c5e676256`,
52,679 entries (re-counted 2 Dec 2026). It contains `.git/hooks`; list only, do not
extract.

**Backup tags (annotated, local only — verified 2 Dec 2026: `git ls-remote --tags origin`
returns nothing, so none of them has been pushed):**

| Tag | Points at (commit) |
|---|---|
| `backup/phase0-20261202-local-6a23709` | `6a237096b72d9a3f92f421328f2f7b88be35e543` |
| `backup/phase0-20261202-main-8925a58` | `8925a58e8e4d5e19884e0f481dafe1716b281f96` |
| `backup/phase0-20261202-feature-698eb12` | `698eb120b6ebdce13f57534261b682b2f4482314` |

## 3. Working-tree status and the commit prerequisite

`git status` on 2 Dec 2026, before and after the final validation test run (the run
itself changed nothing — see §9.1):

- **10 modified files, nothing staged:** `README.md`, `decision.md`,
  `docs/MULTIMODAL_NOTE.md`, `docs/PROJECT_LOG.md`, `results/RESULTS.md`,
  `results/distilbert/PLAN.md`, `scripts/run_baselines.py`,
  `scripts/run_distilbert_final.py`, `src/phishing_xai/baselines.py`,
  `tests/test_extract.py`. Diff: +122 / −29 lines.
- **12 untracked files:** `CORRECTION_LOG.md`, `DATASET_PROVENANCE.md`,
  `EXPERIMENT_INVENTORY.md`, `IMPLEMENTATION_PLAN.md`, `LEAKAGE_RECONCILIATION.md`,
  `PHASE0_FINALIZATION.md`, `REPRODUCIBILITY_BASELINE.md`, `RESEARCH_AUDIT.md`,
  `TREE_RECONCILIATION.md`, `results/finalization_pytest.log`,
  `results/reproducibility_baseline_pytest.log`, `tests/test_latency_device.py`.
- This file, `RECONCILIATION_PREVIEW.md`, is a 13th untracked file. It is a preview
  document, not part of the merge: do **not** add it to preview commit A. (Whether it
  should be committed at all is an owner decision; the trial preview did not include it.)

**Prerequisite:** the working tree is NOT clean, so the merge cannot run as-is. The 22
working-tree files above must first be committed on the feature branch (preview commit A
in §4). The secret scan in §7 was run against exactly this file set; if the working tree
changes before the merge, re-run the scan.

## 4. Merge preview — exact commands (run only after owner approval)

Work in `/home/hatch/workspace/phishing_xai_impl`. Do not push until the verification
step at the end of this section passes and the owner gives a separate go-ahead for the
push. The trial run of these commands in the throwaway clone `/tmp/phase0_trial_merge`
produced preview commits A `a48e002`, B `bf09bb3`, and merge `9f493cc`; the commands
below reproduce that trial, with the one correction in §4.3 (commit B re-tracks 21
files, not 22 — the primary dataset is held).

### 4.1 Step 0 — verify the starting state

```bash
git status --short          # must show exactly the 10 modified + 12 untracked files of §3
git rev-parse HEAD           # must print 6a237096b72d9a3f92f421328f2f7b88be35e543
git fetch origin
git rev-parse origin/main    # must print 8925a58e8e4d5e19884e0f481dafe1716b281f96
git rev-parse origin/feature/multimodal-baselines  # must print 698eb120b6ebdce13f57534261b682b2f4482314
```

### 4.2 Step 1 — preview commit A: the working-tree finalization

```bash
git checkout feature/multimodal-baselines
git add README.md decision.md docs/MULTIMODAL_NOTE.md docs/PROJECT_LOG.md \
  results/RESULTS.md results/distilbert/PLAN.md scripts/run_baselines.py \
  scripts/run_distilbert_final.py src/phishing_xai/baselines.py tests/test_extract.py \
  CORRECTION_LOG.md DATASET_PROVENANCE.md EXPERIMENT_INVENTORY.md \
  IMPLEMENTATION_PLAN.md LEAKAGE_RECONCILIATION.md PHASE0_FINALIZATION.md \
  REPRODUCIBILITY_BASELINE.md RESEARCH_AUDIT.md TREE_RECONCILIATION.md \
  results/finalization_pytest.log results/reproducibility_baseline_pytest.log \
  tests/test_latency_device.py
git status --short           # must show 22 staged, nothing else
git commit -m "Phase 0 finalization: apply audited corrections + latency fix + test isolation"
```

Trial result: 22 files changed, +3,913 / −29; tree 436 files.

### 4.3 Step 2 — preview commit B: re-track (21 files, NOT 22)

First narrow `.gitignore` so the re-tracked paths are no longer ignored (the rejected
datasets stay ignored). Append these negations to `.gitignore` and commit the change
with commit B — do not delete the existing ignore lines:

```gitignore
# Phase 0 re-tracking (2026-12-02): re-track the audited Frontiers code/results
# and the PhishNChips input data; the rejected OOD datasets stay ignored.
!experiments/modern_phishing_ood/datasets/phishnchips_core_emails.csv
!experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/
!experiments/modern_phishing_ood/datasets/zenodo_frontiers/results/
```

Then:

```bash
git add experiments/modern_phishing_ood/datasets/phishnchips_core_emails.csv \
  experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/ \
  experiments/modern_phishing_ood/datasets/zenodo_frontiers/results/ \
  .gitignore
git commit -m "Re-track 21 files per approved re-tracking policy (11 zenodo_frontiers code + 9 Frontiers result tables + PhishNChips input data; local config.py version kept)"
```

**Correction to the trial preview:** the trial commit B (`bf09bb3`) re-tracked **22**
files, including `data/Phishing_Email.csv`. That file is on HOLD (licence unknown —
see §7), so the approved run must **not** re-track it on the feature branch. The file
still survives the merge either way: it was added on `main` after the merge base and the
feature side does not touch it, so the merge keeps main's copy (blob
`34b6bc45ea7672e6af317c8c56f73f660360b9f4`). The approved merged tree therefore has
**462 files**, not the trial's 463; the one-file difference is exactly that CSV, which
remains tracked on `main` under the hold. (Trial commit B: 22 files, +178,967 lines,
tree 458 files.)

### 4.4 Step 3 — move to main at the verified tip and merge

```bash
git branch backup/local-main-1ab597e main        # preserve the stale local main branch
git checkout -B main origin/main
git rev-parse HEAD   # must print 8925a58e8e4d5e19884e0f481dafe1716b281f96
git merge --no-ff feature/multimodal-baselines
```

**Expect 10 conflicts, not 0.** An earlier record said this merge had 0 conflicts; that
is wrong. The trial merge and an independent re-run by Worker E on 2 Dec 2026 both
produce the same 10 conflicts. Resolve every one with the feature (`--theirs`) version:

```bash
# 5 content conflicts
git checkout --theirs -- README.md decision.md docs/MULTIMODAL_NOTE.md docs/PROJECT_LOG.md results/RESULTS.md
# 5 add/add conflicts
git checkout --theirs -- results/distilbert/PLAN.md scripts/run_baselines.py \
  scripts/run_distilbert_final.py src/phishing_xai/baselines.py \
  experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/config.py
git add -A
git commit -m "Merge feature/multimodal-baselines into main: Phase 0 reconciliation"
```

**Why `--theirs` is correct here — verified line by line, 2 Dec 2026.** The feature side
is main's content plus the audited corrections, and the main side of each conflicted file
carries only the older, superseded wording. The diff between the feature side and main
across the 5 content-conflict files is exactly 20 insertions / 20 deletions, and every
one of those 20 main-side lines is a value or claim the audit corrected:

- `README.md` / `results/RESULTS.md` / `decision.md`: main has TF-IDF+SVC F1 0.9856,
  R 0.9892, ROC-AUC 0.9993 and TF-IDF+LR P 0.9702, R 0.9834, F1 0.9767, accuracy
  0.9890 / 0.9823; the feature side has the recomputed means (SVC F1 0.9854, R 0.9889,
  ROC-AUC 0.9992, accuracy 0.9889; LR P 0.9701, R 0.9831, F1 0.9766, accuracy 0.9822).
  Recomputed from `results/baselines/baseline_results.json` in §9.3.
- `README.md`: main states the local pytest count as the unverified 309/7; the feature
  side states the logged baseline 326/333 (and the leakage sentence marking 288/3,727
  UNVERIFIED, which main lacks entirely).
- `docs/MULTIMODAL_NOTE.md` / `docs/PROJECT_LOG.md`: the feature side adds the
  batch-8 provenance qualification and the near-duplicate "0% leakage" definition
  qualification; main lacks them.
- The 5 add/add files do not exist in the merge base, so `--theirs` keeps the feature
  side's audited version (including the fixed `config.py` with the empty
  `os.getenv` default and the latency fix in `run_baselines.py`,
  `run_distilbert_final.py`, `baselines.py`).

No correct main-side content is lost by this resolution: the large main-side additions
since the base (OOD/Kaggle/DistilBERT results, 960 insertions across the 5 files) are
already present on the feature side, because they come from the same source commits.
Verified by checking the merged tree against the feature side: the 10 conflict files in
the trial merge commit are byte-identical to the feature side's versions.

### 4.5 Step 4 — verify, then push only on a separate go-ahead

```bash
git ls-files | wc -l          # must print 462 (463 only if the CSV hold is lifted, §4.3)
git status --short            # must be empty
git log --oneline -3          # merge commit on top, parents 8925a58 + feature tip
git diff --name-status 8925a58 HEAD | awk '{print $1}' | sort | uniq -c
                              # must print 146 A, 12 M (see §5)
.venv/bin/python -m pytest tests/ -q   # expect 334 passed / 7 failed / 2 skipped (see §9.1)
git push origin feature/multimodal-baselines   # publishes commits A and B
git push origin main                            # publishes the merge — OWNER GO-AHEAD ONLY
```

### 4.6 Rollback

**Before the push (merge in progress):** `git merge --abort` — returns to `8925a58`
with the working tree as it was.

**After the merge commit, before the push:**

```bash
git checkout main
git reset --hard 8925a58e8e4d5e19884e0f481dafe1716b281f96
git checkout feature/multimodal-baselines
git reset --mixed 6a237096b72d9a3f92f421328f2f7b88be35e543
```

`--mixed` on the feature branch keeps commits A and B's files on disk as uncommitted
changes, so nothing is lost. Do not use `--hard` on the feature branch for rollback —
it would discard the working-tree finalization.

**After the push:** do not reset or force-push a pushed branch. Revert the merge with a
new commit instead:

```bash
git revert -m 1 <merge-SHA>
git push origin main
```

The backup tags in §2 and the tarball are the fallback if anything worse happens; the
tarball is a listing-verified backup, not an extraction-tested restore, so the revert
above is the first line of defence, not the tarball.

## 5. File-level changes (old main `8925a58` → merged tree)

Verified in the trial merge (commit `9f493cc`):

| Change | Count |
|---|---|
| Files added | 146 |
| Files modified | 12 |
| Files deleted | 0 |
| Lines | +202,993 / −32 (the 32 deletions are lines inside modified files, removed by the conflict resolutions) |
| Resulting tree | 463 files in the trial; **462 in the approved run** (§4.3 — the held CSV is the one-file difference) |

**Added (146):** 121 `data/multimodal_eval/` files (120 synthetic `.eml` + `labels.csv`);
9 OOD plots under `experiments/modern_phishing_ood/plots/`; 4 result plots
(`results/multimodal_eval/` ×2, `results/system_complexity_plots/` ×2); 9 Phase 0 audit
docs (`CORRECTION_LOG.md`, `DATASET_PROVENANCE.md`, `EXPERIMENT_INVENTORY.md`,
`IMPLEMENTATION_PLAN.md`, `LEAKAGE_RECONCILIATION.md`, `PHASE0_FINALIZATION.md`,
`REPRODUCIBILITY_BASELINE.md`, `RESEARCH_AUDIT.md`, `TREE_RECONCILIATION.md`); 2 pytest
logs (`results/finalization_pytest.log`, `results/reproducibility_baseline_pytest.log`);
1 new test file (`tests/test_latency_device.py`).

**Modified (12):** the 10 working-tree files of §3, plus `config.py` (local clean version
kept over main's version) and `samples/multimodal/sample1_body.png` (local re-render
kept; 4.2% pixel difference, same text — see `PHASE0_FINALIZATION.md` §4.1).

## 6. Loss analysis — all 27 remote-only files

"Remote-only" here means: files present on remote `main` (`8925a58`) but absent from
local HEAD (`6a23709`). There are **27**, not 26. The "26" in `PHASE0_FINALIZATION.md`
§3.2 counts only the re-tracking set below; the 27th file is the IEEE PDF, which that
section treats separately. The distinction is scope, not an error — but this preview
uses 27 throughout so the arithmetic closes.

| Group | Files | Fate in the merge |
|---|---|---|
| IEEE report PDF | 1 — `Phishing_XAI_IEEE_Report.pdf` | Kept, unchanged, blob `d233a9fa13710100c4bdb98980b6e1f63cc6cca1`. **This is the OLD, uncorrected PDF.** The regenerated report (§8) lives outside the repo; replacing the PDF on main is a separate commit and a separate owner decision. |
| Re-tracked in commit B | 21 approved (11 Frontiers code + 9 Frontiers result tables + PhishNChips input) | Added from the feature side. |
| Held (licence unknown) | 1 — `data/Phishing_Email.csv` | Kept from main's side, byte-identical blob `34b6bc45ea7672e6af317c8c56f73f660360b9f4`. Not re-tracked on the feature side (§4.3). |
| Rejected datasets | 4 — `human_llm_kaggle/human-generated/phishing.csv`, `human_llm_kaggle/llm-generated/legit.csv`, `human_llm_kaggle/llm-generated/phishing.csv`, `rsb-1000.jsonl` | **Survive the merge.** They were added on main after the merge base and the feature side does not touch them, so the merge keeps them. Deleting them from GitHub is a separate owner decision — the merge does not delete them. |

Verified: all 27 files are present in the trial merged tree (`9f493cc`); the diff from
the feature side after commit B (`bf09bb3`) to the merged tree is exactly 5 files —
the IEEE PDF plus the 4 rejected datasets. (An earlier phrasing, "merged tree vs feature
tip differs by exactly 5 files", is only true against the feature side *after* commit B,
not against the remote feature tip `698eb12`, whose tree has 316 files against the
merged 463. This preview states the comparison explicitly to avoid that confusion.)

**No file is deleted by the merge. No correct main-side content is lost** (§4.4).

## 7. Secret scan and licence results

**Secret scan — confirmation (Worker B's verdict stands).** The working tree on
2 Dec 2026 is exactly the file set Worker B scanned: 10 modified + 12 untracked, same
files, nothing staged. No full re-scan was needed and none was run. All scanned sets
were secret-clean: the 11 source/config files, the 2 datasets, the 9 result tables, and
the pending commit content. Two adjacent findings, both verified by Worker E:

- `decision.md`'s stale flag about the leaked key is already fixed in the working copy
  (the key is read via `os.getenv`).
- No `AKIA` literal occurs anywhere under `data/` in the current tree; the `.eml`
  base64 "AKIA" hits Worker B noted are scanner false positives on encoded content,
  not credentials. Nothing to act on.
- The leaked Azure key persists **only in history** at commit `8a78ed9`. No history
  rewrite is permitted (owner decision, already declined), so it stays in history; the
  owner revokes/rotates the key herself.

**`config.py` — correction to the record (new evidence, 2 Dec 2026).** The working copy
(`experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/config.py`, blob
`94591e4d`) is clean: its `os.getenv("AZURE_API_KEY", ...)` default is the empty string
`""`, verified by reading only the length/emptiness of the default, never its value.
The remote blob on main (`a8edc773`) is **not** byte-identical: its `os.getenv` default
is a 56-character placeholder string (repr length 58 including quotes), and it also
carries a hardcoded Windows `PROJECT_ROOT` path (`C:\Users\RommGT\...`). That default
is a placeholder literal, not a credential — but it **is** a hardcoded literal.
`PHASE0_FINALIZATION.md` §3.2 says the file contains "no hardcoded `api_key = "..."`
literal, in both the remote blob and the local working copy". That wording is imprecise
for the remote blob and is corrected in `CORRECTION_LOG.md` §8 (this file's companion
correction record). The merged tree keeps the local clean version (blob `94591e4d`).

**Licences, per file (Worker B's findings, re-verified for the vendored files):**

| Group | Licence | Decision |
|---|---|---|
| Frontiers code, 11 files (`zenodo_frontiers/code/`) | MIT | **Re-track.** Vendored `LICENSE` file exists at `experiments/modern_phishing_ood/datasets/zenodo_frontiers/LICENSE` and is already tracked; also `experiments/modern_phishing_ood/datasets/LICENSES.md`. |
| Frontiers result tables, 9 files (`zenodo_frontiers/results/`) | CC BY 4.0 | **Re-track** (same vendored `LICENSE` file). |
| PhishNChips input, 1 file (`phishnchips_core_emails.csv`) | MIT, with an attribution caveat (Hugging Face dataset card) | **Re-track with caveat.** `SOURCE_LICENSES.md` is **not** vendored in the repo; ideally vendor it (or record the attribution in `DATASET_PROVENANCE.md`) in the same commit B. |
| Primary Kaggle set, 1 file (`data/Phishing_Email.csv`) | **UNKNOWN** — no licence field on the Kaggle page; Hugging Face mirrors claim LGPL-3.0, but that is the mirrors' claim, not the dataset's | **HOLD — do not re-track on the feature side.** It is already tracked on main, so excluding it from commit B does not remove it from GitHub; removing it from GitHub would be a separate owner decision either way. |
| Synthetic multimodal set, 120 `.eml` + `labels.csv` | Synthetic, generated in-repo | No licence issue. Already in the working tree; added by commit A. |
| Rejected datasets, 4 files | — | Excluded from re-tracking; they survive the merge via main (§6). |

**`.gitignore` change required:** the re-tracked paths are currently ignored
(`.gitignore:70` `data/*.csv`; `:77` `human_llm_kaggle/`; `:78`
`phishnchips_core_emails.csv`; `:80` `rsb-1000.jsonl`; `:83` `zenodo_frontiers/code/`;
`:85` `zenodo_frontiers/results/`). The negations in §4.3 un-ignore only the three
re-tracked paths; lines 70, 77, and 80 stay in force for the held/rejected files.

## 8. Regenerated IEEE report and PPTX — summary

**IEEE report** (Worker C; backups in
`/home/hatch/workspace/phishing_xai_ieee/backup/` — DOCX, PDF, `build_report.py`,
`fig0/fig1/fig2`, MD5s match the pre-correction originals). Regenerated files at
`/home/hatch/workspace/your_files/Phishing_XAI_IEEE_Report.docx` / `.pdf` (symlinks
into the submission-package goal files), 13 pp., Letter.

Corrections applied (verified by Worker E in §9.3): leakage marked UNVERIFIED in 6
places (7 "UNVERIFIED" occurrences in the PDF/DOCX text); Fig. 1 replaced with the
clean-split figure (Train 11,215 / Val 2,803 / Test 3,495 of 17,513); SVC R 0.9889 /
F1 0.9854 / ROC-AUC 0.9992 and LR P 0.9701 / R 0.9831 / F1 0.9766 (recomputed from the
per-seed entries); test count "334 of 343 tests (334 passed, 7 failed, 2 skipped) in
239.49 s" with the environment disclosure; multimodal described as synthetic /
exploratory in 4 more places; §V.E latency disclosure stating the two mislabelled
figures (DistilBERT "CPU" ~9.5 ms, BiLSTM 8.31 ms) were second GPU measurements, not
CPU measurements, with no replacement figures claimed. Old values (0.9856, 0.9702,
"322 of 329", "326 of 333") occur 0 times in the DOCX and the PDF. Headings: H1 ×11,
H2 ×24; 10 tables.

**⚠ TEST-COUNT DISCREPANCY — flagged prominently, as instructed.** The owner's
"326/333, 7 failed, 2 skipped" does not add up: 326 + 7 + 2 = 335, not 333. The
verified final count is **334 passed / 7 failed / 2 skipped, 343 collected, in
239.49 s** (finalization log `results/finalization_pytest.log`), re-verified by Worker E's
own run on 2 Dec 2026: **334 passed / 7 failed / 2 skipped, 343 collected, in
321.03 s** (same 7 failures; duration differs between runs, the counts do not).
The regenerated report correctly states 334/343. **But `README.md:16` and
`results/RESULTS.md:195` in the working tree still state the baseline 326/333** —
"334" appears nowhere in either file — so the merged tree will carry the stale
326/333 while the report says 334/343. This is an open inconsistency, not fixed in this
preview (README/RESULTS edits were outside Worker E's file boundary). Required
follow-up, exact replacement: in `README.md:16` and `results/RESULTS.md:195`, replace
the "326 passed / 7 failed (333 collected), 0 skipped, 288.21 s" baseline citation with
the final run "334 passed / 7 failed / 2 skipped (343 collected), 239.49 s", citing
`results/finalization_pytest.log`, and keep the 326/333 baseline as the earlier logged
run (it is a real run, just not the latest). The owner should approve that two-line
edit before or immediately after the merge so the merged docs agree with the report.

**PPTX** (Worker D; backup at
`/home/hatch/workspace/goals/phishing-xai-research-paper-and-linkedin-post/files/phishing-xai-presentation/backup/phishing-xai-presentation_2026-12-02_pre-correction.pptx`,
SHA-256 matches the original). 11 edits via python-pptx, verified by Worker E: slide 6
leakage UNVERIFIED (body + notes), slide 7 "audit the reported leakage claim", slide 8
RQ4 "synthetic exploratory set", slide 10 "synthetic set", slide 11 SVC F1 0.9856 →
0.9854 (verified: 3-seed mean 0.9854268), slide 15 leakage UNVERIFIED (body + notes).
16 slides; no em/en-dashes; fonts unchanged; smallest body text 13.5 pt; speaker notes
still 475 s total; changes only on slides 6, 10, 11, 15 (slide 7/8 wording is in the
listed edits; no other slide changed). The deck states **no test count anywhere** —
nothing was changed there; whether to add a test-count line is a separate owner
decision.

**Latency sweep (Worker D, confirmed by Worker E):** zero changes were needed in
`README.md` / `results/RESULTS.md`. The DistilBERT "CPU" ~9.5 ms figure appears there
only already qualified as mislabelled, with the true CPU 118.62 ms beside it; the
BiLSTM 8.31 ms figure does not occur in either file.

**What the merge does NOT deliver:** the regenerated report and the corrected PPTX are
both outside the repo (the DOCX and `build_report.py` are not tracked anywhere; the PDF
in the repo is main's old blob `d233a9fa`). The merge delivers the old PDF unchanged.
Replacing the PDF on main with the regenerated one (blob `a50dabff...`, differs from
main's) and deciding the PPTX's home are post-merge owner decisions (§10).

## 9. Validation results (Worker E, 2 Dec 2026)

### 9.1 Final test run

- **Command:** `cd ~/workspace/phishing_xai_impl && .venv/bin/python -m pytest tests/ -q`
- **Environment:** Python 3.12.3, pytest 9.2.0, torch 2.15.0+cpu, transformers 5.23.0,
  CUDA **not** available (CPU-only run).
- **Result: 334 passed, 7 failed, 2 skipped, 5 warnings, 343 collected, in 321.03 s.**
  The 7 failures are identical to the finalization log's 7, all environment mismatches,
  not code failures: `tests/test_sanity.py::test_environment_sanity` (asserts Python
  3.10; the venv runs 3.12.3), `tests/test_explain_and_resumability.py::test_captum_vs_transformers_interpret_tiny_model`
  (`transformers_interpret` not installed locally), and 5 `tests/test_extract.py`
  OCR/QR tests (`test_sample1_image_only_ocr_and_boxes`,
  `test_sample2_text_and_inline_button_ocr`, `test_sample3_qr_code_decode`,
  `test_sample5_scanned_pdf_ocr_fallback`, `test_draw_lita_boxes_on_sample1_image`)
  because tesseract-ocr and libzbar are not installed in this VM.
- **Samples unchanged:** `git status` after the run shows exactly the §3 file set
  (10 modified + 12 untracked, nothing staged); `git diff -- samples/ data/` is empty.
  The test run did not modify any tracked file.

### 9.2 Secret-scan confirmation

Working tree on 2 Dec 2026 is exactly the content Worker B scanned (same 10 modified +
12 untracked files, same names, nothing staged). Worker B's secret-clean verdict stands
for the pending commit content. No full re-scan was run because the tree did not change
since B's scan. See §7 for the `config.py` and `AKIA` notes.

### 9.3 Value verification (claim-verification skill applied)

Headline numbers in the regenerated IEEE report (DOCX + PDF) and the PPTX were checked
against the experiment outputs, recomputed rather than copied:

| Claim | Source | Verified value | Report/PPTX states | Result |
|---|---|---|---|---|
| TF-IDF+SVC F1 (3-seed mean) | `results/baselines/baseline_results.json`, `tfidf_svm.per_seed` (0.9845341, 0.9860535, 0.9856928) | **0.9854268 → 0.9854** | 0.9854 | ✓ |
| TF-IDF+SVC R / ROC-AUC | same | R 0.9889057 → **0.9889**; ROC-AUC 0.9992439 → **0.9992** | 0.9889 / 0.9992 | ✓ |
| TF-IDF+LR P (3-seed mean) | `tfidf_lr.per_seed` (0.9701937, 0.9694940, 0.9707427) | **0.9701435 → 0.9701** | 0.9701 | ✓ |
| TF-IDF+LR R / F1 | same | R 0.9831064 → **0.9831**; F1 0.9765788 → **0.9766** | 0.9831 / 0.9766 | ✓ |
| Test count | `results/finalization_pytest.log` ("7 failed, 334 passed, 2 skipped … in 239.49s") + Worker E's own run (§9.1) | **334 / 7 / 2 / 343** | Report: 334/343; PPTX: no line | ✓ (report) |
| DistilBERT CPU latency | `results/distilbert/latency/latency_explain_time.json` (`distilbert_cpu` median 118.615179) | **118.62 ms** | Report Table X + §V.E; PPTX slide 14 | ✓ |
| RoBERTa latency | `results/rerun_latency/latency_explain_time.json` (GPU median 15.4957, CPU 242.4985) | GPU **15.50**, CPU **242.50 ms** | Report Table X | ✓ |
| BiLSTM latency | same file (GPU 8.3735, CPU 19.8976) | GPU **8.37**, CPU **19.90 ms** | Report Table X | ✓ |
| TF-IDF+LR / SVC CPU, CNN CPU/GPU | `results/robustness_rerun/baseline_results.json`, seed-42 refit (LR 1.0893, SVC 8.4692, CNN CPU 1.6478 / GPU 1.3330) | **1.09 / 8.47 / 1.65 / 1.33 ms** | Report Table X; RESULTS.md §10 | ✓ values; ⚠ provenance flag below |
| Mislabelled figures | Report §V.E; RESULTS.md §10 | DistilBERT "CPU" ~9.5 ms and BiLSTM 8.31 ms are second GPU measurements | Presented as **invalid**, never as valid | ✓ |

**CNN latency provenance flag (open).** The CNN values (CPU 1.65 / GPU 1.33 ms) match
the seed-42 refit JSON exactly, and the JSON carries both `latency_cpu_ms` and
`latency_gpu_ms` for CNN, which is consistent with a proper device switch. But the
device switch for that timing could not be directly evidenced from repo files: the
timing came from the robustness-rerun Kaggle kernel, whose invocation is not logged
in-repo (the in-repo `measure_latency` in `src/phishing_xai/baselines.py` does switch
device properly, but that does not prove the kernel called it that way for CNN). The
values are kept as published in RESULTS.md §10 and the report; if the owner wants
certainty, the CNN timing needs the same device-switch audit that caught the
DistilBERT/BiLSTM mislabelling. Recorded in `CORRECTION_LOG.md` §8.

**BiLSTM CPU — two measurements, both real.** The DistilBERT latency file records a
BiLSTM CPU median of **18.18 ms**; the rerun-latency file records **19.90 ms**. These
are two separate measurements of the same quantity on different runs, not a
contradiction. The report, RESULTS.md, and README.md all use **19.90 ms** (rerun file).
The 18.18 ms figure is not used in any of the three documents. No action needed, but
a reader comparing the JSONs will see both — noted here so it is not mistaken for an
error.

Per the claim-verification skill: no metric was estimated or filled in where it was not
executed; the mislabelled latencies are marked NOT MEASURED as CPU figures and no
replacement CPU figures are claimed; thresholds are stated as fitted on validation only
where thresholds are discussed.

### 9.4 Leakage sweep — 288 / 3,727 / 7.7%

Swept all occurrences of `288/3,727`, `7.7%`, and `leakage` across the repo (`.md`,
`.py`, `.json`, plus the regenerated DOCX/PDF and the PPTX):

- **Living documentation — clean.** Every occurrence of the 288/3,727 figure in a
  living document is marked **UNVERIFIED**: `README.md:138` ("The paper-protocol
  leakage figure of 288/3,727 test emails (7.7%) is **UNVERIFIED in this repo** …"),
  `DATASET_PROVENANCE.md`, `RESEARCH_AUDIT.md`, `IMPLEMENTATION_PLAN.md`,
  `TREE_RECONCILIATION.md`, `LEAKAGE_RECONCILIATION.md`, `PHASE0_FINALIZATION.md`.
  `results/RESULTS.md` does not state the 288/3,727 figure at all (its §2 split section
  claims zero leakage only for the clean, deduplicated protocol, with the
  first-200-char-hash caveat). `decision.md` and `docs/PROJECT_LOG.md` discuss leakage
  only as deduplication/grouping design, not as the 288 figure. The only other "7.7"
  in RESULTS.md is `7.7e-05`, an unrelated threshold value in a table.
- **Regenerated report and PPTX — clean.** All 6 leakage mentions in the report and
  both in the PPTX (slides 6, 15) carry the UNVERIFIED qualification (§8, §9.3).
- **`README_SUBMISSION.md:22,84` — legitimate, not the leakage claim.** These cite the
  paper-protocol *test-set size* (3,727 emails; train 11,925 / val 2,982 / test 3,727)
  as the protocol definition, not as a leakage finding. No change needed.
- **Deliberately retained historical records — left unedited on purpose.**
  `CORRECTION_LOG.md` §4.3 documents the two stale locations kept as history, not
  living documentation: `experiments/modern_phishing_ood/logs/kaggle_pytest_report.md:55`
  (309/7 count) and `experiments/modern_phishing_ood/logs/inspection.md:418–419`
  (old SVC F1 0.9856 / LR P 0.9702). Editing them would falsify the record of what was
  reported at the time. They are noted in the correction log so a reader is not
  misled; the corrected values live in the living docs.
- **No remaining reference presents 288/3,727 (7.7%) as an established finding.**
  The audit/reconciliation docs discuss the figure as UNVERIFIED, which is expected
  and correct.

### 9.5 Cross-document consistency

| Check | README.md | results/RESULTS.md | IEEE report (regen.) | PPTX | Verdict |
|---|---|---|---|---|---|
| SVC / LR values | 0.9854 / 0.9701 ✓ | 0.9854 / 0.9701 ✓ | 0.9854 / 0.9701 ✓ | 0.9854 (slide 11) ✓ | Consistent |
| Leakage wording | UNVERIFIED ✓ | Figure absent ✓ | UNVERIFIED ×6 ✓ | UNVERIFIED (slides 6, 15) ✓ | Consistent |
| Test count | **326/333 (stale)** | **326/333 (stale)** | **334/343** | No line | **INCONSISTENT — open** (§8) |
| Latency qualification | Mislabelled ~9.5 ms qualified ✓; 8.31 absent ✓ | Same ✓ | §V.E disclosure ✓ | 118.62 on slide 14 ✓ | Consistent |
| Multimodal as synthetic | "synthetic 120" ✓ | Synthetic wording ✓ | Synthetic/exploratory ✓ | "synthetic set" (slides 10, 14), "synthetic exploratory set" (RQ4) ✓ | Consistent |
| BiLSTM CPU | 19.90 ms | 19.90 ms | 19.90 ms | — | Consistent (18.18 ms exists only in the DistilBERT latency JSON; see §9.3) |
| CNN latency provenance | Values from robustness refit | Values from robustness refit | Same values | — | Values agree; device-switch evidence flag open (§9.3) |

One further staleness note, found in the sweep: the old SVC/LR values (0.9856 / 0.9702)
survive only in the two deliberately retained historical locations (§9.4) and in audit
docs that quote them *as the values being corrected* (`EXPERIMENT_INVENTORY.md`,
`IMPLEMENTATION_PLAN.md`, `TREE_RECONCILIATION.md`, `LEAKAGE_RECONCILIATION.md`). That
is correct usage, not an inconsistency.

## 10. Remaining decisions (owner approval required)

The merge itself is **not** approved yet — the owner reviews this preview first. In
addition to the merge go-ahead, these decisions are still open:

1. **Approve the merge** (§4) — including the 10 `--theirs` conflict resolutions and
   the 462-file approved tree (or 463 if the CSV hold in decision 3 is lifted).
2. **Primary dataset licence** (`data/Phishing_Email.csv`): licence UNKNOWN. Hold it
   (recommended — it stays on main untouched) or re-track it on the feature side
   (trial behaviour, 463-file tree)? Either way, removing it from GitHub is a separate
   decision. If the owner obtains a licence statement, record it in
   `DATASET_PROVENANCE.md`.
3. **PhishNChips attribution:** vendor `SOURCE_LICENSES.md` (or record the HF-card
   attribution in `DATASET_PROVENANCE.md`) in commit B, as §7 recommends?
4. **Rejected datasets:** delete the 4 rejected OOD files from GitHub in a separate
   commit after the merge, or leave them tracked? (The merge keeps them either way.)
5. **Stale test counts:** approve the two-line edit in §8 (`README.md:16`,
   `results/RESULTS.md:195`: 326/333 → 334/343) before or immediately after the merge.
6. **Regenerated IEEE report:** replace the old PDF on main (blob `d233a9fa`) with the
   regenerated PDF (blob `a50dabff...`) in a separate commit after the merge? The DOCX
   is not tracked anywhere — decide whether it should be.
7. **PPTX test count:** add a test-count line to the deck, or leave it with none?
8. **CNN latency provenance:** accept the CNN 1.65/1.33 ms values as published, or
   require the device-switch audit first (§9.3)?
9. **Phase 1 go-ahead:** not part of this preview. No Phase 1 work was started; the
   audit's Phase 1 plan (`IMPLEMENTATION_PLAN.md`) still awaits a separate approval.
10. **This preview file:** commit `RECONCILIATION_PREVIEW.md` into the repo (and if
    so, where — it is currently an untracked preview document, deliberately excluded
    from commit A), or keep it as an out-of-repo record?

## 11. Trial-merge sanity check

Throwaway clone `/tmp/phase0_trial_merge`: `main` is at the preview merge commit
`9f493cc54b439c875bbbb5a139eecc3972ed1686` (parents `8925a58` + `bf09bb3`), working
tree clean, file count **463**. The 463 (not 462) is the trial's 22-file commit B,
which re-tracked the held CSV (§4.3); the approved run's tree is 462. Everything else
matches Worker A's record: preview commit A `a48e002` (22 files, +3,913/−29, tree 436),
preview commit B `bf09bb3` (22 files, +178,967, tree 458), old-main → merged diff
146 added / 12 modified / 0 deleted files (+202,993/−32 lines), IEEE PDF blob
`d233a9fa13710100c4bdb98980b6e1f63cc6cca1`. Worker E independently re-ran the merge
from `8925a58` against `bf09bb3` in a separate throwaway clone and reproduced the same
10 conflicts, confirming the "0 conflicts" record was wrong. The verification clone
`/tmp/phase0_verify_merge` was left at `8925a58` with the merge aborted; both clones
are throwaway and may be deleted.

## 12. What this validation did NOT do (acceptance gaps)

- **No live-browser or GitHub web-UI check.** The remote state was verified only via
  `git ls-remote` and locally fetched objects (remote HEAD `8925a58`, feature
  `698eb12`, no remote tags, PR #3 head `698eb12`). GitHub-side PR merge states beyond
  local history were not checked.
- **No Kaggle licence-page check.** The primary dataset's licence is UNKNOWN from
  Worker B's finding; Worker E did not re-visit the Kaggle page (browser work is out
  of scope for this subagent). The hold stands on Worker B's evidence.
- **No full secret re-scan.** Justified in §9.2: the tree is byte-identical in file
  set to what Worker B scanned. If the tree changes before the merge, re-scan.
- **No corrected benchmark re-run.** The mislabelled CPU latencies have no replacement
  values because no checkpoint exists in the repo and this machine has no GPU
  (same caveat as `PHASE0_FINALIZATION.md`). The stored values stay qualified as
  mislabelled until a GPU re-run with a checkpoint.
- **`RECONCILIATION_PREVIEW.md` itself is uncommitted** by design (§3). The trial
  preview commits do not contain it.

---

*End of preview. Awaiting the owner's review. Do not run §4 until she approves.*
