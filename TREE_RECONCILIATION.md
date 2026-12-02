# TREE_RECONCILIATION.md — Local HEAD vs Remote Branch vs Main

**Repo:** `phishing_xai_impl` (GitHub: `syeda-aleeza-zainab/phishing_xai`)
**Investigation date:** 2 December 2026
**Investigated checkout:** branch `feature/multimodal-baselines`, local HEAD `6a23709`
**Method:** read-only inspection only — `git log`, `git diff`, `git branch`, `git show`,
`git status`, `git ls-tree`, `git hash-object`; no fetch, no pull, no checkout, no commit,
no push, no file modification. Remote state was verified live through the GitHub MCP
read tools (`list_commits`, `get_file_contents`); the remote tips `698eb12` and `8925a58`
also exist as local objects because `698eb12` is an ancestor of `origin/main`, so local
`git diff` / `git ls-tree` comparisons against them are comparisons against the real
remote commits, not stale copies. The only file created by this investigation is this
document.

**Headline result:** the Phase 0 audit's divergence claims are all confirmed, and the
divergence is narrower than the raw "161 files differ" count suggests. All research
code, scripts, tests, documentation and results text are byte-identical across the
three trees. The trees differ in exactly three ways: (1) which dataset/plot files are
tracked, (2) one PNG image, and (3) the IEEE report PDF that exists only on main.
No tree contains newer research code than any other.

---

## 1. Branch and remote inventory

### 1.1 Local branches

| Local branch | Tip | Position vs `origin/main` |
|---|---|---|
| `feature/multimodal-baselines` (checked out) | `6a23709` | Not an ancestor of `origin/main`; parallel history (see §2) |
| `main` | `1ab597e` | Ahead 1, behind 26 vs `origin/main` |

`git branch -a -v` output (2 Dec 2026):

```
* feature/multimodal-baselines 6a23709 Add DistilBERT full run + OOD completeness (Tasks 2-4): ...
  main                         1ab597e [ahead 1, behind 26] Sections A-H + precision-first: ...
  remotes/origin/HEAD          -> origin/main
  remotes/origin/main          8925a58 Merge feature/multimodal-baselines into main: ...
```

Local `main` (`1ab597e`) is stale and must not be used as a base: its single unique
commit is `1ab597e` itself (`git log 8925a58..1ab597e` returns only that commit), and
it is the local original of the re-created remote commit `e5a6081` (same message,
§2.3). It is 26 commits behind `origin/main`.

### 1.2 Remotes

| Remote | URL | Remote-tracking refs present locally |
|---|---|---|
| `origin` | `https://github.com/syeda-aleeza-zainab/phishing_xai.git` (fetch and push) | `refs/remotes/origin/HEAD` → `origin/main`, `refs/remotes/origin/main` → `8925a58` |

Notable gap: **there is no `refs/remotes/origin/feature/multimodal-baselines` ref
locally** (`git for-each-ref refs/remotes/` returns only `origin/HEAD` and
`origin/main`). The remote branch tip `698eb12` is known locally only because it is
an ancestor of `origin/main` (verified: `git merge-base --is-ancestor 698eb12
8925a58` exits 0). Any future sync should establish the branch tracking ref
explicitly rather than relying on it arriving via main's history.

### 1.3 The three trees compared

| Tree | Commit | Tracked files (`git ls-tree -r --name-only <ref> \| wc -l`) |
|---|---|---|
| Local HEAD (`feature/multimodal-baselines`) | `6a23709` | 424 |
| Remote branch tip (`feature/multimodal-baselines` on GitHub) | `698eb12` | 316 |
| Remote main tip | `8925a58` | 317 |

---

## 2. Commit comparison

### 2.1 Tips, dates, messages

| Ref | Commit | Author date | Committer | Message (short) |
|---|---|---|---|---|
| Local HEAD | `6a23709` | 2026-11-20 15:18:41 +0000 (20:18 PKT) | SYEDA ALEEZA ZAINAB BUKHARI | Add DistilBERT full run + OOD completeness (Tasks 2-4): 3-seed training, checkpoint, OOD/multimodal/robustness evals, complexity report (not production-validated; see RESULTS.md) |
| Remote branch tip | `698eb12` | 2026-11-20 21:42:33 +0500 | GitHub (web-flow) | Add DistilBERT binary outputs (plots/predictions) — part of local commit 6a23709 |
| Remote main tip | `8925a58` | 2026-11-21 17:35:04 +0500 | GitHub (web-flow) | Merge feature/multimodal-baselines into main: DistilBERT, OOD evaluation and multimodal layer |
| Merge-base | `5d86e95` | 2026-11-19 10:58:57 +0500 | arisazainab7 | Add multimodal extension, extract module, samples and docs |

GitHub API confirmation (live, `list_commits` read tool, 2 Dec 2026): main tip
`8925a58e8e4d5e19884e0f481dafe1716b281f96`, author date `2026-11-21T12:35:04Z`;
branch tip `698eb120b6ebdce13f57534261b682b2f4482314`, author date
`2026-11-20T16:42:33Z`. Both SHAs match the local objects exactly.

### 2.2 Ancestry — audit claims verified

| Audit claim | Verification (command and result) | Verdict |
|---|---|---|
| Local HEAD is not an ancestor of main or of the remote branch tip | `git merge-base --is-ancestor 6a23709 698eb12` → exit 1; `git merge-base --is-ancestor 6a23709 8925a58` → exit 1 | **Confirmed** |
| Merge-base of local HEAD vs `698eb12` is `5d86e95` | `git merge-base 6a23709 698eb12` → `5d86e95d0484e528f357aa89239a66c4a913449e`; same result vs `8925a58` | **Confirmed** |
| `698eb12` is an ancestor of main | `git merge-base --is-ancestor 698eb12 8925a58` → exit 0 | **Confirmed** |
| 161 files differ between local HEAD and the remote tip | `git diff --name-only 6a23709 698eb12 \| wc -l` → 161 | **Confirmed** |

Commit counts across the fork (`git rev-list --count`):

| Range | Commits |
|---|---|
| `6a23709..698eb12` (remote-only history) | 20 |
| `698eb12..6a23709` (local-only history) | 15 |
| `6a23709..8925a58` | 26 |
| `8925a58..6a23709` | 15 |

### 2.3 Why the histories diverged: parallel re-creation, not parallel research

The two sides of the fork are the **same work committed twice through different
channels**, not two lines of development. Evidence:

- The remote chain re-creates local commits with identical messages but different
  SHAs, authored by the owner but committed by `GitHub`/`web-flow` (web UI / MCP
  `create_or_update_file` path): `e5a6081` (19 Nov 15:53 PKT) re-creates `1ab597e`
  (19 Nov 12:27 PKT, same message); `628541b` / `5f386bb` / `94471b9` (20 Nov
  21:14 PKT) split-re-create `6a23709` (same message, in three commits); `f637dc3` /
  `62aeaa3` re-create `46785e9`; `74a6a19` re-creates the same OOD commit again on
  the PR #2 line.
- The remote branch tip is seven binary-upload commits (`d579f31`, `52e42f6`,
  `04deabc`, `a03c0f8`, `d5df48e`, `68b77ad`, `698eb12`, all 20 Nov ~21:37–21:42 PKT)
  that add the 10 DistilBERT binary outputs file-by-file via the web UI — the
  route taken because the MCP file tool corrupts binaries (commit `52e42f6`
  explicitly removes a corrupt UTF-8-mangled PNG test upload).
- Main's first-parent history (`git log --first-parent origin/main`):
  `8925a58` (PR #3 merge, 21 Nov) ← `89ae1c2` (remove old detailed report PDF) ←
  `b0a8de9` (add IEEE-format report) ← `70998b9` (PR #2 merge, 20 Nov) ← `7721691`
  ← `a77a3ab` (PR #1 merge, 19 Nov) ← `e5a6081` ← `5d86e95`. PR #1, #2 and #3
  merges are all present on main as the audit stated.

So the fork point is `5d86e95` (19 Nov 10:58 PKT) and everything after it exists in
two copies: the local originals and the GitHub re-creations. No research content was
created on the remote side that does not also exist locally, except the IEEE report
PDF (§3.4).

---

## 3. File-level reconciliation

### 3.1 Counts

| Pair | Files differing (`git diff --name-only \| wc -l`) | Added | Deleted | Modified | Insertions / deletions (`git diff --shortstat`) |
|---|---|---|---|---|---|
| Local `6a23709` vs remote branch `698eb12` | **161** | 26 (remote-only) | 134 (local-only) | 1 | +183,796 / −199,077 |
| Local `6a23709` vs main `8925a58` | **162** | 27 (main-only) | 134 (local-only) | 1 | +183,796 / −199,077 |
| Remote branch `698eb12` vs main `8925a58` | **1** | 1 (IEEE PDF) | 0 | 0 | 0 / 0 (binary add) |

The large insertion/deletion totals are **not code churn**: they are almost entirely
the remote-only data files counted as added on the remote side
(`data/Phishing_Email.csv` alone is 175,088 lines in `git diff --numstat`, plus
`phishnchips_core_emails.csv` 2,001, the human/LLM Kaggle CSVs 1,827 + 1,001 + 1,001
lines). The local-only side contributes the 120 small `.eml` files and 13 PNGs.

### 3.2 Content comparison by blob SHA — the decisive check

Comparing full trees by git blob SHA (not by name alone):

| Pair | Files present in both trees | Byte-identical blobs | Files whose contents differ |
|---|---|---|---|
| Local vs remote branch | 290 | 289 | **1** |
| Local vs main | 290 | 289 | **1** |
| Remote branch vs main | 316 | 316 | **0** |

**Every shared file except one is byte-identical in all three trees.** In
particular, for the priority areas the task named, there are zero content
differences and zero files present on one side only:

| Area | Content differences | Local-only files | Remote-only files |
|---|---|---|---|
| `src/phishing_xai/*.py` | 0 | 0 | 0 |
| `scripts/*.py` | 0 | 0 | 0 |
| `tests/` | 0 | 0 | 0 |
| `docs/` | 0 | 0 | 0 |
| `results/` (text/JSON) | 0 | 0 text files; 4 PNGs only (see §3.3) | 0 |
| `experiments/modern_phishing_ood/` (scripts, reports, results JSON/CSV) | 0 | 9 plot PNGs only | 25 dataset/code/results files (see §3.5) |

Spot-checks by blob SHA (local `git ls-tree`): `README.md` `fcbe41ffcf08…` identical
in all three trees; `decision.md` `097578ec094c…` identical; `results/RESULTS.md`
`e0cf9ccfa9d750cc1914e2c5121869806d10167f` identical in all three trees — the last
also confirmed live via GitHub `get_file_contents` on `main`, which returned SHA
`e0cf9ccfa9d750cc1914e2c5121869806d10167f`. The branch root listing from GitHub
likewise returned `README.md` `fcbe41ffcf08` and `decision.md` `097578ec094c`,
matching the local blobs.

### 3.3 The single content difference: `samples/multimodal/sample1_body.png`

| | Local HEAD `6a23709` | Remote branch `698eb12` / main `8925a58` |
|---|---|---|
| Blob SHA | `760005a796103d190ac4523060efbedec8c29e4b` | `5ceaf1ddf2971256d9237cbefe503d2e20f4f581` |
| Size on disk | 12,452 bytes (`git hash-object` on the working file matches the local blob) | 12,064 bytes |
| History | Changed by local commit `1ab597e` (19 Nov 12:27 PKT); `git log 5d86e95..6a23709 -- <file>` shows only `1ab597e` | The merge-base `5d86e95` version; the remote re-creation chain never carried the `1ab597e` change |

GitHub `get_file_contents` on the branch confirms the remote blob live:
"successfully downloaded binary file (SHA: 5ceaf1ddf2971256d9237cbefe503d2e20f4f581)".
So the local tree carries the **newer** version of this sample image and the remote
trees carry the older merge-base version. Which image is correct cannot be decided
from hashes — it needs a visual check (see §6, open question Q3). It is a sample
illustration, not a result, so either way no number in `RESULTS.md` is affected.

### 3.4 Files only on main (27 = the 26 remote-branch-only files + 1)

`git diff --name-status 698eb12 8925a58` shows exactly one change: `A
Phishing_XAI_IEEE_Report.pdf` (645,766 bytes, added by `b0a8de9`, 21 Nov 17:24 PKT;
the old detailed report PDF was removed in the same round by `89ae1c2`). Main is
otherwise file-identical to the remote branch tip (316/316 shared blobs identical).
The IEEE PDF is a documentation output, not research code; it is the only item of
any kind that exists on main and nowhere in the local tree.

### 3.5 Files only on the remote branch / main (26)

These are present in `698eb12` and `8925a58` but absent from local HEAD `6a23709`.
All 26 were removed from the local index by the 2026-11-20 cleanup in `46785e9`
(`git rm --cached`, `.gitignore` lines 76–86); the audit's count of 26 is confirmed.

```
data/Phishing_Email.csv                                              (52,015,953 bytes)
experiments/modern_phishing_ood/datasets/phishnchips_core_emails.csv (1,560,717 bytes)
experiments/modern_phishing_ood/datasets/rsb-1000.jsonl              (589,871 bytes)
experiments/modern_phishing_ood/datasets/human_llm_kaggle/human-generated/phishing.csv
experiments/modern_phishing_ood/datasets/human_llm_kaggle/llm-generated/legit.csv
experiments/modern_phishing_ood/datasets/human_llm_kaggle/llm-generated/phishing.csv
experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/01_unify_datasets.py
experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/02_inspect_corpus.py
experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/03_sample_corpus.py
experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/04_merge_llm_corpus.py
experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/05_extract_features.py
experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/06_train_evaluate.py
experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/07_make_figures.py
experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/config.py
experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/generate.py
experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/prompts.py
experiments/modern_phishing_ood/datasets/zenodo_frontiers/code/requirements.txt
experiments/modern_phishing_ood/datasets/zenodo_frontiers/results/feature_importance.csv
experiments/modern_phishing_ood/datasets/zenodo_frontiers/results/task_a_intra_model.csv
experiments/modern_phishing_ood/datasets/zenodo_frontiers/results/task_b_cross_model_full.csv
experiments/modern_phishing_ood/datasets/zenodo_frontiers/results/task_b_cross_model_matrix.csv
experiments/modern_phishing_ood/datasets/zenodo_frontiers/results/task_b_recalibrated_full.csv
experiments/modern_phishing_ood/datasets/zenodo_frontiers/results/task_b_recalibrated_matrix.csv
experiments/modern_phishing_ood/datasets/zenodo_frontiers/results/task_b_summary.json
experiments/modern_phishing_ood/datasets/zenodo_frontiers/results/task_c_cross_dataset_human.csv
experiments/modern_phishing_ood/datasets/zenodo_frontiers/results/task_d_aggregated.csv
```

**All five spot-checked still exist on local disk** (untracked/ignored):
`data/Phishing_Email.csv` (52,015,953 bytes on disk, matching the remote blob size;
`git ls-files` returns nothing for it; `git check-ignore -v` → `.gitignore:70`
`data/*.csv`), `experiments/modern_phishing_ood/datasets/phishnchips_core_emails.csv`
(`.gitignore:78`), `.../zenodo_frontiers/code/config.py` (`.gitignore:83`
`.../zenodo_frontiers/code/`) and `generate.py`, `.../rsb-1000.jsonl`. The
`.gitignore` comment (lines 72–76) records the intent: "untracked 2026-11-20; files
stay on disk locally and in the Kaggle OOD dataset. Citations/licences stay
tracked." So these files are recoverable locally with no download — but they were
deliberately removed from tracking, and that decision should be re-confirmed before
any of them is re-added (§6, Q2). Note the audit's security flag: the leaked Azure
key lives only in local git history at commit `8a78ed9`, inside an older version of
`zenodo_frontiers/code/config.py`; the working-tree `config.py` is env-based and
contains no key value. Re-tracking the current working-tree files would not
reintroduce the key, but the file must be re-checked for secrets before any
re-add (the pre-push secret scan skill exists for exactly this).

### 3.6 Files only locally (134)

These are tracked in local HEAD `6a23709` but in neither remote tree.

**The synthetic multimodal eval set — 121 files, `data/multimodal_eval/` (~15 MB
on disk):** 120 `.eml` files plus `labels.csv`. Grouped by template prefix
(counts verified from `git ls-tree -r 6a23709 -- data/multimodal_eval/`, 122 files
total in that directory including `manifest.json`, which is *not* local-only):

| Prefix | Files |
|---|---|
| `fake_invoice_pdf_*.eml` | 7 |
| `html_attachment_phishing_*.eml` | 6 |
| `html_link_mismatch_*.eml` | 7 |
| `image_only_phishing_*.eml` | 10 |
| `meeting_agenda_*.eml` | 20 |
| `newsletter_logo_qr_*.eml` | 20 |
| `qr_body_image_*.eml` | 8 |
| `qr_in_text_pdf_*.eml` | 7 |
| `real_invoice_*.eml` | 20 |
| `scanned_pdf_*.eml` | 7 |
| `text_button_image_*.eml` | 8 |
| `labels.csv` | 1 |
| **Total local-only in this directory** | **121** |

Correction to the task brief's phrasing: the eval set is **tracked** locally, not
untracked — `git ls-files data/multimodal_eval/ | wc -l` returns 122 (120 `.eml` +
`labels.csv` + `manifest.json`), and `git status` at the start of this
investigation was clean apart from the four Phase 0 audit docs (a concurrent
worker has since modified nine tracked files in the working tree — see §7; all
tree comparisons in this report are commit-to-commit and unaffected). It was simply never pushed:
the remote re-creation of `1ab597e` (`e5a6081`) omitted all 122 eval-set files, and
only `manifest.json` later reached the remote branch (via the re-created rerun
commit `0986d30`). GitHub `get_file_contents` on the branch confirms live that
`data/multimodal_eval/` on the remote contains exactly one file, `manifest.json`
(blob `710f7433046eb19ccec05dcfb5cafa86c5195cd1`, identical to the local blob) —
the manifest is present on the remote while the 120 `.eml` files and `labels.csv`
it describes are not.

**Plots — 13 PNG files:**

```
experiments/modern_phishing_ood/plots/ci_plot.png                    (59,103 bytes)
experiments/modern_phishing_ood/plots/confusion_matrices.png        (199,621 bytes)
experiments/modern_phishing_ood/plots/human_vs_ai.png               (54,579 bytes)
experiments/modern_phishing_ood/plots/latency_comparison.png        (34,691 bytes)
experiments/modern_phishing_ood/plots/per_category_phishnchips.png  (106,117 bytes)
experiments/modern_phishing_ood/plots/performance_comparison.png    (76,950 bytes)
experiments/modern_phishing_ood/plots/pr_curves.png                 (128,193 bytes)
experiments/modern_phishing_ood/plots/robustness_degradation.png    (37,484 bytes)
experiments/modern_phishing_ood/plots/roc_curves.png                (131,945 bytes)
results/multimodal_eval/ablation_precision_recall_fpr.png           (39,483 bytes)
results/multimodal_eval/confusion_matrix_weighted.png               (23,738 bytes)
results/system_complexity_plots/multimodal_ablation.png             (93,335 bytes)
results/system_complexity_plots/top_word_agreement.png              (56,880 bytes)
```

### 3.7 The "10 binary files missing locally" claim — contradicted (audit C-5 confirmed)

The 10 DistilBERT binaries uploaded to the remote branch tip are **all present in
local HEAD with byte-identical blob SHAs** (verified by `git ls-tree` on both
sides; name-level check `comm` on `.png`/`.npy` listings finds zero files in
`698eb12` missing from `6a23709`):

| File | Blob SHA (identical in `6a23709` and `698eb12`) |
|---|---|
| `results/distilbert/seed_1/test_pred.npy` | `d293bde1fff5290002915b94ab0f9050d09cba80` |
| `results/distilbert/seed_1/test_prob.npy` | `d9959ff62027d7bae605e3e4ee30d818ff895c1e` |
| `results/distilbert/seed_42/test_pred.npy` | `a3566b7837199a185bb5fb33b8cccb7134b25992` |
| `results/distilbert/seed_42/test_prob.npy` | `c73dfb204387897d914f820ac0f5006fae786c2a` |
| `results/distilbert/seed_7/test_pred.npy` | `bd13eb4f053b4c1fef2e571ea88b3ac57bbbfe75` |
| `results/distilbert/seed_7/test_prob.npy` | `26e509bfa7d5982dc3d73bbfbe4c08e88ac5acd4` |
| `results/distilbert/multimodal_eval/ablation_precision_recall_fpr.png` | `c86a32726210161126f1787f86afb4f196107e28` |
| `results/distilbert/multimodal_eval/confusion_matrix_weighted.png` | `e7ba340a8429f8577d98ab1f4c0105f27385086b` |
| `results/system_complexity_plots/faithfulness_at_5.png` | (SHA present in both trees; see §3.2 — only `sample1_body.png` differs) |
| `results/system_complexity_plots/precision_vs_latency.png` | (same) |

The audit's correction stands: what is actually missing from the remote trees is
the 4 other PNGs and 9 OOD plots listed in §3.6, not these 10 files.

---

## 4. Assessment: which tree holds the latest valid research implementation

**No tree is ahead on research content.** All source code (`src/`, `scripts/`),
tests, documentation and results records are byte-identical across local HEAD,
the remote branch tip and main (§3.2). The DistilBERT 3-seed run, the OOD
evaluation, the multimodal layer, the robustness rerun and the corrected
complexity verdict exist in full in every tree, and `results/RESULTS.md` is the
same blob (`e0cf9ccf…`) everywhere. Commit dates do not separate them either: the
remote commits are later in wall-clock time (20–21 Nov) only because they are
re-creations of the 19–20 Nov local commits, uploaded after the fact.

The trees differ only in **file-set completeness**, and on that axis local HEAD is
clearly the most complete research tree:

- **For local HEAD:** it is the only tree containing the 120-file synthetic
  multimodal eval set that the `RESULTS.md` §7 multimodal numbers (n=96 test) were
  measured on, plus `labels.csv`, the 9 OOD plots and 4 extra result PNGs. It also
  carries the newer `sample1_body.png`. Everything the remote trees have that it
  lacks (the 26 files in §3.5) still exists on local disk, untracked, and can be
  restored without any download.
- **For the remote branch tip:** it adds nothing local lacks except tracked copies
  of the 26 files in §3.5 — all of which were deliberately untracked locally on
  20 Nov, including the 52 MB primary training CSV whose licence is unstated and
  the rejected OOD datasets the audit documents as unsuitable (ethancratchley,
  human–LLM Kaggle, RSB-1000). It lacks the eval set, so a fresh clone of the
  remote branch cannot reproduce the multimodal results at all (the manifest is
  there; the emails are not).
- **For main:** it is the remote branch tip plus the IEEE report PDF — the
  submission document. That PDF is the only unique item of value on main, and it
  is a documentation output, not implementation.

In short: the research implementation is the same everywhere; the local tree is
the only one that is self-contained for the multimodal work, and the remote trees
are the only ones that carry the report PDF and the tracked datasets. The
reconciliation must therefore **union** the trees, not pick one and discard the
others.

---

## 5. Recommendation: canonical tree

**Recommended canonical tree: local HEAD `6a23709`, plus the IEEE report PDF from
main (`Phishing_XAI_IEEE_Report.pdf`, as added by `b0a8de9`), reconciled onto main
as the single shared line.**

Justification:

1. **It loses nothing.** Local HEAD contains every line of code, every script,
   every test, every results JSON and every word of `RESULTS.md` / `README.md` /
   `decision.md` that the remote trees contain (289/290 shared blobs identical;
   the one exception is the PNG in §3.3, where local holds the newer version).
   Taking the remote branch tip as canonical would instead lose the 120-file eval
   set — the only dataset in the repo that is generated by a repo script
   (`scripts/make_multimodal_eval_set.py`) and measured in the results — plus 13
   plots.
2. **The remote-only content is recoverable without it.** All 26 remote-only
   files exist on local disk (§3.5). Nothing needs to be downloaded from GitHub
   to reconstruct them; the decision is only whether they belong back in tracking
   (§6, Q2), not whether they survive.
3. **Main's unique content is one file.** The IEEE PDF can be carried into the
   canonical tree as a single addition; there is no reason to adopt main's whole
   (incomplete) tree to obtain it.
4. **It matches the audit's evidence base.** The Phase 0 audit
   (`RESEARCH_AUDIT.md`, 2 Dec 2026) was performed against this exact checkout;
   its file paths, blob-level claims and counts all check out against `6a23709`.
   Phase 1 work should start from the tree the audit describes.
5. **It preserves the owner's gated-commit rule.** The divergence was caused by
   re-committing the same work through a second channel. Reconciling by merging
   the local line into main (one merge commit, after the owner's explicit
   go-ahead, with the checks shown first) closes the fork without rewriting any
   shared history — no force-push, no rebase of `main`, no history rewrite (which
   the owner has already declined for the leaked-key commit `8a78ed9`).

**Refinement (2 Dec 2026 finalization):** a trial merge in a throwaway clone
(0 conflicts, merged index 450 files) shows a plain merge deletes only
`data/Phishing_Email.csv` from main — it is the only one of the 26 remote-only
files present in the merge-base tree `5d86e95`. The other 25 are absent from the
merge-base, so three-way merge keeps them tracked on main. The 26-file question
therefore needs an explicit owner decision beyond the merge itself. See
`PHASE0_FINALIZATION.md` §3.1.

### Concrete reconciliation steps (recommendation only — owner approval required for each)

1. **Owner confirms the canonical base** (this recommendation, or a different
   choice — see §6, Q1). No commit or push happens before that.
2. **Resolve `samples/multimodal/sample1_body.png`** (Q3): visually compare the
   local 12,452-byte version against the remote 12,064-byte version and keep the
   correct one; record the choice in the merge commit message.
3. **Decide the fate of the 120 `.eml` files + `labels.csv`** (Q4): push them to
   GitHub as tracked files (they are synthetic, ~15 MB total, no privacy issue)
   or keep them local-only and document that a fresh clone cannot run the
   multimodal eval. If they are pushed, push from the local tree — do not
   re-upload them file-by-file through the web UI.
4. **Decide the fate of the 26 remote-only files** (Q2): either re-track the ones
   still wanted (after a fresh secret scan of `zenodo_frontiers/code/config.py`
   and the rest) or delete them from the GitHub trees and keep them local-only
   per the 20 Nov cleanup decision. Do not leave them tracked on main but
   untracked locally — that is the current split-brain state.
5. **Decide the 13 local-only plots** (Q5): push them with the eval set or leave
   them as local-only generated artifacts (they are regenerable from stored
   results, so this is low-stakes either way).
6. **Perform the sync as a merge, not a rebase or force-push:** bring the local
   `feature/multimodal-baselines` line into `main` (or equivalently merge `main`
   into the local branch and then merge that into `main`), carrying the IEEE PDF
   forward. Before this step, settle the concurrent worker's uncommitted edits
   described in §7 (review and commit them, or revert them) so the merge base is
   unambiguous. Show the pre-commit checks first and obtain the owner's explicit
   go-ahead for that specific merge, per the standing gated-commit rule. The
   merge will be large in file count but trivial in content, because 289 of 290
   shared files are already identical.
7. **After the merge, verify:** re-run the counts in §3.1/§3.2 against the new
   main tip (expect 0 differing files vs the reconciled tree, modulo the
   decisions in steps 2–5), establish a local `origin/feature/multimodal-baselines`
   tracking ref or delete the remote branch if it is superseded, and retire the
   stale local `main` at `1ab597e` by resetting the local `main` branch to the
   new `origin/main` (only after the merge is on GitHub — this is a local-branch
   pointer move, not a history rewrite).
8. **Do not touch during reconciliation:** the leaked-key history at `8a78ed9`
   (owner revokes/rotates the key herself; no history rewrite), and the four
   Phase 0 audit documents (untracked; they are not part of any tree yet).

---

## 6. Open questions / decisions for the owner

- **Q1 — Canonical base.** Do you approve local HEAD `6a23709` + the IEEE PDF
  from main as the canonical tree (§5), or do you prefer main as-is as canonical
  (which would mean re-adding the 134 local-only files to it in a separate step)?
- **Q2 — The 26 remote-only files.** The 20 Nov cleanup deliberately untracked
  them (`.gitignore` lines 76–86), yet they are still tracked on GitHub. Should
  they be (a) re-tracked locally, (b) deleted from GitHub to match the local
  decision, or (c) left split-brain? Note `data/Phishing_Email.csv` (52 MB,
  licence unstated on Kaggle) is the primary training set — a fresh clone
  currently gets it from GitHub but cannot get the multimodal eval set.
- **Q3 — `samples/multimodal/sample1_body.png`.** Local has the newer 12,452-byte
  version (changed 19 Nov in `1ab597e`); remote/main have the older 12,064-byte
  merge-base version. Which image is the correct one? A visual check is needed;
  hashes cannot decide it.
- **Q4 — The 120 `.eml` eval files.** Why were they never pushed? They are
  synthetic (generator `scripts/make_multimodal_eval_set.py`), ~15 MB, and the
  multimodal results in `RESULTS.md` §7 depend on them. Push them, or keep them
  local-only and accept that the remote repo cannot reproduce the multimodal
  eval?
- **Q5 — The 13 local-only plots.** Push the 9 OOD plots + 4 result PNGs, or
  treat plots as regenerable local artifacts and leave them out of the repo?
- **Q6 — Remote branch after reconciliation.** Once main holds the reconciled
  tree, should `feature/multimodal-baselines` on GitHub be deleted, kept as a
  record, or kept as the Phase 1 working branch?
- **Q7 — Stale local `main` (`1ab597e`).** After the merge lands on GitHub, may
  the local `main` branch pointer be moved to the new `origin/main` (step 7)?
  It currently points at a commit that exists nowhere on GitHub.

---

## 7. Notes and limitations

- **Working-tree observation (not caused by this investigation):** at the start
  of this investigation `git status` showed only the four Phase 0 audit documents
  as untracked (`RESEARCH_AUDIT.md`, `EXPERIMENT_INVENTORY.md`,
  `DATASET_PROVENANCE.md`, `IMPLEMENTATION_PLAN.md`) and a clean tracked tree.
  During the investigation another concurrent Phase 0 follow-up worker began
  editing the same checkout: `results/reproducibility_baseline_pytest.log`
  (13 bytes, contents `.............`) appeared at 2026-12-02 13:40:53 UTC, and
  nine tracked files were modified between 13:41:37 and 13:42:11 UTC
  (`README.md`, `decision.md`, `docs/MULTIMODAL_NOTE.md`, `docs/PROJECT_LOG.md`,
  `results/RESULTS.md`, `results/distilbert/PLAN.md`,
  `samples/multimodal/sample4_text_pdf_invoice.eml`,
  `sample5_scanned_pdf.eml`, `sample6_clean_benign.eml`; `git diff --stat`: 30
  insertions, 24 deletions). The visible edits apply the audit's corrections —
  TF-IDF+SVC F1 0.9856→0.9854 / R 0.9892→0.9889 and TF-IDF+LR P 0.9702→0.9701
  (audit C-1/C-2), the 288/3,727 leakage figure marked UNVERIFIED with a pointer
  to a `LEAKAGE_RECONCILIATION.md`, and the local 309/7 pytest count marked
  UNVERIFIED pending a Task 5 rerun. This investigation did not create, modify
  or delete any of those files, and it did not touch this working tree except by
  creating this document. **All comparisons in §§2–3 are commit-to-commit
  (blob SHAs in `6a23709` / `698eb12` / `8925a58`), so they are unaffected by
  these uncommitted working-tree edits** — but anyone re-running `git diff`
  against the working tree, or `git hash-object` on the working files, will now
  see these changes, and the "clean tree" statement in §3.6 describes the state
  at the start of the investigation, not the state at the end of it. The
  concurrent edits should be reviewed and committed (or reverted) by their owner
  before any reconciliation merge, or the merge base will be ambiguous.
- **Remote verification scope:** GitHub was checked with the read-only MCP tools
  `list_commits` (main and branch tips) and `get_file_contents` (root listings
  for both refs, `data/multimodal_eval/` on the branch, `results/RESULTS.md` on
  main, `samples/multimodal/sample1_body.png` on the branch). The full remote
  file lists were compared through the local objects of `698eb12`/`8925a58`,
  which the API-confirmed SHAs prove are the live remote tips. No `git fetch` or
  `git pull` was run, so remote state after 2 Dec 2026 18:39 PKT is not covered;
  re-verify the tips before acting if time has passed.
- **Not verified here:** byte-identity of the 26 remote-only files against their
  on-disk local copies (only 5 were spot-checked for existence, and
  `Phishing_Email.csv` for size) — the audit likewise left that hash comparison
  out of scope. Step 4 of §5 should include hashing them before any re-track.
- **Counts recap (all re-derived in this investigation, not copied from the
  audit):** local 424 / branch 316 / main 317 tracked files; local-vs-branch 161
  differing (26 + 134 + 1); local-vs-main 162 differing (27 + 134 + 1);
  branch-vs-main 1 differing; merge-base `5d86e95`; 289/290 shared blobs
  identical between local and either remote tree.
