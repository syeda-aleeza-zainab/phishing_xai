# BiLSTM Retrain Plan — NEW Experiment E51

**Status: PREPARATION ONLY — NOT LAUNCHED. No training has run, no GPU quota has been spent, no file besides this plan has been created or modified.**

**Date prepared:** 3 December 2026
**Repo:** `/home/hatch/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`
**Prepared by:** Decision 4 worker (Phase 1 closure execution, CODE track)

## Experiment ID: E51 — a NEW experiment, NOT a reproduction

**E51 is a NEW three-seed training run from the recorded tuned configuration. It is NOT a reproduction of the historical BiLSTM checkpoint, and its results must be compared to — never assumed equal to — the historical values.**

The historical experiment is E08 in `results/reproducibility_phase1/experiment_registry.json`
(`:291`). Its checkpoint, `results/bilstm/best_bilstm.pt`, is absent from the repo and from
every known copy: no published copy exists anywhere (registry E08: `"checkpoint":
"results/bilstm/best_bilstm.pt (ABSENT; no published copy recorded)"`, `"checkpoint_hash":
null`; closure report §2–§4). The original trained weights are therefore treated as
**unrecoverable**, and E51 trains fresh models from the recorded configuration. The
registry holds experiments E01–E50; E51 is the next free ID (verified 2026-12-03, no
E51 entry exists). E51 must be registered as a new experiment when it runs; it must not
be written over E08 or presented as E08 reproduced.

**What E51 is for:** Phase 2 Plan item 2
(`results/reproducibility_phase1/PHASE2_PLAN.md:12`): "Decide the BiLSTM checkpoint:
retrain from the tuned config … on a GPU and save the artefact, or formally record it
as unrecoverable and drop BiLSTM re-scoring from the study's claims. Retraining is a
new run, not a reproduction — label it as such."

## Gating condition

**NO LAUNCH until she approves the GPU configuration and the Kaggle quota for this run.** The quota must be checked live immediately before launch (see §8); a long brief is not consent to spend quota, and this plan is not approval. No commit, push, merge, or paper/presentation edit is part of this plan. The run itself is out of scope here: this file only prepares it.

---

## 1. Background in one paragraph

The tuned BiLSTM is the study's strongest non-transformer text baseline (3-seed test
means: precision 0.9719, recall 0.9428, F1 0.9571 — see §10), and it is the only
model with a perfect score on the synthetic multimodal set (P 1.00 / R 1.00, n=96).
Its fitted artefact was never published to a Kaggle dataset (unlike RoBERTa v1 and
DistilBERT v2, which are recoverable), and no copy survives on disk. Everything else
about the run survives: the tuning record, the per-seed metrics and predictions
embedded in `results/baselines/baseline_results.json`, and the training code. E51
re-runs that training from those records. Because GPU execution is nondeterministic
at the tenth-of-a-point level (already observed in the RoBERTa tuning, where identical
trial parameters scored val F1 0.9796 in one iteration and 0.9661 in another —
`results/RESULTS.md:31`), E51's numbers will differ slightly from the historical ones
even if everything is done right. That is expected and must be reported, not hidden.

---

## 2. The exact tuned configuration (verified from the records)

Every value below was read from the repo on 2026-12-03. Where a value lives in more
than one record, both are cited; where it lives in only one, that is stated.

### 2.1 Hyperparameters

| Parameter | Value | Source |
|---|---|---|
| emb_dim (embedding size) | **200** | `results/bilstm/tuning.json:8` (`best_params`); `results/baselines/baseline_results.json` `models.bilstm.per_seed[0].extra.emb_dim` (line 70736) |
| hidden (LSTM hidden size, per direction) | **64** | `results/bilstm/tuning.json:9`; `baseline_results.json` `models.bilstm.per_seed[*].extra.hidden` |
| layers (LSTM layers) | **2** | `results/bilstm/tuning.json:10`; `baseline_results.json` `models.bilstm.per_seed[*].extra.layers` |
| dropout | **0.5** | `results/bilstm/tuning.json:11` — recorded ONLY here, not in the per-seed run records |
| learning rate | **0.002** | `results/bilstm/tuning.json:12` — recorded ONLY here, not in the per-seed run records |
| max_len (sequence length) | **128** | `results/bilstm/tuning.json:13`; `baseline_results.json` `models.bilstm.per_seed[*].extra.max_len` |
| batch_size | **16** | `results/bilstm/tuning.json:14` — recorded ONLY here, not in the per-seed run records |
| max_vocab (vocabulary cap) | **30000** | `baseline_results.json` `models.bilstm.per_seed[*].extra.vocab_size` (= 30,000, i.e. the cap was hit); `scripts/run_baselines.py:98` (`--max_vocab` default 30000) |
| epochs (maximum) | **8** | `scripts/run_baselines.py:93` (`--epochs` default 8); `notebooks/kaggle_run.ipynb:386`; registry E08 note ("executed runs used up to 8 epochs with early stopping"). NOT in any per-seed run record — see §3, item 1 |
| patience (early stopping) | **3** | `scripts/run_baselines.py:102` (`--patience` default 3, "Early-stopping patience (val F1)"); `PHASE2_PLAN.md:12`. NOT in any per-seed run record — see §3, item 1 |
| weight_decay | **0.0** | Code default only: `src/phishing_xai/baselines.py:750` (`TorchTrainConfig.weight_decay: float = 0.0`). There is NO `--weight_decay` flag in `run_baselines.py` (verified by grep), so the historical run could only have used this default — unless the code differed then; see §3, item 4 |
| optimizer | **AdamW** | `src/phishing_xai/baselines.py:796` (`torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)`) |
| loss | **CrossEntropyLoss** | `src/phishing_xai/baselines.py:797` |
| LR scheduler | **None** | No scheduler exists in `train_torch_classifier` (`baselines.py:767`–`~900`, read in full) |
| Mixed precision (AMP) | **On iff CUDA** | `baselines.py:799` (`GradScaler("cuda", enabled=use_amp)` where `use_amp = device.type == "cuda"`) |
| Early-stopping rule | **Best val PRECISION subject to val recall >= 0.85**; epochs below the recall floor are scored as precision − 2.0; patience counts epochs without improvement of that score; the best-scoring state is restored | `baselines.py:801`–`~870` (`recall_floor = 0.85` at `:805`); the precision-first rule is the 2026-11-19 owner decision recorded in the code comment there |
| Validation batch size | **batch_size × 2 = 32**, no shuffle | `baselines.py:789`–`792` (val DataLoader) |
| Train shuffling | Shuffled, `torch.Generator().manual_seed(seed)` per seed | `baselines.py:783`–`787` |
| Seeds | **42, 1, 7** | `baseline_results.json` `models.bilstm.aggregate.seeds`; `src/phishing_xai/baselines.py:79` (`DEFAULT_SEEDS = [42, 1, 7]`) |

### 2.2 Architecture (code-read, not executed)

`src/phishing_xai/baselines.py:662`–`703` (`BiLSTMClassifier`): from-scratch
`nn.Embedding(vocab_size, 200, padding_idx=0)` — no pretrained embeddings; 2-layer
**bidirectional** `nn.LSTM` (hidden 64 per direction, dropout 0.5 between layers when
`layers > 1`); max-pooling plus mean-pooling over the packed sequence, concatenated
(64 × 2 directions × 2 poolings = 256 features); `Dropout(0.5)`; `Linear(256, 2)`.
Tokenizer (`baselines.py:614`–`654`, `SimpleTokenizer`): word-level whitespace split,
vocabulary built by frequency from the TRAIN split only (cap 30,000 including
`<pad>`/`<unk>`), unseen words map to `<unk>`, sequences truncated to `max_len`
(128), an empty text maps to a single `<unk>` id. Recorded parameter count
**6,236,034**, size **23.7886 MiB** (= 6,236,034 × 4 bytes = 24,944,136 bytes;
`baseline_results.json` `models.bilstm.per_seed[*].n_params` / `.size_mb`, identical
for all three seeds). Do NOT use the untuned-default count 6,734,210 (hidden 128)
found in `logs_param_counts.txt` — that is a different model.

### 2.3 Which tuning run selected this config

`results/bilstm/tuning.json` (in-repo; driver `scripts/tune_bilstm.py`): random search,
**10 trials, 3 epochs each, seed 42**, recall floor 0.85. Search space
(`tune_bilstm.py:60`–`68`): emb_dim {100, 200}, hidden {64, 128, 256}, layers
{1, 2}, dropout {0.2, 0.3, 0.5}, lr {5e-4, 1e-3, 2e-3}, max_len {128, 256},
batch_size {16, 32}. Winner: **trial 9** (`tuning.json:21`–`36`, `selection.best`),
val precision **0.9798**, recall **0.9364**, F1 **0.9576** (`tuning.json:16`–`18`),
floor met. Selection rule: highest validation precision among trials with validation
recall >= 0.85 (`baselines.py:1912`–`1937`, `select_best_bilstm_trial`; ties: higher
recall, then higher F1). Note the tuning-trial validation profile (P 0.9798 / R
0.9364 / F1 0.9576) is NOT the same as the executed 3-seed best-validation profile
(seed 42: P 0.9730 / R 0.9711 / F1 0.9720, from `baseline_results.json`
`per_seed[0].extra`) — tuning ran 3 epochs, the executed runs ran up to 8 with early
stopping. Do not quote the tuning numbers as the run's validation numbers.

### 2.4 Historical per-seed record (the comparison targets — see §10)

From `baseline_results.json` `models.bilstm.per_seed[*]` (test n=3,495, threshold 0.5):

| Seed | Test P | Test R | Test F1 | Test acc | ROC-AUC | epochs_run | train_seconds |
|---|---|---|---|---|---|---|---|
| 42 | 0.9702 | 0.9614 | 0.9658 | 0.9742 | 0.9955 | 7 | 159.38 |
| 1 | 0.9725 | 0.9365 | 0.9541 | 0.9660 | 0.9934 | 7 | 157.10 |
| 7 | 0.9731 | 0.9304 | 0.9513 | 0.9639 | 0.9938 | 4 | 90.92 |

Aggregate means (`models.bilstm.aggregate`): **P 0.9719 ± 0.0015, R 0.9428 ± 0.0164,
F1 0.9571 ± 0.0077**, accuracy 0.9680 ± 0.0055, ROC-AUC 0.9942, PR-AUC 0.9905.
Best-validation profile per seed (`per_seed[*].extra`): seed 42 P 0.9730 / R 0.9711 /
F1 0.9720; seed 1 P 0.9847 / R 0.9297 / F1 0.9564; seed 7 P 0.9740 / R 0.9393 /
F1 0.9564. Recorded peak memory per seed: CPU RSS 2,389–2,554 MB, peak CUDA
166.52 MB (identical for all three seeds, as recorded).

---

## 3. What is NOT recorded anywhere (decisions / checks needed before launch)

1. **The exact historical command line is NOT recorded, and the one surviving candidate contradicts the stored config.** `notebooks/kaggle_run.ipynb:386` documents
   `python scripts/run_baselines.py --models bilstm --seeds 42 1 7 --epochs 8 --emb_dim 200 --hidden 128 --layers 2 --max_len 256 --output_dir /kaggle/working/results/baselines`
   — hidden **128** and max_len **256**, against the stored hidden **64** / max_len
   **128** in `tuning.json` and every per-seed `extra`. The registry says the same
   (E08 `command`: "Cell 10 as documented (hidden 128 / epochs 8 / max_len 256) does
   NOT match stored config … actual producing invocation not recorded"). **Decision
   taken in this plan: the stored config wins.** The §5 command uses hidden 64 /
   max_len 128 and is therefore a RECONSTRUCTION from the records, not a verbatim
   replay of a recorded invocation. This must be stated in the run log. No owner
   decision is needed beyond approving this plan — but nobody may "correct" the
   command back to the notebook's hidden 128 / max_len 256.
2. **Historical `--output_dir` is ambiguous.** The metrics live in
   `results/baselines/baseline_results.json` while the artefact path is recorded as
   `results/bilstm/best_bilstm.pt`, and `results/bilstm/` today contains no
   `baseline_results.json` (only `tuning.json`, `faithfulness.json`,
   `alpha_ablation.json`, `multimodal_eval.json`, `explanations/`). The run that
   produced the metrics and the run (or move) that placed the artefact cannot be
   separated from the records. Irrelevant to E51 — it uses a NEW output directory
   (§9) — recorded here so nobody treats either historical path as proven.
3. **Which seed's model was saved as `best_bilstm.pt` is NOT recorded verbatim.** No
   "Best bilstm model (seed …, val F1 …) saved" log line exists anywhere in the repo
   (grep over `*.md`/`*.json`/`*.log`/`*.txt`, 2026-12-03). **Inference (not fact):**
   seed **42**, because the best-seed rule (`run_baselines.py:545`–`551`, "best
   validation F1, ties go to the lowest seed"; `decision.md:175`) applied to the
   stored histories gives seed 42 val F1 0.9720 against 0.9564 / 0.9564 for seeds 1
   and 7. E51 re-derives its own best seed from its own validation scores; the
   inference must never be cited as a recorded fact.
4. **Code state at the historical run is not pinned.** `weight_decay`, the optimizer,
   the early-stopping rule, and the architecture are known only from the CURRENT
   code. The working tree is currently dirty (20 modified tracked files at
   2026-12-03, including `src/phishing_xai/baselines.py` and
   `scripts/run_baselines.py`). **Pre-flight requirement (§10):** record `git
   rev-parse HEAD` plus `git status --short` / `git diff --stat` of the exact tree
   packaged for Kaggle, and re-verify the §2 values (TorchTrainConfig defaults,
   `train_torch_classifier`, `BiLSTMClassifier`) in THAT packaged copy. If any of
   those functions changed since this plan was written, stop and re-derive §2.
5. **Kaggle library versions at retrain time will differ from the original.** Original
   (registry `execution_environment_recorded`): Python 3.13.16, torch 2.11.0+cu130,
   transformers 5.20.2, scikit-learn 1.6.1, Kaggle Tesla T4. Record whatever the
   current Kaggle image ships at run time in the run log; transformers is irrelevant
   to BiLSTM (no HF model is loaded), torch minor-version drift is a known source of
   small numeric differences. No decision needed — recording is mandatory.
6. **NLTK WordNet must be present, or the run silently trains on different data.**
   Training uses the balanced train split (see §6); balancing needs WordNet
   (`src/phishing_xai/augment.py:52`, `wordnet.synsets`), and only the `stopwords`
   corpus is downloaded by the code (`augment.py:19`–`20`). If WordNet is missing,
   `_balanced_train` (`run_baselines.py:186`–`196`) falls back to the UNBALANCED
   split with only a warning. **Pre-flight requirement (§10):** prove WordNet works
   before launching; if it does not, stop — an unbalanced-split run is not a
   faithful retrain and must not be labelled E51.
7. **Where the retrained artefact should ultimately live is NOT decided here.**
   Placement into the historical path `results/bilstm/best_bilstm.pt` (the path the
   latency/explanation scripts default to) is a SEPARATE owner decision AFTER the
   §11 acceptance checks pass. E51 writes only to the new directory (§9).
8. **Scope: training + test evaluation only.** Robustness (`--robustness`),
   faithfulness (`--faithfulness`), error analysis (`--analysis`), OOD, and
   multimodal evals are NOT in the retrain command — the historical per-seed records
   contain none of those keys. They are separate Phase 2 steps (Priorities 2 and 5)
   that run after the checkpoint exists.

---

## 4. Training entry point (verified by reading the code; nothing executed)

- **Entry point:** `scripts/run_baselines.py`, `--models bilstm` branch
  (`:486`–`512`). It builds a `TorchTrainConfig` from the CLI flags, calls
  `build_torch_baseline("bilstm", …)` (`src/phishing_xai/baselines.py:1070`), then
  evaluates on the test split, measures CPU latency (model moved to CPU first, move
  asserted) and GPU latency if CUDA is available, fits the validation threshold,
  saves per-seed `bilstm_seed<seed>_test_pred.npy` / `_test_prob.npy`
  (`run_baselines.py:555`–`556`), and after the per-model loop saves the
  best-validation-seed model via `save_baseline_model` to
  `<output_dir>/best_bilstm.pt` (`run_baselines.py:561`–`574`). Artefact format:
  `torch.save` dict `{format: "phishing_xai.baseline.v1", kind: "bilstm", config,
  state_dict, tokenizer: {word2idx, max_vocab, max_len}, n_params, extra}`
  (`baselines.py:1177`–`~1260`), loadable with `load_baseline_model`.
- **Code path exists and is runnable in principle:** all of the above was read on
  2026-12-03 at HEAD `6a23709` plus the current working-tree modifications. The
  `--help` surface and the flags used in §5 all exist in `parse_args`
  (`run_baselines.py:80`–`129`). No training command was run from this machine
  (CPU-only; no GPU here), so runnability is a code-reading judgement, not a test:
  the one thing that cannot be verified from here is Kaggle-side behaviour
  (WordNet availability, current image versions, T4 execution). Those are §10
  pre-flight items, not assumptions.
- **Do NOT use `scripts/tune_bilstm.py` for E51.** Tuning already ran (10 trials,
  §2.3); re-running it would spend GPU quota to re-derive a config already recorded.
- **Do NOT use the notebook's Cell 10 command** — see §3, item 1.

---

## 5. Exact commands

Run from the repo root on Kaggle, GPU session (accelerator GPU T4 x2), Internet ON
(WordNet + pip if needed). One invocation for all three seeds — this is required,
not a preference: the best-seed artefact selection (`run_baselines.py:545`–`551`)
only compares seeds inside a single invocation. Per-seed invocations would each
overwrite `best_bilstm.pt` with that seed alone, and the final file would be seed 7's
model regardless of validation score.

### 5.1 The run (single 3-seed command)

```bash
python scripts/run_baselines.py --models bilstm --seeds 42 1 7 \
  --epochs 8 --emb_dim 200 --hidden 64 --layers 2 --dropout 0.5 \
  --lr 0.002 --max_len 128 --max_vocab 30000 --batch_size 16 --patience 3 \
  --output_dir results/bilstm_retrain --no_merge
```

Flag-by-flag: `--epochs 8`, `--emb_dim 200`, `--max_vocab 30000`, `--patience 3`
equal the CLI defaults (`run_baselines.py:93`–`102`) and are passed explicitly so
the run log records them; `--hidden 64`, `--max_len 128`, `--dropout 0.5`,
`--lr 0.002`, `--batch_size 16` are the tuned overrides (defaults would be 128 /
256 / 0.3 / 1e-3 / 32 — using defaults would train the WRONG model). `--no_merge`
with a fresh output directory guarantees no historical file is merged in or
overwritten. No `--robustness`, `--faithfulness`, `--analysis`, `--ood_csv`,
`--eval_csv`, `--checkpoint`: none of those were in the historical run.

### 5.2 Per-seed commands (recovery / debugging ONLY — not the real run)

If a seed fails and must be re-run alone, use a SEPARATE output directory per seed
(a same-directory re-run with `--no_merge` would overwrite the other seeds'
`baseline_results.json`; a same-directory re-run without it would merge, but would
still overwrite `best_bilstm.pt` with that seed alone). Example for seed 42:

```bash
python scripts/run_baselines.py --models bilstm --seeds 42 \
  --epochs 8 --emb_dim 200 --hidden 64 --layers 2 --dropout 0.5 \
  --lr 0.002 --max_len 128 --max_vocab 30000 --batch_size 16 --patience 3 \
  --output_dir results/bilstm_retrain_seed42 --no_merge
```

(Seeds 1 and 7: same command with `--seeds 1` /
`--output_dir results/bilstm_retrain_seed1`, and `--seeds 7` /
`--output_dir results/bilstm_retrain_seed7`.) After per-seed recovery runs, the
best-seed artefact must be chosen MANUALLY by comparing the three validation F1s
and copying the winner to `best_bilstm.pt` in the merged directory — the script
cannot do it across invocations. Record that manual step in the run log if it happens.

---

## 6. Inputs

- **Data:** `data/Phishing_Email.csv` (default `--data_path`), with
  `results/splits.json` (default `--splits_path`). Both must be present in the Kaggle
  session at the repo-relative paths above, exactly as in the original kernel setup.
  Splits (`results/splits.json:2`–`23`): 18,650 raw rows → 17,513 retained after
  cleaning (−16 nulls, −533 conflicting, −585 exact duplicates); train **11,215**
  (safe 7,039 / phishing 4,176), val **2,803** (1,765 / 1,038), test **3,495**
  (2,173 / 1,322). `load_splits` (`baselines.py:141`) rebuilds the splits from the
  manifest indices and raises on any size/label-distribution mismatch — a wrong CSV
  or wrong splits file fails loudly instead of silently training on different data.
- **Training data actually used:** the BALANCED train split. `_balanced_train`
  (`run_baselines.py:440`, `:186`–`196`) applies `balance_training_data`
  (`src/phishing_xai/augment.py:67`–`92`, synonym augmentation, replace_ratio 0.2):
  2,863 augmented phishing samples, final balanced train size **14,078**
  (`results/splits.json:10`–`11`). Validation and test are never augmented. This is
  why §3 item 6 (WordNet) is a stop condition, not a footnote.
- **Code:** the repo tree as packaged for Kaggle — see §3 item 4 for the
  state-recording requirement. `model.py` and `faithfulness.py` are not touched by
  this plan and are not needed by the retrain path.

---

## 7. Environment

| Item | Original (E08) | E51 requirement |
|---|---|---|
| Hardware | Kaggle Tesla T4 (`experiment_registry.json` `execution_environment_recorded.platform`) | **Same: Kaggle GPU T4 x2**, the only free GPU tier (T4 ×2, 16 GB each). The model is tiny (6.2M params, peak CUDA 166.52 MB recorded) — GPU type matters for comparability and for the recorded latencies, not for fit. |
| Python / torch / sklearn | Python 3.13.16, torch 2.11.0+cu130, transformers 5.20.2, scikit-learn 1.6.1 | Record whatever the current Kaggle image ships; do NOT pin or reinstall torch (see `requirements-kaggle.txt` header: reinstalling torch "would waste time and can break the preinstalled stack"). `pip install -r requirements-kaggle.txt` for the remaining minimums if the image is older than the floors. |
| CPU / RAM | Not recorded per se; recorded peak CPU RSS 2,389–2,554 MB | Any Kaggle GPU session exceeds the recorded peak by an order of magnitude; no special RAM request. |
| Local machine | — | **Not usable for E51: this machine is CPU-only** (registry `local_environment`: `cuda_available: false`, torch 2.15.0+cpu). Do not attempt the retrain here, not even as a smoke run — a CPU run would be a different execution environment and would still consume hours. |

---

## 8. GPU requirements, expected time, and Kaggle quota

### 8.1 Time basis (verified, not estimated from first principles)

The figure **135.80 s mean per run** is the recorded aggregate in
`baseline_results.json` `models.bilstm.aggregate.train_seconds`
(`"mean": 135.79947025866662`, `"std": 38.88197920406611`, `"n": 3` — file line
113493). Per-seed `train_seconds` (outer, around `build_torch_baseline`, including
tokenizer fit): seed 42 **159.38 s**, seed 1 **157.10 s**, seed 7 **90.92 s**
(`per_seed[*].train_seconds`; seed-42 line 99101). Sum: **407.40 s ≈ 6.8 min** of
training for all three seeds. The inner training-loop times
(`per_seed[*].extra.train_info.train_seconds`: 157.51 / 155.48 / 89.31 s, mean
134.10 s) are 1–2 s per seed lower; the plan uses the outer figure because it is
what the aggregate — and this estimate — is built on.

### 8.2 Expected time for E51

| Item | Estimate | Basis / assumption |
|---|---|---|
| Training, 3 seeds | **~7 min** (407 s at the historical mean) | §8.1. Worst case if early stopping never fires (all 8 epochs): scale by 8/7 → ~470 s, ~8 min. Early stopping fired at epochs 7/7/4 historically; expect 4–7 epochs per seed. |
| Test evaluation + CPU/GPU latency + threshold fit + artefact save | **~3–5 min** | Not separately recorded historically; the per-seed outer `train_seconds` excludes it. Latency timing alone is 200 emails × 2 devices per seed plus test-set scoring (3,495 emails). |
| Session setup (repo + data attach, dependency check, WordNet pre-flight) | **~5 min** | Assumes the Kaggle notebook/kernel setup mirrors the original kernels; longer on first setup. |
| **Total GPU-session wall clock** | **~15–20 min** | Sum of the above, rounded up. Session cap is 12 h — not a constraint. |
| **Quota consumed** | **~0.25–0.35 GPU-hours** | 15–20 wall-clock minutes on T4 x2. Quota counts while the GPU session is open, not only while training runs — shut the session down (or stop the kernel) promptly after downloading the outputs; do not leave an idle GPU session open. |

### 8.3 Quota check (mandatory, live, immediately before launch)

No repo file records the account's remaining Kaggle GPU quota — it can only be read
live. Before launch, run `kaggle quota` (or Kaggle Settings → GPU Quota) and record
the remaining hours in the run log. Context only (external, Kaggle's published
policy as quoted in November 2026 guides, NOT a repo record): the free weekly GPU
quota is about **30 GPU-hours**, resetting Saturday 00:00 UTC, and one wall-clock
hour on T4 x2 consumes one quota hour even though two GPUs are attached. Treat 30
as the approximate pool size, not as a guarantee: the live check is the authority,
and the run needs only ~0.3 hours of it. **If the live remaining quota is below 1
GPU-hour, do not launch** — the margin is too thin for a re-run if a seed fails.
E51 must not be combined with any other GPU work in the same session without a
separate approval for that work.

---

## 9. Output paths (nothing historical is overwritten)

On Kaggle, `resolve_output_dir` (`baselines.py:117`–`129`) redirects the relative
`--output_dir results/bilstm_retrain` under `/kaggle/working`, so the run writes to
**`/kaggle/working/results/bilstm_retrain/`**:

| File | Contents |
|---|---|
| `baseline_results.json` | NEW file: the E51 3-seed results only. Must NOT be merged into or overwrite `results/baselines/baseline_results.json`. |
| `best_bilstm.pt` | NEW artefact: best-validation-seed model (format `phishing_xai.baseline.v1`). The historical `results/bilstm/best_bilstm.pt` path is NOT written to. |
| `bilstm_seed42_test_pred.npy`, `bilstm_seed1_test_pred.npy`, `bilstm_seed7_test_pred.npy` | Per-seed test predictions (n=3,495 each). |
| `bilstm_seed42_test_prob.npy`, `bilstm_seed1_test_prob.npy`, `bilstm_seed7_test_prob.npy` | Per-seed test probabilities (n=3,495 each). |
| Run log / console output | Save the full log: it carries the "Balancing training data" line, the per-epoch val lines, the "Best bilstm model (seed …, val F1 …) saved -> …" line, and the library versions. |

**Download before the session ends** (Kaggle sessions are ephemeral) into local
staging **`~/workspace/kaggle_downloads/bilstm_retrain/`** (outside the repo — the
established precedent for Kaggle downloads; nothing can be committed by accident
from there). Record SHA-256 of every downloaded file in the staging manifest; the
`.pt` is covered by `.gitignore` (`*.pt`), so it will stay untracked by design.
**Repo placement is a separate, owner-approved step after §11 passes:** copy into
the NEW directory `results/bilstm_retrain/` (never into `results/bilstm/` and never
over `results/baselines/baseline_results.json`). Placement into the historical path
`results/bilstm/best_bilstm.pt` needs its own explicit decision (§3 item 7).

---

## 10. Pre-flight checks (run in order; any FAIL stops the launch)

1. **Gate:** owner approval for this E51 run, naming the GPU config and quota — see the gating box at the top. No approval, no launch.
2. **Quota:** live `kaggle quota` / Settings → GPU Quota, remaining ≥ 1 GPU-hour (§8.3). Record the number.
3. **Accelerator:** Kaggle session shows GPU T4 x2; `nvidia-smi` confirms a Tesla T4. (The original runs used a Tesla T4; a different GPU would make the latency comparison invalid.)
4. **Inputs present:** `data/Phishing_Email.csv` and `results/splits.json` exist at the repo-relative paths; `load_splits` validation will re-check sizes, but confirm presence before starting the GPU clock.
5. **WordNet works:** `python -c "from nltk.corpus import wordnet; print(len(wordnet.synsets('test')))"` returns a non-zero count (run `nltk.download('wordnet')` first if it fails; Internet must be ON). If WordNet cannot be made to work, STOP — do not accept the unbalanced-split fallback.
6. **Code state recorded:** `git rev-parse HEAD` and `git status --short` / `git diff --stat` of the packaged tree; re-verify `TorchTrainConfig` defaults, `train_torch_classifier`, and `BiLSTMClassifier` in the packaged copy against §2. Record the outputs in the run log.
7. **Config echo:** the command in §5.1 is the one executed — hidden 64, max_len 128, dropout 0.5, lr 0.002, batch 16, epochs 8, patience 3. If any flag differs, stop and reconcile against §2 before proceeding.
8. **Output directory is fresh:** `results/bilstm_retrain/` does not already contain a `baseline_results.json` or `best_bilstm.pt` from an earlier attempt. If it does, move the old contents aside (do not delete) and note it, or use a new directory name.

---

## 11. Acceptance checks after training

E51 is a NEW experiment. Its results are COMPARED to the historical values, never
assumed equal to them. All checks below are performed on the downloaded outputs,
before any repo placement.

### 11.1 Run integrity

- [ ] All three seeds completed; no `status: "NOT RUN YET"` entries in the new `baseline_results.json`.
- [ ] `n_params == 6,236,034` and `size_mb ≈ 23.7886` for every seed. Any other count means the wrong architecture ran — stop.
- [ ] `epochs_run` ≤ 8 for every seed (expect 4–7; early stopping should have fired). A seed at exactly 8 epochs with no early stop is not a failure, but note it.
- [ ] The "Balancing training data" log line is present and the balanced train size is 14,078 (2,863 augmented). If the log shows the unbalanced fallback instead, the run is INVALID as a retrain — discard and re-run with WordNet fixed.
- [ ] The "Best bilstm model (seed …, val F1 …) saved -> …" log line exists; the saved seed is the highest validation F1 of the three (ties: lowest seed).
- [ ] Artefact loads: `load_baseline_model(<new best_bilstm.pt>)` succeeds, reports kind `bilstm`, format `phishing_xai.baseline.v1`, and its predictions on the test split reproduce the saved `bilstm_seed<best>_test_pred.npy` exactly. Record its SHA-256.
- [ ] Per-seed `y_pred`/`y_prob` lengths are 3,495 each; `y_prob` rows sum to 1.

### 11.2 Metric comparison targets (historical values — compare, do not assume)

| Metric (test, threshold 0.5, n=3,495) | Historical seed 42 | Historical seed 1 | Historical seed 7 | Historical 3-seed mean |
|---|---|---|---|---|
| Precision | 0.9702 | 0.9725 | 0.9731 | **0.9719 ± 0.0015** |
| Recall | 0.9614 | 0.9365 | 0.9304 | **0.9428 ± 0.0164** |
| F1 | 0.9658 | 0.9541 | 0.9513 | **0.9571 ± 0.0077** |
| Accuracy | 0.9742 | 0.9660 | 0.9639 | 0.9680 ± 0.0055 |
| ROC-AUC | 0.9955 | 0.9934 | 0.9938 | 0.9942 |

Report the E51 value beside each historical value with the delta. Reading the
deltas: the historical inter-seed spread is itself about 1.5 F1 points (0.9513–
0.9658), and GPU nondeterminism at the tenth-of-a-point level was already observed
in tuning (§1). A per-seed delta inside that spread is consistent with noise and
needs no explanation. A delta BEYOND the historical inter-seed spread on any headline
metric (precision, recall, F1), or a seed whose metrics fall outside the historical
per-seed range on all three at once, needs investigation before the new checkpoint is
trusted — check the §10 pre-flight items first (wrong flags, unbalanced split,
different torch version), then report to the owner. Do not "fix" a delta by
re-running seeds until the numbers match: that is selection on the test set.

### 11.3 What acceptance does and does not mean

Passing §11.1–§11.2 means: a genuine tuned-config BiLSTM checkpoint exists again,
its metrics are on file, and it can be used for re-scoring (robustness, OOD,
multimodal, faithfulness re-runs — all separate steps). It does NOT mean E08 is
"reproduced": E08's weights are still gone, and E51's numbers are E51's numbers.
The paper and presentation are frozen for the 3 December talk and are NOT updated
from E51 in this phase; any paper change from E51 goes through the post-presentation
paper-correction batch with its own approval.

---

## 12. What happens to the stored BiLSTM explanation time (1.87 s/email) and D7

**The retrain does not, by itself, change anything about the stored 1.87 s/email
figure. The historical figure stays flagged until a checkpoint-backed measurement
exists. The retrain is only the step that makes such a measurement possible.**

The facts, verified 2026-12-03:

- The stored figure is BiLSTM LITA-IG **median 1.8724 s/email** (mean 1.7125, std
  0.4875, n=10, `lime_samples=1000`, method `lime_ig`, emails email_1/17/18/25/27/
  29/30/37/42/44) in `results/rerun_latency/latency_explain_time.json`
  (`explanation_seconds_per_email.bilstm_lita_ig`), from kernel
  `phishing-xai-rerun-latency`, 2026-11-19 18:30 UTC. It is quoted in
  `results/RESULTS.md:78` and `:49` ("BiLSTM is fastest (1.87 s/email)") and in the
  system-complexity verdict/paper.
- **Provenance defect (D7, closure report §5/§6):** the explanation entry in that
  JSON carries NO checkpoint field and NO fitted/refit flag (the `"checkpoint":
  "results/bilstm/best_bilstm.pt"` strings in the file belong to the four latency
  entries, not to the explanation entries — verified by grep, 2026-12-03). The
  kernel ran the committed version of `scripts/run_latency_explain_time.py` (HEAD
  `6a23709`), whose explanation section called `load_scorer("bilstm",
  checkpoint=args.bilstm_checkpoint)` (`HEAD:run_latency_explain_time.py:266`).
  `load_scorer` (`baselines.py:2790`–`2822`) does NOT raise for a missing BiLSTM
  checkpoint: it silently trains a fresh **3-epoch untuned** BiLSTM on the real
  train split and returns it. So from the file alone it is UNVERIFIABLE whether the
  1.87 s/email was measured on the tuned checkpoint or on a silent 3-epoch refit.
  The latency values in the same file (BiLSTM GPU 8.37 / CPU 19.90 ms) are NOT
  implicated — they went through the safe `load_baseline_model` path
  (`run_latency_explain_time.py:181`), which raises on a missing artefact.
- **The D7 fix already exists in the working tree but is NOT committed.** The
  current working-tree `scripts/run_latency_explain_time.py:266`–`280` now loads
  via `load_baseline_model` + `BaselineScorer` with a comment stating it "must
  NEVER fall through to the load_scorer bilstm path" (25 insertions, 5 deletions
  vs HEAD; the file is among the 20 currently modified tracked files). The
  committed HEAD version still has the silent-fit call.
- **What E51 enables, in order:** (1) E51 produces a real checkpoint; (2) AFTER
  §11 passes AND the D7 fix is in the code actually run (working-tree version, or
  the fix committed first — an owner decision outside this plan), re-run the
  explanation timing against the NEW checkpoint on the same 10 emails with
  `lime_samples=1000`, and record the new median with the checkpoint path and
  SHA-256 in the output; (3) only then can the 1.87 s/email figure be replaced or
  confirmed. Until step (2) exists, **keep quoting the stored figure as flagged /
  provenance-unverified wherever it appears, and do not edit the paper now**.
- Note the competing CPU latency values for the record: the original run's
  per-seed `latency_cpu_ms` medians (~8.1–8.7 ms, `baseline_results.json`) differ
  from the rerun-kernel canonical 19.90 ms (`RESULTS.md:78`). E51 re-measures
  latency as part of its run; the new values are additional evidence for resolving
  that gap, not a verdict on it.

---

## 13. After the retrain (out of scope here, listed so the sequence is clear)

1. Download + hash + §11 acceptance checks (this plan).
2. Owner decision: repo placement (§9) and whether the artefact goes to the
   historical path `results/bilstm/best_bilstm.pt` (§3 item 7).
3. Register E51 in `experiment_registry.json` (new entry; E08 untouched) and record
   the run in `decision.md` / `results/RESULTS.md` — owner-approved edits, not part
   of the retrain itself.
4. Re-measure BiLSTM latency and explanation time against the new checkpoint with
   the D7-fixed script (§12) — this is what can eventually close the 1.87 s/email
   provenance question.
5. Re-run the checkpoint-dependent Phase 2 items (robustness, OOD, multimodal,
   faithfulness) per `PHASE2_PLAN.md` priorities — each needs its own go-ahead.

---

## 14. Sources consulted (all read 2026-12-03; nothing executed)

- `results/bilstm/tuning.json` — 10-trial tuning record, best trial 9 (`:1`–`:36`)
- `results/baselines/baseline_results.json` — `models.bilstm.per_seed[*]` and
  `.aggregate` (per-seed `train_seconds` seed 42 at line 99101; aggregate
  `train_seconds.mean` 135.79947025866662 at line 113493; `extra.emb_dim` seed 42 at
  line 70736)
- `results/RESULTS.md:31` (tuning ran; best config), `:47` (3-seed means, verdict),
  `:78` (latency + explanation times), `:49` (1.87 s/email in the generalised assessment)
- `results/splits.json:2`–`23` (counts, label distributions, augmentation +2,863 → 14,078)
- `results/rerun_latency/latency_explain_time.json` — latency entries (with
  `checkpoint` fields) and `bilstm_lita_ig` explanation entry (median 1.8724, no
  checkpoint field)
- `results/reproducibility_phase1/experiment_registry.json` — E08 (`:291`), E01–E50
  inventory (E51 free), `execution_environment_recorded` (Kaggle Tesla T4, Python
  3.13.16, torch 2.11.0+cu130, transformers 5.20.2, sklearn 1.6.1),
  `local_environment` (CPU-only, torch 2.15.0+cpu)
- `results/reproducibility_phase1/PHASE2_PLAN.md:12` (retrain decision), `:5`, `:73`
  (ordering + quota/go-ahead rules)
- `/tmp/phase1_closure_report.md` §2–§4 (checkpoint inventory, parameter counts,
  sizes) and §5–§6 (D7 finding, BiLSTM unrecoverable conclusion)
- `scripts/run_baselines.py` — flags (`:80`–`129`), bilstm branch (`:486`–`512`),
  best-seed save (`:545`–`574`), `_balanced_train` (`:186`–`196`, `:440`)
- `src/phishing_xai/baselines.py` — `DEFAULT_SEEDS` (`:79`), `resolve_output_dir`
  (`:117`), `load_splits` (`:141`), `SimpleTokenizer` (`:614`), `BiLSTMClassifier`
  (`:662`), `TorchTrainConfig` (`:736`–`750`), `train_torch_classifier` (`:767`),
  `build_torch_baseline` (`:1070`), `save_baseline_model` (`:1177`),
  `select_best_bilstm_trial` (`:1912`), `load_scorer` silent-fit branch
  (`:2790`–`2822`)
- `scripts/tune_bilstm.py` — search space (`:60`–`68`), tuning driver
- `src/phishing_xai/augment.py:67`–`92` (`balance_training_data`), `:19`–`20`
  (only `stopwords` downloaded), `:52` (WordNet use)
- `scripts/run_latency_explain_time.py` — HEAD version `:266` (`load_scorer` call);
  working-tree version `:266`–`280` (D7 fix, `load_baseline_model`); defaults
  `:109` (`--bilstm_checkpoint` default `results/bilstm/best_bilstm.pt`)
- `notebooks/kaggle_run.ipynb:386` — documented (contradicting) BiLSTM command
- `decision.md:169`–`181` (save/load design, best-seed rule, Kaggle `--output_dir
  results/bilstm` note), `:157` (tuning driver)
- `requirements-kaggle.txt` (Kaggle minimums; do not reinstall torch)
- Kaggle free-GPU quota context (§8.3): Kaggle's published policy as quoted in
  November 2026 guides — ~30 GPU-hours/week, reset Saturday 00:00 UTC, 1 wall-clock
  hour on T4 x2 = 1 quota hour. External context only; the live quota check is
  authoritative.

**What this plan deliberately does NOT contain:** no training launch, no quota
spend, no commit/push/merge, no paper or presentation edit, no change to
`model.py` or `faithfulness.py`, no checkpoint download or handling. One new file
only: this plan.
