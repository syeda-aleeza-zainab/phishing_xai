# Stage B — Metric Recomputation (Phase 1, Reproducibility Audit)

Repo: `/home/hatch/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`,
HEAD `6a23709`. Method: metrics recomputed directly from stored predictions against
labels rebuilt from `data/Phishing_Email.csv` + `results/splits.json` with the repo's
own `load_splits` (read-only rebuild). Formulas were implemented independently in
`recompute_metrics.py` (manual counts for accuracy / precision / recall / F1 /
confusion matrix; sklearn only for ROC-AUC / PR-AUC). No training, no model loading,
no checkpoint substitution, no Git operations. Full-precision values for every record
are in `reproduction_results.json` (910 records).

Paper values below are the 4-decimal figures as printed in `results/RESULTS.md`
(§§3–4, 6–7, 11) and `PAPER_CORRECTIONS.md:9`. "Stored" is the value in the JSON
record named in the source column. Status: **exact** means recomputed − stored is
0 to within 1e-9; **within rounding** means within 5e-5 (consistent with 4-dp
rounding); **differs** means larger. There are no "differs" records at all.

## Verdict in one paragraph

Everything that can be checked from stored predictions reproduces. 903 of 910
records are exact, 5 are within rounding (all five are RoBERTa against the 4-dp
rounded `results/metrics.json`), and the only two non-clean records both describe
the same defect: **the stored RoBERTa "3-seed aggregate" is invalid** — its three
per-seed entries are byte-identical copies of the single seed-42 evaluation.
No result was unreproducible for missing predictions: every headline model has
stored test predictions (embedded in `results/baselines/baseline_results.json`),
every OOD set has prediction CSVs, and every multimodal fusion has per-row scores.

## 1. Headline text results (test n = 3,495; threshold 0.5)

Stored values are the 3-seed means (sample std, ddof=1 — verified, see §4) except
RoBERTa and CNN, which are single-seed (seed 42). Full precision is in the JSON;
the table shows 6 decimals.

| Model | Metric | Paper | Stored | Recomputed | Diff vs paper | Status |
|---|---|---|---|---|---|---|
| RoBERTa (seed 42) | Accuracy | 0.9854 | 0.985408 | 0.985408 | +0.000008 | exact |
| RoBERTa (seed 42) | Precision | 0.9690 | 0.969004 | 0.969004 | +0.000004 | exact |
| RoBERTa (seed 42) | Recall | 0.9932 | 0.993192 | 0.993192 | −0.000008 | exact |
| RoBERTa (seed 42) | F1 | 0.9809 | 0.980949 | 0.980949 | +0.000049 | exact |
| RoBERTa (seed 42) | ROC-AUC | 0.9986 | 0.998627 | 0.998627 | +0.000027 | exact |
| TF-IDF+SVC (3 seeds) | Accuracy | 0.9889 | 0.988937 | 0.988937 | +0.000037 | exact |
| TF-IDF+SVC (3 seeds) | Precision | 0.9820 | 0.981973 | 0.981973 | −0.000027 | exact |
| TF-IDF+SVC (3 seeds) | Recall | 0.9889 | 0.988906 | 0.988906 | +0.000006 | exact |
| TF-IDF+SVC (3 seeds) | F1 | 0.9854 | 0.985427 | 0.985427 | +0.000027 | exact |
| TF-IDF+SVC (3 seeds) | ROC-AUC | 0.9992 | 0.999244 | 0.999244 | +0.000044 | exact |
| TF-IDF+LR (3 seeds) | Precision | 0.9701 | 0.970143 | 0.970143 | +0.000043 | exact |
| TF-IDF+LR (3 seeds) | Recall | 0.9831 | 0.983106 | 0.983106 | +0.000006 | exact |
| TF-IDF+LR (3 seeds) | F1 | 0.9766 | 0.976579 | 0.976579 | −0.000021 | exact |
| TF-IDF+LR (3 seeds) | Accuracy | — | 0.982165 | 0.982165 | — | exact |
| TF-IDF+LR (3 seeds) | ROC-AUC | — | 0.998091 | 0.998091 | — | exact |
| DistilBERT (3 seeds) | Precision | 0.9890 ± 0.0022 | 0.988968 ± 0.002207 | 0.988968 ± 0.002207 | −0.000032 | exact |
| DistilBERT (3 seeds) | Recall | 0.9476 ± 0.0122 | 0.947554 ± 0.012158 | 0.947554 ± 0.012158 | −0.000046 | exact |
| DistilBERT (3 seeds) | F1 | 0.9678 ± 0.0054 | 0.967783 ± 0.005356 | 0.967783 ± 0.005356 | −0.000017 | exact |
| DistilBERT (3 seeds) | Accuracy | — | 0.976156 | 0.976156 | — | exact |
| DistilBERT (3 seeds) | ROC-AUC | 0.9983 | 0.998283 | 0.998283 | −0.000017 | exact |
| BiLSTM tuned (3 seeds) | Precision | 0.9719 ± 0.0015 | 0.971945 ± 0.001516 | 0.971945 ± 0.001516 | +0.000045 | exact |
| BiLSTM tuned (3 seeds) | Recall | 0.9428 | 0.942763 | 0.942763 | −0.000037 | exact |
| BiLSTM tuned (3 seeds) | F1 | 0.9571 | 0.957075 | 0.957075 | −0.000025 | exact |
| BiLSTM tuned (3 seeds) | Accuracy | — | 0.968050 | 0.968050 | — | exact |
| BiLSTM tuned (3 seeds) | ROC-AUC | — | 0.994226 | 0.994226 | — | exact |
| CNN (seed 42) | Precision | 0.9732 | 0.973201 | 0.973201 | +0.000001 | exact |
| CNN (seed 42) | Recall | 0.9614 | 0.961422 | 0.961422 | +0.000022 | exact |
| CNN (seed 42) | F1 | 0.9673 | 0.967275 | 0.967275 | −0.000025 | exact |
| CNN (seed 42) | Accuracy | — | 0.975393 | 0.975393 | — | exact |
| CNN (seed 42) | ROC-AUC | — | 0.996884 | 0.996884 | — | exact |

"—" in the Paper column means the paper does not print that figure as a headline
value; the stored and recomputed values still agree exactly. All "diff vs paper"
values are within 4-dp rounding (±0.00005). Sources: stored values from
`results/baselines/baseline_results.json` (per-seed metrics and aggregates);
RoBERTa also cross-checked against `results/metrics.json` (see §4).

### Per-seed recomputed values (all exact against stored)

| Model | Seed | Accuracy | Precision | Recall | F1 | ROC-AUC | Confusion [[TN, FP], [FN, TP]] |
|---|---|---|---|---|---|---|---|
| RoBERTa | 42 | 0.985408 | 0.969004 | 0.993192 | 0.980949 | 0.998627 | [[2131, 42], [9, 1313]] |
| TF-IDF+SVC | 42 | 0.988269 | 0.981941 | 0.987141 | 0.984534 | 0.999260 | [[2149, 24], [17, 1305]] |
| TF-IDF+SVC | 1 | 0.989413 | 0.982720 | 0.989410 | 0.986054 | 0.999283 | [[2150, 23], [14, 1308]] |
| TF-IDF+SVC | 7 | 0.989127 | 0.981259 | 0.990166 | 0.985693 | 0.999190 | [[2148, 25], [13, 1309]] |
| TF-IDF+LR | 42 | 0.980830 | 0.970743 | 0.978820 | 0.974765 | 0.998148 | [[2134, 39], [28, 1294]] |
| TF-IDF+LR | 1 | 0.982833 | 0.970194 | 0.984871 | 0.977477 | 0.998033 | [[2133, 40], [20, 1302]] |
| TF-IDF+LR | 7 | 0.982833 | 0.969494 | 0.985628 | 0.977494 | 0.998091 | [[2132, 41], [19, 1303]] |
| DistilBERT | 42 | 0.980544 | 0.986801 | 0.961422 | 0.973946 | 0.998651 | [[2156, 17], [51, 1271]] |
| DistilBERT | 1 | 0.974249 | 0.988889 | 0.942511 | 0.965143 | 0.998453 | [[2159, 14], [76, 1246]] |
| DistilBERT | 7 | 0.973677 | 0.991214 | 0.938729 | 0.964258 | 0.997746 | [[2162, 11], [81, 1241]] |
| BiLSTM | 42 | 0.974249 | 0.970229 | 0.961422 | 0.965805 | 0.995484 | [[2134, 39], [51, 1271]] |
| BiLSTM | 1 | 0.965951 | 0.972506 | 0.936460 | 0.954143 | 0.993399 | [[2138, 35], [84, 1238]] |
| BiLSTM | 7 | 0.963948 | 0.973101 | 0.930408 | 0.951276 | 0.993795 | [[2139, 34], [92, 1230]] |
| CNN | 42 | 0.975393 | 0.973201 | 0.961422 | 0.967275 | 0.996884 | [[2138, 35], [51, 1271]] |

False positives / false negatives (seed 42): RoBERTa FP 42 / FN 9; TF-IDF+SVC
FP 24 / FN 17; TF-IDF+LR FP 39 / FN 28; DistilBERT FP 17 / FN 51; BiLSTM FP 39 /
FN 51; CNN FP 35 / FN 51. Per-class (Safe / Phishing) precision, recall and F1
for every seed are in `reproduction_results.json` (records
`precision_class0_safe`, `recall_class0_safe`, `f1_class0_safe`,
`precision_class1_phishing`, …); all exact. The dummy baseline and the
bigger BiLSTM variant (hidden 256, 1 seed) were also recomputed from their
stored predictions and are exact; they are not headline models and are not
tabulated here.

## 2. Alignment and sample-count verification

- **Splits.** `results/splits.json` manifest: train 11,215 / val 2,803 / test
  3,495; label distributions rebuilt from the CSV match exactly (test Safe
  2,173 / Phishing 1,322; train 7,039 / 4,176; val 1,765 / 1,038). Zero overlap
  between any pair of splits; union is 17,513 rows; test indices are sorted
  ascending, which is what makes positional alignment of the stored
  prediction arrays well-defined (no index column is stored with them).
- **Cleaning arithmetic.** Raw 18,650 → `load_data` drops 16 nulls and 3 rows
  that became empty after cleaning → 18,631 → dedup drops 533 conflicting
  plus 585 exact duplicates → 17,513 retained. The naive subtraction from
  `splits.json` alone (18,650 − 16 − 533 − 585 = 17,516) omits the 3
  empty-after-cleaning rows; the 3 are confirmed by running `load_data`
  (`src/phishing_xai/data.py:142-146` logs "Dropping 3 rows…"). Train
  11,215 is the pre-augmentation size; the augmented training size is
  11,215 + 2,863 = 14,078 (this is the "train 14078" in the DistilBERT
  per-seed files — same split, augmented, not a different split).
- **Prediction/probability consistency.** For every model and seed (16
  per-seed prediction sets), `y_pred` equals `y_prob >= 0.5` on all 3,495
  rows, and every stored confusion matrix matches the recomputed one
  cell-for-cell.
- **DistilBERT .npy cross-check.** `results/distilbert/seed_{42,1,7}/test_pred.npy`
  and `test_prob.npy` are element-for-element identical to the arrays embedded
  in `baseline_results.json`, and the per-seed `metrics.json` files agree
  exactly with metrics recomputed from the `.npy` files.
- **Paired McNemar spot check.** Recomputed from the stored seed-42
  predictions: TF-IDF+SVC vs BiLSTM b=16, c=65, exact two-sided p=3.64e-08;
  TF-IDF+SVC vs TF-IDF+LR b=13, c=39, p=0.00041 — identical to
  `results/paired_mcnemar_seed42.json`.

## 3. OOD — PhishNChips (primary set, n = 2,000, threshold 0.5)

Recomputed from `experiments/modern_phishing_ood/predictions/phishnchips_*_predictions.csv`
against `experiments/modern_phishing_ood/results/phishnchips_*_metrics.json`
(`metrics_at_0_5`). All exact.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FP | FN | Confusion |
|---|---|---|---|---|---|---|---|---|---|
| RoBERTa | 0.5130 | 0.933333 | 0.0280 | 0.054369 | 0.7787 | 0.794679 | 2 | 972 | [[998, 2], [972, 28]] |
| BiLSTM | 0.5230 | 0.859375 | 0.0550 | 0.103383 | 0.680091 | 0.676757 | 9 | 945 | [[991, 9], [945, 55]] |
| TF-IDF+SVC | 0.5360 | 0.900000 | 0.0810 | 0.148624 | 0.660363 | 0.672413 | 9 | 919 | [[991, 9], [919, 81]] |
| TF-IDF+LR | 0.5905 | 0.978836 | 0.1850 | 0.311186 | 0.752764 | 0.777148 | 4 | 815 | [[996, 4], [815, 185]] |
| DistilBERT | 0.5070 | 1.000000 | 0.0140 | 0.027613 | 0.822220 | 0.824956 | 0 | 986 | [[1000, 0], [986, 14]] |

The two task-named headlines check out: TF-IDF+LR F1 0.311186 (paper 0.3112,
diff −0.000014) and DistilBERT ROC-AUC 0.822220 (paper 0.8222, diff +0.000020).
The other five OOD sets (BEC, BEC-poisoned, Frontiers human, Frontiers LLM,
PhishFuzzer) were recomputed the same way for all five models — 250 further
records, all exact against their stored metrics files. Total OOD: 300/300
exact, 0 differs, 0 missing (all 30 prediction CSVs present).

## 4. Multimodal (synthetic set, test n = 96, thresholds fitted on validation only)

Recomputed from the per-row scores/predictions in the multimodal eval files.
Weighted fusion (d) at the fitted threshold — all exact:

| Model | Threshold | Accuracy | Precision | Recall | F1 | FPR | Confusion |
|---|---|---|---|---|---|---|---|
| RoBERTa | 0.60 | 0.989583 | 1.000000 | 0.979167 | 0.989474 | 0.0000 | [[48, 0], [1, 47]] |
| BiLSTM | 0.6617 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.0000 | [[48, 0], [0, 48]] |
| DistilBERT | 0.65 | 0.968750 | 1.000000 | 0.937500 | 0.967742 | 0.0000 | [[48, 0], [3, 45]] |
| TF-IDF+LR | 0.35 | 0.968750 | 0.941176 | 1.000000 | 0.969697 | 0.0625 | [[45, 3], [0, 48]] |
| TF-IDF+SVC | 0.50 | 0.927083 | 0.955556 | 0.895833 | 0.924731 | 0.0417 | [[46, 2], [5, 43]] |

Paper values agree within rounding (RoBERTa P 1.00 / R 0.9792 / F1 0.9895;
DistilBERT P 1.00 / R 0.9375 / F1 0.9677; BiLSTM P 1.00 / R 1.00 / F1 1.00).
All five fusions (a, b, c, d-weighted, d-max) at both the fitted threshold and
at 0.5 were recomputed — 275/275 multimodal records exact. Two caveats, both
immaterial to the verdict: (i) `score_d_weighted` is stored rounded to 4
decimals in the rows, so its ROC-AUC recomputation carries a rounding caveat
(it still came out exact to full printed precision); (ii) the stored per-row
`pred_*` columns reproduce the fitted-threshold confusion matrices, i.e. they
are the fitted-threshold predictions, not 0.5 predictions — the @0.5 blocks
were recomputed from the scores, not from those columns.

## 5. Paper-vs-source disagreements and findings

1. **RoBERTa "3-seed aggregate" is invalid (the one real defect).**
   `results/baselines/baseline_results.json`, `models.roberta_eval`: three
   per-seed entries labelled seeds 42, 1, 7 have identical `y_pred` and
   `y_prob` arrays (SHA-256 of the prediction arrays identical, first 12 hex
   `2106c2f947ec` / `4abd54b33fea`; identical metrics; `train_seconds: null`
   on all three). The aggregate therefore reports n_seeds=3 with std 0.0 over
   one run. Effective evidence is **one** seed-42 evaluation. The paper is
   correct to report RoBERTa as single-seed (RESULTS.md:34, "Single test
   evaluation, seed 42"); the stored aggregate must not be cited as a 3-seed
   mean, and single-seed and three-seed means must not be combined as if
   equivalent. Recorded as `invalid_aggregate` (2 records).
2. **RoBERTa vs `results/metrics.json`: rounding only.** That file stores
   4-dp values (P 0.969, R 0.9932, F1 0.9809, acc 0.9854, ROC-AUC 0.9986);
   recomputed full-precision values differ by at most 0.000049 (F1) — within
   rounding. 5 records, `reproduced_within_rounding`.
3. **TF-IDF+LR OOD accuracy prints as 0.591 in RESULTS.md:91 but is stored
   as 0.5905.** That is 3-decimal rounding of the exact value (1,181/2,000),
   not a discrepancy; recomputed is exactly 0.5905.
4. **Standard deviations use the sample convention (ddof=1).** All stored
   3-seed stds match the sample std of the recomputed per-seed values to
   1e-9 (e.g. DistilBERT precision std 0.002207, recall std 0.012158). The
   population std would be smaller by a factor of sqrt(2/3); the paper's
   printed stds (0.0022, 0.0122, 0.0054) match the sample convention. Not a
   discrepancy — recorded here so a future reader does not "correct" it.
5. **Known, already-documented issues confirmed but out of this stage's
   scope:** the DistilBERT summary's CPU latency 9.55 ms is a mislabelled GPU
   measurement (true CPU 118.62 ms, per `baseline_results.json` latency note);
   the CNN latency figures were withdrawn for the same reason. Neither
   affects any metric recomputed here.

## 6. RoBERTa seeds 1 and 7 — feasibility verdict

**Verdict: FEASIBLE, with blockers that must be cleared first. Do not run on
this machine; do not run without the owner's explicit go-ahead and a Kaggle
quota check.**

### What was verified

- **Configuration.** Best config batch 8 / lr 1e-5 / epochs 3, best val F1
  0.9807 (val P 0.9722). Verified directly from the out-of-repo staging copy
  `~/workspace/kaggle_uploads/results_v8/results/stage_b/tuning/results.json`
  (10 iterations, max_length 256, subsample_train 4000, seed 42, search space
  batch [8,16,32] × lr [1e-5,2e-5,3e-5] × epochs [3,4,5], timestamp
  2026-11-19 12:12:24; iteration 8 is the best). The tuning file is **not**
  in this repo (`results/tuning/` does not exist) and `results/metrics.json`
  records no batch size, so batch 8 is **not re-derivable from the repo
  alone** — the staging copy is the only in-workspace evidence. The search
  space itself is in-repo (`src/phishing_xai/tune.py`: batch [8,16,32]).
  `results/metrics.json` independently confirms lr 1e-5, epochs 3, best
  epoch 3, val F1 0.9834, and AMP enabled.
- **Checkpoint.** The seed-42 checkpoint does **not** exist locally: zero
  `.pt` files in the repo (excluding `.venv`, where the only `.pt` is a torch
  test fixture). It exists only as the private Kaggle dataset
  `syedaaleezazainab/phishing-xai-checkpoint` v1 (124,647,170 params,
  475.57 MB, per RESULTS.md:34). For seeds 1/7 no checkpoint is needed —
  they are fresh trainings from `roberta-base` — but the seed-42 checkpoint
  would have to be re-downloaded from Kaggle for any re-evaluation of seed 42.
- **Split and preprocessing protocol.** Frozen manifest `results/splits.json`
  (train 11,215 / val 2,803 / test 3,495, verified in §2); cleaning via
  `phishing_xai.data.clean_text`; train-only synonym augmentation
  (+2,863 rows → 14,078); test evaluated once per seed on the frozen
  best-validation state, thresholds fitted on validation only. Entry point
  exists in-repo: `scripts/run_train.py --best_params_path <tuning
  best_params.json> --seed {1,7}` (it applies tuned params when the file is
  given and seeds training via `set_seed`).
- **GPU availability here: none.** Venv torch is 2.15.0+cpu,
  `torch.cuda.is_available()` is False. The seed-42 run used a Tesla T4 on
  Kaggle (torch 2.11.0+cu130, transformers 5.20.2).

### Resource estimate (estimate, not measured — no RoBERTa training time is recorded anywhere)

`train_seconds` is null for RoBERTa in both `baseline_results.json` and
`results/system_complexity_report.json` (S4). Anchor: DistilBERT, same
protocol, 388.3–389.1 s per seed (3 epochs, 14,078 train rows, batch 16,
max_length 256, 66,955,010 params, peak CUDA 1,719.9–1,725.2 MB, Tesla T4).
RoBERTa is 1.86× the parameters (124.6M), 2× the sequence length (512 vs
256), 2× the layers (12 vs 6), and at batch 8 runs 2× the steps per epoch
(1,760 vs 880). Per-step cost scales roughly with layers × tokens (≈4×);
with 2× the steps that is ≈8× DistilBERT wall time, i.e. **≈30–60 minutes
per seed, 1–2 GPU-hours for both seeds** on a Tesla T4 (range allows for
padding/throughput variation and AMP, which the seed-42 run used).
Memory: DistilBERT peak CUDA ≈1.72 GB; RoBERTa activations scale with
batch × length × layers = (8×512×12)/(16×256×6) = 2× (≈3.4 GB), plus
weights 0.48 GB, AdamW moments ≈1.0 GB, gradients ≈0.5 GB, master weights
≈0.5 GB → **≈6 GB total, comfortably inside a 16 GB Tesla T4**.

### Blockers (all must clear before running)

1. **No GPU here.** Must run on Kaggle (Tesla T4) or equivalent GPU host.
2. **Kaggle quota check + owner's explicit go-ahead required.** Neither is
   held by this stage; a long brief is not consent to spend quota.
3. **Tuning evidence lives outside the repo.** Copy the tuning
   `results.json`/`best_params.json` into the run inputs (or re-verify batch
   8 from the staging copy) before launching; do not re-derive it from
   `results/metrics.json`.
4. **Two protocol decisions to fix in the run plan first:**
   (a) final training uses max_length 512 (`scripts/run_train.py` default)
   while tuning used max_length 256 — replicate the **final** 512 to match
   seed 42, and record the choice; (b) `--seed` drives both model
   initialisation/shuffling and the augmentation sampling
   (`balance_training_data(seed=...)`) — decide and record whether seeds 1/7
   vary the augmentation sample too or only the training seed, so the
   seed-to-seed comparison measures what it claims to.
5. **Expect run-to-run variation.** RESULTS.md:31 records the same trial
   parameters scoring val F1 0.9796 in one iteration and 0.9661 in another
   (GPU nondeterminism at the tenth-of-a-point level); a 3-seed RoBERTa mean
   will therefore have wide uncertainty, and no paired 3-seed significance
   test against the other models exists until these runs complete.

### What not to do

Do not present the current stored "3-seed" RoBERTa aggregate as a result; do
not average the single seed-42 value with future seeds 1/7 as if all three
had been run under the same protocol until they have been; do not substitute
the untrained `roberta-base` fallback for the fine-tuned checkpoint in any
evaluation (the multimodal extension's earlier fallback run is the standing
example of why).

## Files

- `results/reproducibility_phase1/recompute_metrics.py` — recomputation script
  (new file; run with `.venv/bin/python
  results/reproducibility_phase1/recompute_metrics.py`)
- `results/reproducibility_phase1/reproduction_results.json` — 910
  machine-readable records (paper / stored / recomputed / difference / status /
  source files)
- `results/reproducibility_phase1/recompute_log.txt` — run log
- `results/reproducibility_phase1/METRIC_RECOMPUTATION.md` — this file

Record counts: 903 `reproduced_exact`, 5 `reproduced_within_rounding`,
2 `invalid_aggregate` (both the RoBERTa triplication), 0 `differs`,
0 `not_reproducible`.
