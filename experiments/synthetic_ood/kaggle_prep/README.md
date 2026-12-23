# Kaggle prep — transformer augmentation fine-tuning (Stage 3)

**STATUS: NOT RUN YET — awaiting owner Kaggle go-ahead + quota check
(quota UNVERIFIED).** Nothing here has been executed on Kaggle, no quota
has been spent, and no transformer augmentation result exists yet. Do not
run until the owner approves this exact stage and the remaining weekly
GPU quota has been checked and stated.

## What this runs

`train_transformers_augmentation.py` fine-tunes, in two conditions
(**original-only** vs **original+synthetic-train**):

| Model | Seeds | Config (original recorded) | Best-state rule (original per model) |
|---|---|---|---|
| RoBERTa (`roberta-base`) | 42 | batch 8, lr 1e-5, epochs 3, max_length 256, weight_decay 0.01, patience 3, AMP | validation F1 (`phishing_xai.train.train_model`, Stage-B tuned config) |
| DistilBERT (`distilbert-base-uncased`) | 42, 1, 7 | batch 16, lr 2e-5, epochs 3, max_length 256, weight_decay 0.01, patience 3, AMP | val precision s.t. val recall >= 0.85 (`phishing_xai.baselines.train_distilbert`) |

Total: 2 RoBERTa + 6 DistilBERT = **8 fine-tuning runs**.

Protocol identical to the Stage-3 light models: `load_splits`
(train 11,215 / val 2,803 / test 3,495 from `results/splits.json`),
`clean_text`, train-only synonym balancing `balance_training_data(seed=42)`
→ balanced train 14,078. Augmented condition appends
`synthetic_train.jsonl` (602 emails; 5.37% of original train, 4.10% of
the final 14,680 training set; text = `clean_text(subject + "\n" + body)`).

Evaluation per trained model: in-distribution test (3,495),
synthetic-OOD-test (598), PhishNChips core primary (2,000).
`synthetic_ood_test.jsonl` is **never** trained on and **never** used for
threshold fitting; thresholds are fit on validation only
(`fit_threshold_for_recall`, target recall 0.90), primary reporting at
threshold 0.5. Metrics: P/R/F1/ROC-AUC/FPR + confusion counts at 0.5 and
at the validation threshold.

Outputs (default `/kaggle/working/augmentation_transformers/`):
`results.json` (incremental — completed runs are skipped on re-run),
`probs/{model}_{condition}_seed{seed}_{val,test,synthetic_ood_test,phishnchips}_prob.npy`
plus `y_true_*.npy`, and per-run checkpoint directories
(`roberta_{condition}_seed42/best_roberta.pt` + tokenizer,
`distilbert_{condition}_seed{seed}/best_distilbert.pt` + tokenizer/config
via the repo artefact format).

Caveats that must travel with any result: synthetic train/test come from
a **single generator family**, so gains on synthetic-OOD-test are
expected and do **not** prove real-world generalisation; PhishNChips is
the independent check, and it is itself synthetic stimuli grounded in
real malicious URLs with a shared legitimate sample — not real inbox
mail. The synthetic ratio is small (4.10% of final training set).

## GPU-hour estimate (anchored, labelled)

- DistilBERT measured: **388.67 s/seed** mean over seeds 42/1/7
  (388.27 / 388.63 / 389.11 s; 3 epochs, batch 16, lr 2e-5,
  max_length 256, Tesla T4; `results/distilbert/summary.json`,
  `results/reproducibility_phase1/COMPUTATIONAL_COMPLEXITY.md`).
  6 runs (3 seeds × 2 conditions) ≈ 6 × 388.67 s ≈ **0.65 GPU-h**
  (augmented runs have +4.3% training rows, ≈ +17 s each; included in
  rounding).
- RoBERTa per-seed training time: **UNVERIFIED** — never recorded
  (`COMPUTATIONAL_COMPLEXITY.md`: "blocked: never recorded"). Estimate
  band only: batch 8 (vs 16) and 124.6M params / 12 layers (vs 67.0M /
  6) suggest roughly **2–4× the DistilBERT per-seed time**, i.e.
  ~0.22–0.43 GPU-h per run, **~0.43–0.87 GPU-h** for the pair.
  This band is an extrapolation, not a measurement.
- Evaluation (3 sets × 8 models), data prep, weight download, kernel
  setup: ~0.1–0.2 GPU-h.
- **Total estimate: ~1.2–1.8 GPU-h** on a single T4. Actual quota
  remaining is **UNVERIFIED** and must be checked before running.

## Dataset-upload steps (owner / parent agent, after go-ahead)

1. Check remaining Kaggle GPU quota first and state it; get explicit
   go-ahead for this stage.
2. Prepare one private Kaggle dataset (or reuse the existing repo
   dataset if it already contains current `src/`, then add the three
   extra files as a second dataset) containing:
   - repo: `src/phishing_xai/**`, `data/Phishing_Email.csv`,
     `results/splits.json`, `requirements-kaggle.txt`
   - `experiments/synthetic_ood/synthetic_train.jsonl` (602 lines)
   - `experiments/synthetic_ood/synthetic_ood_test.jsonl` (598 lines)
   - `experiments/modern_phishing_ood/datasets/phishnchips_core_emails.csv`
     (2,000 rows; treat URLs as offline text only — never visit them)
   - this folder's `train_transformers_augmentation.py`
   Upload via Kaggle UI (Datasets → New Dataset, private) or
   `kaggle datasets create` — **only after owner approval**; nothing has
   been uploaded by this prep step.
3. Create a notebook/kernel: accelerator **GPU T4 x1** (or P100),
   **Internet ON** (pretrained `roberta-base` /
   `distilbert-base-uncased` weights), attach the dataset(s).
4. Install minimums only if imports fail:
   `pip install -r requirements-kaggle.txt` (do not reinstall torch).
   NLTK `stopwords`/`wordnet` corpora are needed by
   `balance_training_data`; the repo code downloads stopwords on demand
   (Internet ON covers this).
5. Run:
   ```bash
   python train_transformers_augmentation.py
   ```
   Paths under `/kaggle/input` are auto-discovered; override with
   `--repo_root`, `--synthetic_dir`, `--phishnchips_csv` if needed.
   Partial runs: `--models distilbert --seeds 42` etc. Re-running the
   same command skips completed runs (results.json is incremental);
   `--force` re-runs everything.
6. Download `/kaggle/working/augmentation_transformers/` (results.json,
   probs/, checkpoints) back into
   `experiments/synthetic_ood/kaggle_prep/outputs/` locally and verify
   counts (8 entries, probability lengths 2803/3495/598/2000) before
   reporting any number.

## Files here

- `train_transformers_augmentation.py` — ready-to-run script
  (syntax-checked locally with `py_compile`; **not executed**).
- `README.md` — this file.

**NOT RUN YET — awaiting owner Kaggle go-ahead + quota check
(quota UNVERIFIED).**
