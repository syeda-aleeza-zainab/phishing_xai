# Stage D — Computational Complexity Benchmark

Phase 1 (Reproducibility and Computational Complexity Audit), 3 December 2026.
Repo: `feature/multimodal-baselines`, HEAD `6a23709`.
Machine-readable record: `complexity_benchmark_results.json` in this directory.
CSV tables: `csv/model_complexity.csv`, `csv/latency_verification.csv`,
`csv/explanation_latency.csv`, `csv/training_complexity.csv`, `csv/memory.csv`.
Execution logs: `logs_param_counts.txt`, `logs_probe.txt`, `logs_verify.txt`.
Probe script: `stage_d_probe.py` (+ `probe_results.json`).
Verification script: `verify_benchmark.py` (re-reads every source JSON and
asserts the headline values; exits non-zero on any mismatch — it passed).

## 0. What this stage could and could not do

This machine is CPU-only: `torch.cuda.is_available()` is False, there is no
`nvidia-smi`, 4 vCPUs, 8 GB RAM, torch 2.15.0+cpu, scikit-learn 1.9.1,
transformers 5.23.0. A full artefact scan found **zero** `.pt`, `.pkl`,
`.joblib`, `.safetensors` or `.bin` files anywhere in the repo outside
`.venv` (`probe_results.json`). The RoBERTa checkpoint lives only as the
private Kaggle dataset `syedaaleezazainab/phishing-xai-checkpoint` v1, the
DistilBERT checkpoint only as the private Kaggle dataset
`syedaaleezazainab/phishing-xai-distilbert-checkpoint` v2, and no BiLSTM,
CNN or fitted TF-IDF artefact was ever saved or uploaded.

Consequence, stated plainly: **no transformer/RNN latency, memory or
explanation measurement could be re-run here, and none was.** Everything in
sections 2–5 is either (a) measured here from model configs/architectures
that need no weights, or (b) re-verified against a prior run's source JSON.
Every cell in the tables below carries one of these statuses:

- **measured here** — computed on this machine in this stage.
- **verified prior** — taken from a prior Kaggle run and re-checked against
  its source JSON in this stage (values asserted by `verify_benchmark.py`).
- **withdrawn** — a recorded value proven wrong; must not be used.
- **unverified** — a recorded value whose measurement protocol is defective;
  must not be published as verified.
- **blocked** — cannot be measured here and no valid prior value exists.

No code, dataset, prediction, metric JSON or historical record was modified.
No training, fitting or Kaggle/GPU work was run. No Git operation was
performed. The presentation, defence pack and IEEE report were not touched.

One deliberate non-execution, recorded so nobody re-runs it naively:
`scripts/run_latency_explain_time.py` was **not** executed as-is. Its
latency sections are safe (the strict loaders raise `FileNotFoundError` on
missing checkpoints), but its explanation section calls
`load_scorer("bilstm", checkpoint=...)` with no error handling, and
`load_scorer` **silently fits a BiLSTM on the real train split when the
checkpoint is missing** — that is model training, prohibited in this stage.
Instead, `stage_d_probe.py` attempts only the strict loaders
(`load_trained_roberta`, `load_baseline_model`, `load_distilbert_model`),
which raise on missing files, and records the exact errors
(`probe_results.json`, `logs_probe.txt`).

## 1. Benchmark protocol

This is the single documented protocol. It is the protocol the prior
Kaggle runs used (via `baselines.measure_latency` and
`scripts/run_latency_explain_time.py`), and it is the protocol a GPU
machine must re-run to close the blocked cells. Nothing in it was changed
in this stage.

### 1.1 Inputs

- **Latency:** the first 200 test emails of the canonical split
  (`results/splits.json`, n_test = 3,495), in canonical order.
  Batch size 1 throughout. No other batch size was ever measured.
- **Explanation timing:** the same 10 test emails Stage C explained
  (`email_1/17/18/25/27/29/30/37/42/44`, `test_df.head(10)` in canonical
  split order), `lime_samples=1000`, seed 42.
- **Faithfulness evaluation** (a different measurement, not a latency run)
  used 97 sampled test emails with 300 LIME perturbation samples; its
  timings are not latency figures and are not used as such.

### 1.2 Latency measurement

`baselines.measure_latency` (current HEAD, `baselines.py:478-517`):

1. Warm-up: 5 untimed single-email `predict_proba` calls (excluded from
   all statistics).
2. If CUDA is present, `torch.cuda.synchronize()` after warm-up.
3. Time 200 single-email calls with `time.perf_counter()`; when CUDA is
   present, `torch.cuda.synchronize()` is called before the clock starts
   and after the call returns, so the recorded time is inference time, not
   kernel-launch time.
4. Report median, mean and `n_timed`. **P90/P95 were never recorded** by
   this function and are not available for any model; they are not
   estimated here.

### 1.3 Device placement (the rule that decides validity)

CPU and GPU are measured **separately on the same model**, with an explicit
device switch before timing and a device assertion afterwards. The recorded
`device` label is read from the device the model's parameters actually sit
on (`baselines.baseline_device_type`), never from a hardcoded label.
For RoBERTa the script loads the checkpoint twice (once per device); for
BiLSTM/DistilBERT it loads once and calls `model.set_device(...)`.

This rule is exactly what the withdrawn figures violated: the pre-fix code
timed "CPU" without switching the model off CUDA, so the model and its
inputs still executed on CUDA. Any latency value whose run predates the fix
and lacks a per-entry `device` field must be treated as suspect — which is
how the CNN, BiLSTM-ladder and DistilBERT-driver CPU figures were caught.

### 1.4 Explanation timing

`baselines.explain_word_scores` timed once per email with
`time.perf_counter()`, reporting median/mean/std over the 10 emails plus
the per-email seconds. The timed call is the full explanation path, not a
single method:

- **RoBERTa / DistilBERT (LITA):** LIME **twice** plus one
  Transformers-Interpret pass. `explain_word_scores` first calls
  `lime_scores_for_text` (1,000 perturbation samples), then, for
  transformer scorers, calls `LimeExplainer.explain` **again** with 1,000
  samples and overwrites the LIME scores with the second run's output,
  then runs `TransformerExplainer.explain_raw`. So one LITA explanation
  costs ~2,000 LIME perturbation predictions + 1 TI attribution pass.
  The first LIME pass's output is discarded — a real inefficiency in the
  code path, not a measurement artefact.
- **BiLSTM (LITA-IG):** LIME once (1,000 samples) + Captum integrated
  gradients on the embedding layer (`n_steps=50`).
- **TF-IDF+LR:** LIME once + native coefficients (free). Never timed.
- **TF-IDF+SVC / CNN:** never timed.

LIME-only and Transformers-Interpret-only times were **never measured
separately**; only the combined LITA / LITA-IG times exist. Do not quote a
"LIME time" or a "TI time" for this project — no such number exists.

### 1.5 Training timing

Training time is the wall-clock `train_seconds` recorded by the training
driver (outer timer; see §5 for the inner/outer timer discrepancy).
Epochs, batch size, learning rate, early-stopping condition and hardware
are reported alongside every training time, because a training time
without them is not comparable to anything.

### 1.6 Environment

- Prior runs: Kaggle notebooks, **Tesla T4** GPU (recorded as
  `"gpu": "Tesla T4"` in both latency JSONs). The **host CPU model was
  never recorded in any latency artefact** — every CPU latency below is a
  "Kaggle host CPU" number of unknown model, and CPU comparisons across
  kernels are comparisons across unknown, possibly different host CPUs.
- This stage: CPU-only VM, 4 vCPUs, 8 GB RAM, Linux 7.0.0-44-generic,
  Python 3.12.3, torch 2.15.0+cpu, transformers 5.23.0, scikit-learn 1.9.1.
- Throughput figures in this report are **derived** as 1000 / median-ms
  at batch size 1. No batched throughput was ever measured; do not present
  derived throughput as a measured throughput.

## 2. (A) Model complexity

| Model | Architecture | Params (recorded) | Params (rebuilt here) | Trainable | Checkpoint / fitted size | Feature dim / vocab |
|---|---|---|---|---|---|---|
| RoBERTa | roberta-base, 12 layers, hidden 768, 12 heads, max_pos 512 | 124,647,170 (verified prior) | 124,646,402 (measured here) | all | 475.57 MB recorded; 475.49 MB fp32 weights (measured here) | 50,265 BPE |
| DistilBERT | distilbert-base-uncased, 6 layers, hidden 768, 12 heads | 66,955,010 (verified prior) | 66,955,010 (measured here) | all | 255.45 MB recorded; 255.41 MB fp32 weights | 30,522 WordPiece |
| BiLSTM | emb 200, hidden 64, 2 layers, dropout 0.5, max_len 128 | 6,236,034 (verified prior) | 6,236,034 (measured here) | all | 23.79 MB (params x 4 B) | 30,000 word vocab |
| CNN | emb 200, 128 filters, kernels 3/4/5, max_len 256 | 6,308,354 (verified prior) | 6,308,354 (measured here) | all | 24.06 MB (params x 4 B) | 30,000 word vocab |
| TF-IDF+LR | TF-IDF word 1-2 grams + LogisticRegression C=10 | 40,001 ladder / 955,571 robustness refit (verified prior) | blocked (no fitted artefact) | n/a | 0.89 MB ladder / 16.24 MB refit | 20,000 ladder / 477,785 refit |
| TF-IDF+SVC | TF-IDF char_wb 3-6 grams + LinearSVC C=5, 3-fold sigmoid calibration | 3,972,261 (verified prior) | blocked (no fitted artefact) | n/a | 54.81 MB | 662,043 |

How the "rebuilt here" counts were obtained: config-only instantiation on
this machine, no weights, no download — `RobertaForSequenceClassification
(RobertaConfig())`, `DistilBertForSequenceClassification(DistilBertConfig())`,
`BiLSTMClassifier(vocab_size=30000, emb_dim=200, hidden=64, layers=2)` and
`CNNClassifier(vocab_size=30000, emb_dim=200, num_filters=128,
kernel_sizes=(3,4,5))`, counted with the repo's own `count_params_torch`
(sum of `p.numel()` over parameters with `requires_grad`). Full output in
`logs_param_counts.txt`. DistilBERT, BiLSTM and CNN rebuilds match their
recorded counts **exactly**.

Two discrepancies, both documented rather than smoothed over:

1. **RoBERTa: 124,647,170 recorded vs 124,646,402 rebuilt — 768 parameters
   (0.0006%) apart.** The recorded count was taken on Kaggle with
   transformers 5.20.2 / torch 2.11.0+cu130; the rebuild used transformers
   5.23.0 / torch 2.15.0+cpu. The cause cannot be established from repo
   artefacts because the checkpoint is absent. The recorded value is
   canonical (it was counted on the actual fitted model); the 768-parameter
   gap does not change any conclusion (it is 0.0006% of the total and the
   fp32 size gap is 0.083 MB, consistent with `torch.save` container
   overhead on the recorded 475.57 MB on-disk file).
2. **TF-IDF+LR: 40,001 vs 955,571 is not a discrepancy.** The two runs
   fitted different vectorizers with the same C and n-gram range: the
   ladder used `max_features=20000` (vocab 20,000), the robustness refit
   used `max_features=None` (vocab 477,785). Both counts are correct for
   their own fitted model, by the counting rule in
   `baselines._sklearn_n_params`: vocabulary size + classifier coefficients
   + intercept. For LR that is `2*vocab + 1`; for SVC, which is a
   `CalibratedClassifierCV` with 3 folds, it is `3*(2*vocab + 1)` with
   vocab 662,043 — the count includes the vocabulary **and three copies**
   of the coefficient vector (one per calibration fold).

Classical-model warning: a TF-IDF parameter count is a property of the
**fitted vectorizer** (vocabulary size), not of the model family. Quoting
"TF-IDF+LR has 40,001 parameters" without the `max_features=20000`
qualifier is wrong — the same code fitted with no cap has 955,571. The
meaningful complexity numbers for the classical models are the vocabulary
size, the fitted size on disk, and the latency — not a parameter count
compared against a transformer.

The BiLSTM `hidden=128` default in `TorchTrainConfig` is **not** the fitted
model: the tuned model is `hidden=64` (6,236,034 params). Instantiating the
untuned defaults gives 6,734,210 parameters — do not use that number.
(A hidden-256 BiLSTM variant, `bilstm_big`, also exists in the ladder file
at 8,516,994 parameters; it is a secondary variant, not the tuned model.)

## 3. (B) Resources — memory and utilisation

| Model | Peak CPU RSS (MB) | Peak CUDA (MB) | Status |
|---|---|---|---|
| RoBERTa | — | — | blocked: no peak-memory record exists anywhere (S4 peak is null) |
| DistilBERT | 5,586.14 (max of 3 seeds: 3,090.13 / 5,524.74 / 5,586.14) | 1,725.16 (max of 3 seeds: 1,719.91 / 1,725.16 / 1,725.16) | verified prior |
| BiLSTM | 2,554.14 (max of 3 seeds: 2,389.48 / 2,495.87 / 2,554.14) | 166.52 | verified prior, with flag (below) |
| CNN | 4,087.68 (robustness) / 2,289.97 (ladder) | 213.46 | verified prior, with flag (below) |
| TF-IDF+LR | 2,276.21 (max of 3 seeds); robustness run 2,214.89 | 0.0 | verified prior |
| TF-IDF+SVC | 4,652.72 (max of 3 seeds); robustness run 3,963.57 | 0.0 | verified prior |

Read these correctly:

- **Peak CPU RSS is whole-process memory** (Python process including data,
  tokenizers and all loaded objects), not model-only memory. It is a
  process peak, not a model footprint. The fp32-weights column in §2 is
  the model footprint; the two are different quantities.
- **Two suspicious repeats, recorded as-is, not re-derived:** BiLSTM peak
  CUDA is `166.51611328125` MB in **all three** seeds, and CNN peak CUDA is
  `213.4580078125` MB in **both** the ladder and the robustness runs.
  Identical-to-the-bit peaks across independent runs are implausible as
  genuine maxima and suggest the value was captured at the same allocation
  point (or copied) rather than being a true per-run peak. They are
  reported because they are the recorded values, but they should not be
  cited as precise per-run peaks. They cannot be re-derived without
  rerunning.
- **No utilisation figures exist** (no GPU utilisation %, no CPU
  utilisation %, no SM occupancy was ever recorded). Utilisation is
  blocked, not estimated.
- **Device/precision:** all transformer training and GPU inference ran in
  mixed precision (AMP on) on Tesla T4; the recorded checkpoint sizes are
  fp32 state dicts. BiLSTM/CNN trained in fp32. TF-IDF is CPU-only.

Estimated training memory (estimates, not measurements — labelled as such):
AdamW keeps two fp32 moments per parameter plus a gradient, so fp32
training needs about 16 bytes per parameter for weights + gradients +
optimizer states (4 + 4 + 8), before activations and data. That gives
~1,994 MB for RoBERTa (124.6M params), ~1,071 MB for DistilBERT (67.0M),
~100 MB for BiLSTM (6.2M) and ~101 MB for CNN (6.3M), in decimal MB.
These are arithmetic from the verified parameter counts, not measurements;
with AMP the master weights stay fp32 while compute is fp16, and
activations (which scale with batch size and sequence length) are not
included. The measured DistilBERT peak CUDA of 1,725 MB is consistent in
order of magnitude with ~1,071 MB of states plus activations at batch 16 /
max_length 256 — but that is a consistency check, not a validation.

## 4. (C) Inference latency (batch size 1, median of 200, warm-up 5 excluded)

Throughput is derived as 1000 / median-ms; it is not a measured
throughput. P90/P95 were never recorded for any model.

| Model | Device | Median (ms) | Mean (ms) | Throughput (derived, /s) | Status | Source |
|---|---|---|---|---|---|---|
| RoBERTa | GPU | 15.50 | 18.58 | 64.5 | verified prior | rerun_latency |
| RoBERTa | CPU | 242.50 | 282.53 | 4.1 | verified prior | rerun_latency |
| DistilBERT | GPU | 9.07 | 9.05 | 110.2 | verified prior | distilbert/latency |
| DistilBERT | CPU | 118.62 | 101.47 | 8.4 | verified prior | distilbert/latency |
| BiLSTM | GPU | 8.37 | 7.76 | 119.4 | verified prior | rerun_latency |
| BiLSTM | CPU | 19.90 | 16.92 | 50.3 | verified prior | rerun_latency |
| TF-IDF+LR | CPU | 1.09 | 1.21 | 917.9 | verified prior | robustness_rerun |
| TF-IDF+SVC | CPU | 8.47 | 10.27 | 118.1 | verified prior | robustness_rerun |
| CNN | GPU | 1.33 | 1.34 | — | **unverified** | robustness_rerun |
| CNN | CPU | 1.65 | 2.71 | — | **withdrawn** | robustness_rerun |

Hardware: Tesla T4 for every GPU figure; the CPU figures ran on the Kaggle
host CPU (model never recorded). All figures are median of 200 single-email
calls, batch size 1, warm-up excluded, seed 42, canonical test split.

**Valid:** RoBERTa 15.50/242.50, BiLSTM 8.37/19.90, DistilBERT 9.07/118.62,
TF-IDF+LR 1.09, TF-IDF+SVC 8.47. The sklearn CPU labels hold despite the
robustness kernel's torch device bug, because sklearn has no torch module
and genuinely runs on CPU.

**Not valid:** CNN CPU 1.65 ms is **withdrawn** — the robustness kernel
timed it with the model still on CUDA, so it is a second GPU measurement
carrying a CPU label (proven in
`results/paper_audit/cnn_latency_provenance_audit.md`). CNN GPU 1.33 ms is
**unverified** — it did run on GPU, but the executed `measure_latency` had
no `torch.cuda.synchronize()`, so it must not be published as a verified
GPU latency. The ladder file's CNN figures (CPU 1.42 / GPU 1.23 ms) carry
the same defects. **No valid CNN latency exists at all.** The same defect
class also produced the withdrawn BiLSTM ladder CPU figure (3-seed mean
8.31 ms; per-seed 8.66/8.15/8.11) and the withdrawn DistilBERT
training-driver CPU figure (~9.5 ms; per-seed 9.5886/9.5624/9.4896).

**Not measured:** P90/P95 for every model; any batch size other than 1;
GPU latency for TF-IDF models (not applicable — no GPU implementation);
any CNN latency.

### Double values, explained

Each of these pairs is **two independent measurements of the same
checkpoint with the same protocol**, not a contradiction. The canonical
value is the one the system-complexity report and the paper use.

- **RoBERTa GPU 15.50 vs 17.83 ms; CPU 242.50 vs 234.58 ms.**
  `rerun_latency` (19 Nov 2026, 18:33) vs `distilbert/latency` (20 Nov
  2026, 11:12). Both Tesla T4, same protocol, same checkpoint path. The
  gaps (15% GPU, 3% CPU) are run-to-run variation on shared Kaggle
  hardware (different T4 instances, clock states, co-tenancy). Canonical:
  15.50 / 242.50.
- **BiLSTM GPU 8.37 vs 8.22 ms; CPU 19.90 vs 18.18 ms.** Same two
  sessions; gaps 2% and 9%. Canonical: 8.37 / 19.90. Neither value is the
  withdrawn 8.31 ms ladder figure — that one was a GPU measurement
  mislabelled CPU.
- **DistilBERT GPU 9.07 vs 9.57 ms.** 9.07 is the dedicated latency-kernel
  measurement (seed-42 checkpoint, device switched properly). 9.57 is the
  mean of the three per-seed GPU medians recorded by the training driver
  (9.5473 / 9.5368 / 9.6185). Both are GPU measurements; the 5% gap is
  run-to-run plus per-seed variation. Canonical: 9.07.
- **DistilBERT CPU 118.62 vs ~9.55 ms is not a double value.** 118.62 is
  the true CPU latency. ~9.55 is the withdrawn driver figure, timed while
  the model was still on CUDA.
- **TF-IDF+LR CPU 1.09 vs 1.06 ms; TF-IDF+SVC CPU 8.47 vs 8.03 ms.**
  Robustness refit vs ladder seed-42 (same config for SVC; different
  `max_features` for LR). Both valid CPU measurements of their own fitted
  model; ladder 3-seed means are 1.0841 and 8.1113 ms.
- **CNN training 31.90 vs 36.05 s.** Same config, 8 epochs, two kernels,
  13% apart. Run-to-run variation; neither is canonical over the other.

The practical consequence: single-kernel latency figures on shared Kaggle
hardware carry roughly 2–15% run-to-run variation. Any comparison that
depends on a gap smaller than that (for example DistilBERT 9.07 vs BiLSTM
8.37 ms on GPU) is within noise and should not be presented as a firm
ranking.

## 5. (D) Training complexity

Do not compare these times against each other as if the hardware were
identical: they come from different kernels, on different days, on shared
Kaggle hardware, with different configs. The table states the config and
hardware next to every time so the limitation is visible.

| Model | Train time (s) | Epochs | s/epoch | Batch | LR | Max len | Hardware | Status |
|---|---|---|---|---|---|---|---|---|
| RoBERTa | — | 3 | — | 8 | 1e-5 | 256 | Kaggle Tesla T4 | **blocked: never recorded** |
| DistilBERT | 388.27 / 388.63 / 389.11 (mean 388.67) | 3 / 3 / 3 | ~129.6 | 16 | 2e-5 | 256 | Kaggle Tesla T4 | verified prior |
| BiLSTM | 159.38 / 157.10 / 90.92 (mean 135.80) | 7 / 7 / 4 | ~22.7 | 16 | 0.002 | 128 | Kaggle Tesla T4 | verified prior |
| CNN | 31.90 (ladder) / 36.05 (robustness) | 8 / 8 | 3.99 / 4.51 | 32 | 0.001 | 256 | Kaggle Tesla T4 | verified prior |
| TF-IDF+LR | 11.40 / 3.42 / 10.25 (mean 8.36); refit 10.20 | n/a | n/a | n/a | n/a | n/a | Kaggle host CPU | verified prior |
| TF-IDF+SVC | 116.00 / 124.98 / 87.35 (mean 109.44); refit 115.24 | n/a | n/a | n/a | n/a | n/a | Kaggle host CPU | verified prior |

Notes:

- **RoBERTa training time is unknown and unrecoverable without
  retraining.** `results/metrics.json` records no `train_seconds`, and
  `results/summary.json` says `final_training_and_test: NOT RUN YET`.
  The config is known (batch 8, lr 1e-5, 3 epochs, max_length 256, AMP on,
  14,078 balanced train rows, best epoch 3) but no timing exists. Do not
  estimate it from DistilBERT's time — different model, batch size and
  sequence handling.
- **DistilBERT:** 3 seeds, patience 3, weight decay 0.01, AMP on
  (`use_amp=True`). Best epochs 3/1/3 — seed 1's best validation epoch was
  1 but all seeds ran all 3 epochs. The per-seed times are suspiciously
  tight (388.27–389.11 s, std 0.42 s); they are the recorded values.
  The DistilBERT round as a whole used 1.34 GPU-hours across 6 kernels
  (PROJECT_LOG) — that is a billing total, not a training time.
- **BiLSTM:** early stopping, patience 3; seeds ran 7/7/4 epochs, which
  explains the 90.92 s third seed. Per-epoch time is stable (~22.7 s).
  The outer `train_seconds` and the inner `train_info.train_seconds`
  differ slightly (e.g. 159.38 vs 157.51 s) — the outer timer includes
  wrapper overhead; the outer value is the one the system report uses.
  Same pattern for CNN (36.05 vs 33.96 s; 31.90 vs 30.05 s).
- **TF-IDF+LR seed variance is large** (11.40 / 3.42 / 10.25 s). The 3.42 s
  seed is unexplained in any artefact and is reported as-is; do not
  average it away without noting it. SVC time includes the 3-fold sigmoid
  calibration. Both are CPU fits on the Kaggle host CPU, whose model was
  never recorded.
- **Tuning cost is separate and not in this table.** RoBERTa random-search
  tuning (10 trials) and BiLSTM tuning (10 trials x 3 epochs) ran, but no
  total tuning wall-clock was recorded for either. DistilBERT tuning
  (best batch 16 / lr 2e-5 / epochs 3) likewise has no recorded total time.

## 6. (E) Explainability complexity

| Model | Method | Median (s/email) | Mean | Std | n | LIME samples | Status | Source |
|---|---|---|---|---|---|---|---|---|
| RoBERTa | LITA (LIME x2 + TI) | 30.87 | 36.65 | 22.85 | 10 | 1,000 | verified prior | rerun_latency |
| RoBERTa | LITA (LIME x2 + TI) | 34.04 | 38.53 | 23.81 | 10 | 1,000 | verified prior (2nd session) | distilbert/latency |
| DistilBERT | LITA (LIME x2 + TI) | 15.69 | 14.32 | 5.20 | 10 | 1,000 | verified prior | distilbert/latency |
| BiLSTM | LITA-IG (LIME + IG) | 1.87 | 1.71 | 0.49 | 10 | 1,000 | verified prior | rerun_latency |
| BiLSTM | LITA-IG (LIME + IG) | 1.66 | 1.54 | 0.46 | 10 | 1,000 | verified prior (2nd session) | distilbert/latency |
| TF-IDF+LR | LIME + coefficients | — | — | — | — | — | not measured | — |
| TF-IDF+SVC | — | — | — | — | — | — | not measured | — |
| CNN | — | — | — | — | — | — | not measured | — |

All explanation timings ran on the Tesla T4 host (GPU) — the JSONs do not
record a separate device for the explanation section, and the scorers were
loaded on CUDA in that script. Per-email ranges: RoBERTa LITA 14.62–75.92 s
(the spread follows email length — long emails cost far more LIME
perturbation predictions); DistilBERT LITA 7.55–21.37 s; BiLSTM LITA-IG
0.66–2.30 s.

What the cost is: LIME perturbation sampling, not the model. One RoBERTa
LITA explanation (median 30.87 s) costs ~2,000x one RoBERTa GPU inference
(15.50 ms), because it runs ~2,000 perturbed predictions plus a
Transformers-Interpret attribution pass. BiLSTM LITA-IG is ~16x faster
than RoBERTa LITA (1.87 vs 30.87 s) because integrated gradients replaces
the second LIME pass with a single 50-step gradient computation — but note
BiLSTM still pays one full 1,000-sample LIME pass.

**End-to-end latency** (preprocessing + classification + explanation as one
timed call) was **never measured**. The components exist separately
(preprocessing time itself was never timed either), but their sum is not a
measured end-to-end figure and is not presented as one. A defensible
statement is only this: for a RoBERTa + LITA pipeline on GPU, explanation
dominates — classification is ~0.016 s of a ~31 s explanation, so the
end-to-end cost is effectively the explanation cost. That is arithmetic on
verified components, not a measured pipeline latency.

Faithfulness evaluation used a different LIME configuration (300
perturbation samples, n=97 emails) and is a quality measurement, not a
latency measurement; its timings, if any were recorded, are not latency
figures.

## 7. (F) Why FLOP comparisons across these architectures are not meaningful here

No FLOP value is reported in this benchmark, for any model. That is
deliberate, and this section is the reason.

1. **No FLOP measurement was ever run.** No profiler (fvcore, DeepSpeed,
   `torch.profiler` with FLOP counting) was executed on any model, and no
   FLOP count exists in any repo artefact. A FLOP number would have to be
   computed, not quoted — and the computation is not reliable from what
   survives (see below).
2. **FLOPs depend on the input, and the inputs differ.** Transformer
   FLOPs scale with sequence length (attention is quadratic in it); the
   runs used `max_length` 256 for RoBERTa/DistilBERT/CNN but 128 for
   BiLSTM, and real emails are shorter than either cap (dynamic padding).
   A single "FLOPs per email" number would need a fixed length, a fixed
   batch size and a fixed padding policy — none of which is fixed across
   the recorded runs. Comparing a 256-token RoBERTa FLOP count against a
   128-token BiLSTM FLOP count compares different workloads, not different
   models.
3. **FLOPs do not capture the actual cost drivers here.** TF-IDF+SVC's
   cost is sparse-matrix multiplication over a 662k-dimensional feature
   space plus a 3-fold calibrated decision function — a FLOP count for it
   would be dominated by sparse operations whose real cost is memory
   bandwidth and vocabulary lookup, not arithmetic. LIME explanation cost
   (~2,000 perturbed predictions per email) dwarfs inference FLOPs by
   three orders of magnitude, so an inference-FLOP ranking says nothing
   about the deployed pipeline's cost. And on the GPU runs, the measured
   latencies already show the point: BiLSTM (6.2M params) is faster on GPU
   than DistilBERT (67.0M params) but slower than TF-IDF+SVC on CPU —
   parameter count, FLOP count and latency do not move together across
   architectures and devices.
4. **Counting rules differ by architecture.** Embedding lookups, attention
   softmax, LSTM gating, convolution padding, sparse TF-IDF products and
   calibration are counted differently (or not at all) by different
   profilers. Two profilers can disagree by 2x on the same transformer,
   and there is no agreed convention for whether to count the tokenizer,
   the embedding table, or the explanation passes. A cross-architecture
   FLOP table built from mixed conventions would look precise and be
   meaningless.
5. **What would make a FLOP comparison legitimate:** one profiler, run on
   the same machine, on the same fixed input distribution (fixed
   `max_length`, fixed batch size), per model, with the counting
   convention stated — and even then only as a *compute* comparison, never
   as a quality or efficiency ranking, and never mixed with explanation
   cost. That run is listed in §9; it was not possible here (no GPU, no
   checkpoints).

The honest complexity comparison for this project is the one in §§2–6:
parameter counts (with their counting rules stated), checkpoint sizes,
measured latencies on stated hardware, measured training times with
configs, and measured explanation times. Those are all real numbers with
stated provenance. A FLOP column would be the only invented column, so it
is absent.

## 8. Blocker list (complete)

| # | Blocked measurement | Exact blocker |
|---|---|---|
| 1 | All transformer/RNN GPU latency re-measurement | No CUDA on this machine (`torch.cuda.is_available()` False, no `nvidia-smi`) and no checkpoint files locally |
| 2 | All transformer/RNN CPU latency re-measurement | No checkpoint files locally (`results/best_model.pt`, `results/bilstm/best_bilstm.pt`, `results/distilbert/seed_42/best_distilbert.pt` all absent; zero `.pt` files in the repo outside `.venv`) |
| 3 | TF-IDF+LR / TF-IDF+SVC CPU latency re-measurement | No saved fitted pipeline exists; refitting would be model training, prohibited in this stage |
| 4 | Any CNN latency | No CNN artefact was ever saved, and every recorded CNN latency is withdrawn or unverified |
| 5 | RoBERTa training time and peak memory | Never recorded in any repo artefact; unrecoverable without retraining |
| 6 | P90/P95, batch sizes > 1, end-to-end pipeline latency | Never measured in any prior run; needs a GPU machine with the checkpoints |
| 7 | LIME-only / TI-only explanation times | Only combined LITA / LITA-IG times were ever timed |
| 8 | Explanation time for TF-IDF+LR, TF-IDF+SVC, CNN | Never measured in any prior run |
| 9 | GPU utilisation / CPU utilisation | Never recorded in any prior run |
| 10 | FLOP counts | No FLOP measurement was ever run; no reliable value can be computed from surviving artefacts (§7) |
| 11 | Host CPU model for every CPU latency | Never recorded in any latency artefact |
| 12 | Total tuning wall-clock (RoBERTa, BiLSTM, DistilBERT) | Never recorded |

## 9. What a GPU machine with the checkpoints still needs to run

1. **Restore checkpoints.** RoBERTa `best_model.pt` (Kaggle dataset
   `syedaaleezazainab/phishing-xai-checkpoint` v1, ~450 MB); DistilBERT
   `best_distilbert.pt` (dataset
   `syedaaleezazainab/phishing-xai-distilbert-checkpoint` v2). **BiLSTM has
   no published checkpoint** — `results/bilstm/best_bilstm.pt` was never
   uploaded, so it must be retrained (tuned config: emb 200, hidden 64,
   2 layers, dropout 0.5, lr 0.002, max_len 128, batch 16, patience 3) or
   re-saved from a rerun before its latency can be re-measured. **CNN was
   never saved** — retrain with the fixed code (emb 200, 128 filters,
   kernels 3/4/5, max_len 256, batch 32, lr 0.001, 8 epochs).
2. **Run `scripts/run_latency_explain_time.py` with the fixed code**
   (device switch + assertions + `torch.cuda.synchronize()`), on a T4 or
   stated GPU: RoBERTa / BiLSTM / DistilBERT / CNN latency CPU + GPU,
   median of 200, batch 1, warm-up 5; LITA / LITA-IG explanation time on
   the same 10 emails, `lime_samples=1000`. Note the script's BiLSTM
   explanation section must be given an existing checkpoint — with a
   missing one it silently refits (see §0).
3. **Extend `measure_latency` output** to P90/P95 and to batch sizes 1/8/32
   before the run; the current function returns median/mean only, batch 1
   only.
4. **Time LIME-only and Transformers-Interpret-only separately**, and time
   one end-to-end call (clean-text preprocessing + tokenization +
   classification + explanation) per email.
5. **Record `nvidia-smi` output and the host CPU model** in the output
   JSON for every run, and record peak memory for RoBERTa (currently
   missing entirely).
6. **Save fitted TF-IDF pipelines** with `save_baseline_model` so their
   CPU latency can be re-measured without refitting; record the fitted
   vocabulary size alongside any parameter count.
7. **If RoBERTa is ever retrained, record `train_seconds` and peak
   memory** — its training time is currently unknown and unrecoverable.
8. **Optional:** FLOP counting with one profiler on the actual executed
   graph, per model, at fixed `max_length` 256 and fixed batch size, with
   the counting convention stated — and reported as a compute figure only,
   never as a quality ranking (§7).

## Appendix — sources

- `results/rerun_latency/latency_explain_time.json` — RoBERTa/BiLSTM
  latency + explanation time, 19 Nov 2026, Tesla T4.
- `results/distilbert/latency/latency_explain_time.json` — RoBERTa/BiLSTM/
  DistilBERT latency + explanation time, 20 Nov 2026, Tesla T4.
- `results/robustness_rerun/baseline_results.json` — seed-42 refit:
  TF-IDF+LR/SVC/CNN latency, params, sizes, training times, peak memory.
- `results/baselines/baseline_results.json` — original 3-seed ladder:
  params, sizes, training times, peak memory, withdrawn ladder CPU
  latencies.
- `results/distilbert/seed_{42,1,7}/metrics.json` — DistilBERT per-seed
  training times, peak memory, training-driver latencies (CPU values
  withdrawn).
- `results/distilbert/summary.json` — DistilBERT config and per-seed
  summary.
- `results/system_complexity_report.json` — S0–S4 roll-up (params, sizes,
  training means, latency sources, peak-memory maxima).
- `results/paper_audit/cnn_latency_provenance_audit.md` — proof that the
  CNN CPU figure was timed on CUDA and the GPU figure lacks
  synchronisation.
- `results/metrics.json` — RoBERTa test metrics and environment
  (no training time recorded).
- `results/bilstm/tuning.json` — BiLSTM tuned config.
- `src/phishing_xai/baselines.py` — `measure_latency` (lines 478–517),
  `BiLSTMClassifier` / `CNNClassifier`, `_sklearn_n_params`,
  `explain_word_scores`, `load_baseline_model`, `load_distilbert_model`,
  `train_distilbert` (AMP).
- `scripts/run_latency_explain_time.py` — latency + explanation-time
  protocol; `scripts/run_distilbert_final.py` — DistilBERT training
  (`use_amp=True`).
- `docs/PROJECT_LOG.md` — DistilBERT round (6 kernels, 1.34 GPU-h, T4).
