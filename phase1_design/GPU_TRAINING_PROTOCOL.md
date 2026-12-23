# 15 — GPU Training Protocol (Phase 1 design)

**Project:** Phishing Email Detection with XAI (reimplementation of Uddin, Mahiuddin & Sarker 2026)
**Repo:** `~/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`
**Status:** DRAFT — Phase 1 design only. A protocol to be approved, not a run. No training, no
GPU use, no data generation, no commits, no pushes, no edits to any existing file.
**Written:** 10 December 2026. Companion documents: file 01 (GPU environment audit) and
file 02 (compute resource estimates). Read both before using this protocol.

> Naming note: this work is **Phase 1 design**. The repo contains legacy files under
> `results/reproducibility_phase1/phase2_configs/` whose directory name is a legacy label retained as-is;
> that name is legacy. Those files are referred to below only by path, as draft configs
> marked DO NOT EXECUTE. Nothing in this document authorises executing them. In this
> protocol they are called "legacy configs P2-01–P2-08" and each maps to a stage below.

## 1. Purpose and non-goals

**Purpose.** A single, step-by-step protocol for every GPU stage in Phase 1 design, so that
any approved run is reproducible, its cost is recorded, its failures are loud, and its
outputs can be verified against the existing record without re-running anything.

**Non-goals.** This protocol does not authorise any run. Every stage still needs, in order:
(a) a Kaggle quota check stating the remaining hours, (b) the owner's explicit go-ahead for
that stage, and (c) the lockfile recorded before training. A long brief is not consent to
spend quota. This protocol does not cover CPU-only work (tests, TF-IDF refits, leakage
audits) except where a CPU step gates a GPU stage. It does not cover paper corrections —
those wait until the GPU stages produce evidence.

## 2. Ground rules (apply to every GPU stage)

1. **One stage, one approval.** Stages are approved individually. Approval for P2-02 does
   not cover P2-03, and approval for a pilot does not cover a bulk run.
2. **Quota first, always.** Before each stage, state: remaining Kaggle GPU hours, reset day,
   exact stage, expected GPU hours (from file 02), and what will be spent. If the expected
   cost exceeds the remaining quota, stop and re-plan — do not start and hope.
3. **Lockfile before training.** No training run starts until its environment lockfile is
   captured and saved (see §4). A run without a lockfile is not a result; it is an anecdote.
4. **Checkpoints verified before use.** No checkpoint is loaded for scoring or training
   until its SHA-256 matches the manifest and its param count matches the recorded value
   (see §5). Never train or score on an unverified checkpoint.
5. **Fail fast, never fall back silently.** If a checkpoint is missing or corrupt, the run
   raises an error naming the path and the Kaggle dataset + version, and stops. It never
   silently loads untrained `roberta-base` weights and reports the result as if it were a
   fine-tuned model. (This is the P2-07 decision; the Phase 1 closure implemented fail-fast
   in `checkpoint.py` and the training scripts with an `--allow-pretrained-fallback` escape
   hatch — the hatch must be passed explicitly, per run, and its use recorded in the output
   metadata. A run that used the hatch is labelled as untrained-fallback in every table it
   feeds.)
6. **Thresholds on validation only, never test, never OOD.** Unchanged from the existing
   protocol. Any threshold fitted on test data invalidates the run.
7. **Splits are fixed.** `results/splits.json` — train 11,215 / val 2,803 / test 3,495.
   OOD sets are test-only. No re-splitting without a new protocol version.
8. **Record everything, in the output file.** Per-run metadata (§9) is written by the run
   itself, not reconstructed afterwards from memory or chat.
9. **Upload before closing.** Kaggle `/kaggle/working` scratch is wiped at session end.
   Outputs are uploaded to the results dataset (or downloaded) before the session closes.
   A result that exists only in a closed session does not exist.
10. **Close idle sessions.** An open GPU session burns quota while idle. When a stage
    finishes, upload, verify the upload, and close the session.

## 3. Stage map — legacy configs P2-01–P2-08

The legacy configs in `results/reproducibility_phase1/phase2_configs/` are draft JSON
configurations prepared 3 December 2026, each marked `DRAFT — pending owner go-ahead.
DO NOT EXECUTE`. They are the source of truth for per-stage numbers (hyperparameters,
open decisions, success criteria); this protocol is the source of truth for *how* a stage
is executed once approved. If a config and this protocol disagree on procedure, this
protocol governs procedure and the disagreement is recorded as a protocol deviation (§10).

| Stage | Legacy config | Title | GPU? | Depends on | Gate (in addition to §2) |
|---|---|---|---|---|---|
| 0 | P2-01 | Checkpoint recovery, environment pinning, deferred Phase 1 fixes | No (download + verify only) | — | Owner go-ahead; Kaggle auth verified |
| 1 | P2-02 | RoBERTa seeds 1 and 7 | Yes (~1–2 GPU-h, estimate) | Stage 0 | Quota check + owner go-ahead + lockfile |
| 2 | P2-03 | Modern OOD evaluation on new sets | Yes (scoring only) | Stage 0, P2-08 | Quota check + owner go-ahead + corpus decision |
| 3 | P2-04 | Robustness: no-op re-check + new perturbations | Yes (scoring only) | Stage 0, Stage 2 | Quota check + owner go-ahead; P2-04a gates P2-04b |
| 4 | P2-05 | XAI faithfulness redo | Yes (LIME/TI/LITA) | Stage 0 (Stage 1 optional) | Quota check + owner go-ahead + sampling-scheme decision |
| 5 | P2-06 | Latency and complexity | Yes (scoring + CNN retrain) | Stage 0 | Quota check + owner go-ahead + separate CNN-retrain approval |
| 6 | P2-07 | Fail-fast on missing RoBERTa checkpoint | No | Owner decision | Fail-fast vs loud-warning decision FIRST |
| 7 | P2-08 | Leakage audit for new sets + 288/3,727 figure | No | New sets in hand | Owner go-ahead |

**Sequencing.** Stage 0 first — nothing else can be re-scored without the checkpoints.
Stages 1 and 4 need the checkpoints from Stage 0 and a GPU. Stage 2 needs the corpus
decision and the Stage 7 audit before any new-set number is reported. Stage 3 needs Stage 2
(the cross-set perturbations run on the new OOD sets) and its own P2-04a re-check must pass
before P2-04b is designed. Stage 5 needs the CNN retrain decision. Stage 6 (the fail-fast
decision) should be settled before Stages 1–5 run, because it changes what every script
does when a checkpoint is missing. Stage 7 can start in parallel with Stage 0 (CPU-only)
but gates Stage 2 reporting.

**Already-done notes (do not redo work):** the Phase 1 closure (3 Dec 2026) already
recovered the checkpoints from local copies, implemented fail-fast, and verified BiLSTM
seed 42 (17 byte-identical copies, predictions 3,495/3,495). Stage 0's remaining work is
therefore verification against the Kaggle datasets and pinning, not a fresh recovery —
and BiLSTM seed 42 needs **no** retrain. The E51 BiLSTM retrain plan covers seeds 1/7 only.
The direct push to main on 3 Dec 2026 does not change this protocol: no commit, push, or
merge is authorised by this document, and the feature branch remains diverged pending the
owner's reconciliation review.

## 4. Environment pinning (before any GPU run)

### 4.1 Kaggle session setup (per session, in order)

1. Owner signs in to Kaggle; phone verification must already be complete (GPU access
   requires it).
2. New notebook → Settings → Accelerator → **GPU** (expect GPU T4 x2; the run uses one
   16 GiB T4 — see file 01 §8.2) → Internet → **ON**.
3. Attach inputs: the repo as a dataset (read-only under `/kaggle/input/`); the checkpoint
   datasets (RoBERTa v1 `syedaaleezazainab/phishing-xai-checkpoint`, DistilBERT v2
   `syedaaleezazainab/phishing-xai-distilbert-checkpoint`); the data CSV if not inside the
   repo dataset. Record dataset slugs + versions in the run metadata.
4. Copy the repo to writable `/kaggle/working/` (per `notebooks/kaggle_run.ipynb` Cells 1–4).
   Never edit files inside `/kaggle/input/` (read-only; edits will fail or be lost).
5. System packages: `apt-get install -y tesseract-ocr libzbar0` (Cell 2). Record versions
   (`tesseract --version`; expected 5.3.4 to match local; `libzbar.so.0.3.0`).
6. Auth check that spends no meaningful quota (file 01 §9.2 step 2): one cell,
   `python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"`
   plus `!nvidia-smi`. Expected: a CUDA torch build, `Tesla T4`. Then proceed — do not
   leave the session open idle.

### 4.2 Lockfile capture — BEFORE training (mandatory)

In the Kaggle session, **before** any training or scoring run:

```
pip install -r requirements-kaggle.txt
pip freeze > requirements-lock-kaggle.txt
python -c "import torch, transformers, sklearn; print(torch.__version__, torch.cuda.is_available()); print(transformers.__version__, sklearn.__version__)"
nvidia-smi
tesseract --version
```

- Save `requirements-lock-kaggle.txt` as a run output (upload it with the results) and
  record its SHA-256 in the run metadata.
- **Never** install `requirements-lock.txt` (the local CPU lockfile) on Kaggle — it would
  replace the CUDA torch build with `torch==2.15.0+cpu`.
- **Never** add a torch line to `requirements-kaggle.txt` — Kaggle pre-installs CUDA torch.
- If the Kaggle image ships transformers 5.x, do **not** force a downgrade: the code falls
  back to Captum automatically (`src/phishing_xai/explain.py`). Record the actual
  transformers version; a 4.x vs 5.x difference between runs is a run condition, not a
  defect to hide.
- If Colab is ever used instead, the same procedure produces `requirements-lock-colab.txt`
  from `requirements-colab.txt`. No Colab lockfile exists yet; the first Colab session
  must create one before training.

### 4.3 Environment record (every run)

Every output JSON carries an `environment` block: GPU model (`nvidia-smi` output),
torch/transformers/scikit-learn versions, lockfile name + SHA-256, Kaggle image/session
identifier if available, tesseract/libzbar versions, Python version, `torch.cuda.is_available()`,
and the git HEAD of the repo copy used. A run whose environment block is missing is
incomplete and must not be merged into any report table.

## 5. Checkpoint recovery order (Stage 0 / P2-01)

Checkpoints are recovered and verified in this order. Do not start a stage that needs a
checkpoint until that checkpoint has passed all three checks below.

### 5.1 Recovery order

1. **RoBERTa seed 42** — `results/best_model.pt` (475.57 MB). The surviving RoBERTa
   checkpoint; the reference for every RoBERTa comparison. (The path
   `results/checkpoints/latest_checkpoint.pt` never existed — do not look for it; use
   `results/best_model.pt`.)
2. **DistilBERT seeds 42 / 1 / 7** — `results/distilbert/seed_{42,1,7}/best_distilbert.pt`
   (255.45 MB each). (The generic `results/best_distilbert.pt` never existed.)
3. **BiLSTM seed 42** — `results/bilstm/best_bilstm.pt` (24.37 MB). Already verified
   locally; re-verify on receipt if re-downloaded. Seeds 1 and 7 remain missing — retrain
   only under the E51 plan and only with owner approval; seed 42 needs no retrain.
4. **CNN** — no checkpoint exists anywhere. Retrain only under P2-06a with its own
   explicit approval (config: emb 200, 128 filters, kernels [3,4,5], max_len 256,
   batch 32, lr 0.001, 8 epochs; recorded train ~30–36 s).
5. **TF-IDF+LR / SVC** — no artefacts; refit on demand (CPU seconds). No recovery needed.
6. **BiLSTM-big (hidden 256)** — deliberately not saved; fresh train only if ever needed,
   not part of any current stage.

### 5.2 Verification checks (each checkpoint, each receipt)

1. **Hash:** `sha256sum -c` against `results/reproducibility_phase1/SHA256SUMS`.
   Expected hashes (manifest, 10 Dec 2026):
   - RoBERTa 42: `cb4748ca2f132877c03df83c007761453bcf816bb8480f6315cb86f54d760fb2`
   - DistilBERT 42: `ffe7fb1fa93872c2cfa4c9515d81ff2f3b0471abb4a874c50dcd4b0335929033`
   - DistilBERT 1: `f08b30e2b07a6222791f37d5b1dc11a73ac4e99b2dc5facf9f3ca04413dc9c52`
   - DistilBERT 7: `6ebd05076c802326f76b6cd01aa20db3e38ab8585e66ae45d5ddb2a2d3da85ca`
   - BiLSTM 42: `dbdaf7aabea598c4ca2f8c88f002866d39043ede9c23f2c6c634e3d691863bd5`
   A hash mismatch means the file is not the verified checkpoint: stop, do not load it,
   record the mismatch, and re-download or escalate to the owner.
2. **Param count on load:** RoBERTa 124,647,170; DistilBERT 66,955,010; BiLSTM 6,236,034;
   CNN 6,308,354 (on retrain). A mismatch means the weights do not match the architecture:
   stop and record. (Known quirk, recorded: a RoBERTa config rebuild gives 124,646,402 —
   768 fewer — because the checkpoint's position embeddings are [514, 768] vs the rebuild's
   [512, 768] and token-type embeddings [1, 768] vs [2, 768]. The checkpoint is correct;
   the rebuild config is wrong. Load the checkpoint's own config.)
3. **Prediction spot-check:** 200-row spot-check then the full 3,495-row test prediction
   comparison against stored predictions; 0 mismatches required (the standard the Phase 1
   closure met for all five verified checkpoints). Any mismatch stops the stage.
4. **Exclusions:** the truncated RoBERTa copy (22 MB, hash H2) and the 4th DistilBERT
   weight set misfiled under a RoBERTa name (hash H3) are **never** copied into the repo
   and never tested. If a download produces either hash, discard it and record why.

### 5.3 Placement rules

- Place verified checkpoints at their manifest paths only. `git status` must show no new
  tracked files after placement (checkpoints are git-ignored `.pt` files).
- Write the manifest + SHA256SUMS verification result into the stage output. Do not edit
  the manifest by hand; update it only through the verification procedure with a dated
  `manifest_updates` entry (as the 10 Dec 2026 BiLSTM update did).

## 6. Seed protocol (5 seeds preferred, 3 minimum)

- **Seeds:** 42 / 1 / 7 throughout. RoBERTa is seed-42-only until Stage 1 completes.
- **3 seeds minimum** for core comparisons: every model in a comparison must have 3 real
  seeds before a three-seed mean ± std is reported for it. A mean over fewer than 3 real
  seeds is not a three-seed mean and must be labelled with its actual n.
- **5 seeds preferred:** add 2 further seeds per core model (values fixed before the run,
  e.g. 123 and 2024, and recorded in the run metadata). The 5-seed mean ± std is the
  preferred reporting basis for RoBERTa vs DistilBERT vs SVC and for the paired bootstrap
  CIs. Cost of the extension: ≈ +1.6–2.8 GPU-h (file 02 §5).
- **Never triplicate.** The stored RoBERTa "3-seed aggregate" is invalid: all three
  per-seed entries are byte-identical copies of seed 42. New seeds are never averaged with
  those entries. Stage 1's success criterion is that `baseline_results.json`'s RoBERTa
  aggregate becomes three real seeds (no triplication) with `train_seconds` and peak
  memory recorded per seed.
- **Seed scope:** the training seed sets the data order, dropout, and initialisation as the
  training code defines it. Whether seeds 1/7 also vary the augmentation sample is an open
  decision in P2-02 — fix it before the run, record the choice, and do not vary it
  mid-stage.
- **Deterministic audits** (leakage, P2-08) need no training seed; record the MinHash seed
  if MinHash is used.

## 7. Step-by-step GPU training protocol (Stage 1 / P2-02, template for all training)

This section is written for RoBERTa seeds 1 and 7 (the only training in the core scope
with a material cost). The same steps apply to any other training (CNN retrain P2-06a,
BiLSTM seeds 1/7 under E51) with the config values swapped.

### 7.1 Before the run (gates)

1. Quota check done and recorded (remaining hours, reset day, expected 1–2 GPU-h for both
   seeds — file 02 §2.2; re-base after the first seed measures the real time).
2. Owner go-ahead for **this** stage, naming the seeds and the max_length decision.
3. Stage 0 complete: checkpoints verified (§5), lockfile captured (§4.2).
4. Open decisions settled and recorded:
   - **max_length:** 512 (match seed 42) vs 256 (match tuning). Default in `run_train.py`
     is 512; tuning used 256. The choice changes the per-seed time and comparability —
     record it; do not default silently.
   - Whether seeds vary the augmentation sample (see §6).
   - Tuning file: copy `best_params.json` from the recorded staging location into the run
     inputs first — batch 8 is not re-derivable from the repo alone (see P2-02).
5. Confirm the training script and config: `scripts/run_train.py`, RoBERTa batch 8 /
   lr 1e-5 / epochs 3 / max_length (per decision) / AdamW per script defaults. If any value
   differs from `results/tuning/best_params.json`, the run is not the tuned config — record
   the deviation as a protocol deviation (§10).

### 7.2 The run (per seed)

1. Start a fresh GPU session (or reuse the Stage 0 session only if it is still open and
   its environment is already pinned — do not assume; re-verify `nvidia-smi` and the
   lockfile hash).
2. Load the verified seed-42 checkpoint only as the *comparison reference*, not as
   training input: seeds 1/7 train from `roberta-base` (`from_pretrained`, then fine-tuned)
   — this is the intentional starting point, not a fallback, and must be recorded as such.
3. Precision: AMP FP16 mixed precision (recommended; file 02 §7.1). Record the precision
   mode in the output. FP32 throughout only if the owner directed it (§10 decision 5).
4. Save a checkpoint every epoch plus the best-validation checkpoint separately; record
   `best_epoch`, best val F1, and val metrics per seed.
5. Record per seed: `train_seconds` (wall-clock around training), peak CUDA memory
   (`torch.cuda.max_memory_allocated()`), GPU model, batch size, lr, epochs run, max_length,
   seed, lockfile SHA-256, checkpoint SHA-256 of the saved artefact.
6. Evaluate on the test set (n=3,495) once per seed, threshold 0.5 for reporting; fit any
   threshold on validation only. Save predictions (`y_pred`, `y_prob`) per seed — never
   aggregate before saving.
7. If a seed fails (OOM, session drop, divergence): follow §8. Do not silently re-run with
   changed hyperparameters and present the result as the planned seed.

### 7.3 After the run (per seed, before closing the session)

1. Verify the saved checkpoint: SHA-256 it, load it, confirm param count 124,647,170,
   and re-run the 200-row prediction spot-check against the just-saved predictions.
2. Upload the checkpoint, predictions, metrics, and lockfile to the results dataset (or
   download them). Verify the upload (list the dataset contents; confirm sizes/hashes).
3. Update the local record only after the owner reviews: the new RoBERTa aggregate is
   three real seeds with per-seed `train_seconds` and peak memory; paired bootstrap CIs on
   3-seed-mean precision differences are computed (DistilBERT-vs-RoBERTa, SVC-vs-RoBERTa,
   TF-IDF+LR-vs-RoBERTa); the verdict generator is re-run and the system-complexity
   report regenerated. None of this happens inside the GPU session — it is local,
   CPU-only follow-up work.
4. Close the session. Record the session's GPU-hours spent (session open time, from Kaggle)
   next to the sum of `train_seconds`, so billing time and training time are never confused
   (the paper's 1.34 h error came from exactly that confusion).

### 7.4 Scoring-only stages (Stages 2–5): same discipline, no training

- Stages 2 (OOD), 3 (robustness), 4 (faithfulness), and 5 (latency) load verified
  checkpoints and score them; they do not train. The same environment pinning (§4),
  checkpoint verification (§5), per-run metadata (§9), and upload-before-closing (§2.9)
  rules apply.
- Stage 2 needs the corpus decision first (Zenodo v3 + Zero-Day as the synthetic track;
  Manual 300 as secondary — P2-03 open decisions) and the Stage 7 leakage audit before
  any new-set number is reported. No synthetic set is ever described as real-world.
- Stage 3 is gated internally: P2-04a (no-op anomaly re-check: two perturbations × two
  models on n=3,495, predictions saved) must reproduce or be corrected before P2-04b
  (homoglyph / paraphrase / image-hidden) is designed. If the no-ops do not reproduce,
  correct the stored values first — do not design new perturbations around a broken
  baseline.
- Stage 4 needs the sampling scheme fixed **before** the run: N=100 faithfulness /
  N=50 ablation (nested, strict subset, same parameters), LIME 300 samples, one
  max_length (128 vs 256 vs 512 — pick one, record it with the checkpoint hash in every
  output). LITA α grid to be confirmed before the run (the paper's α=0.5 "best balance"
  claim is already false for RoBERTa, whose comprehensiveness peaks at α=0.75). Record
  per-explainer per-email timings — LIME and TI costs were never separately recorded.
- Stage 5 needs the CNN retrain approved separately (P2-06a is new training, not
  measurement) and must resolve the competing latency values: each non-canonical value is
  either replaced by a re-measurement or labelled as a second-session measurement in its
  source file. Latency protocol: median of 200, batch 1/8/32, GPU + CPU, with
  `torch.cuda.synchronize()`, warmup, and `nvidia-smi` + CPU model recorded (the fixed
  latency code — the old code timed CPU on CUDA and timed GPU without synchronisation).

## 8. Precision modes, timeouts, failure handling

### 8.1 Precision modes

| Mode | Use | Notes |
|---|---|---|
| AMP FP16 (mixed precision) | Default for RoBERTa/DistilBERT training and scoring on T4 | FP32 master weights, FP16 forward/backward, dynamic loss scaling. T4 has FP16 tensor cores. Record the mode per run. |
| FP32 | Reference runs that must match historical FP32 results exactly; small models (BiLSTM, CNN) where FP16 buys nothing | Slower, more memory. Required if the owner directs FP32 throughout. |
| BF16 | **Do not plan on T4** | T4 (Turing) has no BF16 tensor-core support; BF16 executes without tensor-core speed. If a future GPU supports BF16, that is a new protocol decision, not an assumption. |
| FP16 inference | Scoring/latency runs where the precision is recorded | Halves latency/memory vs FP32; latency figures in file 02 §2.3 are FP32, so an FP16 latency run is a different measurement and must be labelled as such. |

### 8.2 Timeouts and session limits

- Kaggle session cap: **12 h** (GPU and CPU); TPU 9 h. No single job in this design
  approaches it (longest: RoBERTa 5-seed run up to ~4 h; faithfulness redo up to ~2.5 h).
- Internal per-run wall-clock limit: session cap minus 1 h. Checkpoint before the limit;
  a run that hits its internal limit stops cleanly and resumes from the last checkpoint.
- Interactive idle timeout: ~20 min on Kaggle GPU sessions (60-min idle limit on the GPU
  tips page). Use **Save & Run All** for unattended runs so the notebook runs to completion
  in the background; do not rely on an interactive session staying alive.
- Colab (fallback only): 12 h cap, idle disconnect reported ~30–90 min (Google publishes
  no number), execution stops when the browser closes on the free tier. Keep Colab runs
  short and checkpointed; never plan a multi-hour Colab run as if it were Kaggle.

### 8.3 Failure handling (what happens when something goes wrong)

| Failure | Response |
|---|---|
| Checkpoint missing | **Raise `FileNotFoundError` naming the path + Kaggle dataset + version. Stop.** Never load untrained weights. (P2-07 fail-fast; already implemented in `checkpoint.py` + scripts.) |
| Checkpoint corrupt / hash mismatch | **Raise `RuntimeError` with path + cause. Stop.** Never fall back. Re-download or escalate to the owner. |
| Checkpoint loads but param count mismatches | Stop. Record expected vs measured. Do not train/score on it. |
| Out of memory (OOM) | Stop the run; attach `nvidia-smi` output + `torch.cuda.max_memory_allocated()` + batch/max_length/precision to the failure record. Retry once with the levers in order: dynamic padding → smaller micro-batch + gradient accumulation (same effective batch) → gradient checkpointing. If it still OOMs, escalate to the owner — do not silently switch to CPU and report GPU numbers. |
| Session drop / preemption | Resume from the last epoch checkpoint (§7.2 step 4). A resumed run records the interruption and the resume point. If no checkpoint exists yet, the seed restarts from scratch and the lost time is recorded. |
| Divergent / NaN loss | Stop that seed. Record the loss trace and hyperparameters. Do not change the lr mid-stage and present the result as the planned seed — that is a new config needing its own approval. |
| Silent fallback detected (output says `untrained_fallback: true`) | The output is **not** detection evidence. Quarantine it, label it untrained-fallback in every table, and re-run with the checkpoint present. (Historical example: `results/robustness_rerun/baseline_results.json` carries `untrained_fallback: true` with RoBERTa NOT RUN YET — its RoBERTa entries must never be cited as results.) |
| Quota exhausted mid-stage | Stop cleanly, checkpoint, upload what exists, close the session. Do not borrow quota from another week by re-running under a different account or session type. Re-plan against the next week's quota with the owner. |
| Any failure | Write a failure record: stage, seed, timestamp, GPU model, error, memory log, time lost, and the recovery action. A failed run with a record is useful; a failed run with no record will be repeated. |

### 8.4 Resume and checkpoint recovery

- Resume is from the last saved epoch checkpoint only, with the optimiser state if saved;
  if optimiser state was not saved, resume from the checkpoint weights and record that
  the optimiser restarted (the run is then not bit-identical to an uninterrupted run —
  record it as resumed, not clean).
- Test resume once on a short run (one epoch, small subset or one seed's first epoch)
  before the long runs start. A resume path that has never been tested is not a recovery
  plan.
- Keep the best-validation checkpoint separate from the latest-epoch checkpoint; never
  overwrite the best checkpoint with a later worse epoch.

## 9. What is recorded per run (metadata schema)

Every run writes a JSON metadata block into its output (alongside metrics and predictions).
Minimum fields — a run missing any of these is incomplete:

```json
{
  "stage": "P2-02",
  "model": "roberta",
  "seeds": [1, 7],
  "config": {"batch_size": 8, "lr": 1e-05, "epochs": 3, "max_length": 512,
             "optimizer": "AdamW", "precision": "amp-fp16",
             "init": "roberta-base (from_pretrained, then fine-tuned)"},
  "environment": {"gpu": "Tesla T4", "torch": "<cuda build version>",
                  "transformers": "<version>", "python": "3.x",
                  "lockfile": "requirements-lock-kaggle.txt",
                  "lockfile_sha256": "<sha256>",
                  "tesseract": "5.3.4", "libzbar": "0.3.0",
                  "kaggle_session": "<session id if available>"},
  "inputs": {"repo_dataset": "<slug> v<version>",
             "checkpoint_dataset": "<slug> v<version>",
             "splits": "results/splits.json (train 11215 / val 2803 / test 3495)"},
  "checkpoints": [{"model": "roberta", "seed": 42, "path": "results/best_model.pt",
                   "sha256": "cb4748ca...", "params": 124647170, "verified": true}],
  "results": {"train_seconds": "<per seed>", "peak_memory_cuda_mb": "<per seed>",
              "best_epoch": 3, "best_val_f1": "<per seed>",
              "test": {"n": 3495, "threshold": 0.5}},
  "quota": {"remaining_hours_before": "<owner-reported>", "session_hours_spent": "<kaggle>",
            "expected_hours": "1-2"},
  "deviations": [],
  "untrained_fallback": false
}
```

Additional per-stage fields: OOD — set names, row counts, leakage-audit reference (P2-08)
per set; robustness — perturbation definitions (map, rate, fields) + P2-04a gate outcome;
faithfulness — sampling scheme, N, LIME samples, max_length, checkpoint hash, per-explainer
per-email timings, α values; latency — batch sizes, device labels, warmup, synchronisation
flag, percentiles (mean/median/P90/P95), `nvidia-smi` + CPU model.

## 10. Protocol deviations

Any departure from this protocol or from a legacy config's recorded hyperparameters is a
**deviation** and must be recorded in the run's `deviations` field with: what changed, why,
who approved it, and whether the run remains comparable to the historical numbers. Examples
that count as deviations: a different max_length, a different effective batch, a resumed
run without optimiser state, a transformers 5.x run compared against a 4.x run, a Colab
run reported alongside Kaggle T4 runs. A deviation does not invalidate a run — an
*unrecorded* deviation does.

## 11. Assumptions

1. Kaggle remains the plan of record (T4 x2, one 16 GiB T4 used) and the repo notebook
   (`notebooks/kaggle_run.ipynb`) remains the GPU runner. If the owner directs Colab or
   another platform, §4 must be redone for it.
2. The owner (not this design) performs the quota check, the sign-in, and any credential
   handling. No credential value is ever pasted, printed, or stored by this protocol.
3. The legacy configs P2-01–P2-08 are accurate summaries of their stages' hyperparameters
   and open decisions as of 3 Dec 2026; where they say "not estimated — estimate at
   execution time", file 02 supplies the execution-time estimate.
4. Fail-fast is the assumed P2-07 outcome (it is already implemented in the closure code);
   if the owner instead chooses loud-warning, every script's missing-checkpoint behaviour
   must be re-verified before Stages 1–5 run, because the historical silent-fallback
   failures happened under loud-warning.
5. The historical environment (torch 2.11 / transformers 5.20.2, single T4) is the
   reference; future runs record their own environment and are not silently pooled with it.

## 12. What is UNVERIFIED (do not cite as fact)

| # | Item | How to verify |
|---|---|---|
| U-01 | Kaggle remaining quota; credential validity; dataset reachability | Owner live check (file 01 §9.2) |
| U-02 | Current Kaggle image versions | Lockfile capture in the first approved session (§4.2) |
| U-03 | RoBERTa training time per seed; RoBERTa peak CUDA memory | Measure in Stage 1 (§7.2 step 5) |
| U-04 | Resume-from-checkpoint works for `run_train.py` | Test resume on a short run before long runs (§8.4) |
| U-05 | Whether seeds 1/7 vary the augmentation sample | Owner decision before Stage 1 (P2-02 open decision) |
| U-06 | RoBERTa max_length for seeds 1/7 (512 vs 256) | Owner decision before Stage 1 (P2-02 open decision) |
| U-07 | Faithfulness sampling scheme, max_length, LITA α grid | Owner decisions before Stage 4 (P2-05 open decisions) |
| U-08 | OOD corpus list (Zenodo v3, Zero-Day, Manual 300) | Owner corpus decision before Stage 2 (P2-03) |
| U-09 | CNN retrain approval (P2-06a) | Separate owner approval (Stage 5 gate) |
| U-10 | Fail-fast vs loud-warning (P2-07) | Owner decision FIRST (§3, Stage 6) |
| U-11 | Leakage figure 288/3,727 (7.7%) | Stage 7 audit (P2-08) |
| U-12 | Second latency session 17.83 ms (D-13) | Re-measure with a named canonical run (Stage 5) |
| U-13 | The 376-passed test-suite claim | Fresh full-suite run with a saved log (owner decision) |

## 13. Owner decisions needed

1. **Fail-fast vs loud-warning (P2-07) FIRST.** Recommended: fail-fast (already implemented
   in the closure code). Nothing in Stages 1–5 should run until this is settled, because it
   changes every script's missing-checkpoint behaviour. Also confirm the escape-hatch flag
   name (`--allow-pretrained-fallback` as implemented).
2. **Quota + stage approvals, one stage at a time.** For each stage: state remaining quota,
   then give an explicit go-ahead naming the stage. (Stage 1 first after Stage 0.)
3. **RoBERTa seeds 1/7 open decisions:** max_length 512 vs 256; whether seeds vary the
   augmentation sample. Both before Stage 1.
4. **Seed protocol:** 3 seeds minimum or 5 seeds preferred for core comparisons?
   (Cost difference ≈ +1.6–2.8 GPU-h; file 02 §5.)
5. **Precision mode:** AMP FP16 (recommended) or FP32 throughout? Record the choice per run.
6. **Corpus decision (Stage 2):** approve the new-set list (Zenodo v3 + Zero-Day synthetic
   track; Manual 300 secondary) or direct a different list — before Stage 2.
7. **Faithfulness decisions (Stage 4):** sampling scheme (N=100 / ablation N=50 nested),
   max_length (128 vs 256 vs 512), LITA α grid, and whether the redo runs before or after
   Stage 1.
8. **CNN retrain (Stage 5, P2-06a):** approve as part of Stage 5 or defer? It is new
   training, not measurement, and needs its own approval.
9. **Leakage figure (Stage 7):** if the 288/3,727 figure cannot be computed, is it withdrawn
   from the paper or merely labelled unverified? (Paper-correction decision; P2-08 open
   decision.)
10. **Kaggle CLI:** approve installing the Kaggle CLI locally (for `kaggle quota` / dataset
    checks) or direct that all Kaggle checks happen in the browser/notebook only.
11. **Test-suite baseline:** accept the log-verified counts (351/2 and 334/7/2) or approve a
    fresh full-suite run to log-verify the 376-passed claim before GPU work starts.

## Appendix A — Pre-run checklist (copy into the stage record)

```
Stage: ____  Legacy config: ____  Date: ____  Owner go-ahead (quote/date): ____
[ ] Quota checked: remaining ____ h, reset ____, expected ____ h
[ ] Session: Accelerator GPU, Internet ON, GPU confirmed (nvidia-smi: ____)
[ ] Inputs attached: repo ____ v____, checkpoints ____ v____, data ____
[ ] System packages: tesseract ____, libzbar ____
[ ] Lockfile captured: requirements-lock-kaggle.txt, sha256 ____
[ ] Checkpoints verified: sha256 -c OK; params OK; 200-row spot-check OK
[ ] Open decisions settled (list): ____
[ ] Config matches tuning file (or deviation recorded): ____
[ ] Precision mode: ____  Effective batch: ____ (micro ____ x accum ____)
[ ] Checkpoint-every-epoch ON; resume tested: ____
[ ] Outputs uploaded + verified before session close: ____
[ ] Session closed; session GPU-h spent: ____
```

## Appendix B — Sources (read-only)

- `results/reproducibility_phase1/phase2_configs/P2-01 … P2-08` + `README.md` (stage
  definitions, hyperparameters, open decisions, success criteria, approval gates)
- `results/reproducibility_phase1/PHASE2_PLAN.md` (Priorities 1–6, Stage B §6)
- `results/reproducibility_phase1/checkpoint_manifest.json`, `SHA256SUMS`
- `results/reproducibility_phase1/BILSTM_RETRAIN_PLAN.md` (E51 plan)
- `results/reproducibility_phase1/verify_benchmark.py` (D-13 note; latency verification)
- `results/system_complexity_report.json`, `results/RESULTS.md` (recorded timings, latency,
  test-suite counts)
- `notebooks/kaggle_run.ipynb` (Cells 1–4 setup), `notebooks/colab_run.ipynb`
- `requirements-kaggle.txt`, `requirements-colab.txt`, `requirements-lock.txt`
  (install rules; CPU-lockfile trap)
- `PHASE1_CONSISTENCY_AUDIT.md`, `PHASE1_DISCREPANCY_REGISTER.md` (D-01–D-18)
- Files 01 and 02 of this Phase 1 design set (environment audit; compute estimates).
