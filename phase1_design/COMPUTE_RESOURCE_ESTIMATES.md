# 02 — Compute Resource Estimates (Phase 1 design)

**Project:** Phishing Email Detection with XAI (reimplementation of Uddin, Mahiuddin & Sarker 2026)
**Repo:** `~/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`
**Status:** DRAFT — Phase 1 design only. Estimates, not measurements. No training, no GPU use,
no data generation, no commits, no pushes, no edits to any existing file.
**Estimated:** 10 December 2026, from recorded timings in the repo (cited per figure) plus
explicit derivations where no recording exists. Anything derived or assumed is labelled as such.

> Naming note: this work is **Phase 1 design**. The repo contains legacy files under
> `results/reproducibility_phase1/phase2_configs/` whose directory name is a legacy label retained as-is;
> that name is legacy. Those files are referred to below only by path, as draft configs
> marked DO NOT EXECUTE. Nothing in this document authorises executing them.

## 1. Headline result

| Scope | GPU-hours (T4) | Basis |
|---|---|---|
| **Core scope, 3-seed minimum** (legacy P2-02–P2-06: RoBERTa seeds 1/7, OOD scoring, robustness, faithfulness redo, latency + CNN retrain) | **≈ 3–6 GPU-h** before contingency; **≈ 4–7 GPU-h** with 30% contingency | Recorded per-seed train seconds + recorded per-email latency/explanation costs (§2–§4) |
| **Core scope, 5-seed protocol** (5 seeds preferred for core comparisons; adds 2 more RoBERTa seeds plus 2 extra seeds per other model) | **≈ 5–10 GPU-h** with contingency | §5 |
| **Plus synthetic-data pilots** (LLM generation pilot + CTGAN/TVAE fits) | **+2–10 GPU-h planning allowance — UNVERIFIED** | No historical timing exists; §6. Full-scope range **≈ 7–20 GPU-h** |
| **CPU-only work** (TF-IDF refits, leakage audits, tests) | 0 GPU-h; ≈ 0.5–2 CPU-h wall time | §3.5, §7 |

All three scopes fit inside **one Kaggle week (~30 GPU-hours, published figure — owner's
actual remaining quota UNVERIFIED)** in the low and middle scenarios. The high end of the
full scope (slow LLM throughput) could exceed one week; that is why LLM generation is
scoped as a small pilot first, not a bulk run (§6.1). Nothing here spends quota — these are
planning numbers for the owner to approve against a quota check (see file 01 §9).

## 2. What the estimates are built on (recorded history)

### 2.1 Recorded training times (`train_seconds`, Tesla T4, Kaggle, Nov 2026)

All figures below are read from repo artefacts, not remembered. Sources:
`results/system_complexity_report.json`, `results/baselines/baseline_results.json`,
`results/distilbert/summary.json`, `results/reproducibility_phase1/BILSTM_RETRAIN_PLAN.md`,
`results/reproducibility_phase1/EXPERIMENT_INVENTORY.md`.

| Model | Config (recorded) | `train_seconds` per seed | 3-seed total | GPU-hours (3 seeds) | Status |
|---|---|---|---|---|---|
| RoBERTa | batch 8, lr 1e-5, epochs 3, max_length 512 (final; tuning used 256), 11,215 train + 2,863 aug = 14,078 rows | **null — NOT RUN YET** (all three stored per-seed entries are byte-identical copies of seed 42; no training time was ever recorded) | — | — | **UNVERIFIED — estimated, §2.2** |
| DistilBERT | batch 16, lr 2e-5, epochs 3, max_length 256, wd 0.01, patience 3 | 388.27 / 388.63 / 389.11 (mean **388.67 s**) | 1,166.0 s | **0.324** | Recorded. (The paper §V-A claim of "1.34 GPU hours" for this run is FALSE — 1,166 s = 0.32 h, ~4.1× too large. The 1.34 h in `docs/PROJECT_LOG.md` is a billing total across 6 kernels, not a training time.) |
| BiLSTM (tuned) | emb 200, hidden 64, layers 2, dropout 0.5, lr 0.002, max_len 128, batch 16, patience 3, epochs_run 7 (early stopping, max 8) | aggregate mean **135.80 s** (std 38.88); inner per-seed `train_info` 157.51 / 155.48 / 89.31 s; outer per-seed sum 407.40 s | 407.4 s | **0.113** | Recorded. Outer vs inner differ because the outer figure wraps the build call; the aggregate mean 135.80 s is the figure used here. |
| CNN | emb 200, 128 filters, kernels [3,4,5], max_len 256, batch 32, lr 0.001, epochs 8 | **31.90 s** outer / **30.05 s** inner (1 seed only); robustness-rerun refit recorded **36.05 s** | ~96–108 s (3 seeds, projected) | **~0.027–0.030** | Recorded for 1 seed; 3-seed total is a projection. |
| TF-IDF+LR | C=10, word ngram (1,2), max_features 20,000 | mean **8.36 s** (std 4.32) | 25.1 s | 0 (CPU) | Recorded (CPU time, not GPU). |
| TF-IDF+SVC | C=5, char ngram (3,6), max_features null | mean **109.44 s** (std 19.65) | 328.3 s | 0 (CPU) | Recorded (CPU time, not GPU). |
| Dummy | — | 0.002 s | — | 0 | Recorded; irrelevant to budget. |

**Critical correction carried through this document:** the task brief's note that
"RoBERTa ~159 s/seed is BiLSTM's figure" is itself the trap this table avoids. The
~159 s figure is a BiLSTM inner per-seed value (157.51 s, seed 42); it has nothing to do
with RoBERTa, whose training time was never recorded. Any estimate that prices RoBERTa
at ~159 s/seed is wrong by a factor of roughly 10–20 (see §2.2).

### 2.2 RoBERTa per-seed training time — derived estimate (NOT measured)

No RoBERTa `train_seconds` exists anywhere in the repo. The planning figure is derived
from the measured DistilBERT time by scaling, and it agrees with the independent estimate
already recorded in legacy config P2-02 ("~30–60 minutes per seed on a Tesla T4; no RoBERTa
training time is recorded anywhere, so this is unmeasured until the run records it").

Derivation (state it so it can be checked, not trusted):

- DistilBERT measured: 389 s/seed at 66,955,010 params, max_length 256, batch 16, 3 epochs.
- RoBERTa: 124,647,170 params (1.86× DistilBERT), max_length 512 (2× sequence length),
  batch 8 (2× as many optimiser steps per epoch as batch 16).
- Naive multiplicative scaling: 389 × 1.86 × 2 (sequence) × 2 (steps) ≈ 2,900 s ≈ 48 min/seed.
  This is an upper-ish scaling: attention cost grows quadratically with sequence length but
  most per-token work grows linearly, and the batch-8 step count doubles only the step
  overhead, not the per-token FLOPs. A linear-token scaling gives 389 × 1.86 × 2 ≈ 1,450 s
  ≈ 24 min/seed. The honest band spanning both scalings is **~25–50 min/seed**.
- Adopted planning figure: **30–60 min/seed** (matches P2-02; the top of the band covers
  checkpoint saving, evaluation after each epoch, and Kaggle contention).
- **First-seed rule:** the first RoBERTa seed run measures the real number; all later
  RoBERTa budgeting is re-based on that measurement, and this derivation is then discarded.

### 2.3 Recorded inference latency (median of 200, batch 1, Tesla T4)

Source: `results/rerun_latency/latency_explain_time.json` (19 Nov 2026) and
`results/distilbert/latency/latency_explain_time.json` (20 Nov 2026); canonical values as
used by `results/system_complexity_report.json` and the paper.

| Model | GPU median | CPU median | Full test pass (3,495 emails, batch 1, GPU) |
|---|---|---|---|
| RoBERTa | **15.50 ms/email** (mean 18.58) | 242.50 ms/email | ≈ 54 s |
| DistilBERT | **9.07 ms/email** (mean 9.05) | 118.62 ms/email | ≈ 32 s |
| BiLSTM | 8.37 ms/email (mean 7.76) | 19.90 ms/email | ≈ 29 s |
| TF-IDF+LR | NOT MEASURED (no GPU implementation) | 1.09 ms/email | ≈ 3.8 s (CPU) |
| TF-IDF+SVC | NOT MEASURED (no GPU implementation) | 8.47 ms/email | ≈ 29.6 s (CPU) |
| CNN | WITHDRAWN — the kernel's "CPU" 1.65 ms was timed on CUDA; the 1.33 ms GPU figure was timed without CUDA synchronisation and is unverified. No valid CNN latency exists. | — | Must be re-measured (P2-06) |

Notes: (a) batch-1 figures are an upper bound for scoring cost — batched scoring (batch
8/32) will be faster per email; P2-06 measures batch 1/8/32. (b) The DistilBERT system
table also carries a GPU figure of 9.57 ms from the final-training driver (3-seed
aggregate); the latency-kernel figure 9.07 ms is used here as canonical. (c) A second
latency session exists — see §2.4.

### 2.4 The second latency run (D-13) — unresolved, and what it costs the estimates

A second RoBERTa latency measurement exists: **GPU 17.83 ms / CPU 234.58 ms** (median of
200, batch 1), in `results/distilbert/latency/latency_explain_time.json` (20 Nov 2026),
against the canonical 15.50 / 242.50 ms in `results/rerun_latency/latency_explain_time.json`
(19 Nov 2026). That is a ~15% gap between two sessions measuring the same checkpoint with
the same protocol. The Phase 1 discrepancy register records this as **D-13, unresolved**
(no canonical run named at audit time). A later verification note in
`results/reproducibility_phase1/verify_benchmark.py` attributes the gap to run-to-run
variation on shared Kaggle hardware (different T4 instances, clock states, co-tenancy) and
treats 15.50 ms as canonical because the system-complexity report and the paper use it —
but that attribution is itself an interpretation, not a re-measurement. For budgeting, the
gap is immaterial (scoring is minutes either way); for reporting, P2-06 must re-measure
latency with a named canonical run and record both sessions. **This document uses 15.50 ms
as canonical and flags 17.83 ms wherever a latency figure is quoted.**

### 2.5 Recorded explanation costs (per email)

Source: `results/rerun_latency/latency_explain_time.json` and
`results/distilbert/latency/latency_explain_time.json`; LITA, median of the same 10 test
emails Stage C explained, `lime_samples=1000`.

| Model | Method | Median s/email | Mean | n | Cost of 100 emails |
|---|---|---|---|---|---|
| RoBERTa | LITA | **30.87** | 36.65 (std 22.85; range 14.62–75.92) | 10 | ≈ 51 min |
| DistilBERT | LITA | **15.69** | 14.32 (std 5.20; range 7.55–21.37) | 10 | ≈ 26 min |
| BiLSTM | LITA-IG | **1.87** | 1.71 (std 0.49; range 0.66–2.30) | 10 | ≈ 3 min |
| TF-IDF+LR / SVC | — | NOT RUN YET (no LITA path; coefficient faithfulness 0.0272/0.5531 recorded for LR only) | — | — | — |

The cost driver is LIME perturbation sampling, not the model forward pass: RoBERTa LITA
is ~2,000× slower per email than a single RoBERTa GPU inference (30.87 s vs 15.50 ms).
Historical faithfulness run: `results/faithfulness.json` metadata records sample_count 97,
max_length 128, seed 42, model RoBERTa, method LITA — so the historical N is ~97, not 100.

## 3. Per-model compute tables

### 3.1 Training cost (GPU, Tesla T4)

| Model | Per seed | 3 seeds | 5 seeds | Precision note |
|---|---|---|---|---|
| RoBERTa | **30–60 min (ESTIMATE, §2.2)** | — (only 2 new seeds needed: 1–2 h) | 4 new seeds: **2–4 h** | FP32 master + FP16 mixed precision recommended (§7.1); first seed measures the real time |
| DistilBERT | 389 s (6.5 min, measured) | 1,166 s = 0.32 h (measured; already done — no retrain needed) | +2 seeds: 778 s = 0.22 h | FP16 mixed precision; measured peak CUDA 1,725 MB (recorded — see §7.3 caveat) |
| BiLSTM | 136 s mean (2.3 min, measured) | 407 s = 0.11 h (seed 42 verified; seeds 1/7 only if retrain approved) | +2 seeds: 272 s = 0.08 h | Small; FP32 fine; measured peak CUDA 167 MB |
| CNN | 30–36 s (measured, 1 seed) | ~96–108 s projected = 0.03 h | ~150–180 s = 0.04–0.05 h | Small; FP32 fine; latency must be re-measured, not assumed |
| TF-IDF+LR | 8.4 s CPU | 25 s CPU | 42 s CPU | CPU only; 0 GPU-h |
| TF-IDF+SVC | 109 s CPU | 328 s CPU | 547 s CPU | CPU only; 0 GPU-h |

### 3.2 Inference / scoring cost (GPU unless noted)

| Task | Models | Emails per pass | Cost per pass (batch 1, canonical latencies) |
|---|---|---|---|
| Test-set scoring (n=3,495) | RoBERTa / DistilBERT / BiLSTM | 3,495 | ≈ 54 s / 32 s / 29 s GPU |
| Test-set scoring | TF-IDF+LR / SVC | 3,495 | ≈ 4 s / 30 s CPU |
| OOD scoring, one set (~1,000–2,000 emails) | One transformer | 1,000–2,000 | ≈ 15–30 s GPU (RoBERTa); ~10–20 s (DistilBERT/BiLSTM) |
| OOD scoring, all 5 OOD sets × 5 models | All | ~5,000–10,000 model-emails | ≈ 10–20 min GPU + ≈ 5 min CPU (TF-IDF) |
| Robustness, one perturbation × 5 models (n=3,495) | All | 3,495 × 5 | ≈ 2–3 min GPU + ≈ 1 min CPU |
| Robustness, 3 perturbations × 5 models | All | 3,495 × 15 | ≈ 7–10 min GPU + ≈ 2 min CPU |
| Latency measurement (P2-06: median of 200, batch 1/8/32, GPU+CPU) | All | 200 × 3 batches × 2 devices × 5 models | ≈ 15–30 min wall (incl. warmup, model loading, synchronisation) |

OOD set sizes: the primary set PhishNChips v5.2 is 2,000 rows (per P2-08: `phishnchips 0/2000`);
the 5 OOD sets share one 1,000-email legit sample. Other OOD set sizes are **UNVERIFIED** —
the per-set costs above assume 1,000–2,000 emails and must be re-based on the actual set
sizes once the corpus decision is made (P2-03).

### 3.3 Explanation cost (GPU)

| Task | Cost | Basis |
|---|---|---|
| Faithfulness redo, LITA only (P2-05: N=100 × 3 models) | RoBERTa 51 min + DistilBERT 26 min + BiLSTM 3 min = **≈ 81 min = 1.35 GPU-h** | §2.5 medians × 100 |
| Faithfulness redo, all 4 explainers (LIME + TI + LITA + random baseline) + ablation N=50 (nested subset) | **≈ 1.3–2.5 GPU-h** | LITA is the slowest explainer and dominates; LIME/TI/random + ablation budgeted at ~0.5–1.0× the LITA cost. LIME and TI per-email costs were **never separately recorded** — this multiplier is an assumption, not a measurement. |
| 10-email local explanations re-run (P2-05) | ≈ 5 min (RoBERTa) + 3 min (DistilBERT) + <1 min (BiLSTM) | §2.5 × 10 |
| Multimodal faithfulness (E26, n=96 image/PDF set) | **UNVERIFIED** — no timing recorded; budget as a faithfulness pass over 96 items at the slowest applicable rate and record the real cost | No historical figure exists |

Caveats: (a) measured LITA costs used `lime_samples=1000`; P2-05 plans LIME 300 samples.
LIME cost scales with sample count, so the LIME portion should come in under the
`lime_samples=1000` rate — the 1.3–2.5 h band is therefore an upper-ish planning band, and
the redo must record per-explainer per-email timings so the next estimate is measured.
(b) The wide RoBERTa LITA range (14.62–75.92 s/email, std 22.85) means the 100-email
RoBERTa LITA cost could plausibly run 25–125 min; the 51-min figure is a median-based
central estimate, not a bound. (c) RoBERTa faithfulness is seed-42-only unless P2-02 runs
first (P2-05 open decision).

### 3.4 Hybrid / ensemble inference cost

Ensemble inference cost is the sum of its members plus fusion overhead (a weighted vote or
a small stacking meta-learner; the meta-learner itself is CPU seconds to fit and
microseconds to apply). No joint ensemble training is planned; each member is trained
once and reused.

| Ensemble | Members | Latency/email (batch 1) | Full test pass (3,495) |
|---|---|---|---|
| RoBERTa + DistilBERT + TF-IDF+SVC (weighted fusion) | 15.50 + 9.07 + 8.47 ms | ≈ 33 ms | ≈ 116 s |
| RoBERTa + BiLSTM + TF-IDF+LR | 15.50 + 8.37 + 1.09 ms | ≈ 25 ms | ≈ 87 s |
| All five models | 15.50 + 9.07 + 8.37 + 8.47 + 1.09 ms | ≈ 43 ms | ≈ 149 s |

Fusion overhead is negligible (<1 ms/email for a weighted vote). If a stacking meta-learner
is fitted, add one CPU pass over out-of-fold predictions (seconds). **Ensemble cost is
scoring cost, not training cost — do not budget it as training.**

### 3.5 CPU-only work (0 GPU-h)

| Work | Cost | Where |
|---|---|---|
| TF-IDF+LR refit (3 seeds) | 25 s CPU | Local or Kaggle CPU |
| TF-IDF+SVC refit (3 seeds) | 328 s CPU | Local or Kaggle CPU |
| Leakage audit (P2-08: exact + near-duplicate + URL overlap over 17,487 unique train hashes vs each new set) | Minutes to tens of minutes CPU per set (hash-based; no timing recorded — **UNVERIFIED**, pilot on one set first) | Local |
| Full test suite | ~4–6 min CPU (241.16 s Phase 1 log; 239.49 s finalization log) | Local |
| Checkpoint hash verification | Seconds per file (`sha256sum -c`) | Local / Kaggle |

## 4. Worked totals by legacy config (P2-01–P2-08)

Mapping to the legacy draft configs in `results/reproducibility_phase1/phase2_configs/`
(names are legacy; all are marked DO NOT EXECUTE; each needs its own quota check + owner
go-ahead — see file 15).

| Config | Work | GPU-h (low–high) | Basis |
|---|---|---|---|
| P2-01 checkpoint recovery + env pinning | Download + verify only | **0** | No training; download time is wall-clock, not GPU |
| P2-02 RoBERTa seeds 1 and 7 | Train 2 seeds | **1.0–2.0** | 2 × 30–60 min (§2.2); P2-02's own estimate agrees (1–2 GPU-h total) |
| P2-03 modern OOD evaluation | Scoring only (5 models × new sets) | **0.2–0.5** | §3.2; set sizes unverified — re-base on actual corpus |
| P2-04 robustness | Scoring only (P2-04a no-op re-check + P2-04b 3 new perturbations) | **0.2–0.5** | §3.2; paraphrase generation cost (if LLM-generated) is separate — see §6.1, UNVERIFIED |
| P2-05 faithfulness redo | N=100 × 4 explainers × 3 models + ablation N=50 | **1.3–2.5** | §3.3; dominant cost in the core scope |
| P2-06 latency + complexity | CNN retrain (~30–36 s) + latency measurement | **0.1–0.3** | §3.1 + §3.2; FLOP comparison (P2-06c) is CPU analysis, ~0 GPU |
| P2-07 fail-fast fix | Code change + tests | **0** | CPU-only |
| P2-08 leakage audit | Hash-based audit | **0** | CPU-only |
| **Core subtotal (P2-02–P2-06)** | | **2.8–5.8** | |
| Contingency (one failed/re-run seed, re-measurement, Kaggle contention) at 30% | | +0.8–1.7 | |
| **Core total, 3-seed minimum** | | **≈ 4–7 GPU-h** | |
| 5-seed extension (2 extra seeds per core model + extra scoring) | | +1.6–2.8 | §5 |
| **Core total, 5-seed protocol** | | **≈ 5–10 GPU-h** | |
| Synthetic-data pilots (LLM + CTGAN/TVAE) | | +2–10 (UNVERIFIED allowance) | §6 |
| **Full scope (5-seed + synthetic pilots)** | | **≈ 7–20 GPU-h** | High end dominated by unverified LLM throughput |

## 5. Seed protocol and its cost (5 seeds preferred, 3 minimum)

File 15 specifies the seed protocol; this section prices it.

- **3 seeds minimum (42 / 1 / 7)** for core comparisons: RoBERTa needs 2 new seeds (1, 7);
  DistilBERT already has 3; BiLSTM seed 42 is verified and seeds 1/7 need retraining only
  if the owner approves it (the E51 retrain plan exists; seed 42 needs no retrain); CNN
  has 1 seed and needs 2 more for a 3-seed mean.
- **5 seeds preferred:** add 2 further seeds per core model (seed values to be fixed before
  the run — e.g. 123 and 2024 — and recorded; do not reuse 42/1/7). Added cost:
  RoBERTa 2 × 30–60 min = 1.0–2.0 h; DistilBERT 2 × 389 s = 0.22 h; BiLSTM 2 × 136 s =
  0.08 h; CNN 2 × ~33 s = 0.02 h; extra scoring/faithfulness per-seed ≈ 0.3–0.5 h.
  Total addition **≈ 1.6–2.8 GPU-h**.
- A 5-seed mean with a reported standard deviation is the point: the current RoBERTa
  "3-seed aggregate" is invalid (three byte-identical copies of seed 42), and no
  three-seed-mean difference involving RoBERTa can be computed until real seeds exist.
  Do not average a new seed with the old triplicated entries.

## 6. Synthetic data generation (no history — planning allowances only)

No LLM generation and no GAN/CTGAN/TVAE training has ever run in this project. There is no
recorded timing to scale from. The figures in this section are **planning allowances with
stated assumptions**, not estimates. Each must be replaced by a measured pilot cost before
any bulk generation is approved.

### 6.1 LLM generation (synthetic phishing emails)

Cost formula: `GPU-hours = N_emails × tokens_per_email ÷ throughput_tokens_per_second ÷ 3600`.

Worked example (assumptions labelled): 5,000 emails × ~200 tokens/email = 1,000,000 tokens.
At a local 7–8B-parameter model on a single T4 generating ~10–20 tokens/s (ASSUMPTION —
throughput is UNVERIFIED and depends on model, quantisation, batching, and sequence length),
that is 50,000–100,000 s = **14–28 GPU-h for 5,000 emails** — more than the entire core
scope, and not feasible in one Kaggle week alongside other work. Consequences:

- **Do not plan bulk LLM generation on a single T4.** Pilot first: 500 emails at the same
  assumptions = 1.4–2.8 GPU-h. Measure the real throughput in the pilot, then re-budget.
- Alternatives to price in the pilot decision (owner decision, not assumed here): API
  generation (no GPU-h, but API cost and data-governance review — the generated text
  leaves the project; no API key or provider is assumed in this design), or a smaller
  local model, or batched generation (vLLM-style batching raises throughput several-fold
  on the same card — also UNVERIFIED for this codebase, which has no vLLM integration).
- Generation cost is separate from the cost of *scoring* the generated emails with the
  detectors (scoring: 5,000 emails × ~15 ms ≈ 75 s GPU for RoBERTa — negligible by
  comparison) and from human review of generated samples (wall-clock, not GPU).
- Planning allowance for a pilot-scale LLM track (500–2,000 emails, local model):
  **1–6 GPU-h**, to be replaced by the pilot measurement.

### 6.2 GAN / CTGAN / TVAE generation (tabular)

CTGAN/TVAE here would model tabular features (not raw email text). At this scale
(~17,513 retained rows, tens of features), a CTGAN fit is typically minutes to tens of
minutes on GPU — but that is a general expectation, not a measurement in this repo, and
no CTGAN/TVAE code exists in the repo yet. Planning allowance: **0.25–1.0 GPU-h per model
fit including a small tuning sweep**, pilot on CPU first (CTGAN trains acceptably on CPU
at this row count — ASSUMPTION to verify in the pilot), then confirm on GPU only if the
CPU pilot is too slow. Record per-fit wall time and epoch count; the pilot measurement
replaces this allowance.

### 6.3 Synthetic-data total

Pilot-scale LLM (1–6 h) + CTGAN/TVAE fits (0.5–2 h for two models) + scoring the generated
sets (~0.1 h) ≈ **2–10 GPU-h planning allowance**, carried as a separate line in §4 so a
bad LLM assumption cannot silently inflate the core budget.

## 7. How to run inside the budget (efficiency measures)

### 7.1 Precision modes (T4-specific)

- **T4 hardware:** Turing, FP16/INT8 tensor cores, **no BF16 tensor-core support**.
  BF16 will execute (via FP32 fallback paths) but without tensor-core speed — do not plan
  a BF16 speedup on T4. FP16 mixed precision (AMP) is the available fast path.
- **Recommended:** mixed precision FP16 (AMP) for RoBERTa/DistilBERT training: FP32 master
  weights + FP16 forward/backward, dynamic loss scaling. Expected effect (general, not
  measured here): ~1.5–2× training speedup and ~halved activation memory vs FP32. The
  first RoBERTa seed should record both the AMP setting and the measured time so the
  speedup is evidenced, not assumed.
- **FP32** remains the reference for any number that must match a historical FP32 result
  exactly (e.g. reproducing seed-42 predictions). Do not mix precisions within one
  comparison without recording which runs used which.
- **Inference:** FP16 halves latency and memory for scoring; record the precision in every
  latency output. Latency figures in §2.3 are FP32 (historical runs did not record a
  precision flag — another reason P2-06 re-measures with full metadata).

### 7.2 Memory budget (single 16 GiB T4; derivation, not measurement)

| Component | RoBERTa (FP32) | RoBERTa (AMP FP16) | DistilBERT (AMP FP16) |
|---|---|---|---|
| Weights (124.6M / 67.0M params) | ~500 MB | ~250 MB FP16 + ~500 MB FP32 master | ~134 MB + ~268 MB master |
| AdamW states (2× FP32 per param) | ~1,000 MB | ~1,000 MB | ~536 MB |
| Gradients | ~500 MB | ~500 MB (FP32) | ~268 MB |
| Activations, batch 8 × seq 512, 12 layers (RoBERTa) | ~2–4 GB (DERIVED estimate: 12 layers × 8 × 512 × 768 × ~10–20 bytes retained per element across attention/MLP intermediates) | ~1–2 GB | batch 16 × seq 256, 6 layers: ~0.5–1 GB |
| **Total (derived)** | **~4–6 GB** | **~3–4 GB** | **~1.5–2.5 GB** |
| Headroom on 16 GiB T4 | Comfortable | Comfortable | Comfortable |

Measured anchors: DistilBERT recorded peak CUDA **1,725 MB** and BiLSTM **167 MB**
(`results/system_complexity_report.json`) — consistent with the derived band for
DistilBERT, but treat the 1,725 MB figure with caution: it is a single recorded value
with no note of batch size or phase (training vs scoring), so it is an anchor, not a
guarantee. **RoBERTa peak CUDA memory was never measured (UNVERIFIED)** — the first
RoBERTa GPU run must log `torch.cuda.max_memory_allocated()` and `nvidia-smi` output.
If memory ever exceeds ~14 GiB, the levers in order are: dynamic padding (§7.3), smaller
micro-batch + gradient accumulation (§7.3), gradient checkpointing (§7.3) — not a bigger
GPU, which the free tier does not offer.

### 7.3 Batching, accumulation, padding, checkpointing

- **Gradient accumulation:** effective batch = micro-batch × accumulation steps
  (e.g. micro 8 × accum 2 = effective 16). Use it to hold the effective batch constant
  if the micro-batch must shrink for memory. Record both numbers in run metadata; a run
  that changes the effective batch is a different training configuration.
- **Dynamic padding:** pad each batch to its longest sequence, not to max_length 512.
  Expected saving (ASSUMPTION — the token-length distribution of the training set has not
  been histogrammed in the repo): if the mean tokenised length is well under 512, dynamic
  padding saves roughly 30–50% of padded tokens and a similar fraction of step time.
  Verify with a token-length histogram in the first session; do not claim the saving until
  measured. Note: dynamic padding changes per-step timings, so train_seconds from a
  dynamic-padding run are not directly comparable to the historical fixed-512 figures.
- **Gradient checkpointing:** trades ~30% extra compute for ~60–70% less activation memory
  (general figures, not measured here). Only enable if memory requires it; it slows the
  run, so it must be recorded as a run condition.
- **Dataloaders:** Kaggle GPU sessions have 4 CPU cores — set `num_workers` 2–4 with
  `pin_memory=True`. More workers than cores will not help and can starve the GPU feed.
  Tokenisation should be pre-done or cached, not repeated per epoch.
- **Checkpoint recovery:** save a checkpoint every epoch (and the best-validation
  checkpoint separately). A failed seed costs the time to the failure plus a few minutes
  to reload and resume — not a full re-run — provided resume-from-checkpoint works. Test
  resume once, on a short run, before the long runs start (see file 15).
- **Memory monitoring:** log `torch.cuda.max_memory_allocated()` at end of run and sample
  `nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv` during the run.
  Out-of-memory is the most likely failure mode for a new config; the run must fail loudly
  with the memory log attached, not silently fall back to CPU (see file 15 fail-fast rules).
- **Timeouts:** Kaggle session cap 12 h; the longest single job here (faithfulness redo,
  up to ~2.5 h; RoBERTa 5-seed run, up to ~4 h) fits with margin. No single job in this
  design approaches the cap. Set an internal per-run wall-clock limit 1 h below the
  session cap and checkpoint before it.

### 7.4 What NOT to spend GPU on

- TF-IDF refits (CPU seconds), leakage audits (CPU), test suite (CPU), report generation
  (CPU). Running any of these on a GPU session burns quota for nothing.
- Re-training DistilBERT (already 3 seeds, 0.324 GPU-h of history — reuse the checkpoints).
- Re-training BiLSTM seed 42 (verified, predictions reproduced 3,495/3,495 — reuse it).
- Re-running a whole stage because one seed failed — resume that seed only.
- Leaving a GPU session open while writing up results — quota burns while the session is
  open, idle or not. Close the session; write up locally.

## 8. Assumptions (all of them, in one place)

1. Historical timings were measured on a single Tesla T4 on Kaggle (Nov 2026) and transfer
   to a future Kaggle T4 x2 session using one card. A different GPU (Colab T4, or a
   different card) changes every absolute number; relative ratios are more stable.
2. RoBERTa 30–60 min/seed is a derived band (§2.2), not a measurement. It is the largest
   single uncertainty in the core budget; the first seed re-bases it.
3. Batch-1 latency figures are used as an upper bound for scoring cost; batched scoring is
   faster, so scoring estimates are conservative.
4. LIME/TI per-email costs are assumed to be at most the LITA cost (LITA is the slowest
   explainer on the evidence available); the 1.3–2.5 h faithfulness band depends on this.
5. Dynamic-padding savings (30–50%) and gradient-checkpointing trade-offs (~30% slower,
   ~60–70% less activation memory) are general expectations, not repo measurements.
6. LLM throughput (10–20 tok/s for a 7–8B model on one T4) and CTGAN fit times are
   assumptions for planning allowances only (§6).
7. Kaggle weekly quota (~30 GPU-h) is a published guide, not the owner's balance
   (UNVERIFIED — file 01 §9). All "fits in one week" statements are against the published
   figure.
8. OOD set sizes other than PhishNChips (2,000 rows) are assumed 1,000–2,000 emails;
   actual sizes re-base the P2-03/P2-04 scoring costs.

## 9. What is UNVERIFIED (do not cite as fact)

| # | Item | How to verify |
|---|---|---|
| U-01 | RoBERTa training time per seed (30–60 min is a derived band) | Measure in P2-02, first seed; record `train_seconds` + peak memory |
| U-02 | RoBERTa peak CUDA memory | Log `torch.cuda.max_memory_allocated()` in the first RoBERTa GPU run |
| U-03 | Kaggle remaining quota (owner's account) | Owner checks account settings / `kaggle quota` (file 01 §9.2) |
| U-04 | OOD set sizes (except PhishNChips 2,000 rows) | Corpus decision (P2-03) + record row counts before scoring |
| U-05 | LIME and TI per-email costs (separate from LITA) | Record per-explainer timings in P2-05 |
| U-06 | CNN latency (any value) | Re-measure in P2-06; all historical CNN latency values are withdrawn |
| U-07 | Second latency session 17.83 ms (D-13) — attribution to run-to-run variation | Re-measure with a named canonical run in P2-06 |
| U-08 | LLM generation throughput and cost | Pilot of 500 emails, measure tokens/s, then re-budget |
| U-09 | CTGAN/TVAE fit time at this scale | CPU pilot first, then one GPU fit with timing recorded |
| U-10 | Leakage figure 288/3,727 (7.7%) | P2-08 audit (CPU-only) |
| U-11 | Leakage-audit wall time per set | Pilot on one set, record time |
| U-12 | DistilBERT peak CUDA 1,725 MB (phase/batch-size context) | Re-record with full metadata in the next DistilBERT GPU run |

## 10. Owner decisions needed

1. **Seed protocol:** 3 seeds minimum or 5 seeds preferred for the core comparisons?
   (Cost difference ≈ +1.6–2.8 GPU-h for 5 seeds; see §5.)
2. **RoBERTa max_length for seeds 1/7:** 512 (match seed 42) or 256 (match tuning)?
   (Open decision in P2-02; it changes the per-seed time — 256 is cheaper — and whether
   the new seeds are comparable to seed 42.)
3. **Faithfulness scope:** confirm N=100 / ablation N=50 (nested), LIME 300 samples, and
   whether the redo runs before or after P2-02 (seed-42-only vs per-seed RoBERTa
   faithfulness). (Open decisions in P2-05.)
4. **Synthetic-data pilots:** approve a 500-email LLM pilot and a CTGAN/TVAE CPU pilot
   (with their measurement-first rule), or defer synthetic generation out of Phase 1
   design scope? No bulk generation without a pilot measurement.
5. **Precision mode:** approve AMP FP16 for RoBERTa/DistilBERT training (recommended),
   or require FP32 throughout (slower, more memory, exact match to historical FP32
   runs)? Record the choice per run.
6. **Quota confirmation:** state the remaining Kaggle GPU hours before approving any
   stage (file 01 §9.2). The core scope (≈ 4–7 GPU-h) is small against a full ~30 h
   week, but it is not small against an already-spent week — the check matters.

## Appendix — Sources (read-only)

- `results/system_complexity_report.json` (train_seconds, params, peak memory, latency,
  explanation times per system)
- `results/baselines/baseline_results.json` (per-seed train_seconds incl. CNN 31.90/30.05 s,
  BiLSTM, TF-IDF; RoBERTa train_seconds null)
- `results/distilbert/summary.json` (388.27/388.63/389.11 s per seed)
- `results/rerun_latency/latency_explain_time.json`, `results/distilbert/latency/latency_explain_time.json`
  (latency medians; second session 17.83 ms)
- `results/faithfulness.json` (sample_count 97, max_length 128)
- `results/reproducibility_phase1/EXPERIMENT_INVENTORY.md` (§E05–E08 configs; I2 DistilBERT
  1.34 h correction), `BILSTM_RETRAIN_PLAN.md` (BiLSTM timings), `COMPUTATIONAL_COMPLEXITY.md`,
  `PHASE2_PLAN.md` (Stage B §6 RoBERTa estimate), `MODERN_OOD_SEARCH.md`
- `results/reproducibility_phase1/phase2_configs/P2-01 … P2-08` (per-config GPU-hour
  estimates: P2-02 1–2 h; P2-03/P2-04/P2-05/P2-06 "not estimated — estimate at execution
  time"; P2-01/P2-07/P2-08 0 h)
- `results/reproducibility_phase1/verify_benchmark.py` (D-13 second-session note)
- `results/RESULTS.md` (§8 robustness, §10 latency, §11 OOD, test-suite counts)
- Public web search, 10 Dec 2026: Kaggle T4 x2 / ~30 GPU-h weekly quota / 12 h sessions;
  Colab free-tier limits (file 01 §8.2).
