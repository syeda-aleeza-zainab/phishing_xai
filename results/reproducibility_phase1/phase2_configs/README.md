# Phase 2 Configs — DRAFT (preparation only)

**Repo:** `/home/hatch/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`,
HEAD `6a23709`. **Prepared:** 3 December 2026. **Status: DRAFT — pending the owner's Phase 2
go-ahead. DO NOT EXECUTE.**

These configs prepare the Phase 2 work items from
`results/reproducibility_phase1/PHASE2_PLAN.md` (Priorities 1–6). They are configurations, not
runs: no training was launched, no GPU quota was consumed, no model or benchmark was run, no
dataset or checkpoint was downloaded, and no existing file was modified to produce them. Every
config carries its own `status` and `approval_gate` fields; a config with a GPU item needs, in
order: Kaggle quota check, owner go-ahead for that stage, lockfile recorded, then the run.

## Why one file per experiment (not a single file)

One JSON file per experiment, for three reasons. First, the experiments have different gates:
P2-01/P2-07/P2-08 are CPU-only and can start as soon as the owner approves them, while
P2-02/P2-03/P2-04/P2-05/P2-06 each need their own quota check and stage go-ahead — a single
file would invite running the whole set under one approval. Second, each experiment has its
own open protocol decisions (max_length, sampling scheme, perturbation definitions, corpus
list) that must be settled before *that* run, and a per-file `open_decisions` list makes it
visible when one is still open. Third, the JSON shape matches the existing machine-readable
registry style (`experiment_registry.json`), so a future runner can load a config and check
its gates programmatically. This README is the only prose file; the configs are the source
of truth for the numbers.

## Index

| ID | Title | Priority | GPU? | Depends on | Gate |
|---|---|---|---|---|---|
| P2-01 | Checkpoint recovery, environment pinning, deferred Phase 1 fixes | 1 | No (download + verify only) | — | Owner go-ahead; Kaggle auth verified |
| P2-02 | RoBERTa seeds 1 and 7 | 2 | Yes (~1–2 GPU-h, estimate) | P2-01 | Quota check + owner go-ahead + lockfile |
| P2-03 | Modern OOD evaluation on new sets | 3 | Yes (scoring only) | P2-01, P2-08 | Quota check + owner go-ahead + corpus decision |
| P2-04 | Robustness: no-op re-check + new perturbations | 4 | Yes (scoring only) | P2-01, P2-03 | Quota check + owner go-ahead; P2-04a gates P2-04b |
| P2-05 | XAI faithfulness redo | 5 | Yes (LIME/TI/LITA) | P2-01 (P2-02 optional) | Quota check + owner go-ahead + sampling-scheme decision |
| P2-06 | Latency and complexity | 6 | Yes (scoring + CNN retrain) | P2-01 | Quota check + owner go-ahead + separate CNN-retrain approval |
| P2-07 | Fail-fast on missing RoBERTa checkpoint | 1 | No | Owner decision | Fail-fast vs loud-warning decision FIRST |
| P2-08 | Leakage audit for new sets + 288/3727 figure | 3 | No | New sets in hand | Owner go-ahead |

## Sequencing (from PHASE2_PLAN.md)

Priority 1 first — nothing else can be re-scored without the checkpoints. Priorities 2 and 5
need the checkpoints from P2-01 and a GPU. Priority 3 (corpus search) already ran in parallel
with P2-01: see `../MODERN_OOD_SEARCH.md` — no verified real-world 2023+ corpus was found;
the recommended Phase 2 OOD design is in P2-03. Priority 4 needs the checkpoints for the
loaded-model runs. Priority 6 needs the retrained CNN / BiLSTM. Priority 7 (paper correction
round) is last and has **no config here** — it is deliberately not prepared as an experiment,
because it must wait for Priorities 1–6 to produce evidence.

## Shared conventions (apply to every config)

- **Splits:** `results/splits.json` — train 11,215 / val 2,803 / test 3,495; retained 17,513
  of 18,650. OOD sets are test-only; thresholds are fitted on validation only, never test,
  never OOD.
- **Threshold:** 0.5 for reporting; threshold-transfer floors 0.85 / 0.90 / 0.95 where the
  config says so.
- **Seeds:** 42 / 1 / 7 throughout. RoBERTa is seed-42-only until P2-02 completes.
- **Hyperparameters (verified from the repo, not invented):** RoBERTa batch 8 / lr 1e-5 /
  epochs 3 / max_length 512 (final; tuning used 256 — a recorded open decision in P2-02);
  DistilBERT batch 16 / lr 2e-5 / epochs 3 / max_length 256; BiLSTM emb 200 / hidden 64 /
  2 layers / dropout 0.5 / lr 0.002 / max_len 128 / batch 16 / patience 3 / vocab 30,000;
  CNN emb 200 / 128 filters / kernels 3,4,5 / max_len 256 / batch 32 / lr 0.001 / 8 epochs;
  TF-IDF+LR seed 42 C=10 / ngram (1,2) / max_features None; TF-IDF+SVC seed 42 C=5 / char_wb
  ngram (3,6) / max_features None. Per-seed TF-IDF configs differ — each config records
  that, and no run may present a single seed's fitted config as "the" config.
- **Reference in-distribution test values (seed 42 unless stated):** RoBERTa P 0.9690 /
  R 0.9932 / F1 0.9809 / acc 0.9854 / ROC-AUC 0.9986; DistilBERT P 0.9868 / R 0.9614 /
  F1 0.9739 (3-seed mean P 0.9890±0.0022); BiLSTM 3-seed mean P 0.9719 / R 0.9428 /
  F1 0.9571; CNN P 0.9732 / R 0.9614 / F1 0.9673 (1 seed); TF-IDF+LR 3-seed mean
  P 0.9701 / F1 0.9766; TF-IDF+SVC 3-seed mean P 0.9820 / F1 0.9854.
- **Reference OOD values (PhishNChips, threshold 0.5):** RoBERTa P 0.9333 / R 0.0280 /
  F1 0.0544; DistilBERT P 1.0000 / R 0.0140; TF-IDF+LR P 0.9788 / R 0.1850 / F1 0.3112
  (best F1 of the five models).
- **Never run on untrained base weights.** Every loader in this codebase either fails on a
  missing checkpoint or (for the three RoBERTa scripts) warns — P2-07 exists to close that
  gap. Any run that produces numbers from `roberta-base` instead of the fine-tuned
  checkpoint is not detection evidence and must be labelled NOT RUN YET, not reported.
- **Never silently refit.** `load_scorer` fits BiLSTM/TF-IDF on the real train split when
  the checkpoint is missing or wrong-kind. Any script that loads a baseline artefact must
  verify existence first and record NOT RUN YET if it is missing.
- **Predictions saved, not F1-only.** Every scoring run in P2-03/P2-04/P2-05 saves
  per-email predictions/records so its numbers are recomputable. The current
  loaded-checkpoint robustness runs (F1-only) and the RoBERTa/BiLSTM faithfulness summaries
  (no per-email records) are the cautionary examples.
- **Report status only from a fresh live check with a timestamp.** No config may be marked
  complete on the basis of a background worker's status.

## Open decisions (must be settled before the run they belong to)

| Decision | In config | Blocks |
|---|---|---|
| BiLSTM checkpoint: retrain vs record unrecoverable | P2-01 | P2-04, P2-05, P2-06 (BiLSTM parts) |
| Fail-fast (A) vs loud-warning (B) + flag name | P2-07 | P2-05 |
| `run_latency_explain_time.py` BiLSTM fit: raise / label refit / leave | P2-07 | P2-06 |
| RoBERTa seeds 1/7: max_length 512 vs 256; augmentation sample varied or not | P2-02 | P2-02 |
| OOD corpus list: Zenodo v3 + Zero-Day as synthetic track; NEST-Phish role | P2-03 | P2-03 |
| Faithfulness sampling scheme: N=100/50 nested, LIME 300; max_length 128 vs 256 vs 512 | P2-05 | P2-05 |
| Homoglyph map, paraphrase generator/prompt, image-hidden rendering path | P2-04 | P2-04b |
| Near-duplicate threshold (MinHash / TF-IDF cosine 0.9 proposed) | P2-08 | P2-03 reporting |
| FLOP comparison (P2-06c): run or not; CNN retrain approval | P2-06 | P2-06 |

## What these configs do NOT cover

- **Priority 7 (paper correction round):** intentionally not configured — it waits for
  evidence from Priorities 1–6.
- **The IEEE paper and presentation:** frozen; nothing here edits them.
- **`src/phishing_xai/model.py` and `src/phishing_xai/faithfulness.py`:** hard rule —
  no config proposes touching them. The fail-fast fix lives at script/loader level (P2-07).
- **No commit / push / merge / rebase / branch switch** is authorised by any config.
  Pre-commit checks are shown to the owner first, with her explicit go-ahead for each
  specific commit, and no history rewrite.

## Validation (read-only; run by the preparer)

- All eight JSON files parse (`python3 -m json.tool` on each) — run at preparation time;
  re-run after any edit.
- `git status --porcelain` after preparation shows only new files under
  `results/reproducibility_phase1/phase2_configs/` and the new
  `results/reproducibility_phase1/MODERN_OOD_SEARCH.md` — no modified file.
