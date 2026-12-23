# Phase 1 Readiness Report — GPU Infrastructure, Synthetic Data Generation, Hybrid Ensembles and Explainable AI Architecture

**Project:** phishing_xai (Phishing Email Detection with XAI)
**Phase:** Phase 1 design work. This brief was originally given a different phase label; the owner corrected it on 10 Dec 2026 — this is Phase 1, and every document in this directory says so. The earlier Phase 1 consistency audit (10 Dec 2026) is part of the same Phase 1.
**Location of all deliverables:** `~/workspace/phishing_xai_impl/phase1_design/`
**Date:** 10 Dec 2026
**Status:** DESIGN ONLY. No generation, training, GPU jobs, commits, pushes, data/prediction/checkpoint modification, XAI replacement, or deployment server. Work stops here until the owner approves the design.
**Repo state at delivery:** HEAD `6a23709`, branch `feature/multimodal-baselines`. No Git writes were made during this design work; no tracked file was modified. The `phase1_design/` directory is new and untracked. Working-tree modifications listed by `git status` pre-date this work (Phase 1 closure and consistency-audit changes).

---

## 1. Headline answers (what the owner asked for)

### 1.1 GPU availability — one line

**This VM has no GPU of any kind (CPU-only); the plan of record is Kaggle T4 x2, with the remaining weekly quota UNVERIFIED.**

### 1.2 Recommended generation architecture — one paragraph

Three distinct generator families, never one model as sole generator and sole judge: **A — Anthropic Claude Sonnet 5.5** (`claude-sonnet-5-5`, hosted API, $2/$10 per M tokens) and **B — Google Gemini 3.5 Flash-Lite** (`gemini-3.5-flash-lite`, hosted API, $0.30/$2.50 per M tokens, 1M context) generate email bodies through versioned prompt templates with metadata and snapshot IDs recorded per run, while **C — Qwen2.5-32B-Instruct-AWQ** (open-weight, vLLM on Kaggle T4 x2) provides the self-hosted family; structured records are generated separately with CTGAN 0.12.1 / TVAE (SDV 1.38.5, BUSL-1.1 licence — owner licence decision required) from the 41-feature schema in doc 05 (13 available, 15 derivable, 13 unavailable because the CSV has no sender/header/auth/date/attachment columns), and every LLM body is paired with a structured record by an explicit pairing check; Llama 3.3 70B is rejected as a local generator (~40–42 GiB 4-bit weights cannot fit 2×16 GB T4s) and used instead as an independent judge family, and every synthetic batch passes quality, diversity, memorisation, and mode-collapse checks before any training use, at augmentation ratios 10/25/50/100% as separate configurations.

### 1.3 Ranked ensemble shortlist

1. **E-C11 RoBERTa + DistilBERT + TF-IDF+SVC** (primary) — methods M1 soft voting, M2 weighted averaging, M3 stacking.
2. **E-C03 DistilBERT + SVC**
3. **E-C01 RoBERTa + SVC**
4. **E-C13 RoBERTa + DistilBERT + SVC + LR**
5. **E-C02 RoBERTa + LR** (OOD track only)
6. **E-C15 all-except-CNN** (M1/M2 only)

Ranking basis (doc 07 §8, doc 09): measured complementarity from saved predictions — RoBERTa+SVC miss no phishing between them (both-FN 0/1,322), triple oracle R+D+SVC accuracy 0.9974, and exploratory soft-vote E-C11 F1 0.9890 / accuracy 0.9917 with a paired bootstrap F1 CI [+0.03, +0.91] (the only combination whose F1 CI excludes zero) — diagnostic only, not validated. **OOD complementarity collapses:** PhishNChips error Jaccard 0.80–0.97, errors almost entirely shared false negatives; triple oracle 0.5530. CNN ensembles (E-C07, E-C09, E-C14) are **blocked** until a verified CNN checkpoint exists. E-C10 LR+SVC is a control only. Full combination table E1–E5 and methods M1–M5 (soft voting, weighted averaging, stacking, late fusion, calibration-aware) are defined in doc 07 §E6; the experiment matrix is doc 08.

### 1.4 XAI compatibility matrix — summary

| Explainer | RoBERTa | DistilBERT | BiLSTM | CNN | TF-IDF+LR | TF-IDF+SVC |
|---|---|---|---|---|---|---|
| LIME | CW | CW | CW | CW | CW | CW |
| Transformers-Interpret | C | C | NV | NV | NV | NV |
| Captum IG (baselines.py) | CW* | CW* | CW | CW | NV | NV |
| LITA-magnitude | C | C | CW (LITA-IG) | NV | NV | NV |
| Raw attention | NI (gated) | NI (gated) | NI (gated) | NI (gated) | NI (gated) | NI (gated) |

C = compatible, CW = compatible with caveats, NV = not valid, NI = not implemented. LITA is defined exactly as in `src/phishing_xai/lita.py` and paper Eq. 2: `LITA = alpha · LIME_norm + (1 − alpha) · TI_norm`, normalisation to [-1,1] first; alpha is the LIME weight (alpha=0 is pure TI, alpha=1 is pure LIME); no universal optimum exists. Ensemble explainability is heuristic-labelled design only — incompatible attributions are never averaged (doc 12). Faithfulness protocol (doc 13): n=150, k ∈ {1,3,5}, paired bootstrap CIs, deletion/insertion AUC, first-ever stability protocol, and a pre-registered before-vs-after synthetic-augmentation test (hypothesis stated, outcome not assumed). Audit findings AUDIT-01–25 in doc 10, including the LIME sample-count inconsistency (200/300/1000 across scripts), the silent Transformers-Interpret→Captum fallback with no per-email engine record, and string-keyed LIME alignment collapsing repeated words.

### 1.5 OOD plan — summary

TRACK 0 in-distribution regression baseline; **TRACK 5 unseen-generator OOD** (5A PhishNChips v5.2 primary, 5B synthetic-track sets, 5G separation gate with binding rules R5.1–R5.5); **TRACK 6 independent external real-world OOD** (Manual 300 real-human slice, with its labelling-protocol caveat); **TRACK 7 multimodal** (OCR/PDF/QR); **TRACK 8 hybrid/ensemble generalisation**; **TRACK 9 XAI faithfulness under shift**; cross-cutting **Protocol R** (robustness perturbations), **Protocol C** (calibration and threshold transfer), **Protocol L** (one canonical latency run to resolve D-13). Brief TRACKs 1–4 are augmentation conditions (LLM-only, GAN-only, combined, controlled NLP), evaluated through the evaluation tracks — never as OOD evidence themselves. Evidence labels are binding: real-world, synthetic-stimuli, synthetic-track, synthetic-exploratory, diagnostic. **Synthetic generator-shift results must never be described as real-world OOD evidence.**

### 1.6 Total compute estimate range

| Scope | Estimate (Kaggle T4, with 30% contingency) |
|---|---|
| Core scope, 3 seeds | **4–7 GPU-hours** |
| Core scope, 5 seeds | **5–10 GPU-hours** |
| Full scope with synthetic pilots | **7–20 GPU-hours** |

Anchors (measured, from saved logs): DistilBERT 388.67 s/seed (3 seeds = 0.324 GPU-h — **not** the paper's false 1.34 h); BiLSTM 135.80 s/seed mean; CNN 30–36 s; TF-IDF+LR 8.36 s / SVC 109.44 s per seed (CPU). RoBERTa per-seed training time is a derived 30–60 min band — **UNVERIFIED** (its `train_seconds` is null everywhere). Generation and XAI costs are estimated per model in doc 02; LITA on RoBERTa (30.87 s/email) dominates explanation cost. FP32 vs FP16, accumulation, and checkpointing rules are in doc 15; training, inference, and explanation costs are separated in doc 02.

---

## 2. What was actually inspected

- **Environment (live, 10 Dec 2026):** Ubuntu 24.04.5 LTS, kernel 7.0.0-56-generic, Python 3.12.3, torch 2.15.0+cpu, `torch.cuda.is_available()` False, `nvidia-smi` not installed, 4 vCPU AMD EPYC 9D25, 7.8 GiB RAM (1.7 GiB available), disk 150G with 124G free, /tmp 512M tmpfs, Kaggle CLI not installed, `~/.kaggle/` exists (never read/printed/copied). Repo HEAD `6a23709`, branch `feature/multimodal-baselines`.
- **Phase 1 consistency audit (10 Dec 2026):** `PHASE1_CONSISTENCY_AUDIT.md`, `PHASE1_DISCREPANCY_REGISTER.md` (D-01–D-18), `PHASE1_CHANGELOG.md`, `PHASE1_VALIDATION_REPORT.md`, `results/canonical_results.json` (482 records: 474 VERIFIED / 6 UNVERIFIED / 1 HISTORICAL / 1 PARTIALLY VERIFIED), plus `results/RESULTS.md`, `README.md`, `results/reproducibility_phase1/phase2_configs/` (8 draft P2-01–P2-08 configs, marked DO NOT EXECUTE), and `REPRODUCIBILITY_AUDIT.md`. Findings are built on, not redone.
- **Code read:** `src/phishing_xai/lita.py` (LITA definition), `explain.py`, `faithfulness.py`, `scripts/run_faithfulness.py`, `run_ablation.py`, `data.py` (two-column schema verified), `checkpoint.py`, and the manifest `results/reproducibility_phase1/checkpoint_manifest.json` (5 verified / 6 missing; `sha256sum -c` 5/5 OK).
- **Saved predictions inspected (not recomputed by training):** `results/baselines/`, `results/distilbert/*/test_pred.npy`, OOD tables, multimodal fusion records.
- **Web verification (10 Dec 2026):** Claude Sonnet 5.5 launched 28 Sep 2026, ID `claude-sonnet-5-5`, $2/$10 per M tokens; Gemini 3.5 Flash-Lite released 21 Jul 2026, $0.30/$2.50 per M, 1M context; Google's deprecation page says `gemini-2.5-flash` auto-routes to 3.5 Flash-Lite from 1 Dec 2026 (the repo's earlier BEC generator id no longer answers as that model).
- **Fresh measurement from `data.py`:** URL presence anti-correlated with phishing (≥1 URL: Safe 30.1% vs Phishing 11.1%); click-lure strongest cue (1.0% vs 17.2%) but rare; account-threat cues no separation (1.2% vs 1.3%); median words Safe 183 / Phishing 145; one safe row exceeds 3.5M words (outlier cap required).

---

## 3. The 18 deliverables

| # | File | Contents (one line) |
|---|---|---|
| 1 | `GPU_ENVIRONMENT_AUDIT.md` | Live environment audit: CPU-only finding, versions, disk/RAM/CPU inventory, Kaggle plan of record, cloud-GPU fallback. |
| 2 | `COMPUTE_RESOURCE_ESTIMATES.md` | Per-model, generation, and XAI compute estimates with explicit assumptions (4–7 / 5–10 / 7–20 GPU-h). |
| 3 | `LLM_GENERATION_ARCHITECTURE.md` | Three-family generator design (Sonnet 5.5, Gemini 3.5 Flash-Lite, Qwen2.5-32B-AWQ), prompt templates, metadata, versioning, independent validation. |
| 4 | `GAN_CTGAN_TVAE_ARCHITECTURE.md` | CTGAN/TVAE structured generation (SDV 1.38.5, BUSL-1.1 licence flag), training-on-training-partition-only rule, mode-collapse checks. |
| 5 | `SYNTHETIC_FEATURE_SCHEMA.md` | 41-feature table (name/source/type/missingness/label relationship/leakage-privacy risk/suitability); 13 available / 15 derivable / 13 unavailable. |
| 6 | `INDIVIDUAL_MODEL_EXPERIMENT_PLAN.md` | Per-model plans for all six models with provenance and validity checks. |
| 7 | `HYBRID_ENSEMBLE_ARCHITECTURE.md` | Combinations E1–E5 ranked, methods M1–M5 defined, E-C11 primary shortlist. |
| 8 | `ENSEMBLE_EXPERIMENT_MATRIX.md` | Augmentation × ensemble × evaluation matrix (A0–A4), robustness perturbations, statistics, gating. |
| 9 | `MODEL_COMPLEMENTARITY_ANALYSIS_PLAN.md` | Agreement/error-overlap measurements from saved predictions (never new runs). |
| 10 | `XAI_METHODS_AUDIT.md` | Full XAI audit (AUDIT-01–25) and compatibility matrix. |
| 11 | `LIME_LITA_TRANSFORMER_ATTRIBUTION_PLAN.md` | LIME/LITA/Transformers-Interpret plan with the exact LITA definition and IG validity per model. |
| 12 | `ENSEMBLE_EXPLAINABILITY_PLAN.md` | Ensemble explainability without averaging incompatible attributions (heuristic-labelled). |
| 13 | `XAI_FAITHFULNESS_AND_STABILITY_PROTOCOL.md` | Faithfulness/stability protocol (n=150, k∈{1,3,5}, deletion/insertion AUC, synthetic-augmentation test). |
| 14 | `OOD_GENERALISATION_PROTOCOL.md` | TRACKs 0, 5–9 plus Protocols R/C/L, evidence labels, statistics plan, gating order. |
| 15 | `GPU_TRAINING_PROTOCOL.md` | GPU training protocol: FP32/FP16, accumulation, checkpointing, fail-fast, session rules. |
| 16 | `DEPLOYMENT_ARCHITECTURE.md` | Deployment architecture incl. two-stage fast-triage-then-ensemble option, shadow/advisory mode only. |
| 17 | `REPRODUCIBILITY_AND_TRACKING_PLAN.md` | 48-field manifest (brief §L fully mapped in §4.1), canonical registry v2 proposal, verification statuses. |
| 18 | `PHASE1_READINESS_REPORT.md` | This report. |

Total: 17 design documents, ~93,000 words, plus this report.

---

## 4. Coordinator reconciliation notes (what changed between drafts and finals)

Five worker subagents produced 17 drafts in parallel; I reconciled them against primary evidence before promotion. Three defects were found and fixed:

1. **Doc 14 was truncated** — the draft ended mid-sentence in the TRACK 7 table (line 198), with TRACK 8, TRACK 9 and §§4–10 missing despite the worker's handoff claiming them. I completed TRACK 9, wrote TRACK 8 (hybrid/ensemble generalisation) and Protocol L (latency), and wrote §§4–9 (common procedures, evidence labels, metrics/statistics, gating order, limitations, owner decisions) myself.
2. **TRACK numbering conflict** — the draft's TRACK 0–9 numbering did not match the brief §I. The brief §I is canonical. Remap applied: draft TRACK 1 → brief TRACK 5 (5A PhishNChips, Manual 300 split out to TRACK 6); draft TRACK 2 → TRACK 5B (synthetic-track); draft TRACK 5 gate → 5G; draft TRACK 3 → Robustness protocol R; draft TRACK 4 → Calibration protocol C; draft TRACK 6 → TRACK 7 (multimodal); draft TRACK 7 → TRACK 9 (faithfulness); draft TRACK 9 → TRACK 8 (ensembles); latency → Protocol L. Brief TRACKs 1–4 are augmentation conditions (doc 08, A0–A4), evaluated through the evaluation tracks. The §3.0 mapping table in doc 14 records this.
3. **Doc 17 manifest gaps** — the worker did not have brief §L's field list. Its fields covered most §L concepts under different names, but `model_components` and standalone `generator_name` were genuinely missing. Added as fields 47–48, plus a full §L mapping table (§4.1) covering all 26 §L fields. The manifest now has 48 fields.
4. **Doc 08 mapping note** — O0–O9 are dataset IDs, not brief TRACK numbers; a mapping note (§3.1) was added.
5. **Legacy phase label in prose** — appeared in 7 drafts only inside the legacy-naming note. Reworded everywhere; zero occurrences of the old label remain in the 17 design documents. The directory `results/reproducibility_phase1/phase2_configs/` keeps its pre-existing name; refer to it by path only, with a legacy-name note.

The drafts directory (`phase1_design/_drafts/`) was deleted after promotion was verified.

---

## 5. Decisions the owner must make before implementation

### 5.1 Still unanswered from the Phase 1 consistency audit (10 Dec 2026)
1. Paper-correction batch (13 errors) — apply and show new DOCX/PDF for review first?
2. Fresh full-suite run (~20 min) to log-verify the 376 test count, or accept inventory-consistent status? (The 376 passed / 2 skipped claim told to her on 3 Dec has **no saved log**; log-verified counts are 351/2 and 334/7/2.)
3. RoBERTa ECE provenance — fresh GPU re-scoring from `results/best_model.pt`, or leave the gap documented?
4. Generator guard for `report.py`/`make_report.py` so it cannot recreate `summary.json` and overwrite `RESULTS.md`?
5. Stored-JSON defects + canonical latency run — repair/annotate, or leave as historical record?

### 5.2 From this design work
- Kaggle as plan of record + quota confirmation (quota UNVERIFIED; no GPU work starts without a live quota check).
- Fail-fast vs loud-warning first (fail-fast is implemented for checkpoint loading; confirm it stays the default).
- Seed protocol: 3 seeds vs 5 seeds (5 preferred, 3 minimum).
- RoBERTa max_length 512 vs 256 (and whether `--seed` also varies augmentation).
- AMP FP16 vs FP32.
- SDV/CTGAN BUSL-1.1 licence acceptance.
- Generator choices + pricing approval (Sonnet 5.5, Gemini 3.5 Flash-Lite, Qwen2.5-32B-AWQ) + exact snapshot IDs re-confirmed at execution.
- Manual-300 Spam handling + new-set list (Zenodo v3, Zero-Day, NEST-Phish for TRACK 9 only), subject to licence confirmation.
- Perturbation parameters + paraphrase label-preservation method (Protocol R).
- Recalibration method (Platt / isotonic / temperature) — endorse one or defer.
- Fusion threshold tuning (validation-only; placeholder until tuned).
- Multimodal test-set design (whether a larger, non-synthetic set can be built at all).
- D-13 canonical latency run design (Protocol L).
- Bootstrap B: 10,000 (established) vs 2,000 (doc 08 cheaper alternative) — one B per comparison.
- CNN retrain approval (CNN ensembles blocked without it).
- Leakage-figure (288/3,727) withdrawal vs labelling.
- Test-suite baseline (accept log-verified counts or re-run).
- Stage 1 scorer + GPU provisioning (deployment, doc 16).
- Registry v2 approval (doc 17).

---

## 6. UNVERIFIED items (do not cite as fact)

Kaggle remaining quota, credential validity, and dataset reachability; RoBERTa training time per seed and peak CUDA memory; LLM generation throughput/cost and CTGAN/TVAE fit times (2–10 h planning allowance only); LIME/TI per-email costs; CNN latency (none valid); D-13 second latency run unresolved; leakage 288/3,727; the 376 test count (no log); paper validation P 0.9879 / R 0.8661; BiLSTM 1.87 s/email provenance; Zenodo v3 and Zero-Day licences; Manual-300 per-class counts conflict (100 each vs measured 103/102/95); Qwen2.5-32B-AWQ fit on Kaggle T4 x2 (smoke test specified, not run); SDMetrics exact version (sources conflict 0.33.1 vs 0.28.2); whether Qwen/vLLM determinism and hosted-API seed support hold; no stability measurement exists anywhere (NOT RUN YET); no ensemble exists at all (every ensemble-level number NOT RUN YET); CNN checkpoint location conflict (worker 3 did not locate the reported `best_cnn.pt` copy under `rerun_robustness/results/robustness_rerun/`); BiLSTM stage_d `.npy` provenance UNVERIFIED.

---

## 7. Corrections to existing documents recorded here (not applied)

Per the brief, no existing file was edited during this design work. The following corrections surfaced during design and are recorded here for the owner to approve as a separate step:

- The legacy directory name `results/reproducibility_phase1/phase2_configs/` is a pre-existing label from before the Phase 1 correction; it is kept as-is and referred to by path only. Renaming it is an owner decision (it would break existing cross-references in audit documents).
- Doc 08 proposes B=2,000 bootstrap resamples as a cheaper alternative to the established B=10,000. This is a discrepancy, not a correction — the choice is listed as an owner decision (§5.2).
- The paper's "1.34 GPU hours" DistilBERT claim remains false against the measured 0.324 h (doc 02 anchor); it is part of the pending paper-correction batch (§5.1.1), not fixed here.

---

## 8. Stop condition

Design work is complete. Nothing in this directory authorises execution. The next step is the owner's review and her decisions in §5. Until she approves, there is no generation, no training, no GPU job, no commit, no push, no merge, and no deployment server.
