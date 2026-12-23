# 14 — OOD / Generalisation Protocol (Phase 1 design)

**Project:** Phishing Email Detection with Explainable Transformers — Phase 1 design.
**Repo:** `~/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`.
**Status:** DRAFT design document. No data was generated, no model was trained or scored, no GPU or
Kaggle quota was used, no file outside this draft was modified. Nothing in this document is a result.
**Date:** 10 December 2026.
**Naming note:** this work is **Phase 1 design**. The legacy directory
`results/reproducibility_phase1/phase2_configs/` (draft configs P2-01–P2-08) is referred to only by
path; its "phase2" name is legacy and does not change the status of this work.

## 0. What was actually inspected

This protocol was built only from evidence already in the repo. Files read before writing:

| Source | What it contributed |
|---|---|
| `PHASE1_CONSISTENCY_AUDIT.md` (10 Dec 2026) | Canonical verified values, the 482-record registry, limitations §F (carried forward verbatim in §9), discrepancy register D-01–D-18 |
| `PHASE1_DISCREPANCY_REGISTER.md` (D-01–D-18) | Open defects that constrain the design: D-08 leakage UNVERIFIED, D-09 invalid RoBERTa 3-seed aggregate, D-13 second latency run, D-16 paper errors |
| `results/reproducibility_phase1/MODERN_OOD_SEARCH.md` (3 Dec 2026) | Candidate corpora, verdicts, licences, and the two-search "no verified real-world 2023+ corpus" finding |
| `results/reproducibility_phase1/phase2_configs/P2-03_modern_ood_evaluation.json` (legacy name) | Pre-existing OOD design: sets, entry points, gating conditions, reference values; extended here, not replaced |
| `results/reproducibility_phase1/phase2_configs/P2-05_faithfulness_redo.json` (legacy name) | Faithfulness redo design (sampling scheme, max_length open decision) reused by TRACK 9 |
| `results/canonical_results.json` (482 records) | Verified reference values cited in §2 |
| `results/splits.json` | In-distribution split sizes (train 11,215 / val 2,803 / test 3,495) |
| `experiments/modern_phishing_ood/reports/ood_table_full.md` (via P2-03 reference values) | Current OOD table columns and reference values |

Track numbering in §3 follows the brief §I (TRACK 0–9), which is canonical for this Phase 1 design. Brief TRACKs 1–4 are augmentation conditions (LLM-only, GAN/CTGAN/TVAE-only, combined, controlled NLP), not evaluation tracks: they are evaluated through the evaluation tracks in §3 and the experiment matrix in doc 08 (augmentation tracks A0–A4). No TRACK 0–9 numbering existed in the repo before this design (repo-wide grep for `TRACK [0-9]` returned nothing); the contents below are the substantive part, and the mapping table in §3.0 records the canonical numbering.

## 1. Purpose and scope

This protocol defines how generalisation is evaluated in Phase 1 design: which datasets count as
what kind of evidence, which models are scored on which sets, which metrics are reported, which
statistics are required, and which acceptance criteria decide whether a model is fit for a stated
operational role. It covers the evaluation tracks in §3 (brief TRACK 0 and 5–9; brief TRACKs 1–4 are augmentation conditions evaluated through them — see §3.0) and the statistics plan in §6.

It does **not** authorise any run. Every track is gated by the conditions in §8 (checkpoints present,
leakage audit passed, owner go-ahead for that stage, Kaggle quota checked first for GPU items).

## 2. Established facts the protocol builds on (verified)

All values below are VERIFIED in `results/canonical_results.json` (474 VERIFIED / 6 UNVERIFIED /
1 HISTORICAL / 1 PARTIALLY VERIFIED, 482 records) unless marked otherwise.

### 2.1 In-distribution reference (test n = 3,495; thresholds fitted on validation only)

| Model | Seeds | Precision | Recall | F1 | ROC-AUC | FPR |
|---|---|---|---|---|---|---|
| RoBERTa | 42 only | 0.9690 | 0.9932 | 0.9809 | 0.9986 | — |
| DistilBERT | 42 / 1 / 7 (mean ± SD) | 0.9890 ± 0.0022 | 0.9476 ± 0.0122 | 0.9678 ± 0.0054 | 0.9983 | 0.0064 ± 0.0014 |
| TF-IDF+LR | 3 seeds | per-seed values in registry; see canonical records | | | | |

RoBERTa has a single real seed (42). The stored "3-seed aggregate" for RoBERTa is INVALID (D-09):
the three `per_seed` entries in `results/baselines/baseline_results.json` are byte-identical copies of
seed 42. Any future RoBERTa mean must come from genuinely distinct seeds (see TRACK 0 and the
legacy P2-02 config, which this protocol does not execute).

### 2.2 Out-of-distribution reference (PhishNChips v5.2, threshold 0.5)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | ECE (binary, 10 bins) |
|---|---|---|---|---|---|---|
| TF-IDF+LR | 0.9788 | 0.9788 | 0.185 | 0.3112 | 0.7528 | 0.301 (LR, PhishNChips) |
| RoBERTa (seed 42) | 0.9333 | 0.9333 | 0.0280 | 0.0544 | 0.7787 | — |
| DistilBERT (seed 42) | — | 1.0000 | 0.0140 | — | 0.8222 | 0.491 |

Best OOD F1 on any set is **0.3112** (TF-IDF+LR on PhishNChips). In-distribution ECE is 0.006–0.032
(RoBERTa 0.0108, BiLSTM 0.0201, CNN 0.0189, LR 0.0316, SVC 0.0060, DistilBERT 0.0151); on PhishNChips
it rises to 0.301 (LR) – 0.491 (DistilBERT). **High in-distribution F1 must not be presented as
evidence of reliable modern phishing detection.**

### 2.3 Threshold transfer (established, Phase 0)

Recalibrating the decision threshold on OOD data recovers recall to 0.81–0.85 at precision 0.55–0.71,
but at FPR 0.35–0.70. That trade is **not usable** as a deployment operating point; it is reported as
a diagnostic of how far the score distribution has shifted, not as a fix.

### 2.4 Known limits carried forward (audit §F, verbatim in substance)

1. Primary PhishNChips v5.2 set: synthetic stimuli around real verified URLs, not actual inbox email.
2. Five OOD sets share the same 1,000-email legitimate sample — false-positive estimates are not independent.
3. Broader near-duplicate and campaign-level leakage not established (leakage 288/3,727, 7.7%, is UNVERIFIED — D-08).
4. RoBERTa single-seed; DistilBERT and certain baselines multi-seed.
5. Explanation faithfulness is low in absolute terms (RoBERTa LITA comprehensiveness 0.1055 / sufficiency 0.0809 at k=5, n=97).
6. Alpha ablation does not establish a universally optimal LITA blending weight (RoBERTa comprehensiveness peaks at α=0.75; no selection criterion ever existed).
7. Multimodal evaluation is synthetic and exploratory (n=96 test; gain not significant).
8. High in-distribution F1 must not be presented as evidence of reliable modern phishing detection (best OOD F1 0.3112).
9. DistilBERT's precision-first selection does not imply best for every deployment setting.

## 3. Evaluation tracks and cross-cutting protocols (brief TRACK 0–9, canonical)

### 3.0 Canonical numbering (brief §I)

| Brief TRACK | Meaning | Where designed |
|---|---|---|
| 0 | Original-data baseline | §3 TRACK 0 |
| 1 | LLM-only synthetic augmentation | Doc 08 (A1), doc 03; evaluated on TRACKs 0, 5, 7, 8, 9 |
| 2 | GAN/CTGAN/TVAE structured augmentation | Doc 08 (A2), doc 04; evaluated on TRACKs 0, 5, 7, 8, 9 |
| 3 | Combined LLM + structured augmentation | Doc 08 (A3); evaluated on TRACKs 0, 5, 7, 8, 9 |
| 4 | Controlled NLP augmentation | Doc 08 (A4), doc 05; evaluated on TRACKs 0, 5, 7, 8, 9 |
| 5 | Unseen-generator OOD evaluation | §3 TRACK 5 (5A modern sets, 5B synthetic-track sets, 5G separation gate) |
| 6 | Independent external real-world OOD | §3 TRACK 6 (Manual 300 real-human slice; Zenodo v3 real rows if identifiable) |
| 7 | Multimodal evaluation | §3 TRACK 7 |
| 8 | Hybrid and ensemble generalisation | §3 TRACK 8 (+ Protocol L latency) |
| 9 | XAI robustness and faithfulness under distribution shift | §3 TRACK 9 (+ Protocols R and C as shift conditions) |

### Design rules applying to every track

- **Test-only OOD sets.** No training, no fitting, no threshold selection on any OOD set. Thresholds are
  fitted on the validation split only (never test, never OOD) and transferred; the transfer analysis
  reports the FPR cost of recovered recall (Protocol C).
- **Predictions saved, not F1-only.** Every track saves per-email prediction files (probabilities and
  labels) so any table can be recomputed from the artifact. A metric with no saved predictions behind
  it is not reported as a finding.
- **Per-seed reporting.** Report per-seed values and the multi-seed mean ± SD. Never report a mean
  without stating n (seeds) and never present duplicated-seed copies as a multi-seed mean (D-09).
- **Stratified reporting.** Report by scenario / generator / dataset / class, never aggregate-only (§6).
- **Honest labelling.** Every result carries its evidence label (real-world / synthetic-stimuli /
  synthetic-track / synthetic-exploratory) from §5. The label travels with the number into any paper,
  table, or slide.

### TRACK 0 — In-distribution regression and replication baseline

| Item | Design |
|---|---|
| Objective | Re-establish the in-distribution baseline against which every generalisation claim is measured, and close the seed-protocol defects (D-09) before any OOD comparison is interpreted. |
| Data | `data/Phishing_Email.csv` via `results/splits.json`: train 11,215 / val 2,803 / test 3,495. No new split. |
| Models | RoBERTa (seeds 42/1/7 once genuinely trained — legacy P2-02, NOT executed here), DistilBERT (42/1/7), BiLSTM, CNN, TF-IDF+LR, TF-IDF+SVC. |
| Metrics | Accuracy, precision, recall, F1, ROC-AUC, PR-AUC, FPR, FNR, ECE-10 (binary, convention stated), Brier score; latency (Protocol L). |
| Acceptance criteria | (a) All previously VERIFIED test values reproduce within rounding from saved predictions; any deviation is a finding, not a silent update. (b) RoBERTa 3-seed mean is reported only from three genuinely distinct checkpoints; until then RoBERTa is reported as seed-42-only. (c) No stored-JSON aggregate is cited without its verification status. |
| Gating | Checkpoints present (fail-fast, `src/phishing_xai/checkpoint.py`); GPU quota checked for transformer scoring. |
| UNVERIFIED | Whether RoBERTa seeds 1/7 can be trained within quota; the 376-pass test-suite count (D-06) is inventory-consistent, NOT log-verified. |


### TRACK 5 — Unseen-generator OOD evaluation

#### 5A — Modern OOD sets (PhishNChips primary)

| Item | Design |
|---|---|
| Objective | Test whether the central OOD finding — all five models collapse on recall on modern sets — survives contact with the primary synthetic-stimuli set. The only real-human modern slice (Manual 300) is evaluated separately under TRACK 6, so a synthetic result is never presented as real-world evidence. |
| Data | PhishNChips v5.2 (HF `AreLit/PhishNChips`, 2,000 = 1,000 phish / 1,000 legit; already downloaded). |
| Models | All five: RoBERTa, DistilBERT, BiLSTM, CNN, TF-IDF+LR, TF-IDF+SVC (six scorers; "five models" in earlier prose counts the transformer/BiLSTM/CNN/LR/SVC set — state the scorer list explicitly per run). |
| Metrics | Same as TRACK 0 at threshold 0.5, plus threshold-transfer tables (Protocol C) and calibration (ECE, Brier, reliability curves). |
| Acceptance criteria | (a) Per-model × set prediction CSVs saved. (b) OOD table extended in the same columns as `experiments/modern_phishing_ood/reports/ood_table_full.md`. (c) Results are reported per set with the evidence label synthetic-stimuli; no synthetic result is labelled real-world. |
| Gating | Gate G5 (§3, 5G) passed before scoring; PhishNChips licence and provenance already recorded (see MODERN_OOD_SEARCH.md). |
| UNVERIFIED | Whether any real-world 2023+ corpus beyond Manual 300 exists (two searches found none — a finding of the searches, not a universal proof; see TRACK 6). |

### TRACK 6 — Independent external real-world OOD evaluation

| Item | Design |
|---|---|
| Objective | Test the central OOD finding against the only real-human modern slice found (PhishFuzzer Manual 300), with its limits stated. This is the only track in this protocol whose evidence label is real-world (with caveats); everything else is synthetic-stimuli or synthetic-track. |
| Data | PhishFuzzer Manual 300 (GitHub `DataPhish/PhishFuzzer`, Source == Manual; measured 103 Phishing / 102 Valid / 95 Spam; years 2024–2026). Manual-300 handling: drop the 1 known training-overlapping row; report Spam separately or exclude it — owner decision (open, §9). The 100 real rows in Zenodo v3 are reported here too if identifiable in metadata, never folded silently into a "real" claim. |
| Models | Same six scorers as TRACK 5 (5A). |
| Metrics | Same as TRACK 5 (5A) at threshold 0.5, plus calibration (ECE, Brier, reliability curves). Results reported with confidence intervals; n=300 means CIs are wide and a null result here is weak evidence either way — state this, do not over-claim. |
| Acceptance criteria | (a) Per-model prediction CSVs saved. (b) Labelling-protocol gap for Manual 300 reported alongside the numbers (no labelling protocol is documented for the Manual subset itself). (c) Spam rows handled exactly as the owner decision in §9 states, and the handling is stated in every table caption. |
| Gating | Leakage audit (gate G5 / legacy P2-08) on Manual 300 before scoring; licence check recorded (CC BY-NC 4.0). |
| UNVERIFIED | Manual-300 per-class counts (README says 100 each; Phase 0 measured 103/102/95 — re-count required before citing either); Manual-300 labelling protocol; whether the 100 real Zenodo v3 rows are identifiable. |

#### 5B — Synthetic-track OOD (new synthetic sets)

| Item | Design |
|---|---|
| Objective | Measure generator-shift and template generalisation on synthetic sets that are honestly labelled as synthetic — never as real-world evidence. |
| Data | Zenodo "Phishing validation emails" v3 (records/23954793; 2,000 = 1,000/1,000; 95% template-generated from 26+26 templates; 100 real rows) — download + inspect first; licence NOT VERIFIED on the fetched page, confirm on the record before use. Zero-Day Phishing Emails Corpus (Kaggle `mutahirshaukat/zero-day-phishing-emails-corpus`; 60,000 = 30,000/30,000; template-based NLP augmentation; 5% typo injection; `[URL]` tokens) — licence NOT STATED, confirm before use. Existing synthetic track retained: Frontiers multi-LLM corpus (9,986 phishing-only, paired with PhishNChips legit 1,000), Adversarial BEC (4,181 phishing-only). |
| Models | Same six scorers as TRACK 5 (5A). |
| Metrics | Same as TRACK 5 (5A), plus template-group-aware breakdown for Zenodo v3 (group by template ID from `phishing_v3_metadata.csv`) and per-category breakdown for Zero-Day (10 phishing categories / 7 legit types). |
| Acceptance criteria | (a) Group-aware analysis for Zenodo v3 (template IDs) so template memorisation cannot masquerade as detection. (b) High scores on these sets are reported as template/generator recognition, with the caveat stated in the same table caption. (c) The 100 real rows in Zenodo v3 are reported separately if identifiable in metadata, never folded silently into a "real" claim. |
| Gating | Download + inspect + leakage audit before scoring (label integrity, duplicate/template rate, exact + near-duplicate overlap vs training, licence confirmation). Owner agrees the new-set list. |
| UNVERIFIED | Zenodo v3 licence; Zero-Day licence; Zero-Day label integrity and template rate (page description only, file not inspected); whether the 100 real Zenodo rows are identifiable. |
#### 5G — Unseen-generator separation gate (binding rules R5.1–R5.5)

| Item | Design |
|---|---|
| Objective | Guarantee that generator-shift results measure generalisation to unseen generators, not memorisation of a generator's style. This track is a **gate**, not a scoring run: no TRACK 5B or synthetic-training result is reportable until it passes this gate. |
| Data | The generator inventory: every synthetic corpus used anywhere in the study, with generator identity, prompt/template version, model (where known), and generation date. For Zenodo v3: template IDs. For Zero-Day: template/augmentation version. For Frontiers LLM: generating LLM (GPT-4.1 / DeepSeek 3.2 / Llama 3.3 70B). For NEST-Phish (if used, TRACK 9 only): Nebulon synthetic. |
| Rules (binding) | **R5.1** Generators used in training (including augmentation generators) must never appear in TRACK 5 test data. **R5.2** Test data is never used for model selection, threshold selection, or any fitting decision. **R5.3** Where a corpus mixes generators, splits are by generator (group-aware), never random rows. **R5.4** Any row whose generator is unknown is quarantined (excluded from the generalisation claim, listed with its count) until its provenance is established. **R5.5** Overlap audit (exact + near-duplicate MinHash / TF-IDF cosine > 0.9 + URL overlap vs the 17,487 unique training hashes) runs on every new set before scoring; overlapping rows are dropped and the count recorded, never silently kept. |
| Metrics | Overlap counts (exact, near-duplicate, URL), generator inventory completeness (fraction of rows with known generator), quarantine counts. |
| Acceptance criteria | (a) Generator inventory is complete for every set used in a generalisation claim. (b) Overlap audit clean or overlapping rows dropped + counted. (c) A generalisation claim that fails R5.1–R5.5 is withdrawn, not footnoted. |
| Gating | Runs before any TRACK 5B scoring; blocks reporting, not just training. |
| UNVERIFIED | Generator identity for the irfanahammad 12k set (method unstated) and the LLMGen set (GPT-written, prompts unknown) — both NEEDS INSPECTION and are excluded from generalisation claims until inspected. |
### TRACK 7 — Multimodal generalisation (OCR / PDF / QR)

| Item | Design |
|---|---|
| Objective | Test whether the multimodal pipeline (extraction + fusion) generalises beyond its synthetic eval set, and whether each modality adds value or only adds false positives. |
| Data | Existing synthetic eval set (`data/multimodal_eval/`, test n=96) as the baseline; new multimodal test material is NOT RUN YET and must be designed (not collected ad hoc) — see open decisions. Ablations (a)–(d) from `scripts/run_multimodal_eval.py`: (a) text-body only, (b) text + OCR, (c) text + OCR + QR + PDF, (d) full fusion (weighted + max). |
| Models | RoBERTa and DistilBERT as scorers; TF-IDF+LR / SVC / BiLSTM fitted on the real-data train split and evaluated on the same extractor output (never fitted on the synthetic eval set — that would be train/test leakage). Fusion via `src/phishing_xai/multimodal.py` `fuse_email` (weights 0.45/0.20/0.20/0.15, corroboration gate, high-confidence threshold 0.75). |
| Metrics | Precision (lead metric, per user priority), recall, F1, FPR per ablation; per-modality contribution table; OCR error rate on the eval set; fraction of emails where OCR/QR changed the verdict. |
| Acceptance criteria | (a) Ablation table complete for every email (both fusions reported). (b) The n=96 size is stated with CIs; the current RoBERTa fusion F1 0.9895 gain is NOT significant and must not be reported as a demonstrated improvement. (c) The fusion threshold (currently a 0.5 PLACEHOLDER in `FusionConfig`) is tuned on validation only, never on the eval set; until tuned, the placeholder status is stated. |
| Gating | Checkpoint present; untrained fallback is FORBIDDEN for reported numbers (the 2026-11-12 precedent: untrained fallback scored 0.43–0.44, all Safe — not valid results). |
| UNVERIFIED | Whether a larger, non-synthetic multimodal test set can be built at all; OCR accuracy on real-world phishing images; the tuned fusion threshold (NOT RUN YET). |

### TRACK 8 — Hybrid and ensemble generalisation

| Item | Design |
|---|---|
| Objective | Test whether the shortlist ensembles (doc 07) generalise better than their strongest individual member — on in-distribution data, on TRACK 5 sets, and under Protocols R and C — or whether they only add complexity. An ensemble is compared with its strongest constituent, never only with a weak baseline. |
| Data | In-distribution test (n=3,495) and TRACK 5 sets (5A + 5B); multimodal slices under TRACK 7 where the ensemble includes a multimodal component. Training data for stacking meta-classifiers comes from out-of-fold predictions on TRAINING data only — never test predictions. |
| Models | Shortlist (doc 07 §8): E-C11 RoBERTa + DistilBERT + TF-IDF+SVC (primary), E-C03 DistilBERT + SVC, E-C01 RoBERTa + SVC, E-C13 R+D+SVC+LR, E-C02 RoBERTa + LR (OOD track only), E-C15 all-except-CNN (M1/M2 only). Methods M1 soft voting, M2 weighted averaging, M3 stacking, M4 late fusion, M5 calibration-aware (doc 07 §E6). CNN ensembles (E-C07, E-C09, E-C14) are blocked until a verified CNN checkpoint exists. |
| Metrics | Same as TRACK 0, plus per-pair paired bootstrap CIs on the F1/accuracy difference vs the strongest member, exact McNemar, Holm correction across the shortlist (doc 08 §9), ensemble latency (measured, never summed — Protocol L), and calibration (ECE, Brier) per ensemble. |
| Acceptance criteria | (a) An ensemble is accepted only if it beats its strongest member with a paired bootstrap 95% CI excluding zero on the primary metric (F1 in-distribution, F1 on TRACK 5 primary), or improves ECE by ≥ 0.05 with no F1 regression. (b) A deployment pick is re-tested per setting (in-distribution vs OOD) — the precision-first ladder pick (DistilBERT) is not assumed to transfer. (c) An ensemble that adds complexity without a generalisation or operational benefit is rejected (doc 07 §E7). |
| Gating | TRACK 0 green; member checkpoints present; stacking uses out-of-fold train predictions only; GPU quota checked. |
| UNVERIFIED | No ensemble result exists yet (NOT RUN YET); GPU memory for joint inference unmeasured; ensemble latency unmeasured; CNN ensembles blocked. |

### TRACK 9 — Explanation faithfulness under distribution shift

| Item | Design |
|---|---|
| Objective | Re-run the faithfulness benchmark so the XAI claims are as trustworthy as the detection claims, on the same emails for every model. |
| Data | Sampled emails from the TEST split, fixed seed 42, identical IDs across models; faithfulness n=100, ablation n=50 as a strict subset with identical parameters (legacy P2-05 design). Current runs (n=97 faithfulness / n=49 ablation, mismatched LIME samples 300 vs 200) are NOT directly comparable — the redo unifies them. |
| Models / explainers | RoBERTa, BiLSTM, DistilBERT, TF-IDF+LR (coefficients method recorded explicitly). Explainers: LIME, Transformers-Interpret, LITA (magnitude-preserving, α grid per doc 11), Captum IG for BiLSTM (LITA-IG). One max_length for all models in the redo (open decision, doc 11); the old three-max_length defect must not be repeated. |
| Metrics | Comprehensiveness and sufficiency at k = 1, 3, 5 (primary), deletion/insertion AUC (secondary), stability measures per doc 13, explanation latency per email. All metrics per model × explainer, with paired bootstrap CIs. |
| Acceptance criteria | (a) Same 100 email IDs for every model; ablation n=50 is a strict subset with identical parameters. (b) Faithfulness and ablation use the same LIME sample count (unlike the old 300 vs 200 mismatch). (c) Results reported per model, never pooled across explainers. (d) The old n=97/n=49 runs are labelled HISTORICAL, not overwritten. |
| Gating | Checkpoints present; GPU quota checked for transformer explanations (LITA RoBERTa 30.87 s/email is the dominant cost — see doc 02). |
| UNVERIFIED | Which max_length the redo uses (open decision); whether the redo fits in quota at n=100 (see doc 02 estimates); explanation stability under shift has never been measured (NOT RUN YET — this track measures it). |
### Robustness protocol R (cross-cutting; applied within TRACKs 0, 5, and 8)

| Item | Design |
|---|---|
| Objective | Measure how detection degrades under realistic evasions, on in-distribution test mail AND on the TRACK 5 sets (not in-distribution only). |
| Data | Perturbations applied to (a) the in-distribution test split (n=3,495) and (b) PhishNChips + Manual 300. Perturbation families (to be fixed in the run manifest before execution): homoglyph substitution, typo injection (cf. Zero-Day's built-in 5% slice, which is a generator property, not this track's perturbation), paraphrase/rewording, image-hidden text (text moved from body into an image/PDF so only OCR can recover it), URL obfuscation (shortener, punycode, extra subdomains). Each perturbation is versioned (method + parameters + seed) in the manifest. |
| Models | Same six scorers; multimodal fusion (TRACK 7) scored on the image-hidden slice. |
| Metrics | Per-perturbation ΔF1, Δrecall, Δprecision, FPR change, and attack success rate (fraction of phishing emails flipped to Safe). Report clean vs perturbed side by side; never report perturbed-only numbers. |
| Acceptance criteria | (a) Every perturbation is reproducible from the manifest (method, parameters, seed, input IDs). (b) No perturbation is applied to training data. (c) The two no-op anomalies from Phase 0 (see legacy PHASE2_PLAN Priority 4) are re-checked and their outcome recorded. |
| Gating | Checkpoints present; perturbation code reviewed as a code change. |
| UNVERIFIED | Which perturbation parameters will be used (open decision); whether paraphrase preserves the phishing label (requires a label-preservation check, method TBD — do not assume it). |
### Calibration protocol C (cross-cutting; applied within TRACKs 0, 5, and 8)

| Item | Design |
|---|---|
| Objective | Quantify calibration shift from in-distribution to OOD, and the exact price (in false positives) of recovering recall by moving the threshold. |
| Data | All TRACK 0 and TRACK 5 sets. Thresholds fitted on validation only; transfer evaluated at recall floors 0.85 / 0.90 / 0.95. |
| Models | All six scorers (calibration is per-model; do not average calibration across models). |
| Metrics | ECE-10 (binary convention, stated every time; max-confidence ECE is a different number and must not be substituted silently — cf. audit §4 Issue 2), Brier score, reliability/calibration curves (per model × set, saved as figures + binned data), threshold-transfer tables: threshold value, recovered recall, precision at that threshold, FPR at that threshold. |
| Acceptance criteria | (a) ECE reported per model × set with bin counts (empty bins stated). (b) Every threshold-transfer row states the FPR cost; a transfer that recovers recall at FPR ≥ 0.35 is reported as not usable, not as a success. (c) No threshold fitted on OOD data is ever presented as a deployment threshold (see §6.4). |
| Gating | None beyond TRACK 0 and TRACK 5 gating; this track is analysis of saved predictions, so it can run CPU-only once predictions exist. |
| UNVERIFIED | Whether any recalibration method (Platt/isotonic/temperature) generalises across sets — NOT RUN YET; no recalibration method is endorsed by this protocol until tested per §6.4. |

### Latency protocol L (cross-cutting; supports TRACK 8)

| Item | Design |
|---|---|
| Objective | Produce ONE canonical latency run that resolves D-13 (RoBERTa GPU 15.50 ms vs 17.83 ms in two runs) and reports end-to-end cost, so latency claims stop citing whichever run is convenient. |
| Data | In-distribution test subset (n=200, same protocol as the 2026-11-19 rerun: median of 200, batch 1) plus the multimodal slices under TRACK 7. |
| Models | All six individual models plus the TRACK 8 shortlist ensembles (ensemble latency measured end-to-end, never summed from members). |
| Metrics | Median, P90, P95 per-email latency at batch sizes 1, 8, and 32; device (GPU model or CPU model) and batch size recorded with every number; split into extraction vs scoring vs explanation where measurable. |
| Acceptance criteria | (a) The canonical run is named in the registry and all later latency claims cite it. (b) D-13 is resolved by naming, not by averaging the two runs. (c) CNN latency is reported only if a valid run exists — today none does (all historical values withdrawn or unverified). (d) Extraction/OCR time is reported as measured or marked unmeasured, never folded silently into scoring latency. |
| Gating | GPU session with `nvidia-smi` output recorded; batch size and device recorded in the manifest (doc 17). |
| UNVERIFIED | D-13 (15.50 vs 17.83 ms) unresolved until the canonical run; CNN latency — none valid; extraction/OCR time unmeasured; ensemble latency NOT RUN YET. |


## 4. Common procedures (scoring runs)

- Every scoring run saves per-email prediction files (probabilities and labels, with email IDs) — a metric with no saved predictions behind it is not reported as a finding.
- Saved predictions are re-used wherever possible (e.g. calibration analysis in Protocol C runs CPU-only on saved predictions).
- Per-seed values are reported alongside any multi-seed mean ± SD; n (seeds) is always stated.
- Every run writes a manifest per doc 17 (48 fields) and is ingested into the canonical registry with a verification status.

## 5. Evidence labels (binding)

| Label | Meaning | Applies to |
|---|---|---|
| real-world | Actual inbox mail, provenance documented | TRACK 6 (Manual 300, with its labelling-protocol caveat) |
| synthetic-stimuli | Synthetic emails built around real verified URLs | PhishNChips v5.2 |
| synthetic-track | Template- or generator-built corpora | Zenodo v3, Zero-Day, Frontiers LLM, BEC sets |
| synthetic-exploratory | Small synthetic eval sets | Multimodal eval (n=96) |
| diagnostic | Analysis of saved predictions, not a new measurement | Protocol C threshold-transfer tables |

The label travels with the number into any paper, table, or slide. Synthetic generator-shift results must never be described as real-world OOD evidence. Honest paper wording: "No verified real-world 2023+ phishing-plus-legitimate email-body corpus was found in searches of [sources, dates]; the OOD results below are therefore synthetic-stimuli and synthetic-track evidence, not real-world validation."

## 6. Metrics and statistics plan

### 6.1 Metrics (every track, per model × set)

Accuracy, precision, recall, F1, ROC-AUC, PR-AUC, FPR, FNR, ECE-10 (binary convention, stated every time), Brier score, calibration curves (per model × set, saved as figures + binned data), inference latency (Protocol L), memory consumption, explanation latency (TRACK 9).

### 6.2 Seeds and reporting

Five seeds preferred, three minimum for core comparisons. Report per-seed values and the multi-seed mean ± SD. Never report a mean without stating n (seeds). RoBERTa stays seed-42-only until genuinely distinct seeds 1/7 are trained.

### 6.3 Paired comparisons

Paired bootstrap 95% CIs on differences (B=10,000 resamples, the established Phase 1 choice — doc 08 lists B=2,000 as a cheaper alternative; the choice is an owner decision, and one B must be used consistently within any single comparison). Exact McNemar two-sided test for paired classification errors. Holm correction across each family of comparisons. An ensemble is superior only if it beats its strongest member with a CI excluding zero — never on one seed or one metric.

### 6.4 Threshold rule (binding)

Thresholds are fitted on validation only, never on test or OOD data. A threshold fitted on OOD data is a diagnostic, never a deployment threshold. A threshold-transfer row that recovers recall at FPR ≥ 0.35 is reported as not usable, not as a success.

### 6.5 Pre-defined operational acceptance criteria

Recall floor 0.85 (precision-first ladder: highest precision subject to recall ≥ 0.85). If no model meets the floor on a track, the outcome is "no deployable configuration for that setting; stay in shadow mode and redesign" — the floor is never silently lowered to manufacture a pass.

## 7. Gating and execution order

1. Checkpoints present (fail-fast); 2. Kaggle quota checked (GPU items); 3. Leakage audit (Gate G5) on any new set; 4. Owner go-ahead for that stage; 5. Scoring runs in track order (TRACK 0 first, then 5, 6, 7, 8, 9); 6. Protocols R, C, L run on saved predictions where possible; 7. Review before any claim is written into the paper.

## 8. Limitations

The nine limitations in §2.4 apply to every track in this protocol and must appear in any paper, slide, or report that cites its results. Nothing in this protocol removes a limitation; only new evidence can.

## 9. Owner decisions needed

1. Manual-300 Spam handling: report separately or exclude (TRACK 6).
2. New-set list: approve Zenodo v3, Zero-Day, and NEST-Phish (TRACK 9 only) for use, subject to licence confirmation.
3. Perturbation parameters for Protocol R, and the label-preservation check method for paraphrase.
4. Recalibration method (Platt / isotonic / temperature) — endorse one for testing or defer.
5. Fusion threshold tuning approach for TRACK 7 (validation-only; placeholder status until tuned).
6. Multimodal test-set design: whether a larger, non-synthetic set can be built at all.
7. RoBERTa seed plan: 3 seeds vs 5 seeds, and max_length 512 vs 256.
8. Canonical latency run design to resolve D-13 (Protocol L).
9. Bootstrap resamples B: 10,000 (established) vs 2,000 (doc 08 cheaper alternative).
10. TRACK 6 scope: whether Manual 300 alone suffices for real-world claims, or a further corpus search is commissioned.
