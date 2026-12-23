# Kaggle transformer augmentation: independent verification report

Run: `transformer_augmentation_kaggle` Version 2 (committed 20 Dec 2026 21:48 PKT, execution 1h31m, GPU T4 x2). Verification executed 21 Dec 2026 from downloaded artifacts only; no training was re-run and the notebook was not touched. Status language: **Executed** = experiment completed; **Verified** = saved artifacts independently reproduce the reported metrics; **Supported** = the verified comparison justifies the scientific claim.

## Evidence preserved

- `original_artifacts/results.json` (50,565 bytes, SHA-256 `f046e3f15f6cebb0b4bee7c584be4ad7ddb289512f02969973563290f578517f`, matches the hash recorded at download) and 36 `.npy` files in `original_artifacts/probs/` (8 runs x test/val/synthetic_ood_test/phishnchips probabilities + 4 `y_true_*` label arrays), copied under their original names, no duplicates, none missing, set read-only after copying. All 37 artifacts hashed in `artifact_hashes.csv`.
- Probability arrays validated: 32/32 correct shapes (test 3,495; val 2,803; synthetic-OOD 598; PhishNChips 2,000), values in [0,1], no NaN/Inf. Assumption stated in the verifier: each array holds P(phishing) for label 1, in the same order as its `y_true_*` array.
- Not downloaded: the 8 checkpoints, full execution logs, notebook source. See pending items.

## Were all 8 runs genuinely completed?

Yes, Executed and Verified at the artifact level. `results.json` contains exactly 8 entries (RoBERTa original/augmented seed 42; DistilBERT original/augmented seeds 42/1/7), each with config, training history, best epoch, wall time, validation-fitted threshold and evaluation blocks for all three datasets. `train_n` is 14,078 for every original run and 14,680 for every augmented run. Best epochs: RoBERTa original 2, augmented 1; DistilBERT original 3/3/3 (seeds 42/1/7), augmented 3/2/3. Wall times: RoBERTa 951.7 s / 978.3 s; DistilBERT 385.1-397.8 s per run. Every run has all four probability arrays at the correct shapes. Detail in `run_registry.csv`.

## Were original and augmented conditions different as intended?

Yes, as far as artifacts and local data can establish. Original = balanced train 14,078 (11,215 original train + 2,863 balancing augmentation, seed 42; class counts 7,039/7,039). Augmented = 14,078 + 602 synthetic-train = 14,680 (7,339/7,341). Local audit (`training_condition_audit.csv`, all checks VERIFIED): synthetic-train 602 rows (300 legit / 302 phishing), held-out synthetic-OOD 598 rows (300/298), zero exact-text or ID overlap between synthetic-train and synthetic-OOD-test, zero exact cleaned-text overlap between either synthetic set and the train/val/test splits, split index overlaps [0,0,0]. The training script loads only `synthetic_train.jsonl` for training; the 598 held-out examples appear only as an evaluation set. Documented confound, not an error: at equal epochs the augmented condition takes more optimizer steps (RoBERTa 1,835 vs 1,760 steps/epoch; DistilBERT 918 vs 880; +602 examples = +4.28% vs 14,078), with no step-matched control. Kaggle-side sample IDs as actually seen in training were not downloaded, so condition identity rests on `train_n`, the script, and the local manifests.

## Do the probability arrays correspond to the correct checkpoints?

**Pending.** Checkpoints were not downloaded, so checkpoint-to-probability correspondence cannot be directly established. What would be needed: the 8 run folders (RoBERTa ~500 MB, DistilBERT ~256 MB each), then load each checkpoint, score a fixed batch, and compare against the saved arrays. Internal consistency checks that were possible all pass: no two runs share an identical probability array on any dataset (0 identical SHA-256 pairs; max abs diffs are large, e.g. 0.95-0.998 on test; see `prediction_similarity_report.md`); each run's validation probabilities at its stored fitted threshold reproduce the stored `val_precision`/`val_recall`/`val_f1` exactly for all 8 runs; DistilBERT original seed 42 reproduces its historical results exactly (test P 0.9868 / R 0.9614 / F1 0.973946; PhishNChips R 0.0140 / F1 0.027613 / ROC-AUC 0.8222), which is strong evidence the arrays come from the named model family and protocol.

## Were the three evaluation datasets evaluated correctly?

Yes. Label counts in the saved `y_true_*` arrays: test 2,173 legit / 1,322 phishing (n=3,495), synthetic-OOD 300/298 (n=598), PhishNChips 1,000/1,000 (n=2,000), val 1,765/1,038 (n=2,803). All metrics were recomputed independently from probabilities and labels (no repo metric code) at threshold 0.5 and at each run's validation-fitted threshold: 48 run x dataset x threshold records in `recomputed_metrics.csv`. **Mismatches against `results.json` beyond 1e-9: 0** (`mismatches.csv` is header-only). Thresholds were fitted on validation only (target recall 0.90); no threshold was optimised on any evaluation set in this verification.

## Why did the logs repeatedly show 0.9841?

Root cause: misreading, not a logging, rounding, caching or evaluation bug. 0.9841 is the RoBERTa original seed-42 test F1 at threshold 0.5 (full precision 0.984103). The other runs have different test F1 values, several of which are merely in the same neighbourhood. Earlier readings that reported 0.9841 for nearly every run came from truncated/misread log cells. Evidence: 0 mismatches between recomputation and `results.json`, 0 identical probability arrays, and the full-precision table below.

| run | test P | test R | test F1 (full precision) | cm [[tn,fp],[fn,tp]] |
|---|---|---|---|---|
| roberta original seed42 | 0.9848 | 0.9834 | 0.984103 | [[2153,20],[22,1300]] |
| roberta augmented seed42 | 0.9826 | 0.9803 | 0.981446 | [[2150,23],[26,1296]] |
| distilbert original seed42 | 0.9868 | 0.9614 | 0.973946 | [[2156,17],[51,1271]] |
| distilbert augmented seed42 | 0.9886 | 0.9834 | 0.985969 | [[2158,15],[22,1300]] |
| distilbert original seed1 | 0.9885 | 0.9781 | 0.983270 | [[2158,15],[29,1293]] |
| distilbert augmented seed1 | 0.9884 | 0.9682 | 0.978219 | [[2158,15],[42,1280]] |
| distilbert original seed7 | 0.9790 | 0.9856 | 0.982284 | [[2145,28],[19,1303]] |
| distilbert augmented seed7 | 0.9921 | 0.9501 | 0.970634 | [[2163,10],[66,1256]] |

## Recomputed results at threshold 0.5

### In-distribution test (n=3,495)

| run | P | R | F1 | ROC-AUC | PR-AUC | FPR | ECE-10 | Brier |
|---|---|---|---|---|---|---|---|---|
| roberta original seed42 | 0.9848 | 0.9834 | 0.9841 | 0.9989 | 0.9980 | 0.0092 | 0.0048 | 0.0089 |
| roberta augmented seed42 | 0.9826 | 0.9803 | 0.9814 | 0.9984 | 0.9971 | 0.0106 | 0.0078 | 0.0114 |
| distilbert original seed42 | 0.9868 | 0.9614 | 0.9739 | 0.9987 | 0.9978 | 0.0078 | 0.0151 | 0.0159 |
| distilbert augmented seed42 | 0.9886 | 0.9834 | 0.9860 | 0.9992 | 0.9987 | 0.0069 | 0.0080 | 0.0092 |
| distilbert original seed1 | 0.9885 | 0.9781 | 0.9833 | 0.9987 | 0.9978 | 0.0069 | 0.0115 | 0.0117 |
| distilbert augmented seed1 | 0.9884 | 0.9682 | 0.9782 | 0.9988 | 0.9977 | 0.0069 | 0.0113 | 0.0126 |
| distilbert original seed7 | 0.9790 | 0.9856 | 0.9823 | 0.9985 | 0.9971 | 0.0129 | 0.0109 | 0.0118 |
| distilbert augmented seed7 | 0.9921 | 0.9501 | 0.9706 | 0.9988 | 0.9980 | 0.0046 | 0.0181 | 0.0170 |

### Held-out synthetic-OOD test (n=598, same generator family as synthetic-train)

| run | P | R | F1 | ROC-AUC | PR-AUC | FPR | ECE-10 | Brier |
|---|---|---|---|---|---|---|---|---|
| roberta original seed42 | 0.6879 | 0.3255 | 0.4419 | 0.6693 | 0.6863 | 0.1467 | 0.2884 | 0.3209 |
| roberta augmented seed42 | 0.9318 | 0.9631 | 0.9472 | 0.9876 | 0.9902 | 0.0700 | 0.0392 | 0.0394 |
| distilbert original seed42 | 0.6436 | 0.6242 | 0.6337 | 0.7105 | 0.7247 | 0.3433 | 0.2784 | 0.3010 |
| distilbert augmented seed42 | 0.9704 | 0.9899 | 0.9801 | 0.9964 | 0.9962 | 0.0300 | 0.0177 | 0.0182 |
| distilbert original seed1 | 0.5739 | 0.4430 | 0.5000 | 0.6218 | 0.6012 | 0.3267 | 0.3799 | 0.3879 |
| distilbert augmented seed1 | 0.9767 | 0.9832 | 0.9799 | 0.9976 | 0.9976 | 0.0233 | 0.0103 | 0.0150 |
| distilbert original seed7 | 0.6019 | 0.6242 | 0.6129 | 0.6743 | 0.6727 | 0.4100 | 0.3384 | 0.3460 |
| distilbert augmented seed7 | 0.9963 | 0.9027 | 0.9472 | 0.9973 | 0.9973 | 0.0033 | 0.0577 | 0.0390 |

### PhishNChips (n=2,000, independent-source synthetic)

| run | P | R | F1 | ROC-AUC | PR-AUC | FPR | ECE-10 | Brier |
|---|---|---|---|---|---|---|---|---|
| roberta original seed42 | 1.0000 | 0.0040 | 0.0080 | 0.8293 | 0.8440 | 0.0000 | 0.4937 | 0.4903 |
| roberta augmented seed42 | 0.9785 | 0.2730 | 0.4269 | 0.8991 | 0.8986 | 0.0060 | 0.3599 | 0.3365 |
| distilbert original seed42 | 1.0000 | 0.0140 | 0.0276 | 0.8222 | 0.8250 | 0.0000 | 0.4910 | 0.4880 |
| distilbert augmented seed42 | 1.0000 | 0.2560 | 0.4076 | 0.9163 | 0.9291 | 0.0000 | 0.3696 | 0.3455 |
| distilbert original seed1 | 1.0000 | 0.0110 | 0.0218 | 0.8619 | 0.8677 | 0.0000 | 0.4918 | 0.4888 |
| distilbert augmented seed1 | 0.9470 | 0.1430 | 0.2485 | 0.8774 | 0.8723 | 0.0080 | 0.4169 | 0.3992 |
| distilbert original seed7 | 0.9500 | 0.0190 | 0.0373 | 0.7875 | 0.7822 | 0.0010 | 0.4889 | 0.4868 |
| distilbert augmented seed7 | 1.0000 | 0.0920 | 0.1685 | 0.8265 | 0.8293 | 0.0000 | 0.4482 | 0.4332 |

## Did augmentation improve performance? (paired, augmented minus original, threshold 0.5)

Paired bootstrap 95% CIs (10,000 resamples, seed 42) and exact McNemar tests; full table in `paired_comparison_results.csv`.

| pair | dataset | delta F1 [95% CI] | delta recall [95% CI] | delta FPR [95% CI] | McNemar p |
|---|---|---|---|---|---|
| roberta seed42 | test | -0.0027 [-0.0069, +0.0016] | -0.0030 [-0.0094, +0.0031] | +0.0014 [-0.0022, +0.0050] | 0.296 |
| roberta seed42 | synthetic_ood_test | +0.5053 [+0.4495, +0.5637] | +0.6376 [+0.5825, +0.6916] | -0.0767 [-0.1197, -0.0358] | 1.62e-53 |
| roberta seed42 | phishnchips | +0.4189 [+0.3845, +0.4529] | +0.2690 [+0.2418, +0.2971] | +0.0060 [+0.0020, +0.0111] | 1.92e-71 |
| distilbert seed42 | test | +0.0120 [+0.0071, +0.0171] | +0.0219 [+0.0136, +0.0307] | -0.0009 [-0.0036, +0.0014] | 1.64e-06 |
| distilbert seed42 | synthetic_ood_test | +0.3463 [+0.3027, +0.3924] | +0.3658 [+0.3114, +0.4204] | -0.3133 [-0.3668, -0.2587] | 2.09e-58 |
| distilbert seed42 | phishnchips | +0.3800 [+0.3446, +0.4151] | +0.2420 [+0.2156, +0.2693] | +0.0000 [+0.0000, +0.0000] | 5.37e-70 |
| distilbert seed1 | test | -0.0051 [-0.0098, -0.0004] | -0.0098 [-0.0183, -0.0015] | +0.0000 [-0.0027, +0.0024] | 0.0533 |
| distilbert seed1 | synthetic_ood_test | +0.4799 [+0.4292, +0.5338] | +0.5403 [+0.4821, +0.5986] | -0.3033 [-0.3581, -0.2500] | 2.04e-70 |
| distilbert seed1 | phishnchips | +0.2267 [+0.1944, +0.2595] | +0.1320 [+0.1113, +0.1538] | +0.0080 [+0.0030, +0.0140] | 1.92e-29 |
| distilbert seed7 | test | -0.0117 [-0.0184, -0.0050] | -0.0356 [-0.0467, -0.0248] | -0.0083 [-0.0125, -0.0046] | 0.00126 |
| distilbert seed7 | synthetic_ood_test | +0.3343 [+0.2903, +0.3816] | +0.2785 [+0.2218, +0.3365] | -0.4067 [-0.4642, -0.3517] | 7.65e-53 |
| distilbert seed7 | phishnchips | +0.1312 [+0.1024, +0.1605] | +0.0730 [+0.0561, +0.0905] | -0.0010 [-0.0031, +0.0000] | 3.4e-18 |

- DistilBERT 3-seed mean delta on test: F1 -0.0016 (seed SD 0.0122), recall -0.0078 (SD 0.0288), FPR -0.0031 (SD 0.0045).
- DistilBERT 3-seed mean delta on synthetic_ood_test: F1 +0.3869 (seed SD 0.0808), recall +0.3949 (SD 0.1333), FPR -0.3411 (SD 0.0570).
- DistilBERT 3-seed mean delta on phishnchips: F1 +0.2460 (seed SD 0.1255), recall +0.1490 (SD 0.0858), FPR +0.0023 (SD 0.0049).

Reading, dataset by dataset:

- **In-distribution test:** no consistent improvement. RoBERTa delta F1 -0.0027 [-0.0069, +0.0016], McNemar p=0.296 (single seed). DistilBERT seed deltas +0.0120 / -0.0051 / -0.0117, mean -0.0016 (SD 0.0122): one seed up, two down. Augmentation neither clearly helps nor clearly harms in-distribution performance; seed-to-seed variability dominates.
- **Held-out synthetic-OOD:** large, consistent gains in every pair (delta F1 +0.5053 RoBERTa; DistilBERT +0.3463/+0.4799/+0.3343, mean +0.3869, SD 0.0808; all CIs exclude zero; McNemar p <= 7.7e-53). Recall rises by +0.28 to +0.64 and FPR falls sharply. This is expected and weak evidence about the real world: the held-out set comes from the same generator family as the 602 synthetic training emails, so the models may have learned that generator's style.
- **PhishNChips (independent-source synthetic):** consistent gains in every pair (delta F1 +0.4189 RoBERTa; DistilBERT +0.3800/+0.2267/+0.1312, mean +0.2460, SD 0.1255; all CIs exclude zero; McNemar p <= 3.4e-18), driven by recall (RoBERTa 0.0040 -> 0.2730; DistilBERT seed42 0.0140 -> 0.2560). Absolute performance remains poor: best augmented recall is 0.2730, so roughly three quarters of PhishNChips phishing is still missed at threshold 0.5. Original-condition precision of 1.0000 on PhishNChips is degenerate (0-4 true positives at recall <= 0.019) and must not be presented as an advantage.
- **False-positive cost:** no meaningful FPR increase accompanies the OOD gains. PhishNChips delta FPR: RoBERTa +0.0060 [+0.0020, +0.0111] (6 extra FP in 1,000 legit), DistilBERT +0.0000 / +0.0080 / -0.0010, mean +0.0023. Synthetic-OOD FPR falls in every pair. In-distribution delta FPR is small and mixed (RoBERTa +0.0014, CI includes zero; DistilBERT mean -0.0031).
- **Calibration:** ECE-10 and Brier improve markedly on both OOD sets in every pair (e.g. RoBERTa PhishNChips ECE 0.4937 -> 0.3599, Brier 0.4903 -> 0.3365) but remain poor in absolute terms on PhishNChips (augmented ECE 0.36-0.45). In-distribution ECE/Brier changes are small and mixed.
- **Seed consistency (DistilBERT):** direction of the OOD gains is consistent across all three seeds on both OOD sets; magnitude varies (PhishNChips delta F1 0.1312-0.3800). In-distribution deltas are inconsistent in sign.

## What can be claimed, what remains uncertain, what cannot be claimed

**Can be claimed (Verified, and Supported within these evaluations):** all 8 runs completed; saved probabilities reproduce every reported metric exactly; the repeated 0.9841 was a log-reading artefact; adding 602 same-generator synthetic emails to training substantially improved both transformers on held-out same-generator synthetic email and, consistently across seeds, on the independent-source synthetic PhishNChips benchmark, with negligible false-positive cost and improved calibration, while in-distribution performance was essentially unchanged on average.

**Remains uncertain:** whether gains reflect learning phishing characteristics or generator/benchmark style (cross-generator test not yet run); RoBERTa effect size (single seed pair, no variability estimate); the +4.28% training-budget confound (no step-matched control); checkpoint-to-probability correspondence (checkpoints not downloaded); near-duplicate (as opposed to exact) overlap between synthetic data and evaluation sets; behaviour at operationally chosen thresholds beyond the validation-fitted ones already reported.

**Cannot be claimed:** real-world or modern-inbox OOD generalisation (both OOD sets are synthetic; PhishNChips is synthetic stimuli around real URLs, not real inbox mail); that augmentation helps transformers in general beyond these two models, this synthetic set and these benchmarks; any deployment readiness (best PhishNChips recall 0.2730 at threshold 0.5); multi-seed RoBERTa evidence.

## Pending

1. Checkpoint download + correspondence check (8 run folders).
2. Full execution logs + notebook source/version archived and hashed.
3. Cross-generator OOD experiment (train on one generator family, test on another) before any stronger generalisation claim.

