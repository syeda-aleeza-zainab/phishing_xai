# Stage 3 report — augmentation training (light models) + Kaggle prep

Date: 2026-12-20. CPU-only, torch threads = 2. No git writes; no existing
source/results modified. All artifacts in this folder and
`../kaggle_prep/`.

## Protocol verification

- Splits rebuilt via `load_splits` (`load_data` + `deduplicate_data`,
  `results/splits.json`): train 11,215 (7,039 safe / 4,176 phishing),
  val 2,803 (1,765/1,038), test 3,495 (2,173/1,322) — matches manifest.
- `clean_text` preprocessing everywhere. Train-only synonym balancing
  `balance_training_data(seed=42)` -> balanced train 14,078 (7,039/7,039),
  used for every condition/seed in this stage so only the synthetic
  addition varies. (Historical per-seed runs balanced with seed=seed;
  therefore TF-IDF seeds 1/7 here are not exact historical reruns, while
  seed 42 is.)
- Augmented: balanced 14,078 + `synthetic_train.jsonl` 602 appended
  (300 legit / 302 phishing; text = `clean_text(subject + "\n" + body)`)
  = 14,680. Synthetic ratio: 5.37% of original train (11,215), 4.10% of
  final training set.
- `augmented_x3` (TF-IDF only, optional dose variant): balanced + 1,806
  synthetic copies = 15,884; 16.10% of original train, 11.37% of final.
- `synthetic_ood_test.jsonl` (598; 300/298) never in training or
  threshold fitting. Thresholds fit on validation only
  (`fit_threshold_for_recall`, target recall 0.90); primary reporting at
  0.5. Torch best-state: val precision s.t. val recall >= 0.85,
  patience 3.
- Configs as recorded: TF-IDF per-seed `extra.params` from
  `results/baselines/baseline_results.json`; BiLSTM tuned
  (`results/bilstm/tuning.json`: emb 200, hidden 64, layers 2,
  dropout 0.5, lr 0.002, max_len 128, batch 16, epochs 8 max,
  patience 3); CNN emb 200, filters 128, kernels 3/4/5, dropout 0.3,
  max_len 256, lr 1e-3, batch 32, epochs 8, patience 3.
- CNN original-only REUSED Wave-1 checkpoint
  (`../cnn_retrain/best_cnn_seed42_cpu.pt`), not retrained; recomputed
  test probabilities match Wave-1 saved probabilities exactly
  (max abs diff 0.0), test P 0.9834 / R 0.8986 / F1 0.9391.
- Sanity: TF-IDF seed-42 original-only test metrics reproduce the
  historical record exactly (LR P 0.9707/R 0.9788/F1 0.9748;
  SVC P 0.9819/R 0.9871/F1 0.9845).
- PhishNChips primary: `phishnchips_core_emails.csv`, n=2,000
  (1,000 phishing / 1,000 legit), columns id, url_raw, phish_label,
  email_content (JSON: sender/from/subject/body/link_display_text/
  link_url), strategy, url_category, datasource, model_used.
  Input = `clean_text(subject + "\n" + body)`, label = `phish_label`.
  Caveat: synthetic stimuli grounded in real malicious URLs with a
  shared legitimate sample — not real inbox mail.
- Seeds run: TF-IDF+LR and TF-IDF+SVC seeds 42/1/7 x
  {original, augmented, augmented_x3}; BiLSTM seed 42 x
  {original, augmented}; CNN seed 42 augmented (+ original reused).
  22 entries in `results.json`; probabilities per model/condition/
  dataset in `probs/` (92 .npy incl. y_true); BiLSTM/CNN checkpoints
  saved here. TF-IDF fitted pipelines not saved (script + recorded
  params + probabilities retained).

# Stage 3 — Augmentation training: original-only vs original+synthetic (light models)

Threshold 0.5 primary. Confusion as TN/FP/FN/TP. Validation-fitted thresholds (target recall 0.90, validation only) and metrics at those thresholds are in `results.json`; probabilities in `probs/`.

## In-distribution test (n=3,495)

| Model | Seed | Condition | Precision | Recall | F1 | ROC-AUC | FPR | TN/FP/FN/TP |
|---|---|---|---|---|---|---|---|---|
| tfidf_lr | 42 | original | 0.9707 | 0.9788 | 0.9748 | 0.9981 | 0.0179 | 2134/39/28/1294 |
| tfidf_lr | 42 | augmented | 0.9700 | 0.9773 | 0.9736 | 0.9981 | 0.0184 | 2133/40/30/1292 |
| tfidf_lr | 42 | augmented_x3 | 0.9692 | 0.9773 | 0.9733 | 0.9981 | 0.0189 | 2132/41/30/1292 |
| tfidf_lr | 1 | original | 0.9709 | 0.9849 | 0.9778 | 0.9981 | 0.0179 | 2134/39/20/1302 |
| tfidf_lr | 1 | augmented | 0.9679 | 0.9811 | 0.9745 | 0.9980 | 0.0198 | 2130/43/25/1297 |
| tfidf_lr | 1 | augmented_x3 | 0.9685 | 0.9766 | 0.9725 | 0.9979 | 0.0193 | 2131/42/31/1291 |
| tfidf_lr | 7 | original | 0.9687 | 0.9841 | 0.9764 | 0.9981 | 0.0193 | 2131/42/21/1301 |
| tfidf_lr | 7 | augmented | 0.9672 | 0.9803 | 0.9737 | 0.9978 | 0.0202 | 2129/44/26/1296 |
| tfidf_lr | 7 | augmented_x3 | 0.9672 | 0.9803 | 0.9737 | 0.9975 | 0.0202 | 2129/44/26/1296 |
| tfidf_svm | 42 | original | 0.9819 | 0.9871 | 0.9845 | 0.9993 | 0.0110 | 2149/24/17/1305 |
| tfidf_svm | 42 | augmented | 0.9812 | 0.9887 | 0.9849 | 0.9992 | 0.0115 | 2148/25/15/1307 |
| tfidf_svm | 42 | augmented_x3 | 0.9805 | 0.9894 | 0.9849 | 0.9991 | 0.0120 | 2147/26/14/1308 |
| tfidf_svm | 1 | original | 0.9834 | 0.9887 | 0.9860 | 0.9993 | 0.0101 | 2151/22/15/1307 |
| tfidf_svm | 1 | augmented | 0.9798 | 0.9894 | 0.9846 | 0.9993 | 0.0124 | 2146/27/14/1308 |
| tfidf_svm | 1 | augmented_x3 | 0.9783 | 0.9887 | 0.9834 | 0.9992 | 0.0133 | 2144/29/15/1307 |
| tfidf_svm | 7 | original | 0.9820 | 0.9887 | 0.9853 | 0.9992 | 0.0110 | 2149/24/15/1307 |
| tfidf_svm | 7 | augmented | 0.9798 | 0.9887 | 0.9842 | 0.9991 | 0.0124 | 2146/27/15/1307 |
| tfidf_svm | 7 | augmented_x3 | 0.9783 | 0.9894 | 0.9838 | 0.9990 | 0.0133 | 2144/29/14/1308 |
| bilstm | 42 | original | 0.9728 | 0.9486 | 0.9606 | 0.9945 | 0.0161 | 2138/35/68/1254 |
| bilstm | 42 | augmented | 0.9834 | 0.8986 | 0.9391 | 0.9935 | 0.0092 | 2153/20/134/1188 |
| cnn | 42 | original | 0.9834 | 0.8986 | 0.9391 | 0.9963 | 0.0092 | 2153/20/134/1188 |
| cnn | 42 | augmented | 0.9765 | 0.9425 | 0.9592 | 0.9966 | 0.0138 | 2143/30/76/1246 |

## Synthetic-OOD-test (n=598)

| Model | Seed | Condition | Precision | Recall | F1 | ROC-AUC | FPR | TN/FP/FN/TP |
|---|---|---|---|---|---|---|---|---|
| tfidf_lr | 42 | original | 0.5630 | 0.7047 | 0.6259 | 0.6089 | 0.5433 | 137/163/88/210 |
| tfidf_lr | 42 | augmented | 0.8562 | 0.9195 | 0.8867 | 0.9571 | 0.1533 | 254/46/24/274 |
| tfidf_lr | 42 | augmented_x3 | 0.8797 | 0.9329 | 0.9055 | 0.9698 | 0.1267 | 262/38/20/278 |
| tfidf_lr | 1 | original | 0.5676 | 0.7047 | 0.6287 | 0.6114 | 0.5333 | 140/160/88/210 |
| tfidf_lr | 1 | augmented | 0.8805 | 0.9396 | 0.9091 | 0.9647 | 0.1267 | 262/38/18/280 |
| tfidf_lr | 1 | augmented_x3 | 0.9194 | 0.9564 | 0.9375 | 0.9849 | 0.0833 | 275/25/13/285 |
| tfidf_lr | 7 | original | 0.5584 | 0.7383 | 0.6358 | 0.6002 | 0.5800 | 126/174/78/220 |
| tfidf_lr | 7 | augmented | 0.8421 | 0.9128 | 0.8760 | 0.9483 | 0.1700 | 249/51/26/272 |
| tfidf_lr | 7 | augmented_x3 | 0.8656 | 0.9295 | 0.8964 | 0.9672 | 0.1433 | 257/43/21/277 |
| tfidf_svm | 42 | original | 0.5616 | 0.5503 | 0.5559 | 0.5887 | 0.4267 | 172/128/134/164 |
| tfidf_svm | 42 | augmented | 0.8875 | 0.9262 | 0.9064 | 0.9451 | 0.1167 | 265/35/22/276 |
| tfidf_svm | 42 | augmented_x3 | 0.8929 | 0.9228 | 0.9076 | 0.9456 | 0.1100 | 267/33/23/275 |
| tfidf_svm | 1 | original | 0.5704 | 0.5436 | 0.5567 | 0.5907 | 0.4067 | 178/122/136/162 |
| tfidf_svm | 1 | augmented | 0.8871 | 0.9228 | 0.9046 | 0.9460 | 0.1167 | 265/35/23/275 |
| tfidf_svm | 1 | augmented_x3 | 0.8997 | 0.9329 | 0.9160 | 0.9543 | 0.1033 | 269/31/20/278 |
| tfidf_svm | 7 | original | 0.5642 | 0.5604 | 0.5623 | 0.5912 | 0.4300 | 171/129/131/167 |
| tfidf_svm | 7 | augmented | 0.8900 | 0.9228 | 0.9061 | 0.9395 | 0.1133 | 266/34/23/275 |
| tfidf_svm | 7 | augmented_x3 | 0.8990 | 0.9262 | 0.9124 | 0.9457 | 0.1033 | 269/31/22/276 |
| bilstm | 42 | original | 0.6774 | 0.4228 | 0.5207 | 0.6658 | 0.2000 | 240/60/172/126 |
| bilstm | 42 | augmented | 0.9384 | 0.6644 | 0.7780 | 0.9336 | 0.0433 | 287/13/100/198 |
| cnn | 42 | original | 0.6689 | 0.3389 | 0.4499 | 0.6554 | 0.1667 | 250/50/197/101 |
| cnn | 42 | augmented | 0.8566 | 0.8221 | 0.8390 | 0.9322 | 0.1367 | 259/41/53/245 |

## PhishNChips core primary (n=2,000)

| Model | Seed | Condition | Precision | Recall | F1 | ROC-AUC | FPR | TN/FP/FN/TP |
|---|---|---|---|---|---|---|---|---|
| tfidf_lr | 42 | original | 0.9159 | 0.2070 | 0.3377 | 0.7493 | 0.0190 | 981/19/793/207 |
| tfidf_lr | 42 | augmented | 0.9381 | 0.2730 | 0.4229 | 0.7867 | 0.0180 | 982/18/727/273 |
| tfidf_lr | 42 | augmented_x3 | 0.9577 | 0.2720 | 0.4237 | 0.7933 | 0.0120 | 988/12/728/272 |
| tfidf_lr | 1 | original | 0.8982 | 0.2470 | 0.3875 | 0.7282 | 0.0280 | 972/28/753/247 |
| tfidf_lr | 1 | augmented | 0.9143 | 0.3200 | 0.4741 | 0.7726 | 0.0300 | 970/30/680/320 |
| tfidf_lr | 1 | augmented_x3 | 0.8462 | 0.3740 | 0.5187 | 0.7575 | 0.0680 | 932/68/626/374 |
| tfidf_lr | 7 | original | 0.8193 | 0.2720 | 0.4084 | 0.7146 | 0.0600 | 940/60/728/272 |
| tfidf_lr | 7 | augmented | 0.8747 | 0.4330 | 0.5793 | 0.7643 | 0.0620 | 938/62/567/433 |
| tfidf_lr | 7 | augmented_x3 | 0.8748 | 0.4820 | 0.6215 | 0.7691 | 0.0690 | 931/69/518/482 |
| tfidf_svm | 42 | original | 0.9390 | 0.0770 | 0.1423 | 0.6603 | 0.0050 | 995/5/923/77 |
| tfidf_svm | 42 | augmented | 0.8348 | 0.2780 | 0.4171 | 0.7224 | 0.0550 | 945/55/722/278 |
| tfidf_svm | 42 | augmented_x3 | 0.8455 | 0.2790 | 0.4195 | 0.7243 | 0.0510 | 949/51/721/279 |
| tfidf_svm | 1 | original | 0.9368 | 0.0890 | 0.1626 | 0.6348 | 0.0060 | 994/6/911/89 |
| tfidf_svm | 1 | augmented | 0.8196 | 0.3180 | 0.4582 | 0.7131 | 0.0700 | 930/70/682/318 |
| tfidf_svm | 1 | augmented_x3 | 0.7967 | 0.3330 | 0.4697 | 0.7073 | 0.0850 | 915/85/667/333 |
| tfidf_svm | 7 | original | 0.9425 | 0.0820 | 0.1509 | 0.6655 | 0.0050 | 995/5/918/82 |
| tfidf_svm | 7 | augmented | 0.8490 | 0.2530 | 0.3898 | 0.7258 | 0.0450 | 955/45/747/253 |
| tfidf_svm | 7 | augmented_x3 | 0.8489 | 0.2810 | 0.4222 | 0.7262 | 0.0500 | 950/50/719/281 |
| bilstm | 42 | original | 0.8462 | 0.0550 | 0.1033 | 0.6710 | 0.0100 | 990/10/945/55 |
| bilstm | 42 | augmented | 0.7895 | 0.0300 | 0.0578 | 0.6942 | 0.0080 | 992/8/970/30 |
| cnn | 42 | original | 1.0000 | 0.0080 | 0.0159 | 0.6595 | 0.0000 | 1000/0/992/8 |
| cnn | 42 | augmented | 0.7778 | 0.0420 | 0.0797 | 0.7555 | 0.0120 | 988/12/958/42 |

## Deltas (augmented - original, F1 / recall at 0.5)

| Model | Seed | test dF1/dR | synthetic-OOD dF1/dR | PhishNChips dF1/dR |
|---|---|---|---|---|
| tfidf_lr | 42 | -0.0011 / -0.0015 | +0.2608 / +0.2148 | +0.0852 / +0.0660 |
| tfidf_lr | 1 | -0.0034 / -0.0038 | +0.2803 / +0.2349 | +0.0866 / +0.0730 |
| tfidf_lr | 7 | -0.0027 / -0.0038 | +0.2402 / +0.1745 | +0.1709 / +0.1610 |
| tfidf_svm | 42 | +0.0004 / +0.0015 | +0.3505 / +0.3758 | +0.2748 / +0.2010 |
| tfidf_svm | 1 | -0.0015 / +0.0008 | +0.3479 / +0.3792 | +0.2957 / +0.2290 |
| tfidf_svm | 7 | -0.0011 / +0.0000 | +0.3438 / +0.3624 | +0.2390 / +0.1710 |
| bilstm | 42 | -0.0214 / -0.0499 | +0.2573 / +0.2416 | -0.0455 / -0.0250 |
| cnn | 42 | +0.0201 / +0.0439 | +0.3892 / +0.4832 | +0.0638 / +0.0340 |

## Discussion (honest read)

- **In-distribution test:** augmentation is roughly neutral for TF-IDF
  (LR F1 -0.001 to -0.003 across seeds; SVC -0.001 to +0.0004) and the
  x3 dose costs a further ~0.001-0.002 F1. No meaningful in-distribution
  harm at the 4.10% ratio, and no gain either.
- **Synthetic-OOD-test:** very large gains for every model
  (F1 +0.24 to +0.39). This is EXPECTED and weak evidence: synthetic
  train and synthetic-OOD-test come from the same single generator
  family, so this mainly shows the models can learn that generator's
  distribution from 602 examples. It does NOT prove real-world
  generalisation.
- **PhishNChips (independent check):** TF-IDF models gain substantially
  and consistently across all three seeds (LR F1 +0.085/+0.087/+0.171;
  SVC F1 +0.275/+0.296/+0.239), driven by recall (e.g. SVC seed 42
  recall 0.077 -> 0.278). The trade-off is precision/FPR for SVC
  (precision ~0.94 -> 0.82-0.85, FPR 0.005-0.006 -> 0.045-0.070);
  LR precision is stable or improves. Absolute PhishNChips recall
  remains low (best augmented 0.433, LR seed 7) — augmentation helps
  but does not solve this OOD set. The x3 dose adds further
  PhishNChips F1 in most TF-IDF cases (up to 0.622, LR seed 7) at a
  small test-F1 and FPR cost, suggesting dose matters, but x3 is
  duplication of the same 602 emails, not new diversity.
- **BiLSTM (single seed):** mixed/hurt at threshold 0.5 — test F1
  -0.021, PhishNChips F1 -0.046 (recall 0.055 -> 0.030) despite
  PhishNChips ROC-AUC improving (0.671 -> 0.694) and synthetic-OOD F1
  +0.257. Confound: the precision-first best-state rule selected
  epoch 5 (val P 0.9819 / R 0.8892) over later higher-F1 epochs, so
  the 0.5-threshold recall drop is partly best-state selection noise,
  not cleanly attributable to augmentation. One seed cannot settle it.
- **CNN (single seed):** augmented improves all three sets
  (test F1 +0.020, synthetic +0.389, PhishNChips +0.064; PhishNChips
  recall still only 0.042). Confound in the other direction: the
  reused Wave-1 original-only checkpoint is itself a low-recall
  best-state draw (test recall 0.899 vs historical GPU CNN 0.961), so
  part of the CNN delta is best-state variance between two single
  runs, not necessarily augmentation.
- **Limitations:** small synthetic ratio (4.10% of final training
  set); single generator family for synthetic train/test; PhishNChips
  is synthetic stimuli around real URLs with a shared legit sample,
  not real mail; neural models single-seed with precision-first
  best-state selection adding variance; TF-IDF seed variation here is
  only the recorded per-seed hyperparameters (balancing fixed at
  seed 42, classifier random_state fixed in the builders).

## NOT RUN YET

- RoBERTa / DistilBERT augmentation fine-tuning: NOT RUN YET —
  prepared in `../kaggle_prep/` (script + README), awaiting owner
  Kaggle go-ahead + quota check (quota UNVERIFIED). Estimate
  ~1.2-1.8 GPU-h total (DistilBERT anchored on measured 388.67 s/seed;
  RoBERTa per-seed time UNVERIFIED, band only).
- BiLSTM/CNN seeds 1/7 and neural augmented_x3: NOT RUN (CPU time;
  brief required seed 42 for neural, x3 TF-IDF only).
- No Kaggle run, no quota spend, no git writes in this stage.
