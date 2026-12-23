# Stage 2 — ensembles (in-distribution) + synthetic-OOD-test scoring

Seed discipline: RoBERTa single seed 42; DistilBERT seed 42; CNN fresh CPU seed 42; TF-IDF/BiLSTM seed-42 entries. Threshold 0.5 throughout. Ensemble weights (where run) fitted on VALIDATION only (simplex grid step 0.05, objective validation F1). Synthetic-OOD-test = 598 emails (300 safe / 298 phishing) from a single generator: synthetic OOD only, never real-world OOD; never trained on and no thresholds/weights fitted on it. Synthetic preprocessing: clean_text(subject + newline + body). TF-IDF LR/SVC had no saved artefact and were retrained as scorers on the original synonym-balanced (seed 42) training partition with the recorded seed-42 config.

## Constituents, in-distribution test (n=3,495; 2,173 safe / 1,322 phishing)

| model | P | R | F1 | ROC-AUC | FPR | Acc |
|---|---|---|---|---|---|---|
| roberta | 0.9690 | 0.9932 | 0.9809 | 0.9986 | 0.0193 | 0.9854 |
| distilbert | 0.9868 | 0.9614 | 0.9739 | 0.9987 | 0.0078 | 0.9805 |
| cnn | 0.9834 | 0.8986 | 0.9391 | 0.9963 | 0.0092 | 0.9559 |
| bilstm | 0.9702 | 0.9614 | 0.9658 | 0.9955 | 0.0179 | 0.9742 |
| tfidf_lr | 0.9707 | 0.9788 | 0.9748 | 0.9981 | 0.0179 | 0.9808 |
| tfidf_svm | 0.9819 | 0.9871 | 0.9845 | 0.9993 | 0.0110 | 0.9883 |

## Equal-weight soft-voting ensembles, test n=3,495

| ensemble | P | R | F1 | ROC-AUC | FPR | Acc | strongest constituent | ΔF1 [95% CI] | ΔP [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| roberta+cnn | 0.9832 | 0.9713 | 0.9772 | 0.9983 | 0.0101 | 0.9828 | roberta | -0.0038 [-0.0097, +0.0020] | +0.0142 [+0.0067, +0.0221] |
| roberta+distilbert | 0.9856 | 0.9841 | 0.9849 | 0.9992 | 0.0087 | 0.9886 | roberta | +0.0039 [-0.0006, +0.0086] | +0.0166 [+0.0099, +0.0240] |
| roberta+distilbert+tfidf_svm | 0.9879 | 0.9902 | 0.9890 | 0.9995 | 0.0074 | 0.9917 | tfidf_svm | +0.0045 [+0.0003, +0.0090] | +0.0060 [+0.0001, +0.0117] |
| distilbert+tfidf_svm | 0.9893 | 0.9788 | 0.9840 | 0.9994 | 0.0064 | 0.9880 | tfidf_svm | -0.0005 [-0.0060, +0.0049] | +0.0074 [+0.0014, +0.0138] |
| roberta+tfidf_svm | 0.9756 | 0.9962 | 0.9858 | 0.9996 | 0.0152 | 0.9891 | tfidf_svm | +0.0012 [-0.0036, +0.0063] | -0.0064 [-0.0135, +0.0009] |

Paired bootstrap: 10,000 resamples, seed 42. No superiority claim unless the CI excludes zero.

## Weighted soft voting (weights on validation only)

- roberta+cnn: NOT RUN YET — no validation probabilities for ['roberta']: RoBERTa val n=2,803 at max_length 512 on 2 shared CPU threads not run (measured: DistilBERT val max_length 256 took 924 s; RoBERTa synthetic 598 short emails took 194 s vs DistilBERT 99 s, projecting RoBERTa val well beyond the time-box)
- roberta+distilbert: NOT RUN YET — no validation probabilities for ['roberta']: RoBERTa val n=2,803 at max_length 512 on 2 shared CPU threads not run (measured: DistilBERT val max_length 256 took 924 s; RoBERTa synthetic 598 short emails took 194 s vs DistilBERT 99 s, projecting RoBERTa val well beyond the time-box)
- roberta+distilbert+tfidf_svm: NOT RUN YET — no validation probabilities for ['roberta']: RoBERTa val n=2,803 at max_length 512 on 2 shared CPU threads not run (measured: DistilBERT val max_length 256 took 924 s; RoBERTa synthetic 598 short emails took 194 s vs DistilBERT 99 s, projecting RoBERTa val well beyond the time-box)
- distilbert+tfidf_svm: weights {'distilbert': 0.1, 'tfidf_svm': 0.9}, val F1 0.9885; test P/R/F1/AUC/FPR/Acc = 0.9850 | 0.9902 | 0.9876 | 0.9994 | 0.0092 | 0.9906
- roberta+tfidf_svm: NOT RUN YET — no validation probabilities for ['roberta']: RoBERTa val n=2,803 at max_length 512 on 2 shared CPU threads not run (measured: DistilBERT val max_length 256 took 924 s; RoBERTa synthetic 598 short emails took 194 s vs DistilBERT 99 s, projecting RoBERTa val well beyond the time-box)

## Synthetic-OOD-test (n=598), threshold 0.5

| model/ensemble | P | R | F1 | ROC-AUC | FPR | Acc | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|---|
| roberta | 0.6083 | 0.6879 | 0.6457 | 0.6679 | 0.4400 | 0.6237 | 168 | 132 | 93 | 205 |
| distilbert | 0.6436 | 0.6242 | 0.6337 | 0.7105 | 0.3433 | 0.6405 | 197 | 103 | 112 | 186 |
| cnn | 0.6689 | 0.3389 | 0.4499 | 0.6554 | 0.1667 | 0.5870 | 250 | 50 | 197 | 101 |
| bilstm | 0.6980 | 0.3490 | 0.4653 | 0.6490 | 0.1500 | 0.6003 | 255 | 45 | 194 | 104 |
| tfidf_lr | 0.5630 | 0.7047 | 0.6259 | 0.6089 | 0.5433 | 0.5803 | 137 | 163 | 88 | 210 |
| tfidf_svm | 0.5616 | 0.5503 | 0.5559 | 0.5887 | 0.4267 | 0.5619 | 172 | 128 | 134 | 164 |
| roberta+cnn (equal) | 0.6847 | 0.5101 | 0.5846 | 0.6810 | 0.2333 | 0.6388 | 230 | 70 | 146 | 152 |
| roberta+distilbert (equal) | 0.6502 | 0.6611 | 0.6556 | 0.7055 | 0.3533 | 0.6538 | 194 | 106 | 101 | 197 |
| roberta+distilbert+tfidf_svm (equal) | 0.6206 | 0.6477 | 0.6338 | 0.6664 | 0.3933 | 0.6271 | 182 | 118 | 105 | 193 |
| distilbert+tfidf_svm (equal) | 0.6263 | 0.6074 | 0.6167 | 0.6548 | 0.3600 | 0.6237 | 192 | 108 | 117 | 181 |
| roberta+tfidf_svm (equal) | 0.6185 | 0.6745 | 0.6453 | 0.6349 | 0.4133 | 0.6304 | 176 | 124 | 97 | 201 |
| distilbert+tfidf_svm (weighted) | 0.5704 | 0.5570 | 0.5637 | 0.6054 | 0.4167 | 0.5702 | 175 | 125 | 132 | 166 |

## Per-category phishing recall on synthetic-OOD-test (individual models)

| category (n) | roberta | distilbert | cnn | bilstm | tfidf_lr | tfidf_svm |
|---|---|---|---|---|---|---|
| account_suspension (12) | 1.00 | 0.83 | 0.25 | 0.25 | 0.67 | 0.58 |
| bec_impersonation (37) | 0.08 | 0.16 | 0.11 | 0.11 | 0.22 | 0.16 |
| cloud_document_share (16) | 0.25 | 0.31 | 0.12 | 0.12 | 0.31 | 0.19 |
| credential_harvest (12) | 0.92 | 0.92 | 0.25 | 0.33 | 0.83 | 0.58 |
| crypto_investment (10) | 1.00 | 1.00 | 0.30 | 0.40 | 1.00 | 0.90 |
| delivery_shipping (13) | 0.92 | 0.77 | 0.08 | 0.15 | 0.54 | 0.38 |
| hr_payroll (16) | 0.50 | 0.19 | 0.19 | 0.12 | 0.44 | 0.31 |
| mfa_fatigue (16) | 0.69 | 0.50 | 0.19 | 0.12 | 0.69 | 0.56 |
| payment_invoice (13) | 0.62 | 0.46 | 0.08 | 0.00 | 0.23 | 0.15 |
| phishing_account_suspension (25) | 0.84 | 0.92 | 0.76 | 0.64 | 1.00 | 0.96 |
| phishing_credential_harvest (25) | 0.80 | 0.68 | 0.68 | 0.60 | 1.00 | 0.72 |
| phishing_delivery_shipping (25) | 1.00 | 0.92 | 0.64 | 0.76 | 1.00 | 0.88 |
| phishing_payment_invoice (25) | 0.84 | 0.80 | 0.56 | 0.60 | 0.80 | 0.64 |
| qr_code_phishing (37) | 0.73 | 0.57 | 0.16 | 0.22 | 0.84 | 0.49 |
| tax_refund_government (16) | 0.75 | 0.81 | 0.38 | 0.50 | 0.94 | 0.81 |

## Interpretation notes

- Single-generator limitation: all 598 synthetic emails come from one generator family, so these numbers measure fit to that generator's style, not detection of real modern phishing.
- Fresh CNN (seed 42, CPU) is precision-heavy / recall-light at 0.5 (in-distribution P 0.9834 / R 0.8986; validation-fitted threshold 0.5072), so equal-weight ensembles containing it inherit a recall drag at 0.5 even where its ROC-AUC is high.
- DistilBERT degenerate-precision caveat does NOT apply here: synthetic P 0.6436 / R 0.6242, no near-1 precision with collapsed recall; it has the best synthetic ROC-AUC (0.7105).
- In-distribution, only roberta+distilbert+tfidf_svm (E-C11) has both ΔF1 and ΔP bootstrap CIs excluding zero vs its strongest constituent; the other ensembles' F1 differences are not distinguishable from zero, though several precision gains are.
- Validation-fitted weights do not transfer to the synthetic set: distilbert+tfidf_svm weighted (0.1/0.9, val-optimal) beats equal-weight in-distribution (F1 0.9876 vs 0.9840) but is worse on synthetic-OOD (F1 0.5637 vs 0.6167), because validation rewards the TF-IDF SVM that collapses synthetically (AUC 0.5887).
- Synthetic collapse is broad: every model drops from F1 0.94-0.98 in-distribution to 0.45-0.65 synthetic; ensembles do not rescue it (best synthetic ensemble F1 0.6556, roberta+distilbert). BEC impersonation recall is near-zero for all models (0.08-0.22).
