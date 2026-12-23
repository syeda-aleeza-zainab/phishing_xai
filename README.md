# Phishing_Email_Detection_XAI

A reproducible refactoring and scientific benchmarking of RoBERTa-based phishing email detection with Explainable AI (LIME, Transformers-Interpret / Captum Integrated Gradients, and LITA hybrid attributions). The detector is now extended, without retraining, to image, QR-code and PDF phishing in `.eml` mail (see the multimodal section below).

---

## Status & Experimental Results

- **Production Status**: Production model fine-tuning (5 epochs $\times$ 14,078 balanced samples), full hyperparameter search (10 trials $\times$ 4,000 samples), and XAI faithfulness benchmarks are configured for Kaggle GPU execution ([`notebooks/kaggle_run.ipynb`](notebooks/kaggle_run.ipynb), GPU T4, Internet ON). The older Colab notebook ([`notebooks/colab_run.ipynb`](notebooks/colab_run.ipynb)) is kept in the repo but is no longer the primary path.
- **Primary metric**: phishing-class **precision** (user decision, 2026-11-19: minimise false positives and the false-positive rate). F1, accuracy and recall are reported alongside precision everywhere, but no model, threshold or fusion is selected on F1 alone. Every threshold is fitted on **validation only, never test**.
- **Debug Isolation**: All local metrics from fast CPU `--debug` runs are strictly isolated to `results/debug/` and are never reported as production findings.
- **Reports**: See [`results/RESULTS.md`](results/RESULTS.md) for live dataset hygiene counts and production results (unexecuted stages are explicitly marked `*NOT RUN YET*`). The dataset behind those counts is locked in [`results/splits.json`](results/splits.json): 17,513 retained emails, split 11,215 train / 2,803 validation / 3,495 test, with train-only WordNet augmentation adding 2,863 rows to reach 14,078.
- **Decisions Log**: For complete architecture decisions, legacy bug analysis, and technical changelogs, see [`decision.md`](decision.md) and [`docs/PROJECT_LOG.md`](docs/PROJECT_LOG.md).
- **Kaggle run results (2026-11-19, all executed on Tesla T4)**: RoBERTa test precision **0.9690** / recall 0.9932 / F1 0.9809 / accuracy 0.9854 (n=3,495, best epoch 3); checkpoint in private dataset `syedaaleezazainab/phishing-xai-checkpoint`. Ladder: TF-IDF+SVC **0.9820** precision / 0.9854 F1 beats RoBERTa on precision and F1 (seed-42 paired bootstrap 95% CI on the SVC minus RoBERTa precision difference [+0.44, +2.17] points, which excludes zero; no paired interval on the three-seed-mean difference exists because RoBERTa was run once); tuned BiLSTM 0.9719 / 0.9571. **DistilBERT (2026-11-20, 3 seeds 42/1/7, tuning best batch 16 / lr 2e-5 / epochs 3): test precision 0.9890 +/- 0.0022 / recall 0.9476 +/- 0.0122 / F1 0.9678 +/- 0.0054 / ROC-AUC 0.9983, the highest precision of any model; checkpoints in private dataset `syedaaleezazainab/phishing-xai-distilbert-checkpoint`.** Multimodal (synthetic 120, test n=96): full weighted fusion **P 1.00 / R 0.9792 / F1 0.9895 / FPR 0.00**; BiLSTM backbone P 1.00 / R 1.00. Corrected code-generated verdict (fixed generator, regenerated 2026-11-20 from the measured numbers, `results/system_complexity_report.md/.json`): "RoBERTa is below the best simple baseline by 1.30 precision points on the text test set (RoBERTa 0.9690 vs SVC 0.9820; seed-42 paired bootstrap 95% CI on the difference [+0.44, +2.17] points, which excludes zero) at 28.6x CPU latency and 31.4x parameters. GPU latency multiple: NOT MEASURED (TF-IDF has no GPU implementation). Its complexity is NOT justified by a precision gain on this dataset." (Note 2026-12-10: the verdict generator was fixed in the Phase 1 closure (2026-12-03, defects D1–D7) and the report regenerated; the quoted verdict is the fixed bootstrap text. The earlier 2026-12-02 note saying the generator was not yet fixed is superseded.) The earlier "significant gain of 5.88 points" wording was a generator bug (a +5.88-point gap with McNemar p = 0.625 was wrongly called significant) and is withdrawn. The same regeneration corrected the TF-IDF+LR comparison's latency multiple from 223.7x to 222.6x (LR CPU latency source changed from the 3-seed aggregate 1.084 ms to the seed-42 refit 1.089 ms); the old 0.11-point LR verdict text is kept in `verdict_vs_tfidf_lr`. The regeneration also fixed a cross-load bug: the published RoBERTa/BiLSTM top-5 explanation agreement (Jaccard 1.0000) was the BiLSTM file compared to itself; the true agreement is Jaccard **0.1004**, Spearman **−0.4974** (n=10). Rerun round the same day added TF-IDF multimodal runs at recall floors 0.80 and 0.85 (identical for learned models; only the rule-based scorer moved), robustness (RoBERTa F1 0.9809 clean / 0.9638 typo-synonym; TF-IDF+SVC the most robust), and latency (RoBERTa GPU 15.50 / CPU 242.50 ms/email median of 200; LITA 30.87 s/email). **The 2026-11-20 DistilBERT regeneration of the same report (3-seed DistilBERT numbers throughout) now recommends DistilBERT (S3, precision 0.9890, recall 0.9476; recall floor 0.85 met) as the deployment model by the ladder rule.** Full numbers in [`results/RESULTS.md`](results/RESULTS.md); all stage outputs in results dataset `syedaaleezazainab/phishing-xai-results` v7, rerun outputs in-repo under `results/rerun_mm/`, `results/robustness_rerun/`, `results/rerun_latency/`.
- **Out-of-distribution test (COMPLETED 2026-11-20 for all five models)**: no verified real-world 2023+ phishing+legit email-body corpus was found among the sources searched (2026-11-19/20 search of Hugging Face, Kaggle, GitHub and Zenodo, 14 candidate datasets, 13 inspected). Primary set PhishNChips v5.2 (HF, 2026-04, 2,000 rows, synthetic stimuli around real verified URLs, NOT real inbox mail): RoBERTa P 0.9333 / R 0.0280 / F1 0.0544 / ROC-AUC 0.7787; BiLSTM P 0.8594 / R 0.0550 / F1 0.1034 / ROC-AUC 0.6801 — both models collapse on recall. H1a (RoBERTa better ranking) SUPPORTED; H1b (operational detection at the 0.85 recall floor) REJECTED for all five models. TF-IDF+LR is the best model on the primary set by precision, recall and F1 (P 0.9788 / R 0.1850 / F1 0.3112), beating both neural models; TF-IDF+SVC P 0.9000 / R 0.0810 / F1 0.1486. **DistilBERT (2026-11-20): P 1.0000 / R 0.0140 / F1 0.0276 / ROC-AUC 0.8222 — the best ranking of the five models on the primary set, and the worst recall.** On the synthetic track RoBERTa is decisively better on LLM-generated phishing (recall 0.9394 vs 0.4787) and BEC (0.3772 vs 0.2102); TF-IDF is essentially tied with RoBERTa on human-authored phishing (LR recall 0.8400 vs 0.8402) and ahead on BEC (SVC recall 0.3882 vs 0.3772). TF-IDF OOD ran as Kaggle Kernel 4 (CPU-only, `phishing-xai-ood-tf-idf-baselines`, COMPLETED 2026-11-20). Full analysis in [`experiments/modern_phishing_ood/reports/final_comparative_report.md`](experiments/modern_phishing_ood/reports/final_comparative_report.md) and the expanded paired statistics in [`experiments/modern_phishing_ood/reports/statistical_comparison_expanded.md`](experiments/modern_phishing_ood/reports/statistical_comparison_expanded.md).
- **Test Suite**: 316 tests collected on Kaggle (see below). The local full-suite count is now recorded from the final logged run on 2026-12-02: **334 passed / 7 failed / 2 skipped (343 collected)**, in 239.49 s (the 321.03 s quoted in earlier versions was a separate unlogged re-run, not the finalization log), command `.venv/bin/python -m pytest tests/ -q`, CPU-only (Python 3.12.3, pytest 9.2.0, torch 2.15.0+cpu); all 7 failures are environment mismatches. Current tree (2026-12-10): 378 tests collected; no saved full-suite log exists for the closure claim of 376 passed / 2 skipped (consistent with the inventory, NOT log-verified); targeted re-run 2026-12-10: 88 passed, 0 failed, CPU-only. The earlier logged baseline of the same suite, before 10 latency regression tests were added, was 326 passed / 7 failed (333 collected), 0 skipped, in 288.21 s — retained only as a historical pre-latency-test baseline. The previously reported 2026-11-20 count (309 passed / 7 failed) is **UNVERIFIED — no saved local log supports it**. Log: `results/finalization_pytest.log`; see `results/REPRODUCIBILITY_BASELINE.md`. Kaggle run 2026-11-20 (kernel `phishing-xai-pytest-ocr-qr-env-check` v3, tesseract-ocr + libzbar0 installed): **315 passed / 1 failed** — all 5 OCR/QR tests pass on Kaggle; the only failure is the Python-version sanity test (Kaggle runs Python 3.13.18, the test asserts 3.10). Run with `.venv/bin/python -m pytest -q`.

## Out-of-distribution evaluation (COMPLETED 2026-11-20)

**Headline: in-distribution scores (~98% F1) do NOT transfer to modern phishing.** On PhishNChips every model has recall ≤ ~0.19 at threshold 0.5; TF-IDF+LR is best operationally but still misses most phishing; DistilBERT ranks best (ROC-AUC 0.8222) but is poorly calibrated OOD and has the worst recall (0.0140); RoBERTa clearly wins only on LLM-generated phishing. **No model is deployment-ready on modern phishing, and the Transformer's extra complexity is not justified by OOD detection at the operating threshold.**

Primary set PhishNChips v5.2 (Hugging Face, 2026-04, n=2,000, synthetic stimuli around real verified URLs — NOT real inbox mail), threshold 0.5. Full 5-model × 6-set table (with precision at recall 0.90), calibration, threshold transfer and paired statistics: `experiments/modern_phishing_ood/reports/ood_table_full.md`, `calibration_report.md`, `threshold_transfer.md`, `paired_stats_vs_tfidf_lr.md`; summary in [`results/RESULTS.md`](results/RESULTS.md) §11.

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | P@R.90 | FPR |
|---|---|---|---|---|---|---|---|
| RoBERTa | 0.9333 | 0.0280 | 0.0544 | 0.7787 | 0.7947 | 0.5636 | 0.0020 |
| BiLSTM | 0.8594 | 0.0550 | 0.1034 | 0.6801 | 0.6768 | 0.5263 | 0.0090 |
| TF-IDF+SVC | 0.9000 | 0.0810 | 0.1486 | 0.6604 | 0.6724 | 0.5441 | 0.0090 |
| TF-IDF+LR | 0.9788 | 0.1850 | 0.3112 | 0.7528 | 0.7771 | 0.5714 | 0.0040 |
| DistilBERT | 1.0000 | 0.0140 | 0.0276 | 0.8222 | 0.8250 | 0.6348 | 0.0000 |

Secondary sets (threshold 0.5): Frontiers LLM (n=5,986) RoBERTa recall 0.9394 vs BiLSTM 0.4787 vs LR 0.8187 vs DistilBERT 0.7669; Frontiers human (n=6,000, 2007–08 corpora, not modern) DistilBERT recall 0.8572 (best) / F1 0.9231, LR recall 0.8400, essentially tied with RoBERTa 0.8402; BEC (n=5,181) SVC recall 0.3882 ahead of RoBERTa 0.3772, DistilBERT 0.1502; BEC-poisoned RoBERTa 0.4303, DistilBERT 0.2344; PhishFuzzer (n=205) LR best (F1 0.6160) but near chance for all, DistilBERT F1 0.5636.

**Calibration:** all models are badly miscalibrated OOD (ECE-10 on PhishNChips 0.30–0.49, vs 0.006–0.032 in-distribution where measured). Low recall at 0.5 is a calibration/threshold failure for RoBERTa (mean P(phishing) on phishing emails 0.033), TF-IDF+LR (0.276) and DistilBERT (0.018 — the most squashed scores and the worst ECE, 0.491, but the best ranking: ROC-AUC 0.8222, P@R.90 0.6348), and a ranking failure as well for BiLSTM (ROC-AUC 0.6801) and TF-IDF+SVC (0.6604). **Threshold transfer** (target-domain recalibration — uses labelled OOD data, NOT pure OOD; threshold picked on a stratified 20% slice at recall floor 0.85, evaluated on the remaining 80%): recall recovers to 0.81–0.85 at precision 0.55–0.71, but at FPR 0.35–0.70 — not a usable operating point; DistilBERT transfers best (holdout P 0.708 / R 0.835 / F1 0.766). **Paired statistics vs TF-IDF+LR** (McNemar on errors, bootstrap 95% CIs, 1,000 resamples, seed 42): LR commits significantly fewer errors than RoBERTa (p=9.6e-28), BiLSTM (p=1.9e-22), SVC (p=8.9e-19) and DistilBERT (p=1.4e-33); DistilBERT is the one exception to the no-gain pattern — its precision difference vs LR is positive (+0.021 [0.005, 0.044], CI excludes 0) and so are its ROC-AUC (+0.070 [0.047, 0.090]) and PR-AUC (+0.048 [0.027, 0.069]) differences — but its precision is 1.0000 on 14 true positives and 0 false positives, a degenerate precision at recall 0.014, not a usable gain. H1a (RoBERTa better ranking) SUPPORTED; H1b (operational detection at the 0.85 recall floor) REJECTED for all five models.

**Latency (verified 2026-11-20 from `results/rerun_latency/latency_explain_time.json` and `results/distilbert/latency/latency_explain_time.json`):** RoBERTa GPU 15.50 / CPU 242.50 ms/email; BiLSTM GPU 8.37 / CPU 19.90; TF-IDF+SVC CPU 8.469, TF-IDF+LR CPU 1.089; DistilBERT GPU 9.07 / CPU 118.62 (median of 200, batch 1, Tesla T4). CPU multiples vs SVC: RoBERTa 28.63x, BiLSTM 2.35x, DistilBERT 14.00x. GPU multiples vs SVC are NOT COMPUTABLE — TF-IDF is CPU-only (sklearn, no GPU implementation). Correction: the final-training driver reported a DistilBERT "CPU median 9.55 ms" — that timed the model without moving it off CUDA, so it measured GPU time again; the true CPU latency is 118.62 ms from the latency kernel, which switches device properly.

**Threats to validity.** (1) The OOD "legit" class is a shared 1,000-email PhishNChips legit sample (legit bodies derived from Tranco top domains, plus cross-domain expansion) used in 5 of the 6 sets — FPR estimates depend on it; only PhishFuzzer has its own legit emails (102), and there FPR is 0.44–0.69. (2) Synthetic/LLM-generated sets may carry generator artifacts. (3) The Frontiers human slice is 2007–08-era corpora, not modern. (4) The multimodal set is synthetic with n=96 test. (5) Single seeds for some models (CNN 1 seed, RoBERTa single test evaluation; BiLSTM, TF-IDF and DistilBERT 3 seeds on text). No verified real-world 2023+ phishing+legit email-body corpus was found among the sources searched — every modern downloadable candidate inspected is synthetic text, synthetic stimuli around real URLs, or phishing-only (see `experiments/modern_phishing_ood/reports/dataset_provenance.md`).

---

## Quickstart

### Environment Setup (Python 3.10)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

### Fast CPU Smoke-Test Pipeline
```powershell
# 1. Download and strictly verify dataset
python scripts/download_data.py

# 2. Preprocess, deduplicate, group near-duplicates, and generate split manifest
python scripts/make_splits.py

# 3. Quick CPU hyperparameter tuning (~2.5 minutes)
python scripts/run_tune.py --debug

# 4. Quick CPU fine-tuning (~14 minutes)
python scripts/run_train.py --debug --params results/tuning/best_params.json

# 5. Local explainability visualizations (LIME, TI, LITA)
python scripts/run_explain.py --debug

# 6. Faithfulness evaluation (Comprehensiveness, Sufficiency, Random Baseline)
python scripts/run_faithfulness.py --debug

# 7. Alpha parameter ablation study on LITA
python scripts/run_ablation.py --debug

# 8. Generate consolidated report
python scripts/make_report.py

# 9. Run full test suite (193 tests)
pytest -v
```

### Full Production Training (Kaggle GPU — the primary path)
Run [`notebooks/kaggle_run.ipynb`](notebooks/kaggle_run.ipynb) top to bottom, cells in order, with these settings:

1. **Accelerator: GPU** — Settings -> Accelerator -> GPU (T4 or P100).
2. **Internet: ON** — Settings -> Internet -> ON (needed for apt-get, pip, and the dataset download in the notebook).
3. **Attach the repo as a dataset** — Add Input -> upload a zip or folder of this repo (it must contain `scripts/run_train.py` and `requirements-kaggle.txt`). It appears read-only under `/kaggle/input/<dataset-name>/`; the notebook copies it to writable `/kaggle/working` and works from there.
4. **(Optional) Attach the data and checkpoint** — if `data/Phishing_Email.csv` is inside the repo dataset the notebook uses it, otherwise attach the CSV as a second dataset or let the notebook download it from the Hugging Face mirror. Attach a dataset containing `best_model.pt` to skip training (the notebook copies it to `/kaggle/working/results/best_model.pt`).
5. **Run the cells in order** — GPU check, install (`requirements-kaggle.txt`, plus `apt-get install -y tesseract-ocr libzbar0` for OCR and QR decoding), data and splits (train 11,215 / validation 2,803 / test 3,495), optional tuning, training with `--resume`, explainability, faithfulness, alpha ablation, the multimodal pipeline, the baseline ladder, and the complexity report. Tuning, the CNN/DistilBERT baselines and the consolidated single-invocation baseline run are optional cells; training can be skipped only if a checkpoint was attached.
6. **Save output** — Save Version with output saved, so `/kaggle/working/results/` persists. To reuse the checkpoint later, either attach that saved run output as an input dataset in the next notebook, or download `results/best_model.pt` and upload it via Datasets -> New Dataset.

The notebook depends on `requirements-kaggle.txt` (unpinned minimums matching Kaggle's preinstalled stack, with no torch line because Kaggle ships a CUDA torch build). The older Colab notebook (`notebooks/colab_run.ipynb`, Google Drive backups) is kept for reference but is not the path this README documents.

### Multimodal extension (image / QR / PDF phishing)
The trained RoBERTa detector and LITA explainer are extended to image-only, QR-code, text-PDF and scanned-PDF phishing emails without retraining and without modifying `src/phishing_xai/model.py` or `src/phishing_xai/faithfulness.py`. The pipeline runs in three stages, extract, then URL risk, then fusion:

- **Extract** ([`src/phishing_xai/extract.py`](src/phishing_xai/extract.py)): parses `.eml` MIME parts, runs `pytesseract` OCR with word-level bounding boxes, extracts PDF text and links via `pdfplumber` with a `PyMuPDF` page-render and OCR fallback for scanned PDFs, decodes QR payloads via `pyzbar`, and now also parses HTML bodies structurally (anchor versus href mismatch, hidden text kept separate from body text, base64 images, forms, `cid:` images), reads headers and the subject as a scored part, and handles `.docx`, nested messages, `.zip` listings and `.svg` attachments under documented safety limits. It returns `body_text`, `parts`, `headers`, `links`, `flags` and `skipped`.
- **URL risk** ([`src/phishing_xai/url_risk.py`](src/phishing_xai/url_risk.py)): a purely static lexical scorer (no fetching, no DNS). It scores each URL 0 to 1 from signals such as dangerous schemes, IP hosts, punycode, suspicious TLDs, shorteners, brand-keyword mismatch, high-entropy tokens and QR-only origin.
- **Fusion** ([`src/phishing_xai/multimodal.py`](src/phishing_xai/multimodal.py)): builds one concatenated context (`[SUBJECT] [BODY] [HIDDEN] [OCR] [PDF] [ATTACHMENT] [QR_URL]`) scored by RoBERTa, scores the worst URL and the structural flags, and fuses them. The default `--fusion weighted` uses weights 0.45 context, 0.20 best part, 0.20 URL, 0.15 flags, and a phishing verdict additionally needs corroboration across channels (at least two channels at 0.5 or more, or one channel plus a flag score of 0.30 or more, or a fused score of 0.75 or more), so a single noisy part cannot flip the verdict on its own. `--fusion max` keeps the old any-part rule as a recall-heavy baseline for comparison. The decision threshold is **0.5 as a placeholder**; it must be tuned on validation only, choosing the value that maximises phishing-class precision subject to a recall floor, and no tuned value is claimed anywhere until that run exists.
- **Evaluation** ([`scripts/make_multimodal_eval_set.py`](scripts/make_multimodal_eval_set.py), [`scripts/run_multimodal_eval.py`](scripts/run_multimodal_eval.py)): a deterministic synthetic eval set of 120 `.eml` files (60 phishing / 60 benign, 24 validation / 96 test) in `data/multimodal_eval/`, evaluated with precision-first ablation tables for text-only, text plus OCR, text plus OCR plus QR plus PDF, and full fusion (weighted and max). See [`docs/MULTIMODAL_NOTE.md`](docs/MULTIMODAL_NOTE.md) for the architecture diagram, the results that come from real runs, and what is still not run.
- **Baselines and complexity** ([`src/phishing_xai/baselines.py`](src/phishing_xai/baselines.py), [`scripts/run_baselines.py`](scripts/run_baselines.py), [`scripts/run_complexity_report.py`](scripts/run_complexity_report.py)): a baseline ladder (dummy, TF-IDF logistic regression and SVM, BiLSTM, 1D-CNN, DistilBERT, RoBERTa eval-only) on the identical splits, ranked by precision first, with McNemar tests, bootstrap precision intervals, robustness and faithfulness, and a code-written verdict on whether the transformer is justified. The full runs executed on Kaggle 2026-11-19; see [`results/RESULTS.md`](results/RESULTS.md).
- **Samples** ([`scripts/make_multimodal_samples.py`](scripts/make_multimodal_samples.py)): deterministically generates 6 synthetic `.eml` samples in `samples/multimodal/` covering image-only phishing, an inline button image, QR phishing, a text PDF invoice, a scanned image-only PDF, and a benign mail with harmless image and PDF.

```powershell
# 1. Generate the 6 multimodal .eml samples
python scripts/make_multimodal_samples.py

# 2. Extract structured JSON from a single .eml file
python -m phishing_xai.extract samples/multimodal/sample1_image_only_phish.eml --no_boxes

# 3. Score all 6 samples with weighted fusion (default) and LITA explanations + overlays
python scripts/run_multimodal_predict.py --explain

# 4. Evaluate LITA faithfulness (top-k=5, with a random baseline) on the 6 samples
python scripts/run_multimodal_faithfulness.py

# 5. Regenerate the 120-email synthetic eval set and evaluate the full pipeline on it
python scripts/make_multimodal_eval_set.py
python scripts/run_multimodal_eval.py --allow_pretrained_fallback --output_dir results/multimodal_eval
```

Step 5 needs the warning in the limitations below: without the trained checkpoint it runs on untrained base `roberta-base` and its numbers are pipeline demonstration only, never detection evidence.

---

## Threat model & limitations

This section states what the system is built to catch, what it cannot see, and what has not been measured yet. The same points are repeated in [`docs/MULTIMODAL_NOTE.md`](docs/MULTIMODAL_NOTE.md) and [`decision.md`](decision.md); this README copy is the visible one.

**What it is built for.** Ordinary phishing mail whose signal lives in text, links, attachments or structure: deceptive wording, mismatched anchor text, suspicious URLs, QR codes hiding a link, fake invoices in PDF, and scanned images carrying the lure as pixels. The detector reads what the mail contains; it never fetches a URL, resolves DNS, or opens an attachment, so a link is judged only by its spelling and shape.

**What it cannot see.** The RoBERTa model is text-only, so it cannot inspect brand logos, page layout, or visual spoofing directly; a pixel-perfect clone of a login page that OCR reads as clean text looks benign to the model unless its words or links betray it. OCR itself fails on adversarial images: heavy compression, skew, CAPTCHA-style noise, decorative fonts and colour-on-colour banners corrupt tokens, and a missed token means the model and the LITA word match never see it. QR decoding has the same exposure, since a damaged or stylised code yields no payload at all.

**What the evaluation does not prove.** The 120-email eval set is synthetic, built from a small set of templates with simulated OCR stressors, and contains no real emails and no real adversary variation, so its numbers measure pipeline behaviour on those templates only. The 6 sample mails are likewise synthetic demonstrations. The full baseline ladder and the complexity verdict HAVE run (Kaggle 2026-11-19, see [`results/RESULTS.md`](results/RESULTS.md) §6), as have production tuning, training and faithfulness; the fusion threshold default of 0.5 is still an untuned placeholder, but the executed runs fitted thresholds on validation only.

**Precision and recall trade-off.** Precision is the priority, so the weighted fusion and its corroboration gate deliberately sacrifice recall to avoid false alarms: a single suspicious part is not enough to call a mail phishing. That choice is right for a detector whose false positives cost trust, but it means some real phishing will be missed, and the size of that miss is unknown until a trained-checkpoint run on labelled data measures it.

**Data age and leakage notes.** The training data is an older Enron-style corpus, so high scores on it do not imply the same performance on modern or AI-written phishing; the out-of-distribution test has now run (2026-11-20, see the OOD bullet above and `experiments/modern_phishing_ood/reports/`) and both neural models collapse on recall on the primary modern set. Near-duplicate grouping uses the MD5 hash of the first 200 alphanumeric characters to keep template variants in one split, but no script in the repo logs a near-duplicate group count, so no group figure is claimed here. The paper-protocol leakage figure of 288/3,727 test emails (7.7%) is **UNVERIFIED in this repo** — no script, JSON, or log in the checkout computes it; see `LEAKAGE_RECONCILIATION.md` for the investigation and what evidence is missing.

**Latency.** Measured on Kaggle (Tesla T4, median of 200 emails, batch size 1, 2026-11-19 rerun): RoBERTa GPU 15.50 ms/email, CPU 242.50 ms/email; tuned BiLSTM GPU 8.37, CPU 19.90 ms/email; TF-IDF+LR CPU 1.09, TF-IDF+SVC CPU 8.47 ms/email. Explanation time per email (same 10 test emails): RoBERTa LITA median 30.87 s/email, BiLSTM LITA-IG median 1.87 s/email. OCR, PDF rendering and per-part scoring add further time over plain-text inference on full multimodal mails; those per-part costs are not separately measured.

**Untrained-fallback labelling.** Any run made with `--allow_pretrained_fallback` scores with untrained base `roberta-base` (about 0.43 to 0.44 phishing probability on every part) and prints a loud UNTRAINED MODEL warning while writing `"untrained_fallback": true` into every output JSON row. Those numbers demonstrate that the pipeline runs; they are not detection results and must always be quoted with that label.

**Test failures (environment, not code).** Local run 2026-11-20 (`.venv`, Python 3.12): the previously reported count of 309 passed / 7 failed is **UNVERIFIED — no saved local log supports it**. The earlier logged baseline run (2026-12-02, pre-latency-test baseline) is **326 passed / 7 failed (333 collected)**; all 7 failures are the same environment failure modes (see the Test Suite bullet above). The failure modes reported for that run were `tests/test_sanity.py::test_environment_sanity` (asserts Python 3.10), `tests/test_explain_and_resumability.py::test_captum_vs_transformers_interpret_tiny_model` (`transformers_interpret` not installed locally), and 5 `tests/test_extract.py` OCR/QR tests (`test_sample1_image_only_ocr_and_boxes`, `test_sample2_text_and_inline_button_ocr`, `test_sample3_qr_code_decode`, `test_sample5_scanned_pdf_ocr_fallback`, `test_draw_lita_boxes_on_sample1_image`) because tesseract-ocr and libzbar are not installed in this VM. **Kaggle run 2026-11-20** (kernel `phishing-xai-pytest-ocr-qr-env-check` v3, Python 3.13.18, tesseract 5.3.4 + libzbar0 installed): **315 passed / 1 failed** — all 5 OCR/QR tests pass there, and `transformers_interpret` imports fine, so the only remaining failure is the sanity test (it asserts Python 3.10 exactly; Kaggle now runs 3.13.18). That is a test/environment expectation mismatch, not a code failure. Full log in `experiments/modern_phishing_ood/logs/kaggle_pytest_report.md`.

**Known open issue (fixed in Section G, verify on Kaggle).** Separate `run_baselines.py` invocations used to rewrite `results/baselines/baseline_results.json` from scratch, so the complexity report only ever saw the most recent run. The runner now merges per-model results keyed by model and seed by default (use `--no_merge` for a clean overwrite); the merge is covered by unit tests, but accumulating a real ladder across several Kaggle invocations has not been exercised yet.

---

## Acknowledgements

- **Original Base Repository**: This project builds upon and scientifically refactors the initial research codebase from [Amazuddin/Phishing_Email_Detection_XAI](https://github.com/Amazuddin/Phishing_Email_Detection_XAI).
- **Dataset**: Kaggle "Phishing Emails" dataset created by `subhajournal` ([Kaggle Dataset Link](https://www.kaggle.com/datasets/subhajournal/phishingemails)), mirrored on Hugging Face at `zefang-liu/phishing-email-dataset`.
