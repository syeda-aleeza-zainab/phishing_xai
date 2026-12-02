# Task 6 — Deployment-conclusion audit (Worker 4, final scientific audit)

Scope: `phishing_xai_ieee/build_report.py` (539 lines; the DOCX/PDF are built
from it) and the regenerated report at
`~/workspace/your_files/Phishing_XAI_IEEE_Report.docx`. No file was modified.
All line numbers are `build_report.py` lines. DOCX cross-check: paragraph text
of the regenerated DOCX was searched with python-docx — "the transformer is
not justified" occurs 4x, "DistilBERT is the recommended" 1x, "No verified
real-world" 2x, "no prior study combines" 1x, "addresses all four" 1x — i.e.
the DOCX carries the same sentences audited below (paragraph text only;
tables not counted).

## 1. The six numbers — verified against the JSONs (not just trusted)

| # | Winner (as the paper must name it) | Number | Verification (file : value) |
|---|---|---|---|
| (a) | Highest in-distribution precision — **DistilBERT** | **0.9890 ± 0.0022** (3-seed mean; seed 42: 0.9868) | `results/distilbert/seed_{42,1,7}/metrics.json` test precisions 0.9868 / 0.9889 / 0.9912; mean 0.98897, sample SD 0.0022. Confirmed in `results/system_complexity_report.json` S3 precision mean 0.988968, std 0.002207; `results/RESULTS.md` §6. |
| (b) | Highest in-distribution recall — **RoBERTa** | **0.9932** (single seed 42) | `results/metrics.json` `final_test_metrics.recall` 0.993192; `results/RESULTS.md` §4. Single evaluation, not a 3-seed mean — unlike (a), (c). |
| (c) | Highest in-distribution F1 — **TF-IDF+SVC** | **0.9854** (3-seed mean; seed 42: 0.9845) | `results/system_complexity_report.json` S0 F1 mean 0.985427, std 0.000794; `results/RESULTS.md` §6. |
| (d) | Lowest inference latency — **TF-IDF+LR** | **1.09 ms/email, CPU** (median 1.089 ms) | `results/robustness_rerun/baseline_results.json` TF-IDF+LR `latency_ms_per_email_median` 1.08929 (seed-42 refit, median of 200, batch 1, CPU); `results/system_complexity_report.json` S1 `latency_cpu_ms` mean 1.08929 (n=1); `results/RESULTS.md` §10/§11.5. Scope: CPU only — TF-IDF has no GPU implementation, so GPU latency was never measured. Paper's "1.09" is the correct rounding of 1.089. |
| (e) | Best primary-OOD F1 — **TF-IDF+LR** | **0.3112** on PhishNChips v5.2 (n=2,000, thr 0.5; P 0.9788, R 0.1850) | `experiments/modern_phishing_ood/results/ood_table_full.json` `table.phishnchips.tfidf_lr.f1` 0.311186; `experiments/modern_phishing_ood/reports/ood_table_full.md`; `results/RESULTS.md` §11. "Primary set" qualifier is essential: on Frontiers LLM RoBERTa is best (F1 0.9686) and on Frontiers human DistilBERT is best (F1 0.9231). |
| (f) | Best primary-OOD ranking — **DistilBERT** | **ROC-AUC 0.8222** (PR-AUC 0.8250, P@R.90 0.6348) | Same OOD JSON: `table.phishnchips.distilbert.roc_auc` 0.82222; `results/RESULTS.md` §11. Ranking only: same row has recall 0.0140 (worst of the five) and precision 1.0000 on 14 TP / 0 FP, which the paper itself calls degenerate. |

No single model wins more than two of (a)–(f). That is the fact the
deployment conclusion must carry, in every section.

## 2. Ladder-rule check — the rule as stated is accurate; the pick is valid but unproven as a *gain*

- Rule (line 349, §IV.B): "the precision-first ladder picks the model with
  the highest precision subject to recall of at least 0.85." Accurate, and
  it matches `results/system_complexity_report.json`
  (`precision_first: true`, `recall_floor: 0.85`,
  `recommended_deployment_model: "distilbert (S3, precision 0.9890, recall
  0.9476; recall floor 0.85 met)"`) and `results/RESULTS.md` §6.
- DistilBERT meets the floor with margin: 3-seed mean recall **0.9476 ±
  0.0122**; per-seed recalls 0.9614 / 0.9425 / 0.9387 — every seed clears
  0.85, and mean − 1 SD (0.9354) still clears it. **Verified: the pick is
  legitimate under the rule.**
- Two qualifications the paper must not drop:
  1. The floor is **non-binding**: every text model clears it (RoBERTa
     0.9932, TF-IDF+SVC 0.9889, TF-IDF+LR 0.9831, CNN 0.9614, BiLSTM
     0.9428, DistilBERT 0.9476). The ladder therefore reduces to
     "highest precision wins", and the pick is a point-estimate ranking,
     not a demonstration that the floor did any work.
  2. The precision lead is **not proven significant**. McNemar
     DistilBERT vs RoBERTa p = 0.0754 (line 388; RESULTS §6); the
     bootstrap 95% CI [0.9799, 0.9930] sits above RoBERTa's 0.9690, but
     the paired test is not significant. There is **no paired
     DistilBERT-vs-TF-IDF+SVC test anywhere in the repo** (no p-value for
     0.9890 vs 0.9820), so the paper must not imply the lead over SVC is
     significant either. Correct phrasing: "highest precision (point
     estimate)".
- The paper's own line 388 says this correctly ("a higher point estimate
  is not a proven gain"). The Abstract and Conclusion do not carry that
  qualification.

## 3. Inventory of deployment-conclusion problems

Severity: **A** = false or self-contradictory as written; **B** =
over-generalised / ambiguous; **C** = unqualified (true but missing the
metric/scope it needs).

### D1 (A) — Abstract, line 273: "the transformer" verdict contradicts the deployment pick in the same sentence

- Original (Abstract, line 273, final two sentences): "DistilBERT is the
  recommended deployment model by the precision-first ladder rule; the
  transformer is not justified by a precision gain on this dataset."
- Problem: DistilBERT **is** a transformer (§II.B: "DistilBERT is a
  compressed version [of BERT]"). The sentence simultaneously recommends a
  transformer and declares "the transformer" unjustified, with no scope.
  A reader cannot tell that the verdict is about RoBERTa vs TF-IDF+SVC on
  precision on this dataset, and that the recommended model is itself a
  transformer that beats RoBERTa on precision (0.9890 vs 0.9690).
- Corrected wording: "DistilBERT — itself a transformer — is the
  recommended deployment model under the precision-first ladder rule
  (highest precision, 0.9890 ± 0.0022, subject to recall ≥ 0.85, which it
  meets at 0.9476). RoBERTa's greater complexity, by contrast, is not
  justified by a precision gain on this dataset: RoBERTa reaches
  precision 0.9690, below TF-IDF+SVC at 0.9820 (McNemar p = 0.2530) and
  below DistilBERT at 0.9890 (p = 0.0754, not significant)."

### D2 (A) — Conclusion, line 492: same contradiction, plus "the transformer does not beat…" stated generally

- Original (Conclusion, line 492): "On a cleaned test set of 3,495 emails
  the transformer does not beat the best simple baseline on precision:
  TF-IDF with a support vector classifier reaches 0.9820 against
  RoBERTa's 0.9690 (McNemar p = 0.2530), and DistilBERT's precision lead
  (0.9890, p = 0.0754) is also not significant under a paired test, while
  RoBERTa keeps the highest recall (0.9932). … DistilBERT is the
  deployment pick under the precision-first rule, at 9.07 ms per email on
  GPU and 15.69 seconds per LITA explanation. The transformer is not
  justified by a precision gain on this dataset."
- Problem: (i) "the transformer does not beat the best simple baseline on
  precision" is false for DistilBERT as a point estimate (0.9890 >
  0.9820); it is true only for RoBERTa. The sentence then cites
  DistilBERT's lead as if it were the same claim, conflating the two
  transformers. (ii) Final sentence repeats D1. (iii) "at 9.07 ms per
  email on GPU" gives only the GPU figure; a CPU-only gateway sees
  118.62 ms — the deployment figure must name the device.
- Corrected wording: "On a cleaned test set of 3,495 emails RoBERTa does
  not beat the best simple baseline on precision: TF-IDF+SVC reaches
  0.9820 against RoBERTa's 0.9690 (McNemar p = 0.2530). DistilBERT, also
  a transformer, has the highest precision as a point estimate (0.9890 ±
  0.0022), ahead of TF-IDF+SVC, but the paired lead over RoBERTa
  (p = 0.0754) is not significant and no paired test against TF-IDF+SVC
  was run, so the lead is not a proven gain. RoBERTa keeps the highest
  recall (0.9932, single seed). … DistilBERT is the deployment pick under
  the precision-first rule (highest precision subject to recall ≥ 0.85),
  at 9.07 ms per email on GPU (118.62 ms on CPU) and 15.69 seconds per
  LITA explanation. RoBERTa's complexity, specifically, is not justified
  by a precision gain on this dataset."

### D3 (B) — §I findings, line 307, finding (2): "the transformer" = RoBERTa, silently

- Original: "(2) On the cleaned test set the transformer does not beat the
  best simple baseline on precision: TF-IDF with a support vector
  classifier reaches 0.9820 against RoBERTa's 0.9690, and the difference
  is not significant under a paired test."
- Problem: same RoBERTa→"the transformer" generalisation; DistilBERT
  (0.9890) is a transformer that does beat SVC on the point estimate.
  Finding (5) in the same paragraph then says "DistilBERT, not RoBERTa,
  is the deployment pick under the precision-first rule" — correct, but
  it does not repair finding (2), because finding (2) never says it
  meant RoBERTa.
- Corrected wording: "(2) On the cleaned test set RoBERTa does not beat
  the best simple baseline on precision: TF-IDF+SVC reaches 0.9820
  against RoBERTa's 0.9690 (McNemar p = 0.2530, not significant).
  DistilBERT, the other transformer in the study, has the highest
  precision as a point estimate (0.9890 ± 0.0022), but that lead is not
  significant under a paired test against RoBERTa (p = 0.0754)."

### D4 (B) — §V complexity paragraph, line 399, and Finding 1, line 400: the verdict paragraph generalises at its last step

- Original (line 399, last two sentences): "No simple system passed all
  three verdict conditions on both sets, so the 'transformer is not
  statistically justified' verdict did not trigger; the verdict is that
  the transformer is not justified by a precision gain, which is a
  narrower and more honest claim."
- Problem: the quoted code-generated verdict itself is correctly scoped
  ("RoBERTa is below the best simple baseline by 1.30 precision points
  … Its complexity is NOT justified by a precision gain on this
  dataset"). The paper's own gloss then drops "RoBERTa" and "on this
  dataset" is the only scope left, and "the transformer" again reads as
  the model family. The sentence is right that the verdict is narrower
  than "not statistically justified" — but it is still one step too
  broad: the verdict is about **RoBERTa vs TF-IDF+SVC on precision**.
  Note also the "Against DistilBERT…" sentence in the same paragraph
  calls DistilBERT "the highest-precision baseline" — DistilBERT is a
  transformer, not a simple baseline; calling it a baseline while the
  verdict calls RoBERTa "the transformer" is the conflation in miniature.
- Corrected wording (replace the last two sentences): "No simple system
  passed all three verdict conditions on both sets, so the 'transformer
  is not statistically justified' verdict did not trigger. The verdict
  that did trigger is narrower and RoBERTa-specific: RoBERTa's
  complexity is not justified by a precision gain on this dataset
  (RoBERTa 0.9690 vs TF-IDF+SVC 0.9820). It is not a verdict on
  transformers in general: DistilBERT, also a transformer, has the
  highest precision in the study (0.9890 ± 0.0022)."
- Original (Finding 1, line 400, last sentence): "RoBERTa's advantage is
  recall (0.9932), and its complexity is not justified by a precision
  gain on this dataset."
- Verdict: this sentence is **correct as written** ("its complexity" =
  RoBERTa's) and should be kept as the model for the other locations.
  The preceding sentence in Finding 1 ("the transformer does not beat
  the best simple baseline on precision…") needs the D3 fix: replace
  "the transformer" with "RoBERTa".

### D5 (A) — §VI.A, line 475: "the simple TF-IDF models beat the transformers on F1 and on precision" is false on precision

- Original: "Text accuracy on an old, separable corpus is cheap: every
  model in this study scores above 0.95 F1, and the simple TF-IDF models
  beat the transformers on F1 and on precision."
- Problem: on F1 the claim holds (TF-IDF+SVC 0.9854 is highest; both
  TF-IDF models beat both transformers: SVC 0.9854 and LR 0.9766 vs
  RoBERTa 0.9809 — **no**: LR 0.9766 is *below* RoBERTa 0.9809, so even
  the F1 half is false as a blanket "TF-IDF models (plural) beat the
  transformers (plural)"). On precision it is flatly false:
  DistilBERT 0.9890 > TF-IDF+SVC 0.9820 > TF-IDF+LR 0.9701; only
  RoBERTa (0.9690) is below both TF-IDF models. The very next sentence
  contradicts it ("DistilBERT wins precision…").
- Corrected wording: "Text accuracy on an old, separable corpus is cheap:
  every model in this study scores above 0.95 F1. On F1, TF-IDF+SVC is
  best (0.9854) and RoBERTa is second (0.9809), ahead of TF-IDF+LR
  (0.9766); on precision, DistilBERT is best (0.9890 ± 0.0022), ahead of
  TF-IDF+SVC (0.9820), and RoBERTa is lowest (0.9690). No family wins
  on both measures."

### D6 (A) — §V.B, line 388, and §VI.D, line 481: "DistilBERT has the lowest recall of the five" is false

- Original (line 388): "DistilBERT has the highest precision at 0.9890
  ± 0.0022 and the lowest false-positive rate at 0.0064, but the lowest
  recall of the five at 0.9476 ± 0.0122." Repeated at line 481: "the
  lowest recall of the five (0.9476)".
- Problem: tuned BiLSTM recall is **0.9428 ± 0.0164** (RESULTS §6;
  system_complexity S2), lower than DistilBERT's 0.9476. (If "the five"
  is meant to exclude BiLSTM it is undefined; the text test set has six
  models including the CNN at 0.9614.) "Lowest false-positive rate"
  (0.0064) is correct. The error matters for deployment: it overstates
  DistilBERT's recall weakness and understates BiLSTM's.
- Corrected wording (both places): "DistilBERT has the highest precision
  at 0.9890 ± 0.0022 and the lowest false-positive rate at 0.0064, but
  the second-lowest recall at 0.9476 ± 0.0122 (only BiLSTM is lower, at
  0.9428; RoBERTa is highest at 0.9932)."

### D7 (C) — Deployment pick stated without its metric/rule: Finding 4 (line 470) and §VI.D (line 481)

- Original (line 470): "The deployment pick is DistilBERT; the
  generalised picture says the choice depends on which metric the
  deployment can least afford to lose." Original (line 481): "The ladder
  rule picks DistilBERT, and that pick survives the generalised picture:
  it has the highest precision (0.9890)…"
- Problem: line 470 states the pick bare, with no rule and no metric; a
  reader who has just read that DistilBERT has the worst primary-OOD
  recall (0.0140), the worst OOD calibration (ECE 0.491) and the least
  faithful explanations (0.0498) cannot tell *why* it is the pick.
  Line 481 is better (names the ladder rule and lists strengths) but
  still never spells out the rule in that paragraph, and its list omits
  the counter-fact that the precision lead is not significant.
- Corrected wording (line 470): "The deployment pick under the
  precision-first ladder rule — highest precision subject to recall ≥
  0.85 — is DistilBERT (precision 0.9890 ± 0.0022, recall 0.9476); the
  generalised picture says the choice depends on which metric the
  deployment can least afford to lose." (Line 481: add after "The ladder
  rule picks DistilBERT": "(highest precision, 0.9890, subject to recall
  ≥ 0.85; the precision lead over RoBERTa is not significant, p =
  0.0754)".)

### D8 (B/C) — Hypothesis H3 and RQ1, lines 347–349: "the transformer" is undefined

- Original (line 347): "H3: the transformer beats the best simple
  baseline on precision." RQ1 (same paragraph): "does the transformer
  beat the best simple baseline?"
- Problem: the study has two transformers with opposite answers on the
  point estimate (RoBERTa 0.9690 < SVC 0.9820; DistilBERT 0.9890 >
  SVC 0.9820). As written H3 is untestable; as executed it was tested
  as RoBERTa-vs-SVC, and the "H3 not supported" verdict (lines 388,
  400) is a RoBERTa verdict. Same ambiguity in the ladder definition
  (line 349): "the complexity verdict compares the transformer against
  the best simple baseline" — the generator compares RoBERTa (and
  separately BiLSTM) against TF-IDF+SVC.
- Corrected wording: "H3: RoBERTa beats the best simple baseline
  (TF-IDF+SVC) on precision." / "RQ1 … and does RoBERTa beat the best
  simple baseline on precision?" / (line 349) "the complexity verdict
  compares RoBERTa against the best simple baseline (TF-IDF+SVC) on
  precision, latency and parameter count."

### D9 (C) — §VI.E, line 483: "a complexity verdict that shows the transformer is not justified by a precision gain"

- Original: "a baseline ladder with paired tests and a complexity verdict
  that shows the transformer is not justified by a precision gain".
- Corrected wording: "a baseline ladder with paired tests and a
  complexity verdict that shows RoBERTa's complexity is not justified by
  a precision gain on this dataset (RoBERTa 0.9690 vs TF-IDF+SVC 0.9820),
  while DistilBERT, also a transformer, has the highest precision
  (0.9890 ± 0.0022)."

### D10 (C) — §V.E, line 459: the six-way summary is the one place that gets it right — keep it, and add the two missing qualifiers

- Original (line 459): "The deployment pick by the ladder rule (highest
  precision subject to recall of at least 0.85) is DistilBERT. The
  generalised picture, across all metrics rather than precision alone,
  is that no single model wins everywhere: DistilBERT has the highest
  precision and the lowest false-positive rate, TF-IDF+SVC has the
  highest F1, accuracy and ROC-AUC, RoBERTa has the highest recall,
  TF-IDF+LR has the lowest latency with near-top accuracy, DistilBERT
  loses the least under perturbation and transfers best after
  recalibration, and RoBERTa is the most faithful on explanations."
- Verdict: **correct in substance and the model for the rest of the
  paper.** Two additions needed: (i) "TF-IDF+LR has the lowest latency"
  must say "**lowest CPU latency (1.09 ms/email)**", since TF-IDF GPU
  latency was never measured; (ii) append the OOD half of the picture,
  which this paragraph omits: "on the primary OOD set TF-IDF+LR has the
  best F1 (0.3112) and DistilBERT the best ranking (ROC-AUC 0.8222)
  with the worst recall (0.0140); no model meets the recall floor of
  0.85 on modern phishing." Without (ii), a reader can leave §V.E
  thinking the deployment pick survives OOD; it does not — §VI.D says
  so, §V.E does not.
- Note on "TF-IDF+SVC has the highest F1, accuracy and ROC-AUC": verified
  (F1 0.9854, accuracy 0.9889, ROC-AUC 0.9992; RESULTS §6). Keep.

### D11 (C, minor) — §VI.D, line 481: deployment strengths list omits the CPU latency cost of the pick

- Original lists the pick "at 9.07 ms per email on GPU" only. DistilBERT
  CPU latency is 118.62 ms/email (vs TF-IDF+LR 1.09 ms, TF-IDF+SVC 8.47
  ms) — a 109× CPU gap against the cheapest model, and the relevant
  figure for a CPU-only gateway. Corrected: "at 9.07 ms per email on GPU
  (118.62 ms on CPU)".

## 4. The six-way distinction, as a single canonical paragraph (use in Abstract, §V.E, §VI.D and Conclusion)

> No single model wins everywhere. On the held-out test set (n = 3,495)
> DistilBERT has the highest precision (0.9890 ± 0.0022, 3-seed mean),
> RoBERTa the highest recall (0.9932, single seed), TF-IDF+SVC the
> highest F1 (0.9854, 3-seed mean), and TF-IDF+LR the lowest CPU
> inference latency (1.09 ms/email, median of 200). On the primary
> out-of-distribution set (PhishNChips v5.2, n = 2,000) TF-IDF+LR has the
> best F1 (0.3112) and DistilBERT the best ranking (ROC-AUC 0.8222) with
> the worst recall (0.0140); no model meets the recall floor of 0.85
> there. Under the precision-first ladder rule — highest precision
> subject to recall ≥ 0.85, which DistilBERT meets at 0.9476 — the
> deployment pick is DistilBERT, but its precision lead is a point
> estimate, not a proven gain (paired McNemar vs RoBERTa p = 0.0754; no
> paired test vs TF-IDF+SVC was run). The complexity verdict is
> RoBERTa-specific: RoBERTa's complexity is not justified by a precision
> gain on this dataset (0.9690 vs TF-IDF+SVC 0.9820, p = 0.2530). It is
> not a verdict on transformers in general — DistilBERT, also a
> transformer, is the highest-precision model in the study.

## 5. What was checked and what was not

- Checked: all six numbers recomputed/traced to their JSON sources (table
  in §1); ladder rule and floor against per-seed DistilBERT recalls and
  `system_complexity_report.json`; every "deployment / justified /
  recommended / transformer is not" occurrence in `build_report.py`
  (lines 273, 304, 307, 347, 349, 388, 399, 400, 459, 470, 475, 477,
  481, 483, 492) and the regenerated DOCX paragraph text.
- Not checked (other workers' tasks): the replication numbers, the
  faithfulness numbers beyond the deployment-pick interaction, and the
  OOD secondary-set winners beyond the two cited in §1(e).
- One further factual error found in passing (deployment-adjacent, in the
  same sentences): see D6. No other deployment number was found to be
  wrong; the errors are all scope, generalisation and omission, not
  arithmetic — except D6, which is arithmetic (0.9428 < 0.9476).
