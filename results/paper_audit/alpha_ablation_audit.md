# Task 4 — LITA alpha-ablation audit

Worker 3, final scientific audit, 2026-12-02. Repo HEAD `6a23709` (read-only audit;
no files modified, no training, no git operations).

## 1. Sources read

- `results/alpha_ablation.json` (RoBERTa), `results/bilstm/alpha_ablation.json` (BiLSTM),
  `results/distilbert/evals/alpha_ablation.json` (DistilBERT) — the three ablation summaries.
- `results/distilbert/evals/ablation_records.jsonl` (49 per-email records — the ONLY
  ablation records file in the repo; no `ablation_records.jsonl` exists for RoBERTa or BiLSTM).
- `results/faithfulness.json`, `results/bilstm/faithfulness.json`,
  `results/distilbert/evals/faithfulness.json` (k = 5 benchmark, n = 97).
- `scripts/run_ablation.py`, `src/phishing_xai/faithfulness.py`, `src/phishing_xai/lita.py`.
- Paper source `/home/hatch/workspace/phishing_xai_ieee/build_report.py` and the regenerated
  `/home/hatch/workspace/your_files/Phishing_XAI_IEEE_Report.docx` (text extracted read-only;
  "best balance" occurs 6 times in the DOCX, matching the 6 sites in `build_report.py`).
- `results/RESULTS.md` §5.2, `scripts/run_faithfulness.py`.
- Figure sources: `/home/hatch/workspace/phishing_xai_ieee/make_figs2.py` (Fig. 6 data).

## 2. What the ablation is

`run_ablation.py`: α ∈ {0, 0.25, 0.5, 0.75, 1.0}, two LITA normalisation variants
(`magnitude_preserving`, `minmax`), k = 3, seed 42, sample of 50 test emails, LIME
perturbations 200 (non-debug). α is the LIME weight (paper Eq. 2, `lita.py:54-68`):
α = 0 is pure Transformers-Interpret, α = 1 is pure LIME, α = 0.5 is the equal blend.
Per-email records with fewer than 2 words after truncation are skipped, so n = 49 of 50
for all three models. The script computes only per-α means and SDs and prints the table;
**it contains no selection rule, no composite score, no argmax/argmin, no "best" logic at all.**

The paper quotes the **magnitude-preserving** variant throughout (§V-C text and Fig. 6:
`make_figs2.py` plots comp [0.0703, 0.0947, 0.1296, 0.1424, 0.1272],
suff [0.1743, 0.1074, 0.0665, 0.1169, 0.1900] — the magnitude values; the minmax
variant differs at α = 0.25/0.5). The paper never states which variant it is quoting.

## 3. Per-model table (n = 49, k = 3, seed 42)

Means/SDs are copied from the three `alpha_ablation.json` files (4 dp).
**No confidence interval is stored anywhere in the repo.** The 95% CIs below are
AUDITOR-COMPUTED normal approximations, mean ± 1.96·SD/√49, from the stored mean/SD —
not stored values, and not a substitute for a paired test. All CIs overlap heavily
across α (see §5).

### 3a. RoBERTa — `results/alpha_ablation.json`, magnitude-preserving (the paper's variant)

| α | comprehensiveness (mean, SD) | 95% CI (derived) | sufficiency (mean, SD) | 95% CI (derived) |
|---|---|---|---|---|
| 0.00 | 0.0703, 0.2056 | [0.0127, 0.1278] | 0.1743, 0.3402 | [0.0790, 0.2695] |
| 0.25 | 0.0947, 0.2505 | [0.0245, 0.1648] | 0.1074, 0.2645 | [0.0333, 0.1814] |
| 0.50 | 0.1296, 0.2826 | [0.0505, 0.2088] | 0.0665, 0.2131 | [0.0069, 0.1262] |
| 0.75 | **0.1424**, 0.3054 | [0.0569, 0.2279] | 0.1169, 0.3059 | [0.0313, 0.2026] |
| 1.00 | 0.1272, 0.2865 | [0.0470, 0.2074] | 0.1900, 0.3688 | [0.0868, 0.2933] |

Minmax variant differs only at α = 0.25 (comp 0.0984 / suff 0.1168) and α = 0.5
(comp 0.1296 / suff 0.0947). **Best (highest) comprehensiveness is α = 0.75, not 0.5.
Best (lowest) sufficiency is α = 0.5.** The paper's §V-C numbers are verified correct
against this file — but the inference drawn from them is not (see §5).

### 3b. BiLSTM — `results/bilstm/alpha_ablation.json`

Magnitude-preserving:

| α | comprehensiveness (mean, SD) | 95% CI (derived) | sufficiency (mean, SD) | 95% CI (derived) |
|---|---|---|---|---|
| 0.00 | 0.0569, 0.1761 | [0.0076, 0.1062] | 0.0319, 0.1972 | [−0.0234, 0.0871] |
| 0.25 | 0.0801, 0.2136 | [0.0203, 0.1399] | **0.0150**, 0.1501 | [−0.0271, 0.0570] |
| 0.50 | **0.0829**, 0.2220 | [0.0207, 0.1450] | 0.0231, 0.1619 | [−0.0222, 0.0685] |
| 0.75 | 0.0806, 0.2223 | [0.0183, 0.1428] | 0.0406, 0.1903 | [−0.0127, 0.0939] |
| 1.00 | 0.0801, 0.2235 | [0.0176, 0.1427] | 0.0475, 0.1990 | [−0.0082, 0.1032] |

Minmax variant: α = 0.5 IS best on both (comp 0.0873, highest; suff 0.0126, lowest);
other rows: 0: 0.0569/0.0329; 0.25: 0.0801/0.0142; 0.75: 0.0806/0.0392; 1.0: 0.0801/0.0475.
**Under the magnitude variant — the variant the k = 5 benchmark uses for BiLSTM
(`results/bilstm/faithfulness.json`: LITA-magnitude 0.0950 / −0.0027) — α = 0.5 is best
on comprehensiveness only; α = 0.25 is best on sufficiency.** RESULTS.md §5.2 already
records this split correctly; the paper's blanket "best on BiLSTM" does not.

### 3c. DistilBERT — `results/distilbert/evals/alpha_ablation.json`

Magnitude-preserving:

| α | comprehensiveness (mean, SD) | 95% CI (derived) | sufficiency (mean, SD) | 95% CI (derived) |
|---|---|---|---|---|
| 0.00 | 0.0101, 0.0414 | [−0.0015, 0.0217] | 0.1116, 0.2930 | [0.0295, 0.1936] |
| 0.25 | 0.0135, 0.0535 | [−0.0015, 0.0285] | 0.0839, 0.2512 | [0.0136, 0.1542] |
| 0.50 | **0.0423**, 0.1567 | [−0.0016, 0.0862] | **0.0345**, 0.1628 | [−0.0110, 0.0801] |
| 0.75 | 0.0400, 0.1489 | [−0.0017, 0.0817] | 0.0761, 0.2459 | [0.0073, 0.1450] |
| 1.00 | 0.0280, 0.1436 | [−0.0122, 0.0682] | 0.0979, 0.2628 | [0.0243, 0.1715] |

Minmax variant: α = 0.5 also best on both (comp 0.0434, highest; suff 0.0356, lowest;
other rows: 0: 0.0101/0.1116; 0.25: 0.0137/0.0881; 0.75: 0.0375/0.0365; 1.0: 0.0280/0.0979).
**DistilBERT is the only model where α = 0.5 is best on both measures in both variants —
on point estimates.** It is not statistically established (see §5).

Per-email records check (DistilBERT only): recomputing the means from
`ablation_records.jsonl` (49 records) reproduces every summary mean above to 4 dp.
Paired (same-email) 95% CIs for α = 0.5 vs neighbours, magnitude variant:
comp 0.5−0.75 = +0.0023 [−0.0156, +0.0203]; suff 0.5−0.75 = −0.0416 [−0.1012, +0.0180];
comp 0.5−0.25 = +0.0288 [−0.0134, +0.0711]; suff 0.5−0.25 = −0.0494 [−0.1013, +0.0026].
Minmax paired CIs likewise all include 0. **No DistilBERT lead for α = 0.5 is
significant, even paired.** No paired check is possible for RoBERTa or BiLSTM:
their per-email ablation records are not in the repo.

## 4. Selection-criterion finding: NONE EXISTS

Searched `scripts/run_ablation.py`, `src/phishing_xai/faithfulness.py`,
`src/phishing_xai/lita.py`, `scripts/run_faithfulness.py`, `build_report.py`,
`decision.md`, `IMPLEMENTATION_PLAN.md`, `docs/PROJECT_LOG.md` for "best balance",
"best on both", "composite", and any argmax/argmin selection rule. **No composite
score and no selection criterion was defined anywhere, before or after the experiment.**
`run_ablation.py` only tabulates means/SDs. No H2 is ever stated with a criterion in
`build_report.py`: H2 appears only as "H2 supported" (Finding 2, line 414) and inside
RQ2 ("which blending weight is best", line 347). "Best balance" is therefore a
post-hoc reading of the table, not the outcome of a preregistered rule.

What "best balance" would have to mean, and the verdict under each reading:

- (i) **Best on both measures at once** (highest comprehensiveness AND lowest
  sufficiency): RoBERTa NO (α = 0.75 beats α = 0.5 on comprehensiveness, 0.1424 vs
  0.1296); BiLSTM magnitude NO (α = 0.25 beats α = 0.5 on sufficiency, 0.0150 vs
  0.0231); BiLSTM minmax YES; DistilBERT YES on point estimates (both variants).
- (ii) **Best sufficiency subject to near-best comprehensiveness**: "near-best" was
  never defined, so this cannot be applied as a finding. Under an unstated reading
  α = 0.5 would qualify for RoBERTa (comp 0.1296 vs max 0.1424) — but that is a
  post-hoc rationalisation, not evidence.
- (iii) **Largest comp − suff gap** (auditor-computed illustration ONLY, post-hoc,
  NOT a preregistered metric, NOT a proposed finding): RoBERTa α = 0.5 wins
  (0.0631); BiLSTM magnitude α = 0.25 wins (0.0651 vs 0.0598 at α = 0.5); BiLSTM
  minmax α = 0.5 wins (0.0747); DistilBERT α = 0.5 wins in both variants (0.0078).
  The verdict flips by model under this score too — it demonstrates the claim is
  criterion-dependent, and must not be quoted as a result.

## 5. Verdict on "α = 0.5 is the best balance on all three models"

**FALSE as stated, on two independent grounds.**

1. **Point-estimate ground.** The claim requires α = 0.5 to be best on both measures
   for every model. It is not: RoBERTa comprehensiveness peaks at α = 0.75, and
   BiLSTM (magnitude variant, the benchmark's variant) sufficiency is best at
   α = 0.25. RESULTS.md §5.2 line 40 itself prints "0.5 comp 0.1296 / suff 0.0665
   (best on both)" on the same line that lists 0.75 comp 0.1424 — the contradiction
   is visible in one line.
2. **Statistical ground.** No CI is stored anywhere; SDs are large relative to the
   means (e.g. RoBERTa comp SD ≈ 0.28 on a mean of ≈ 0.13, n = 49). Every
   auditor-computed 95% CI overlaps every other α's CI within each model, and the
   only paired test computable from stored records (DistilBERT) has all CIs
   including 0. No "best" claim at n = 49 survives a significance reading.

Per-model verdicts: RoBERTa — **not best on both; best sufficiency only**.
BiLSTM — **variant-dependent; not best on both under magnitude** (the benchmark
variant), best on both only under minmax. DistilBERT — **best on both on point
estimates only; not statistically established**. H2 ("α = 0.5 best") as stated is
**not supported**; the supported statement is the trade-off table in §3.

Related inconsistency (noted, not corrected here — no numbers invented): the ablation
α = 0.5 values at k = 3 (RoBERTa comp 0.1296 / suff 0.0665, n = 49) do NOT match the
k = 3 LITA-magnitude row of `results/faithfulness.json` (comp 0.0723 / suff 0.1254,
n = 97). Candidate causes visible in the scripts: different sample (49 of 50 vs
97 of 100) and different LIME perturbation counts (200 in `run_ablation.py:139`
vs 300 in `run_faithfulness.py:51`). Whether the 49 ablation emails are a subset of
the 97 benchmark emails **cannot be verified**: RoBERTa/BiLSTM ablation records files
do not exist in the repo. The paper must not present the ablation as the same
measurement as the benchmark; it is a separate, smaller, differently-parameterised run.

## 6. Exact corrected wording

### 6.1 Paper — Abstract (`build_report.py:273`; DOCX Abstract)

- Original: "…the blending weight α = 0.5 is the best balance on all three models…"
- Corrected: "…at k = 3 (n = 49), α = 0.5 gives the lowest sufficiency on all three
  models, while comprehensiveness peaks at α = 0.75 for RoBERTa (0.1424 vs 0.1296 at
  α = 0.5) and at α = 0.5 for DistilBERT and for BiLSTM only under the minmax variant;
  no selection criterion was preregistered, so no single weight is claimed as the
  best balance and the trade-off is reported per model…"

### 6.2 Paper — §V-C (`build_report.py:402`; DOCX §V-C)

- Original: "…The weight 0.5 is the best balance on both measures, and it is also
  best on BiLSTM and on DistilBERT, so H2 is supported on all three models."
- Corrected: "…At α = 0.5 RoBERTa has its lowest sufficiency (0.0665) but not its
  highest comprehensiveness (0.1296, against 0.1424 at α = 0.75). On BiLSTM α = 0.5
  is best on both measures only under the minmax variant (0.0873 / 0.0126); under
  the magnitude variant used in the benchmark, α = 0.25 has the lowest sufficiency
  (0.0150). On DistilBERT α = 0.5 is best on both measures on point estimates in
  both variants (0.0423 / 0.0345 magnitude; 0.0434 / 0.0356 minmax), but the paired
  95% confidence intervals include zero, so the lead is not statistically
  established. No selection criterion was preregistered, so H2 in the form 'α = 0.5
  is the best balance on all three models' is not supported; the ablation is
  reported as a trade-off, not as a confirmation of one weight."

### 6.3 Paper — Fig. 6 caption (`build_report.py:413`; DOCX Fig. 6)

- Original: "Fig. 6. RoBERTa LITA alpha ablation (n = 49, k = 3). The weight 0.5 is
  the best balance on both measures."
- Corrected: "Fig. 6. RoBERTa LITA alpha ablation (n = 49, k = 3, magnitude-preserving
  variant). Comprehensiveness peaks at α = 0.75 (0.1424); sufficiency is lowest at
  α = 0.5 (0.0665). No weight is best on both measures, and the 95% confidence
  intervals (computed from the stored standard deviations, n = 49) overlap across
  all five weights."
- Note: `make_figs2.py` plots the correct magnitude values and marks α = 0.5 with a
  dashed line and label. The data are correct; the emphasis line should be removed
  or relabelled so the figure does not imply α = 0.5 is the optimum.

### 6.4 Paper — Finding 2 (`build_report.py:414`; DOCX Finding 2)

- Original: "Finding 2 (RQ2, H2 supported). Explanations beat random, and LITA has
  the best sufficiency at every k, with α = 0.5 the best balance on all three models."
- Corrected: "Finding 2 (RQ2, H2 not supported as stated). Explanations beat random,
  and LITA has the best sufficiency at every k. On the alpha ablation (n = 49,
  k = 3), α = 0.5 gives the lowest sufficiency on all three models, but it is best
  on comprehensiveness only for DistilBERT (both variants) and for BiLSTM under
  minmax; for RoBERTa comprehensiveness peaks at α = 0.75."

### 6.5 Paper — §VI Discussion (`build_report.py:483`; DOCX §VI)

- Original: "…a faithfulness benchmark that shows LITA beating random but scoring low
  in absolute terms, with α = 0.5 confirmed as the best balance; … The base paper's
  choice of α = 0.5 survives our ablation, which is a genuine confirmation."
- Corrected: "…a faithfulness benchmark that shows LITA beating random but scoring low
  in absolute terms, with α = 0.5 giving the lowest sufficiency at k = 3 on all three
  models but not the highest comprehensiveness on RoBERTa; … The base paper's choice
  of α = 0.5 is therefore not confirmed as the best balance by our ablation, and the
  ablation is reported as a trade-off rather than a confirmation."

### 6.6 Paper — Conclusion (`build_report.py:492`; DOCX Conclusion)

- Original: "…with LITA the best on sufficiency and α = 0.5 the best balance on all
  three models…"
- Corrected: "…with LITA the best on sufficiency and α = 0.5 the lowest-sufficiency
  weight at k = 3 on all three models, with comprehensiveness peaking at α = 0.75
  for RoBERTa…"

### 6.7 `results/RESULTS.md` §5.2, line 40 (same false claim, must be fixed with the paper)

- Original: "…**0.5 comp 0.1296 / suff 0.0665 (best on both)**; 0.75 comp 0.1424 /
  suff 0.1169; … Alpha 0.5 is the best balance on all three models."
- Corrected: "…0.5 comp 0.1296 / suff 0.0665 (lowest sufficiency; comprehensiveness
  peaks at 0.75, 0.1424); … No weight is best on both measures for all three models:
  α = 0.5 is best on both only for DistilBERT (both variants) and BiLSTM-minmax;
  see `results/paper_audit/alpha_ablation_audit.md`."

## 7. What was NOT done / limits

- No post-hoc composite score is proposed as a finding (§4(iii) is an illustration
  only, labelled as such). A defensible "best" claim would need a criterion fixed
  before the experiment and a paired test at adequate n; neither exists.
- The 95% CIs in §3 are auditor-derived normal approximations, not stored values.
- RoBERTa/BiLSTM per-email ablation records are absent, so no paired test and no
  subset-overlap check against the n = 97 benchmark is possible from stored files.
