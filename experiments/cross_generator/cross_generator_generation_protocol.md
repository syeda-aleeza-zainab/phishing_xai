# Cross-Generator Generation Protocol (summary)

Consistent with the protocol drafted with ChatGPT and approved by
Aleeza on 23 December 2026. This file summarises; the notebook
`qwen_feasibility_kaggle.ipynb` implements the pilot stage only.

## Question

Does augmentation with 602 Muse-family LLM-generated emails improve
performance on emails from a genuinely independent generator family
(Qwen2.5-14B-Instruct-AWQ), or was the gain same-generator style
adaptation? PhishNChips gains already suggest some transfer to an
independent-source synthetic benchmark; this experiment tests
cross-generator transfer directly.

## Stages

1. Feasibility pilot (this package): 36 emails, hardware/quality/
   runtime measurement, checkpoint availability. No classifier use.
2. Full generation (only after feasibility report + quota approval):
   1,200 emails, 600 phishing / 600 legitimate, six domains x
   100 per label: account security; finance and invoices; HR and
   recruitment; cloud storage and file sharing; delivery and
   purchasing; business communication/BEC.
3. Review, leakage audit, freeze, hash.
4. Evaluation of the eight existing checkpoints (no retraining).

## Leakage controls

- Generator sees scenario prompts only; never Muse emails, existing
  evaluation texts/labels, PhishNChips messages, predictions or
  explanations. No few-shot examples from any existing dataset.
- Pre-registered scenario plan; frozen generator name, revision,
  prompt template, decoding settings (temperature 0.8, top_p 0.95,
  max_new_tokens 400) and per-example seeds.
- Raw output preserved before cleaning; unique sample IDs; intended
  label is not ground truth: independent review with adjudication,
  exclusions by predeclared rules and reported with reasons. If human
  review is unavailable, labels are marked generator-intended and
  moderator-reviewed, not human-verified.
- Exact, normalized-text, n-gram and semantic near-duplicate checks
  against original train/val/test, synthetic-train 602, held-out
  synthetic-OOD 598 and PhishNChips; manual inspection of
  high-similarity pairs; removals recorded, never silent.
- New set is never used for training, threshold fitting, model or
  prompt selection. Frozen with SHA-256 manifest before inference;
  no revisions after viewing performance except logged corrections.
- Legitimate emails must be genuinely benign, not phishing with
  suspicious elements removed. Vary length, tone, formatting, urgency
  and context; avoid trivial separability via repeated templates or
  artificial markers. Only subject + body go to classifiers.

## Evaluation and claim rules

- Primary: paired augmented-minus-original F1, recall, precision,
  FPR at threshold 0.5, paired bootstrap CIs, paired test; secondary
  ROC-AUC, PR-AUC, Brier, ECE-10, confusion matrices, previously
  fitted validation thresholds (never tuned on the new set).
- DistilBERT: three seed-level differences plus mean/SD. RoBERTa:
  single seed pair only, stated as such.
- Gains persisting across DistilBERT seeds on Qwen emails support
  cross-generator transfer for this generator pair. Gains only on
  same-generator held-out data indicate style adaptation. Recall
  gains bought with large FPR increases are reported as a trade-off.
- Even success does not establish real-world inbox robustness or
  deployment readiness. No claim before the frozen evaluation runs.
