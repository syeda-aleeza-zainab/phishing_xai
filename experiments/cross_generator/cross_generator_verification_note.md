# Cross-generator evaluation verification (23 Dec 2026)

Independent recomputation from cross_generator_per_example_probs.csv (n=1,165; 580 phishing / 585 legitimate) by verify_cross_generator.py, which imports no repo metric code. All 64 rows of cross_generator_metrics.csv (8 runs x frozen + URL-masked + 6 domains) and 960 fields recomputed: 0 mismatches beyond 1e-9 (max diff 1.33e-15). PR-AUC is average precision with tied scores grouped by threshold.

Paired bootstrap: 10,000 resamples over identical examples, seed 42, percentile 95% CIs for augmented minus original dF1/dRecall/dFPR, frozen and URL-masked. McNemar exact two-sided on paired correctness at threshold 0.5. Results in cross_generator_paired_comparisons.csv.

Headline (frozen, threshold 0.5): RoBERTa seed 42 F1 0.5191 to 0.8278 (dF1 +0.3087 [0.2671, 0.3504]), recall 0.3983 to 0.9534, FPR 0.1350 to 0.3470, McNemar p=8.3e-21. DistilBERT dF1 +0.2426/+0.2909/+0.2248 (seeds 42/1/7), mean +0.2528 (SD 0.0342), all CIs exclude zero; dRecall mean +0.3937 (SD 0.1024); dFPR +0.0598/+0.0735/-0.1077, mean +0.0085 (SD 0.1009). URL-masked dF1 remains positive for all four pairs (RoBERTa +0.2497; DistilBERT mean +0.2382, SD 0.0952).

Checkpoints: 8/8 loaded on Kaggle, SHA-256 recorded, deterministic repeat max diff 0.0 on first 32; checkpoint-to-saved-probability correspondence for the December augmentation runs remains pending (eval texts for saved probs not in attached inputs).

Status: Executed and Verified at saved-probability/metric-recomputation level. Supported claim is limited to transfer to this Qwen-generated synthetic evaluation, with FPR trade-off and audit caveats (length gap, URL correlation, stock phrasing, single-reviewer 60-email sample, intended labels). No real-world or deployment claim.
