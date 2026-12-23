#!/usr/bin/env python3
"""Independent verification of the Kaggle transformer augmentation run.

Given a directory containing ``results.json`` and ``probs/`` exactly as
produced by ``train_transformers_augmentation.py`` on Kaggle, this script
independently (no repo metric code is imported):

  1. Hashes every artifact (SHA-256 + size) -> artifact_hashes.csv
  2. Builds run_registry.csv for the 8 expected runs.
  3. Validates every probability array (shape vs labels, range [0, 1],
     NaN/Inf). ASSUMPTION, stated explicitly: each saved array holds
     P(phishing), i.e. the probability of the positive class label 1,
     one value per example, in the same order as the matching
     ``y_true_<ds>.npy`` label array. This matches the training script,
     which saves ``evaluate_dataloader`` probabilities alongside labels
     built from the same ordered lists.
  4. Recomputes, for every run x {test, synthetic_ood_test, phishnchips}
     at threshold 0.5 AND at the run's validation-fitted threshold from
     results.json: accuracy, precision, recall, F1, TP/TN/FP/FN, FPR,
     specificity, balanced accuracy, MCC, ROC-AUC, PR-AUC (average
     precision), binary ECE-10, Brier score -> recomputed_metrics.csv
     (full precision). Prediction rule: prob >= threshold (same rule as
     repo ``compute_metrics_full``). ECE-10 convention: 10 equal-width
     bins [0,0.1) ... [0.9,1.0]; per bin, |fraction positive - mean
     prob|, weighted by bin share.
  5. Compares recomputed values against results.json
     (keys: accuracy, precision, recall, f1, roc_auc, pr_auc,
     confusion_matrix [[tn,fp],[fn,tp]], false_positive_rate, n) and
     flags any mismatch beyond 1e-9 -> mismatches.csv.
  6. Pairwise-compares all probability arrays (identical SHA-256,
     max abs diff, Pearson correlation, identical classifications at
     0.5) -> prediction_similarity_report.md.
  7. Paired original-vs-augmented comparisons per matched pair
     (RoBERTa s42; DistilBERT s42/s1/s7) per dataset: delta
     F1/recall/precision/FPR/PR-AUC/ROC-AUC/MCC/Brier at 0.5, paired
     bootstrap 95% CI (10,000 resamples, seed 42) for delta
     F1/recall/precision/FPR, exact McNemar test at 0.5; DistilBERT
     seed-level deltas plus mean/SD -> paired_comparison_results.csv.

It fails loudly (exit code 2, itemised list) if required files are
missing. It never modifies the input directory.

Usage:
    python verify_kaggle_results.py --input-dir <dir with results.json+probs/>
                                    [--output-dir <dir>]
    python verify_kaggle_results.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

RUNS = [
    ("roberta", "original", 42),
    ("roberta", "augmented", 42),
    ("distilbert", "original", 42),
    ("distilbert", "augmented", 42),
    ("distilbert", "original", 1),
    ("distilbert", "augmented", 1),
    ("distilbert", "original", 7),
    ("distilbert", "augmented", 7),
]
DATASETS = ["test", "synthetic_ood_test", "phishnchips"]
EXPECTED_N = {"test": 3495, "synthetic_ood_test": 598, "phishnchips": 2000, "val": 2803}
PAIRS = [("roberta", 42), ("distilbert", 42), ("distilbert", 1), ("distilbert", 7)]
MISMATCH_TOL = 1e-9
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 42


# ---------------------------------------------------------------- metrics
def confusion(y: np.ndarray, prob: np.ndarray, threshold: float):
    pred = (prob >= threshold).astype(int)
    tp = int(np.sum((y == 1) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    return tp, tn, fp, fn


def metrics_from_cm(tp, tn, fp, fn):
    n = tp + tn + fp + fn
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom > 0 else 0.0
    return {
        "n": n,
        "accuracy": (tp + tn) / n if n else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "fpr": fpr,
        "specificity": specificity,
        "balanced_accuracy": (recall + specificity) / 2.0,
        "mcc": mcc,
    }


def roc_auc(y: np.ndarray, prob: np.ndarray) -> float:
    """Mann-Whitney AUC with tie-averaged ranks."""
    pos, neg = prob[y == 1], prob[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(prob, kind="mergesort")
    ranks = np.empty(len(prob), dtype=float)
    sorted_prob = prob[order]
    i = 0
    while i < len(prob):
        j = i
        while j + 1 < len(prob) and sorted_prob[j + 1] == sorted_prob[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0  # 1-based average rank
        i = j + 1
    rank_pos = ranks[y == 1].sum()
    return float((rank_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def average_precision(y: np.ndarray, prob: np.ndarray) -> float:
    """sklearn-compatible average precision: sum_n (R_n - R_{n-1}) * P_n,
    evaluated at distinct probability thresholds (ties grouped)."""
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-prob, kind="mergesort")
    y_sorted, p_sorted = y[order], prob[order]
    # group ends: last index of each distinct probability value
    group_ends = np.flatnonzero(np.diff(p_sorted)) 
    group_ends = np.append(group_ends, len(y) - 1)
    tp_cum = np.cumsum(y_sorted == 1)[group_ends].astype(float)
    fp_cum = np.cumsum(y_sorted == 0)[group_ends].astype(float)
    precision = tp_cum / (tp_cum + fp_cum)
    recall = tp_cum / n_pos
    recall_prev = np.concatenate(([0.0], recall[:-1]))
    return float(np.sum((recall - recall_prev) * precision))


def ece10(y: np.ndarray, prob: np.ndarray) -> float:
    """Binary ECE, 10 equal-width bins [0,0.1)...[0.9,1.0]."""
    total = 0.0
    for b in range(10):
        lo, hi = b / 10.0, (b + 1) / 10.0
        mask = (prob >= lo) & (prob < hi) if b < 9 else (prob >= lo) & (prob <= hi)
        count = int(np.sum(mask))
        if count:
            total += (count / len(y)) * abs(float(np.mean(y[mask])) - float(np.mean(prob[mask])))
    return float(total)


def full_metrics(y: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    m = metrics_from_cm(*confusion(y, prob, threshold))
    m.update({
        "threshold": threshold,
        "roc_auc": roc_auc(y, prob),
        "pr_auc": average_precision(y, prob),
        "ece10": ece10(y, prob),
        "brier": float(np.mean((prob - y) ** 2)),
    })
    return m


def mcnemar_exact(y, prob_a, prob_b, threshold=0.5):
    """Exact two-sided McNemar: a=original, b=augmented."""
    correct_a = ((prob_a >= threshold).astype(int) == y)
    correct_b = ((prob_b >= threshold).astype(int) == y)
    b = int(np.sum(correct_a & ~correct_b))   # original right, augmented wrong
    c = int(np.sum(~correct_a & correct_b))   # original wrong, augmented right
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return b, c, min(p, 1.0)


def paired_bootstrap_ci(y, prob_orig, prob_aug, threshold=0.5,
                        resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """Paired bootstrap via multinomial counts over 8 (y, pred_o, pred_a) types.

    Returns {metric: (delta, ci_low, ci_high)} for f1/recall/precision/fpr,
    delta = augmented - original. Percentile 95% CI.
    """
    pred_o = (prob_orig >= threshold).astype(int)
    pred_a = (prob_aug >= threshold).astype(int)
    types = y * 4 + pred_o * 2 + pred_a  # 0..7
    counts = np.bincount(types, minlength=8).astype(float)
    n = int(counts.sum())
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n, counts / n, size=resamples).astype(float)

    def cms(d):
        # d[..., type]; type = y*4 + pred_o*2 + pred_a
        def cell(yy, po, pa):
            return d[..., yy * 4 + po * 2 + pa]
        orig = (cell(1, 1, 0) + cell(1, 1, 1),   # tp
                cell(0, 0, 0) + cell(0, 0, 1),   # tn
                cell(0, 1, 0) + cell(0, 1, 1),   # fp
                cell(1, 0, 0) + cell(1, 0, 1))   # fn
        aug = (cell(1, 0, 1) + cell(1, 1, 1),
               cell(0, 0, 0) + cell(0, 1, 0),
               cell(0, 0, 1) + cell(0, 1, 1),
               cell(1, 0, 0) + cell(1, 1, 0))
        return orig, aug

    def metric(cm, name):
        tp, tn, fp, fn = cm
        with np.errstate(invalid="ignore", divide="ignore"):
            if name == "f1":
                return np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
            if name == "recall":
                return np.where(tp + fn > 0, tp / (tp + fn), 0.0)
            if name == "precision":
                return np.where(tp + fp > 0, tp / (tp + fp), 0.0)
            if name == "fpr":
                return np.where(fp + tn > 0, fp / (fp + tn), 0.0)
        raise ValueError(name)

    orig_cm, aug_cm = cms(draws)
    point_orig, point_aug = cms(counts)
    out = {}
    for name in ("f1", "recall", "precision", "fpr"):
        deltas = metric(aug_cm, name) - metric(orig_cm, name)
        delta = float(metric(point_aug, name) - metric(point_orig, name))
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        out[name] = (delta, float(lo), float(hi))
    return out


# ------------------------------------------------------------------ helpers
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def prob_filename(model, condition, seed, ds):
    return f"{model}_{condition}_seed{seed}_{ds}_prob.npy"


# --------------------------------------------------------------------- main
def verify(input_dir: Path, output_dir: Path) -> int:
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    probs_dir = input_dir / "probs"
    results_path = input_dir / "results.json"

    # ---- required files -------------------------------------------------
    required = [results_path]
    for ds in DATASETS + ["val"]:
        required.append(probs_dir / f"y_true_{ds}.npy")
    for model, condition, seed in RUNS:
        for ds in DATASETS + ["val"]:
            required.append(probs_dir / prob_filename(model, condition, seed, ds))

    # ---- hash everything present (evidence preservation) ----------------
    hash_rows = []
    present = [p for p in sorted(input_dir.rglob("*")) if p.is_file()]
    for p in present:
        hash_rows.append({
            "relative_path": str(p.relative_to(input_dir)),
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        })
    write_csv(output_dir / "artifact_hashes.csv", hash_rows,
              ["relative_path", "size_bytes", "sha256"])

    missing = [str(p.relative_to(input_dir)) for p in required if not p.exists()]
    if missing:
        print("ERROR: required Kaggle artifacts are MISSING. Cannot verify.", file=sys.stderr)
        for m in missing:
            print(f"  MISSING: {m}", file=sys.stderr)
        print(f"Hashed {len(hash_rows)} present file(s) into artifact_hashes.csv. "
              "Download the missing files from the Kaggle notebook output and re-run.",
              file=sys.stderr)
        return 2

    doc = json.loads(results_path.read_text(encoding="utf-8"))
    entries = {(e["model"], e["condition"], int(e["seed"])): e for e in doc.get("entries", [])}
    missing_entries = [r for r in RUNS if r not in entries]
    if missing_entries:
        print(f"ERROR: results.json lacks entries for runs: {missing_entries}", file=sys.stderr)
        return 2

    # ---- load + validate arrays -----------------------------------------
    labels = {}
    problems = []
    for ds in DATASETS + ["val"]:
        y = np.load(probs_dir / f"y_true_{ds}.npy")
        labels[ds] = y.astype(int)
        if len(y) != EXPECTED_N[ds]:
            problems.append(f"y_true_{ds}.npy length {len(y)} != expected {EXPECTED_N[ds]}")
        if not set(np.unique(y)).issubset({0, 1}):
            problems.append(f"y_true_{ds}.npy has non-binary values {np.unique(y)}")

    probs = {}
    for model, condition, seed in RUNS:
        for ds in DATASETS + ["val"]:
            name = prob_filename(model, condition, seed, ds)
            arr = np.load(probs_dir / name).astype(float)
            probs[(model, condition, seed, ds)] = arr
            if arr.ndim != 1:
                problems.append(f"{name}: ndim {arr.ndim} != 1 (shape {arr.shape})")
            if len(arr) != len(labels[ds]):
                problems.append(f"{name}: length {len(arr)} != labels {len(labels[ds])}")
            if not np.all(np.isfinite(arr)):
                problems.append(f"{name}: contains NaN/Inf")
            elif arr.min() < 0.0 or arr.max() > 1.0:
                problems.append(f"{name}: range [{arr.min()}, {arr.max()}] outside [0,1] "
                                "(logits saved instead of probabilities?)")
    if problems:
        print("ERROR: probability/label validation failed:", file=sys.stderr)
        for p in problems:
            print(f"  {p}", file=sys.stderr)
        return 2

    # ---- run registry -----------------------------------------------------
    registry_rows = []
    for model, condition, seed in RUNS:
        e = entries[(model, condition, seed)]
        cfg, info = e.get("config", {}), e.get("train_info", {})
        registry_rows.append({
            "model": model, "condition": condition, "seed": seed,
            "config_model_name": cfg.get("model_name", ""),
            "batch_size": cfg.get("batch_size", ""), "lr": cfg.get("lr", ""),
            "epochs": cfg.get("epochs", ""), "max_length": cfg.get("max_length", ""),
            "weight_decay": cfg.get("weight_decay", ""), "patience": cfg.get("patience", ""),
            "train_n": info.get("train_n", ""),
            "best_epoch": info.get("best_epoch", ""),
            "best_val_f1": info.get("best_val_f1", ""),
            "best_state_rule": info.get("best_state_rule", ""),
            "checkpoint_path_in_results_json": info.get("checkpoint", ""),
            "train_wall_seconds": info.get("train_wall_seconds", ""),
            "val_threshold": e.get("threshold_val", {}).get("threshold", ""),
            "prob_files": ";".join(prob_filename(model, condition, seed, ds)
                                   for ds in DATASETS + ["val"]),
            "completion_status": "entry present in results.json; probs validated",
        })
    write_csv(output_dir / "run_registry.csv", registry_rows, list(registry_rows[0].keys()))

    # ---- recompute metrics + compare with results.json --------------------
    metric_rows, mismatch_rows = [], []
    recomputed = {}
    for model, condition, seed in RUNS:
        e = entries[(model, condition, seed)]
        val_thr = float(e["threshold_val"]["threshold"])
        for ds in DATASETS:
            y, prob = labels[ds], probs[(model, condition, seed, ds)]
            for thr_label, thr in (("0.5", 0.5), ("val_threshold", val_thr)):
                m = full_metrics(y, prob, thr)
                recomputed[(model, condition, seed, ds, thr_label)] = m
                metric_rows.append({
                    "model": model, "condition": condition, "seed": seed,
                    "dataset": ds, "threshold_type": thr_label,
                    **{k: (repr(v) if isinstance(v, float) else v) for k, v in m.items()},
                })
                stored = e["eval"][ds][f"metrics_at_{thr_label}"]
                checks = {
                    "accuracy": m["accuracy"], "precision": m["precision"],
                    "recall": m["recall"], "f1": m["f1"],
                    "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"],
                    "false_positive_rate": m["fpr"], "n": m["n"],
                }
                for field, value in checks.items():
                    if field in stored and abs(float(stored[field]) - value) > MISMATCH_TOL:
                        mismatch_rows.append({
                            "model": model, "condition": condition, "seed": seed,
                            "dataset": ds, "threshold_type": thr_label, "field": field,
                            "results_json_value": repr(float(stored[field])),
                            "recomputed_value": repr(value),
                            "abs_diff": repr(abs(float(stored[field]) - value)),
                        })
                stored_cm = stored.get("confusion_matrix")
                recomputed_cm = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
                if stored_cm is not None and [list(r) for r in stored_cm] != recomputed_cm:
                    mismatch_rows.append({
                        "model": model, "condition": condition, "seed": seed,
                        "dataset": ds, "threshold_type": thr_label,
                        "field": "confusion_matrix",
                        "results_json_value": json.dumps(stored_cm),
                        "recomputed_value": json.dumps(recomputed_cm),
                        "abs_diff": "n/a",
                    })
    write_csv(output_dir / "recomputed_metrics.csv", metric_rows, list(metric_rows[0].keys()))
    write_csv(output_dir / "mismatches.csv", mismatch_rows,
              ["model", "condition", "seed", "dataset", "threshold_type", "field",
               "results_json_value", "recomputed_value", "abs_diff"])

    # ---- pairwise probability similarity ----------------------------------
    hash_by_name = {r["relative_path"]: r["sha256"] for r in hash_rows}
    lines = [
        "# Prediction similarity report",
        "",
        "Pairwise comparison of saved probability arrays within each dataset.",
        "Identical hashes or near-zero max abs diff across different runs would",
        "indicate reused predictions; identical classifications alone do not.",
        "",
    ]
    identical_pairs = []
    for ds in DATASETS + ["val"]:
        lines += [f"## {ds} (n={len(labels[ds])})", "",
                  "| run A | run B | same SHA-256 | max abs diff | correlation | "
                  "identical predictions @0.5 |", "|---|---|---|---|---|---|"]
        for run_a, run_b in itertools.combinations(RUNS, 2):
            a = probs[(*run_a, ds)]
            b = probs[(*run_b, ds)]
            same_hash = (hash_by_name.get(f"probs/{prob_filename(*run_a, ds)}") ==
                         hash_by_name.get(f"probs/{prob_filename(*run_b, ds)}"))
            max_diff = float(np.max(np.abs(a - b))) if len(a) else float("nan")
            corr = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else float("nan")
            same_pred = bool(np.array_equal(a >= 0.5, b >= 0.5))
            if same_hash or max_diff == 0.0:
                identical_pairs.append((ds, run_a, run_b))
            lines.append(
                f"| {'/'.join(map(str, run_a))} | {'/'.join(map(str, run_b))} | "
                f"{same_hash} | {max_diff:.6g} | {corr:.6f} | {same_pred} |")
        lines.append("")
    lines += ["## Verdict", ""]
    if identical_pairs:
        lines.append(f"WARNING: {len(identical_pairs)} pair(s) have identical probability "
                     f"arrays: {identical_pairs}. Investigate prediction reuse.")
    else:
        lines.append("No two runs share an identical probability array on any dataset. "
                     "Repeated rounded F1 values, if present, are not caused by "
                     "byte-identical saved predictions.")
    lines.append("")
    (output_dir / "prediction_similarity_report.md").write_text("\n".join(lines), encoding="utf-8")

    # ---- paired original vs augmented --------------------------------------
    paired_rows = []
    distilbert_deltas = {ds: {k: [] for k in ("f1", "recall", "precision", "fpr")}
                         for ds in DATASETS}
    for model, seed in PAIRS:
        for ds in DATASETS:
            y = labels[ds]
            p_orig = probs[(model, "original", seed, ds)]
            p_aug = probs[(model, "augmented", seed, ds)]
            m_orig = recomputed[(model, "original", seed, ds, "0.5")]
            m_aug = recomputed[(model, "augmented", seed, ds, "0.5")]
            boot = paired_bootstrap_ci(y, p_orig, p_aug)
            b, c, p_val = mcnemar_exact(y, p_orig, p_aug)
            row = {"model": model, "seed": seed, "dataset": ds, "n": len(y)}
            for name in ("f1", "recall", "precision", "fpr", "pr_auc", "roc_auc", "mcc", "brier"):
                row[f"delta_{name}"] = repr(m_aug[name] - m_orig[name])
            for name in ("f1", "recall", "precision", "fpr"):
                delta, lo, hi = boot[name]
                row[f"delta_{name}_bootstrap95_low"] = repr(lo)
                row[f"delta_{name}_bootstrap95_high"] = repr(hi)
                row[f"delta_{name}_ci_excludes_zero"] = bool(lo > 0 or hi < 0)
                if model == "distilbert":
                    distilbert_deltas[ds][name].append(delta)
            row.update({"mcnemar_b_orig_right_aug_wrong": b,
                        "mcnemar_c_orig_wrong_aug_right": c,
                        "mcnemar_exact_p": repr(p_val)})
            paired_rows.append(row)
    for ds in DATASETS:  # DistilBERT seed mean/SD rows
        row = {"model": "distilbert", "seed": "mean_sd_3seeds", "dataset": ds,
               "n": EXPECTED_N[ds]}
        for name, deltas in distilbert_deltas[ds].items():
            row[f"delta_{name}"] = repr(float(np.mean(deltas)))
            row[f"delta_{name}_seed_sd"] = repr(float(np.std(deltas, ddof=1)))
        paired_rows.append(row)
    fieldnames = sorted({k for r in paired_rows for k in r},
                        key=lambda k: (["model", "seed", "dataset", "n"].index(k)
                                       if k in ("model", "seed", "dataset", "n") else 4, k))
    write_csv(output_dir / "paired_comparison_results.csv", paired_rows, fieldnames)

    # ---- summary -------------------------------------------------------------
    print(f"Verified 8 runs x {len(DATASETS)} datasets from {input_dir}")
    print(f"Artifacts hashed: {len(hash_rows)}; probability arrays validated: {len(probs)}")
    print(f"results.json mismatches beyond {MISMATCH_TOL:g}: {len(mismatch_rows)}")
    for r in mismatch_rows[:20]:
        print(f"  MISMATCH {r['model']}/{r['condition']}/s{r['seed']} {r['dataset']} "
              f"@{r['threshold_type']} {r['field']}: stored={r['results_json_value']} "
              f"recomputed={r['recomputed_value']}")
    print(f"Identical probability-array pairs: {len(identical_pairs)}")
    print("Test F1 @0.5 per run (full precision):")
    for model, condition, seed in RUNS:
        m = recomputed[(model, condition, seed, "test", "0.5")]
        print(f"  {model} {condition} seed{seed}: F1={m['f1']!r} "
              f"P={m['precision']:.6f} R={m['recall']:.6f} "
              f"cm=[[tn={m['tn']},fp={m['fp']}],[fn={m['fn']},tp={m['tp']}]]")
    print(f"Outputs written to {output_dir}")
    return 0


# ----------------------------------------------------------------- self-test
def self_test() -> int:
    """Exercise metric functions + full pipeline on tiny synthetic arrays.

    Uses fabricated toy data ONLY to prove the code runs and computes known
    values; produces no claim about the real experiment.
    """
    y = np.array([0, 0, 1, 1])
    prob = np.array([0.1, 0.6, 0.4, 0.9])
    m = full_metrics(y, prob, 0.5)
    assert (m["tp"], m["tn"], m["fp"], m["fn"]) == (1, 1, 1, 1), m
    assert abs(m["f1"] - 0.5) < 1e-12 and abs(m["accuracy"] - 0.5) < 1e-12
    assert abs(m["roc_auc"] - 0.75) < 1e-12, m["roc_auc"]
    assert abs(m["brier"] - np.mean((prob - y) ** 2)) < 1e-12
    # perfect ranking
    assert roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert abs(average_precision(y, np.array([0.1, 0.2, 0.8, 0.9])) - 1.0) < 1e-12
    # ECE: perfectly calibrated toy case
    assert ece10(np.array([0, 1]), np.array([0.0, 1.0])) == 0.0
    # McNemar: b=9, c=1 -> p = 2*(C(10,0)+C(10,1))/1024 = 22/1024
    yy = np.ones(10, dtype=int)
    b, c, p = mcnemar_exact(yy, np.array([0.9] * 9 + [0.1]),
                            np.array([0.1] * 9 + [0.9]))
    assert (b, c) == (9, 1) and abs(p - 22 / 1024) < 1e-12, (b, c, p)
    # bootstrap: identical probs -> delta 0, CI [0,0]
    boot = paired_bootstrap_ci(y, prob, prob, resamples=200)
    assert boot["f1"] == (0.0, 0.0, 0.0), boot["f1"]

    # full pipeline on a fabricated miniature input directory
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "probs").mkdir()
        entries = []
        global EXPECTED_N
        saved = dict(EXPECTED_N)
        try:
            for ds in DATASETS + ["val"]:
                EXPECTED_N[ds] = 40
                np.save(root / "probs" / f"y_true_{ds}.npy",
                        np.array([0, 1] * 20))
            for model, condition, seed in RUNS:
                entry = {"model": model, "condition": condition, "seed": seed,
                         "config": {"model_name": "toy"}, "train_info": {},
                         "threshold_val": {"threshold": 0.5}, "eval": {}}
                for ds in DATASETS + ["val"]:
                    p = rng.random(40)
                    np.save(root / "probs" / prob_filename(model, condition, seed, ds), p)
                    if ds in DATASETS:
                        yy40 = np.array([0, 1] * 20)
                        mm = full_metrics(yy40, p, 0.5)
                        stored = {"accuracy": mm["accuracy"], "precision": mm["precision"],
                                  "recall": mm["recall"], "f1": mm["f1"],
                                  "roc_auc": mm["roc_auc"], "pr_auc": mm["pr_auc"],
                                  "false_positive_rate": mm["fpr"], "n": mm["n"],
                                  "confusion_matrix": [[mm["tn"], mm["fp"]],
                                                       [mm["fn"], mm["tp"]]]}
                        entry["eval"][ds] = {"metrics_at_0.5": stored,
                                             "metrics_at_val_threshold": stored}
                entries.append(entry)
            (root / "results.json").write_text(json.dumps({"entries": entries}))
            rc = verify(root, root / "out")
            assert rc == 0
            for name in ("artifact_hashes.csv", "run_registry.csv",
                         "recomputed_metrics.csv", "mismatches.csv",
                         "paired_comparison_results.csv",
                         "prediction_similarity_report.md"):
                assert (root / "out" / name).exists(), name
            mismatch_lines = (root / "out" / "mismatches.csv").read_text().strip().splitlines()
            assert len(mismatch_lines) == 1, mismatch_lines  # header only
            # missing-file path must fail loudly
            (root / "probs" / prob_filename(*RUNS[0], "test")).unlink()
            assert verify(root, root / "out2") == 2
        finally:
            EXPECTED_N.clear()
            EXPECTED_N.update(saved)
    print("SELF-TEST PASSED: metric functions match hand-computed values; "
          "full pipeline runs on fabricated toy input; missing files fail loudly.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", help="directory containing results.json and probs/")
    ap.add_argument("--output-dir", default=str(Path(__file__).parent / "verification_outputs"))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.input_dir:
        ap.error("--input-dir is required (or use --self-test)")
    return verify(Path(args.input_dir), Path(args.output_dir))


if __name__ == "__main__":
    sys.exit(main())
