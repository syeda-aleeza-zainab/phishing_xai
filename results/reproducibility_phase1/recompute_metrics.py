"""Stage B (Phase 1) metric recomputation — read-only audit.

Recomputes every headline metric directly from stored predictions
(embedded y_pred / y_prob arrays in results/baselines/baseline_results.json,
DistilBERT .npy arrays, OOD prediction CSVs, multimodal per-row scores)
against labels rebuilt from data/Phishing_Email.csv + results/splits.json
via the repo's own load_splits (read-only rebuild, no training, no writes
outside results/reproducibility_phase1/).

Metric formulas are implemented independently in this file (manual counts
for accuracy / precision / recall / F1 / confusion matrix; sklearn only
for ROC-AUC / PR-AUC, which have no closed form from counts).

Status vocabulary (per record):
  reproduced_exact            |recomputed - stored| <= 1e-9
  reproduced_within_rounding  |diff| <= 5e-5 + 1e-9 (consistent with 4-dp rounding)
  differs                     |diff| larger than rounding tolerance
  not_reproducible            required predictions / file missing
  invalid_aggregate           stored aggregate claims seeds it does not have
Paper values are the 4-dp figures printed in results/RESULTS.md
(and PAPER_CORRECTIONS.md:9); a recomputed value within 5e-5 of the
printed figure is "reproduced_within_rounding" against the paper too.

Run with the repo venv python (has numpy / sklearn / pandas):
  .venv/bin/python results/reproducibility_phase1/recompute_metrics.py
Writes: results/reproducibility_phase1/reproduction_results.json
        results/reproducibility_phase1/recompute_log.txt
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "results" / "reproducibility_phase1"
sys.path.insert(0, str(REPO / "src"))

from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

RECORDS: list[dict] = []


def add(category, model, scope, metric, n, paper, paper_source, stored,
        stored_source, recomputed, status, notes="", source_files=None):
    diff_s = None if (stored is None or recomputed is None) else recomputed - stored
    diff_p = None if (paper is None or recomputed is None) else recomputed - paper
    RECORDS.append({
        "id": f"{category}|{model}|{scope}|{metric}",
        "category": category,
        "model": model,
        "scope": scope,
        "metric": metric,
        "n": n,
        "paper_value": paper,
        "paper_source": paper_source,
        "stored_value": stored,
        "stored_source": stored_source,
        "recomputed_value": recomputed,
        "diff_recomputed_minus_stored": diff_s,
        "diff_recomputed_minus_paper": diff_p,
        "status": status,
        "notes": notes,
        "source_files": source_files or [],
    })


def classify(diff, tol_round=5e-5):
    if diff is None:
        return "not_reproducible"
    a = abs(diff)
    if a <= 1e-9:
        return "reproduced_exact"
    if a <= tol_round + 1e-9:
        return "reproduced_within_rounding"
    return "differs"


def binary_metrics(y_true, y_pred, y_prob=None):
    """Manual counts; y_prob optional (ROC/PR AUC need it)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    n = len(y_true)
    acc = (tp + tn) / n
    prec1 = tp / (tp + fp) if (tp + fp) else 0.0
    rec1 = tp / (tp + fn) if (tp + fn) else 0.0
    f1_1 = 2 * prec1 * rec1 / (prec1 + rec1) if (prec1 + rec1) else 0.0
    prec0 = tn / (tn + fn) if (tn + fn) else 0.0
    rec0 = tn / (tn + fp) if (tn + fp) else 0.0
    f1_0 = 2 * prec0 * rec0 / (prec0 + rec0) if (prec0 + rec0) else 0.0
    out = {
        "accuracy": acc, "precision": prec1, "recall": rec1, "f1": f1_1,
        "precision_class0_safe": prec0, "recall_class0_safe": rec0,
        "f1_class0_safe": f1_0,
        "precision_class1_phishing": prec1, "recall_class1_phishing": rec1,
        "f1_class1_phishing": f1_1,
        "false_positive_rate": fp / (fp + tn) if (fp + tn) else 0.0,
        "false_negative_rate": fn / (fn + tp) if (fn + tp) else 0.0,
        "true_positives": tp, "true_negatives": tn,
        "false_positives": fp, "false_negatives": fn,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "n_predicted_phishing": int((y_pred == 1).sum()),
        "n_predicted_safe": int((y_pred == 0).sum()),
    }
    if y_prob is not None:
        y_prob = np.asarray(y_prob, dtype=float)
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        out["pr_auc"] = float(average_precision_score(y_true, y_prob))
    return out


def mean_std(vals):
    a = np.asarray(vals, dtype=float)
    sd1 = float(a.std(ddof=1)) if len(a) > 1 else float("nan")
    return float(a.mean()), float(a.std(ddof=0)), sd1


# ---------------------------------------------------------------- paper values
# 4-dp figures as printed in results/RESULTS.md:34,47,49,52,88-92 and
# PAPER_CORRECTIONS.md:9. "None" = not printed as a headline figure.
PAPER_TEXT = {
    # model -> {metric: (value, std_or_None)} for the 3-seed means / single seed
    "roberta": {"accuracy": 0.9854, "precision": 0.9690, "recall": 0.9932,
                "f1": 0.9809, "roc_auc": 0.9986},
    "tfidf_svm": {"accuracy": 0.9889, "precision": 0.9820, "recall": 0.9889,
                  "f1": 0.9854, "roc_auc": 0.9992},
    "tfidf_lr": {"precision": 0.9701, "recall": 0.9831, "f1": 0.9766},
    "distilbert": {"precision": 0.9890, "recall": 0.9476, "f1": 0.9678,
                   "roc_auc": 0.9983},
    "bilstm": {"precision": 0.9719, "recall": 0.9428, "f1": 0.9571},
    "cnn": {"precision": 0.9732, "recall": 0.9614, "f1": 0.9673},
}
PAPER_TEXT_STD = {  # printed +/- stds (RESULTS.md:47)
    "distilbert": {"precision": 0.0022, "recall": 0.0122, "f1": 0.0054},
    "tfidf_svm": {"precision": 0.0007},
    "bilstm": {"precision": 0.0015},
}
PAPER_OOD = {  # PhishNChips, RESULTS.md:88-92 (threshold 0.5, n=2000)
    "roberta": {"accuracy": 0.513, "precision": 0.9333, "recall": 0.0280,
                "f1": 0.0544, "roc_auc": 0.7787, "pr_auc": 0.7947},
    "bilstm": {"accuracy": 0.523, "precision": 0.8594, "recall": 0.0550,
               "f1": 0.1034, "roc_auc": 0.6801, "pr_auc": 0.6768},
    "tfidf_svm": {"accuracy": 0.536, "precision": 0.9000, "recall": 0.0810,
                  "f1": 0.1486, "roc_auc": 0.6604, "pr_auc": 0.6724},
    "tfidf_lr": {"accuracy": 0.591, "precision": 0.9788, "recall": 0.1850,
                 "f1": 0.3112, "roc_auc": 0.7528, "pr_auc": 0.7771},
    "distilbert": {"accuracy": 0.507, "precision": 1.0000, "recall": 0.0140,
                   "f1": 0.0276, "roc_auc": 0.8222, "pr_auc": 0.8250},
}
PAPER_MM = {  # weighted fusion (d), fitted threshold, test n=96, RESULTS.md:52
    "roberta": {"precision": 1.0, "recall": 0.9792, "f1": 0.9895,
                "false_positive_rate": 0.0, "threshold": 0.6},
    "bilstm": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "threshold": 0.6617},
    "distilbert": {"precision": 1.0, "recall": 0.9375, "f1": 0.9677,
                   "false_positive_rate": 0.0, "threshold": 0.65},
    "tfidf_lr": {"precision": 0.9412, "recall": 1.0, "f1": 0.9697,
                 "threshold": 0.35},
    "tfidf_svm": {"precision": 0.9556, "recall": 0.8958, "f1": 0.9247,
                  "false_positive_rate": 0.0417, "threshold": 0.5},
}


def main():
    log = []
    log.append("Stage B recomputation — read-only; no training, no git, no writes "
               "outside results/reproducibility_phase1/")
    import torch
    log.append(f"torch {torch.__version__} cuda_available={torch.cuda.is_available()}")
    pt_files = [str(p) for p in REPO.rglob("*.pt")
                if ".venv" not in p.parts and ".git" not in p.parts]
    log.append(f".pt checkpoint files in repo (excl .venv): {len(pt_files)} {pt_files}")
    add("environment", "all", "repo", "n_pt_checkpoints", None, None, None,
        len(pt_files), "repo tree walk excl .venv", len(pt_files),
        "reproduced_exact" if len(pt_files) == 0 else "differs",
        "Zero .pt files in the repo; the single .pt under .venv is a torch "
        "test fixture, not a model checkpoint.",
        ["results/reproducibility_phase1/recompute_metrics.py"])
    add("environment", "all", "repo", "cuda_available", None, None, None,
        int(torch.cuda.is_available()), "torch.cuda.is_available() (venv CPU torch)",
        int(torch.cuda.is_available()),
        "reproduced_exact", "CPU-only machine; no GPU for retraining.",
        ["results/reproducibility_phase1/recompute_metrics.py"])

    # ---------------------------------------------------------- splits / labels
    from phishing_xai.data import deduplicate_data, load_data
    from phishing_xai.baselines import load_splits

    raw_n = 18650
    df_raw = load_data(REPO / "data" / "Phishing_Email.csv")
    n_after_load = len(df_raw)  # nulls dropped + empty-after-clean dropped
    df_dedup = deduplicate_data(df_raw, text_col="clean_text", label_col="label")
    n_after_dedup = len(df_dedup)
    manifest = json.loads((REPO / "results" / "splits.json").read_text())
    splits = load_splits()  # validates sizes + label dists, raises on mismatch
    y_test = splits["test"]["label"].to_numpy(dtype=int)
    test_ids = manifest["test_indices"]
    log.append(f"load_data rows: {n_after_load} (raw {raw_n}); after dedup: {n_after_dedup}")
    log.append(f"load_splits OK: train={len(splits['train'])} val={len(splits['val'])} "
               f"test={len(splits['test'])}; test labels 0={int((y_test==0).sum())} "
               f"1={int((y_test==1).sum())}")
    for name, expected_n, expected_dist in (
            ("train", 11215, {"0": 7039, "1": 4176}),
            ("val", 2803, {"0": 1765, "1": 1038}),
            ("test", 3495, {"0": 2173, "1": 1322})):
        got_n = len(splits[name])
        got_dist = {str(k): int(v) for k, v in
                    splits[name]["label"].value_counts().items()}
        add("alignment", "splits", f"{name}_n", "n", got_n, None, None, expected_n,
            "results/splits.json summary", got_n,
            "reproduced_exact" if got_n == expected_n else "differs", "",
            ["results/splits.json", "data/Phishing_Email.csv"])
        add("alignment", "splits", f"{name}_label_dist", "label_dist_match", got_n,
            None, None, 1 if got_dist == expected_dist else 0,
            "results/splits.json summary vs rebuilt labels", 1 if got_dist == expected_dist else 0,
            "reproduced_exact" if got_dist == expected_dist else "differs",
            f"rebuilt dist {got_dist} vs manifest {expected_dist}",
            ["results/splits.json", "data/Phishing_Email.csv"])
    tr, va, te = (set(manifest[f"{k}_indices"]) for k in ("train", "val", "test"))
    for pair, ov in (("train&val", len(tr & va)), ("train&test", len(tr & te)),
                     ("val&test", len(va & te))):
        add("alignment", "splits", pair, "overlap", 3495, None, None, 0,
            "results/splits.json (expected 0)", ov,
            "reproduced_exact" if ov == 0 else "differs", "",
            ["results/splits.json"])
    add("alignment", "splits", "cleaning_arithmetic", "rows_after_load_data",
        n_after_load, None, None, 18650 - 16 - 3, "data.py:142-146 (16 nulls + 3 empty-after-clean)",
        n_after_load, "reproduced_exact" if n_after_load == 18650 - 16 - 3 else "differs",
        "18650 raw - 16 nulls - 3 empty-after-cleaning = 18631; splits.json "
        "alone (18650-16-533-585=17516) omits the 3 empty rows, resolved by "
        "load_data. After dedup (533 conflicting + 585 exact dups): "
        f"{n_after_dedup} vs retained 17513.",
        ["results/splits.json", "src/phishing_xai/data.py"])
    add("alignment", "splits", "cleaning_arithmetic", "rows_after_dedup",
        n_after_dedup, None, None, 17513, "results/splits.json total_unique_retained",
        n_after_dedup, "reproduced_exact" if n_after_dedup == 17513 else "differs",
        "", ["results/splits.json", "src/phishing_xai/data.py"])
    # manifest index order: predictions are stored in test-split order; the
    # manifest test_indices are sorted ascending and load_splits rebuilds in
    # deduped-frame (ascending email_id) order, so position i <-> i-th test id.
    sorted_ok = test_ids == sorted(test_ids)
    add("alignment", "splits", "test_indices", "sorted_ascending", 3495, None, None,
        1 if sorted_ok else 0, "results/splits.json test_indices order",
        1 if sorted_ok else 0, "reproduced_exact" if sorted_ok else "differs",
        "Prediction position i therefore corresponds to the i-th smallest "
        "test email_id; no separate index column is stored with the "
        "predictions, so alignment rests on this ordering + the label "
        "distribution / pred-vs-prob consistency checks below.",
        ["results/splits.json"])

    # ------------------------------------------------------- text headline models
    base = json.loads((REPO / "results" / "baselines" / "baseline_results.json").read_text())
    model_key = {"roberta": "roberta_eval", "tfidf_svm": "tfidf_svm",
                 "tfidf_lr": "tfidf_lr", "distilbert": "distilbert",
                 "bilstm": "bilstm", "cnn": "cnn"}
    for paper_model, key in model_key.items():
        entries = base["models"][key]["per_seed"]
        agg = base["models"][key]["aggregate"]
        # hash check: are the "seeds" distinct runs or copies?
        hashes = [hashlib.sha256(json.dumps(e["y_pred"]).encode()).hexdigest()[:12]
                  for e in entries]
        distinct = len(set(hashes))
        log.append(f"{paper_model}: seeds={[e.get('seed') for e in entries]} "
                   f"distinct y_pred hashes={distinct}/{len(entries)}")
        if distinct < len(entries):
            add("alignment", paper_model, "multi_seed",
                "distinct_prediction_arrays", len(entries), None, None, distinct,
                "results/baselines/baseline_results.json per_seed y_pred hashes",
                distinct, "invalid_aggregate",
                f"{len(entries)} per_seed entries labelled seeds "
                f"{[e.get('seed') for e in entries]} but only {distinct} distinct "
                f"prediction array(s); stored aggregate claims n_seeds="
                f"{agg.get('n_seeds')} with std 0.0. Effective evidence is "
                f"{distinct} run(s), not {len(entries)}.",
                ["results/baselines/baseline_results.json"])
        recomputed_per_seed = {}
        for e in entries:
            seed = e.get("seed")
            scope = f"seed_{seed}"
            yp = np.asarray(e["y_pred"], dtype=int)
            yq = np.asarray(e["y_prob"], dtype=float)
            src = ["results/baselines/baseline_results.json"]
            # alignment: length + pred == (prob >= 0.5)
            add("alignment", paper_model, scope, "n_predictions", 3495, None, None,
                3495, "stored metrics n", len(yp),
                "reproduced_exact" if len(yp) == 3495 else "differs", "", src)
            pred_from_prob = (yq >= 0.5).astype(int)
            agree = int((pred_from_prob == yp).sum())
            add("alignment", paper_model, scope, "pred_matches_prob_ge_0.5", 3495,
                None, None, 3495, "y_pred vs y_prob>=0.5 (threshold 0.5)",
                agree, "reproduced_exact" if agree == 3495 else "differs",
                f"{agree}/3495 agree; a mismatch would indicate a "
                "threshold / ordering problem.", src)
            m = binary_metrics(y_test, yp, yq)
            recomputed_per_seed[seed] = m
            stored_m = e["metrics"]
            for metric in ("accuracy", "precision", "recall", "f1", "roc_auc",
                           "pr_auc", "false_positive_rate",
                           "precision_class0_safe", "recall_class0_safe",
                           "f1_class0_safe"):
                if metric not in stored_m and metric not in m:
                    continue
                stored = stored_m.get(metric)
                rec = m.get(metric)
                if stored is None:
                    continue
                add("text_per_seed", paper_model, scope, metric, 3495, None, None,
                    stored, "results/baselines/baseline_results.json per_seed metrics",
                    rec, classify(rec - stored),
                    "", src)
            # confusion matrix as one record (exact match of all four cells)
            cm_match = (m["confusion_matrix"] == stored_m["confusion_matrix"])
            add("text_per_seed", paper_model, scope, "confusion_matrix", 3495,
                None, None, None,
                "results/baselines/baseline_results.json per_seed metrics",
                None, "reproduced_exact" if cm_match else "differs",
                f"stored {stored_m['confusion_matrix']} recomputed "
                f"{m['confusion_matrix']}", src)
            for cell, name in ((m["false_positives"], "false_positives"),
                               (m["false_negatives"], "false_negatives")):
                stored_cell = (stored_m["confusion_matrix"][0][1] if name == "false_positives"
                               else stored_m["confusion_matrix"][1][0])
                add("text_per_seed", paper_model, scope, name, 3495, None, None,
                    stored_cell, "stored confusion_matrix", cell,
                    "reproduced_exact" if cell == stored_cell else "differs", "", src)
        # aggregates recomputed from the per-seed recomputed values
        seeds_sorted = sorted(recomputed_per_seed)
        for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
            vals = [recomputed_per_seed[s][metric] for s in seeds_sorted]
            mean, sd0, sd1 = mean_std(vals)
            agg_m = agg[metric]
            # Stored stds use the SAMPLE convention (ddof=1) wherever n>1:
            # verified by direct comparison below. Recompute with ddof=1 so
            # the comparison tests the numbers, not the convention. (For the
            # single-seed models the stored std is 0.0 by construction.)
            match0 = abs(sd0 - agg_m["std"]) <= 1e-9
            match1 = abs(sd1 - agg_m["std"]) <= 1e-9 if len(vals) > 1 else False
            conv = "sample (ddof=1)" if match1 else ("population (ddof=0)" if match0 else "neither")
            rec_std = sd1 if len(vals) > 1 else 0.0
            add("text_aggregate", paper_model, f"mean_{len(vals)}_seeds", metric,
                3495, PAPER_TEXT.get(paper_model, {}).get(metric),
                "results/RESULTS.md:34,47 (4-dp printed figure)",
                agg_m["mean"], "results/baselines/baseline_results.json aggregate",
                mean, classify(mean - agg_m["mean"]),
                f"stored std {agg_m['std']:.6g} matches {conv}; "
                f"recomputed std ddof=0 {sd0:.6g}, ddof=1 {sd1:.6g}. "
                f"Paper value is the {'3-seed mean' if len(vals) > 1 else 'single seed'} "
                f"as printed; diff vs paper "
                f"{(mean - PAPER_TEXT[paper_model][metric]) if metric in PAPER_TEXT.get(paper_model, {}) else None}.",
                ["results/baselines/baseline_results.json", "results/RESULTS.md"])
            add("text_aggregate", paper_model, f"std_{len(vals)}_seeds",
                metric + "_std", 3495,
                PAPER_TEXT_STD.get(paper_model, {}).get(metric), "results/RESULTS.md:47",
                agg_m["std"], "results/baselines/baseline_results.json aggregate",
                rec_std, classify(rec_std - agg_m["std"]),
                f"Stored std convention: {conv}. Recomputed std ddof=0 "
                f"{sd0:.6g}, ddof=1 {sd1 if len(vals) > 1 else float('nan'):.6g}. "
                f"Paper printed std "
                f"{PAPER_TEXT_STD.get(paper_model, {}).get(metric)}.",
                ["results/baselines/baseline_results.json", "results/RESULTS.md"])
        # RoBERTa aggregate is invalid when triplicated (flagged above); also
        # record the single-seed-vs-mean distinction explicitly.
        if paper_model == "roberta":
            add("text_aggregate", paper_model, "mean_3_seeds_claimed", "n_effective_seeds",
                3495, None, None, 3,
                "results/baselines/baseline_results.json aggregate n_seeds",
                distinct, "invalid_aggregate",
                "Aggregate labelled n_seeds=3, seeds [42, 1, 7], std 0.0 — but "
                "all three per_seed entries are byte-identical copies of the "
                "single seed-42 evaluation (same y_pred/y_prob hashes, "
                "train_seconds None). The paper correctly reports RoBERTa as "
                "a single-seed result; the stored 3-seed aggregate must not "
                "be cited as a 3-seed mean.",
                ["results/baselines/baseline_results.json", "results/RESULTS.md:34"])

    # RoBERTa vs results/metrics.json (rounded stored values)
    rm = json.loads((REPO / "results" / "metrics.json").read_text())
    roberta42 = base["models"]["roberta_eval"]["per_seed"][0]
    m42 = binary_metrics(y_test, np.asarray(roberta42["y_pred"], dtype=int),
                         np.asarray(roberta42["y_prob"], dtype=float))
    for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        stored_r = rm["final_test_metrics"][metric]
        rec = m42[metric]
        add("text_per_seed", "roberta", "seed_42", metric + "_vs_metrics_json",
            3495, PAPER_TEXT["roberta"][metric], "results/RESULTS.md:34",
            stored_r, "results/metrics.json final_test_metrics", rec,
            classify(rec - stored_r),
            "results/metrics.json stores 4-dp rounded values; recomputed "
            "full-precision value should agree within rounding.",
            ["results/metrics.json", "results/baselines/baseline_results.json"])

    # ------------------------------------------- DistilBERT .npy cross-check
    for seed in (42, 1, 7):
        d = REPO / "results" / "distilbert" / f"seed_{seed}"
        yp_npy = np.load(d / "test_pred.npy")
        yq_npy = np.load(d / "test_prob.npy")
        emb = next(e for e in base["models"]["distilbert"]["per_seed"]
                   if e.get("seed") == seed)
        same_pred = bool(np.array_equal(yp_npy, np.asarray(emb["y_pred"])))
        same_prob = bool(np.allclose(yq_npy, np.asarray(emb["y_prob"]),
                                     rtol=0, atol=1e-12))
        add("alignment", "distilbert", f"seed_{seed}", "npy_matches_embedded_pred",
            3495, None, None, 1 if same_pred else 0,
            "results/distilbert/seed_*/test_pred.npy vs embedded y_pred",
            1 if same_pred else 0, "reproduced_exact" if same_pred else "differs",
            "", ["results/distilbert/seed_42/test_pred.npy",
                 "results/baselines/baseline_results.json"])
        add("alignment", "distilbert", f"seed_{seed}", "npy_matches_embedded_prob",
            3495, None, None, 1 if same_prob else 0,
            "results/distilbert/seed_*/test_prob.npy vs embedded y_prob",
            1 if same_prob else 0, "reproduced_exact" if same_prob else "differs",
            "atol 1e-12; .npy is float64, embedded JSON floats are the same values.",
            ["results/distilbert/seed_42/test_prob.npy",
             "results/baselines/baseline_results.json"])
        dm = json.loads((d / "metrics.json").read_text())
        mn = binary_metrics(y_test, yp_npy, yq_npy)
        for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
            stored = dm["test_metrics"][metric]
            add("text_per_seed", "distilbert", f"seed_{seed}",
                metric + "_vs_seed_metrics_json", 3495, None, None, stored,
                f"results/distilbert/seed_{seed}/metrics.json test_metrics",
                mn[metric], classify(mn[metric] - stored), "",
                [f"results/distilbert/seed_{seed}/metrics.json",
                 f"results/distilbert/seed_{seed}/test_pred.npy",
                 f"results/distilbert/seed_{seed}/test_prob.npy"])

    # ------------------------------------------------- paired McNemar spot check
    from math import comb
    def mcnemar_exact(b, c):
        n = b + c
        p = sum(comb(n, k) for k in range(0, min(b, c) + 1)) * (0.5 ** n) * 2
        return min(p, 1.0)
    preds42 = {}
    for key, name in (("tfidf_svm", "tfidf_svm"), ("bilstm", "bilstm"),
                      ("tfidf_lr", "tfidf_lr")):
        e = next(x for x in base["models"][key]["per_seed"] if x.get("seed") == 42)
        preds42[name] = np.asarray(e["y_pred"], dtype=int)
    stored_mc = json.loads((REPO / "results" / "paired_mcnemar_seed42.json").read_text())
    for a, bname, pair_key in (("tfidf_svm", "bilstm", "tfidf_svm_vs_bilstm"),
                               ("tfidf_svm", "tfidf_lr", "tfidf_svm_vs_tfidf_lr")):
        pa, pb = preds42[a], preds42[bname]
        ea, eb = (pa != y_test), (pb != y_test)
        b_ct = int(((ea) & (~eb)).sum())  # first wrong, second right
        c_ct = int(((~ea) & (eb)).sum())
        p_val = mcnemar_exact(b_ct, c_ct)
        st = stored_mc["pairs"][pair_key]
        add("text_per_seed", a, "seed_42", f"mcnemar_b_vs_{bname}", 3495, None, None,
            st["b"], "results/paired_mcnemar_seed42.json", b_ct,
            "reproduced_exact" if b_ct == st["b"] else "differs", "",
            ["results/paired_mcnemar_seed42.json",
             "results/baselines/baseline_results.json"])
        add("text_per_seed", a, "seed_42", f"mcnemar_c_vs_{bname}", 3495, None, None,
            st["c"], "results/paired_mcnemar_seed42.json", c_ct,
            "reproduced_exact" if c_ct == st["c"] else "differs", "",
            ["results/paired_mcnemar_seed42.json",
             "results/baselines/baseline_results.json"])
        add("text_per_seed", a, "seed_42", f"mcnemar_p_vs_{bname}", 3495, None, None,
            st["p_exact_two_sided"], "results/paired_mcnemar_seed42.json", p_val,
            classify(p_val - st["p_exact_two_sided"]),
            "Exact two-sided binomial McNemar, recomputed from the stored "
            "seed-42 predictions.", ["results/paired_mcnemar_seed42.json",
                                     "results/baselines/baseline_results.json"])

    # ------------------------------------------------------------- OOD (all sets)
    ood_pred_dir = REPO / "experiments" / "modern_phishing_ood" / "predictions"
    ood_res_dir = REPO / "experiments" / "modern_phishing_ood" / "results"
    for csv_path in sorted(ood_pred_dir.glob("*_predictions.csv")):
        stem = csv_path.name.replace("_predictions.csv", "")
        set_name, model = stem.rsplit("_", 1) if "_" in stem else (stem, "")
        # filenames are <set>_<model> with set itself containing underscores;
        # recover by matching known model suffixes
        for m in ("tfidf_lr", "tfidf_svm", "distilbert", "roberta", "bilstm"):
            if stem.endswith("_" + m):
                model = m
                set_name = stem[: -(len(m) + 1)]
                break
        rows = list(csv.DictReader(open(csv_path)))
        y_true = np.asarray([int(r["true_label"]) for r in rows])
        y_pred = np.asarray([int(r["predicted_label_at_0_5"]) for r in rows])
        y_prob = np.asarray([float(r["prob_phishing"]) for r in rows])
        n = len(rows)
        src = [f"experiments/modern_phishing_ood/predictions/{csv_path.name}"]
        mj_path = ood_res_dir / f"{set_name}_{model}_metrics.json"
        stored_m = None
        if mj_path.exists():
            stored_m = json.loads(mj_path.read_text())["metrics_at_0_5"]
            src.append(f"experiments/modern_phishing_ood/results/{mj_path.name}")
        else:
            log.append(f"OOD stored metrics file missing: {mj_path.name}")
        agree = int(((y_prob >= 0.5).astype(int) == y_pred).sum())
        add("alignment", model, f"ood_{set_name}", "pred_matches_prob_ge_0.5", n,
            None, None, n, "prediction CSV predicted_label_at_0_5 vs prob_phishing",
            agree, "reproduced_exact" if agree == n else "differs", "", src)
        m = binary_metrics(y_true, y_pred, y_prob)
        paper = PAPER_OOD.get(model) if set_name == "phishnchips" else None
        for metric in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
                       "false_positive_rate"):
            stored = stored_m.get(metric) if stored_m else None
            add("ood", model, set_name, metric, n,
                paper.get(metric) if paper else None,
                "results/RESULTS.md:88-92" if (paper and metric in paper) else None,
                stored, f"experiments/modern_phishing_ood/results/{set_name}_{model}_metrics.json metrics_at_0_5" if stored_m else None,
                m[metric],
                classify(m[metric] - stored) if stored is not None else "not_reproducible",
                "" if stored_m else "Stored metrics file missing; recomputed only.",
                src)
        cm_match = stored_m is not None and m["confusion_matrix"] == stored_m["confusion_matrix"]
        add("ood", model, set_name, "confusion_matrix", n, None, None, None,
            f"experiments/modern_phishing_ood/results/{set_name}_{model}_metrics.json" if stored_m else None,
            None, "reproduced_exact" if cm_match else ("not_reproducible" if stored_m is None else "differs"),
            f"stored {stored_m['confusion_matrix'] if stored_m else None} recomputed "
            f"{m['confusion_matrix']}", src)
        add("ood", model, set_name, "false_positives", n, None, None,
            stored_m["confusion_matrix"][0][1] if stored_m else None,
            f"experiments/modern_phishing_ood/results/{set_name}_{model}_metrics.json" if stored_m else None,
            m["false_positives"],
            "reproduced_exact" if (stored_m and m["false_positives"] == stored_m["confusion_matrix"][0][1]) else ("not_reproducible" if stored_m is None else "differs"),
            "", src)
        add("ood", model, set_name, "false_negatives", n, None, None,
            stored_m["confusion_matrix"][1][0] if stored_m else None,
            f"experiments/modern_phishing_ood/results/{set_name}_{model}_metrics.json" if stored_m else None,
            m["false_negatives"],
            "reproduced_exact" if (stored_m and m["false_negatives"] == stored_m["confusion_matrix"][1][0]) else ("not_reproducible" if stored_m is None else "differs"),
            "", src)

    # ------------------------------------------------------------- multimodal
    mm_files = {
        "roberta": REPO / "results" / "multimodal_eval" / "multimodal_eval.json",
        "distilbert": REPO / "results" / "distilbert" / "multimodal_eval" / "multimodal_eval.json",
        "bilstm": REPO / "results" / "bilstm" / "multimodal_eval.json",
        "tfidf_lr": REPO / "results" / "rerun_mm" / "floor_0.80" / "tfidf_lr" / "multimodal_eval.json",
        "tfidf_svm": REPO / "results" / "rerun_mm" / "floor_0.80" / "tfidf_svm" / "multimodal_eval.json",
    }
    for model, path in mm_files.items():
        if not path.exists():
            add("multimodal", model, "d_weighted_fitted", "file_present", 96, None,
                None, None, str(path), None, "not_reproducible",
                "Multimodal eval file missing.", [str(path)])
            continue
        d = json.loads(path.read_text())
        rel = str(path.relative_to(REPO))
        rows = [r for r in d["rows"] if r["split"] == "test"]
        y_true = np.asarray([int(r["label"]) for r in rows])
        n_test = len(rows)
        n_phish = int((y_true == 1).sum())
        add("alignment", model, "multimodal_test", "n_test_rows", n_test, None, None,
            d["metadata"].get("n_test"), f"{rel} metadata n_test", n_test,
            "reproduced_exact" if n_test == d["metadata"].get("n_test") else "differs",
            f"test labels: phishing {n_phish}, benign {n_test - n_phish}.",
            [rel])
        paper = PAPER_MM.get(model, {})
        for fusion in ("a", "b", "c", "d_weighted", "d_max"):
            stored = d["test_metrics"].get(fusion)
            if stored is None:
                continue
            thr = stored.get("threshold")
            score_key = {"a": "score_a", "b": "score_b", "c": "score_c",
                         "d_weighted": "score_d_weighted", "d_max": "score_d_max"}[fusion]
            pred_key = {"a": "pred_a", "b": "pred_b", "c": "pred_c",
                        "d_weighted": "pred_d_weighted", "d_max": "pred_d_max"}[fusion]
            scores = np.asarray([float(r[score_key]) for r in rows])
            # (i) from stored per-row pred columns
            yp_col = np.asarray([int(r[pred_key]) for r in rows])
            m_col = binary_metrics(y_true, yp_col, scores)
            # (ii) from scores at the stored fitted threshold
            yp_thr = (scores >= thr).astype(int) if thr is not None else None
            m_thr = binary_metrics(y_true, yp_thr, scores) if yp_thr is not None else None
            # (iii) from scores at 0.5
            yp_05 = (scores >= 0.5).astype(int)
            m_05 = binary_metrics(y_true, yp_05, scores)
            scope = f"{fusion}_fitted_thr_{thr}"
            is_headline = (fusion == "d_weighted")
            for metric in ("accuracy", "precision", "recall", "f1",
                           "false_positive_rate"):
                stored_v = stored.get(metric)
                rec_v = m_thr[metric] if m_thr else None
                # the stored fitted-threshold metrics should match the
                # score>=threshold recomputation; the pred-column version is
                # reported in the note when it differs.
                status = classify(rec_v - stored_v) if (rec_v is not None and stored_v is not None) else "not_reproducible"
                add("multimodal", model, scope, metric, n_test,
                    paper.get(metric) if is_headline else None,
                    "results/RESULTS.md:52" if (is_headline and metric in paper) else None,
                    stored_v, f"{rel} test_metrics.{fusion}", rec_v, status,
                    f"pred-column recomputation {metric}={m_col[metric]:.6f}; "
                    f"score>=0.5 recomputation {metric}={m_05[metric]:.6f} "
                    f"(stored @0.5 block: "
                    f"{d['test_metrics_at_0_5'][fusion].get(metric)}). "
                    + ("score_d_weighted is stored rounded to 4 dp in rows, so "
                       "threshold/ROC recomputation for d_weighted carries a "
                       "rounding caveat." if fusion == "d_weighted" else ""),
                    [rel])
            # ROC-AUC (score-based; d_weighted scores are 4-dp rounded in rows)
            stored_auc = stored.get("roc_auc")
            rec_auc = m_thr["roc_auc"] if m_thr else None
            tol = 5e-4 if fusion == "d_weighted" else 5e-5
            st = classify(rec_auc - stored_auc, tol_round=tol) if (rec_auc is not None and stored_auc is not None) else "not_reproducible"
            add("multimodal", model, scope, "roc_auc", n_test, None, None,
                stored_auc, f"{rel} test_metrics.{fusion}", rec_auc, st,
                "ROC-AUC recomputed from per-row scores"
                + (" (4-dp rounded for d_weighted; tolerance widened to 5e-4)."
                   if fusion == "d_weighted" else "."),
                [rel])
            cm_match = m_thr["confusion_matrix"] == stored["confusion_matrix"]
            add("multimodal", model, scope, "confusion_matrix", n_test, None, None,
                None, f"{rel} test_metrics.{fusion}", None,
                "reproduced_exact" if cm_match else "differs",
                f"stored {stored['confusion_matrix']} recomputed "
                f"{m_thr['confusion_matrix']} (pred-column CM "
                f"{m_col['confusion_matrix']})", [rel])
            # @0.5 block check
            stored05 = d["test_metrics_at_0_5"].get(fusion, {})
            for metric in ("accuracy", "precision", "recall", "f1"):
                if metric in stored05:
                    add("multimodal", model, f"{fusion}_at_0.5", metric, n_test,
                        None, None, stored05[metric],
                        f"{rel} test_metrics_at_0_5.{fusion}", m_05[metric],
                        classify(m_05[metric] - stored05[metric]),
                        "Recomputed from per-row scores >= 0.5.", [rel])

    out = {
        "generated_by": "results/reproducibility_phase1/recompute_metrics.py (Stage B, Phase 1)",
        "repo_head": "6a23709 (branch feature/multimodal-baselines)",
        "method": "Metrics recomputed from stored predictions (embedded y_pred/y_prob, "
                  ".npy arrays, OOD CSVs, multimodal per-row scores) against labels "
                  "rebuilt with the repo's own load_splits; formulas implemented "
                  "independently in this script. No training, no model loading, "
                  "no checkpoint substitution. Paper values are the 4-dp figures "
                  "printed in results/RESULTS.md (and PAPER_CORRECTIONS.md:9).",
        "n_records": len(RECORDS),
        "records": RECORDS,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "reproduction_results.json").write_text(json.dumps(out, indent=2))
    (OUT_DIR / "recompute_log.txt").write_text("\n".join(log) + "\n")
    # console summary
    from collections import Counter
    print("\n".join(log))
    print(f"\nrecords: {len(RECORDS)}")
    print("by status:", dict(Counter(r["status"] for r in RECORDS)))
    print("by category:", dict(Counter(r["category"] for r in RECORDS)))
    worst = sorted((r for r in RECORDS if r["diff_recomputed_minus_stored"] is not None),
                   key=lambda r: -abs(r["diff_recomputed_minus_stored"]))[:15]
    print("\nlargest |recomputed - stored| diffs:")
    for r in worst:
        print(f"  {r['id']}: stored={r['stored_value']} recomputed={r['recomputed_value']} "
              f"diff={r['diff_recomputed_minus_stored']:.3g} status={r['status']}")
    print("\nnon-reproduced records:")
    for r in RECORDS:
        if r["status"] in ("differs", "not_reproducible", "invalid_aggregate"):
            print(f"  {r['id']}: status={r['status']} stored={r['stored_value']} "
                  f"recomputed={r['recomputed_value']} notes={r['notes'][:160]}")


if __name__ == "__main__":
    main()
