"""Paired bootstrap confidence intervals for TEXT precision differences.

Paper-audit Task 1 (McNemar / precision). Read-only analysis: this script
reads already-saved per-example test predictions and labels, and writes its
outputs ONLY into this directory (results/paper_audit/).

Question
--------
The paper attaches McNemar p-values to precision-difference claims (e.g.
"TF-IDF+SVC reaches 0.9820 against RoBERTa's 0.9690 (McNemar p = 0.2530)").
McNemar tests paired classification ERRORS only; it cannot test whether one
model's PRECISION is higher than another's. The correct paired evidence for
a precision difference is a paired bootstrap CI on that difference: resample
the same test examples for both models, recompute both precisions, and take
the distribution of the difference.

Method
------
- Labels: canonical test split rebuilt with the repo's own
  ``phishing_xai.baselines.load_splits`` (data/Phishing_Email.csv +
  results/splits.json). n = 3,495 (1,322 phishing / 2,173 safe).
- Predictions: per-example ``y_pred`` embedded in
  results/baselines/baseline_results.json, models.<model>.per_seed[seed].y_pred.
  Seed 42 throughout (the paper's RoBERTa is single-seed 42). Before any
  bootstrap, each y_pred is verified to reproduce its stored per-seed
  precision/recall/F1 to <1e-9; a mismatch would abort that comparison.
- Bootstrap: 10,000 resamples with replacement, seed 42, using the same
  resampling scheme as the repo's own bootstrap functions
  (``numpy.random.RandomState(42).randint``). For each resample the SAME
  indices are used for both models (paired), precision is recomputed for
  each, and the difference (comparator minus RoBERTa) is recorded.
  Reported: observed difference, bootstrap mean difference, 95% percentile
  CI [2.5%, 97.5%], and the fraction of resamples in which the difference
  is <= 0 (descriptive only -- it is NOT a p-value).
- McNemar b/c/p are recomputed with the repo's own ``mcnemar_test`` for
  the inventory only; they are never used as evidence about precision.

IMPORTANT CAVEAT (stated in every output)
------------------------------------------
The paper's headline precisions for DistilBERT (0.9890), TF-IDF+SVC
(0.9820), TF-IDF+LR (0.9701) and BiLSTM (0.9719) are THREE-SEED MEANS,
while RoBERTa (0.9690) is single-seed 42. A seed-42 paired bootstrap
compares seed-42 models only. It is NOT a confidence interval on the
3-seed-mean difference, and it must never be quoted as one.

Provenance notes (verified 2026-12-02, see the .md for detail)
--------------------------------------------------------------
- The paper's quoted LR McNemar p = 0.3491 was computed with LR *seed 1*
  predictions (reference_seed 1 in baseline_results.json); LR seed 42
  gives p = 0.0771. Both pairings are bootstrapped below; the seed-42
  pairing is primary.
- In-repo BiLSTM/DistilBERT seed-42 y_pred differ from the Stage D
  download's own files (75 / 58 positions) and match results_v7 instead;
  the in-repo arrays are used because they are the ones that reproduce
  the paper's stored seed-42 metrics.
- The paper's SVC-vs-BiLSTM p = 3.64e-08 and SVC-vs-LR p = 0.00041 come
  from the exact-binomial McNemar in results/paired_mcnemar_seed42.json,
  not from the repo's chi-square-with-continuity-correction mcnemar_test
  (which gives 9.64e-08 and 0.00053 for the same b/c). Same conclusion,
  different variant; the paper does not say which variant it uses where.

Usage (from the repo root; writes only into results/paper_audit/):
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python results/paper_audit/bootstrap_precision.py
"""

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/home/hatch/workspace/phishing_xai_impl")
AUDIT_DIR = REPO / "results" / "paper_audit"
BASELINE_JSON = REPO / "results" / "baselines" / "baseline_results.json"

N_RESAMPLES = 10_000
SEED = 42

sys.path.insert(0, str(REPO / "src"))
from phishing_xai.baselines import load_splits, mcnemar_test  # noqa: E402


def precision(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    if tp + fp == 0:
        return 0.0
    return tp / (tp + fp)


def recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    if tp + fn == 0:
        return 0.0
    return tp / (tp + fn)


def f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    p, r = precision(y_true, y_pred), recall(y_true, y_pred)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def get_pred(doc: dict, model: str, seed: int) -> tuple[np.ndarray, dict]:
    for entry in doc["models"][model]["per_seed"]:
        if entry["seed"] == seed and entry.get("y_pred") is not None:
            return np.asarray(entry["y_pred"], dtype=int), entry
    raise KeyError(f"no y_pred for {model} seed {seed} in {BASELINE_JSON}")


def paired_bootstrap_precision_diff(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> dict:
    """Paired bootstrap CI for precision(B) - precision(A).

    Same resample indices for both models. Returns observed difference,
    bootstrap mean, 95% percentile CI, fraction of resamples with
    diff <= 0 (descriptive, NOT a p-value), and degenerate-resample count.
    """
    n = len(y_true)
    rng = np.random.RandomState(seed)
    obs = precision(y_true, pred_b) - precision(y_true, pred_a)
    diffs = np.empty(n_resamples, dtype=float)
    degenerate = 0
    for i in range(n_resamples):
        idx = rng.randint(0, n, size=n)
        yt, pa, pb = y_true[idx], pred_a[idx], pred_b[idx]
        tp_a = int(((pa == 1) & (yt == 1)).sum())
        fp_a = int(((pa == 1) & (yt == 0)).sum())
        tp_b = int(((pb == 1) & (yt == 1)).sum())
        fp_b = int(((pb == 1) & (yt == 0)).sum())
        if tp_a + fp_a == 0 or tp_b + fp_b == 0:
            degenerate += 1
        prec_a = tp_a / (tp_a + fp_a) if tp_a + fp_a > 0 else 0.0
        prec_b = tp_b / (tp_b + fp_b) if tp_b + fp_b > 0 else 0.0
        diffs[i] = prec_b - prec_a
    return {
        "observed_diff": float(obs),
        "bootstrap_mean_diff": float(diffs.mean()),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "frac_diff_le_0": float((diffs <= 0).mean()),
        "degenerate_resamples": int(degenerate),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
    }


def main() -> None:
    splits = load_splits(
        data_path=REPO / "data" / "Phishing_Email.csv",
        splits_path=REPO / "results" / "splits.json",
        seed=42,
    )
    y_true = splits["test"]["label"].to_numpy(dtype=int)
    n = len(y_true)
    assert n == 3495, f"unexpected test n={n}"
    assert int(y_true.sum()) == 1322, "unexpected test positives"

    doc = json.loads(BASELINE_JSON.read_text())

    # --- verification: every y_pred reproduces its stored metrics -------
    verification = {}
    models_used = ["roberta_eval", "tfidf_svm", "tfidf_lr", "distilbert",
                   "bilstm", "cnn"]
    preds: dict[tuple[str, int], np.ndarray] = {}
    for model in models_used:
        seeds = [42] + ([1] if model == "tfidf_lr" else [])
        for seed in seeds:
            pred, entry = get_pred(doc, model, seed)
            preds[(model, seed)] = pred
            stored = entry["metrics"]
            check = {
                "n": int(len(pred)),
                "precision_recomputed": precision(y_true, pred),
                "precision_stored": stored["precision"],
                "recall_recomputed": recall(y_true, pred),
                "recall_stored": stored["recall"],
                "f1_recomputed": f1(y_true, pred),
                "f1_stored": stored["f1"],
                "reproduces_stored_metrics": bool(
                    abs(precision(y_true, pred) - stored["precision"]) < 1e-9
                    and abs(recall(y_true, pred) - stored["recall"]) < 1e-9
                    and abs(f1(y_true, pred) - stored["f1"]) < 1e-9
                ),
            }
            verification[f"{model}_seed{seed}"] = check
            assert check["reproduces_stored_metrics"], (
                f"{model} seed {seed} y_pred does NOT reproduce stored metrics"
            )

    # RoBERTa y_pred is a single evaluation copied across seed entries.
    verification["roberta_identical_across_seeds_42_1_7"] = bool(
        all(
            (preds[("roberta_eval", 42)] == get_pred(doc, "roberta_eval", s)[0]).all()
            for s in (1, 7)
        )
    )

    # Cross-check: in-repo DistilBERT seed-42 .npy equals the embedded y_pred.
    distil_npy = np.load(REPO / "results" / "distilbert" / "seed_42" / "test_pred.npy")
    verification["distilbert_seed42_npy_equals_embedded_y_pred"] = bool(
        (distil_npy == preds[("distilbert", 42)]).all()
    )

    # --- comparisons: (comparator, comparator seed) vs RoBERTa seed 42 --
    # observed precisions are seed-42 values; the paper's headline values
    # for the comparators are 3-seed means (recorded separately below).
    headline_3seed_mean = {
        "tfidf_svm": 0.9820,
        "tfidf_lr": 0.9701,
        "distilbert": 0.9890,
        "bilstm": 0.9719,
        "cnn": 0.9732,  # single seed; no mean exists
    }
    comparisons_spec = [
        ("tfidf_svm_vs_roberta", "tfidf_svm", 42, "roberta_eval", 42),
        ("tfidf_lr_seed42_vs_roberta", "tfidf_lr", 42, "roberta_eval", 42),
        ("distilbert_seed42_vs_roberta", "distilbert", 42, "roberta_eval", 42),
        ("bilstm_vs_roberta", "bilstm", 42, "roberta_eval", 42),
        ("cnn_vs_roberta", "cnn", 42, "roberta_eval", 42),
        # Extra: the verdict attaches McNemar p = 3.64e-08 to a precision
        # gap between SVC and BiLSTM, so that pair gets a bootstrap too.
        ("tfidf_svm_vs_bilstm", "tfidf_svm", 42, "bilstm", 42),
        # Sensitivity: the paper's quoted LR p = 0.3491 pairs RoBERTa
        # seed 42 with LR *seed 1* (reference_seed 1), not seed 42.
        ("tfidf_lr_seed1_vs_roberta", "tfidf_lr", 1, "roberta_eval", 42),
    ]

    comparisons = []
    for comp_id, model_b, seed_b, model_a, seed_a in comparisons_spec:
        pred_a = preds[(model_a, seed_a)]
        pred_b = preds[(model_b, seed_b)]
        boot = paired_bootstrap_precision_diff(y_true, pred_a, pred_b)
        mc = mcnemar_test(y_true, pred_a, pred_b)
        stored_mc = doc.get("comparisons_vs_roberta", {}).get(model_b, {})
        stored_mc = stored_mc.get("mcnemar_vs_roberta", {}) if model_a == "roberta_eval" else {}
        comparisons.append({
            "id": comp_id,
            "model_a_reference": model_a,
            "seed_a": seed_a,
            "model_b_comparator": model_b,
            "seed_b": seed_b,
            "n": n,
            "precision_a_seed42": precision(y_true, pred_a),
            "precision_b_seed42": precision(y_true, pred_b),
            "precision_b_paper_headline": headline_3seed_mean.get(model_b),
            "precision_b_headline_is_3seed_mean": model_b in
                ("tfidf_svm", "tfidf_lr", "distilbert", "bilstm"),
            "observed_diff_b_minus_a": boot["observed_diff"],
            "bootstrap": boot,
            "ci_excludes_0": bool(boot["ci_low"] > 0 or boot["ci_high"] < 0),
            "mcnemar_recomputed": {
                "b": mc["b"], "c": mc["c"],
                "statistic": mc["statistic"], "p_value": mc["p_value"],
                "convention": "b = A wrong / B right; c = A right / B wrong; "
                              "chi-square with continuity correction, exact "
                              "binomial when b+c < 25 (repo mcnemar_test)",
            },
            "mcnemar_p_value_stored_in_baseline_results": stored_mc.get("p_value"),
            "mcnemar_b_c_stored": [stored_mc.get("b"), stored_mc.get("c")]
                if stored_mc else None,
            "prediction_files_used": [
                f"results/baselines/baseline_results.json "
                f"models.{model_a}.per_seed[seed={seed_a}].y_pred",
                f"results/baselines/baseline_results.json "
                f"models.{model_b}.per_seed[seed={seed_b}].y_pred",
            ],
            "labels_source": "results/splits.json test_indices via "
                             "phishing_xai.baselines.load_splits on "
                             "data/Phishing_Email.csv",
            "conclusive": True,
            "conclusive_basis": "paired per-example predictions on the same "
                                "3,495 test examples for both models; "
                                "10,000-resample paired bootstrap CI computed.",
            "caveat": "Seed-42 comparison only. The paper's headline "
                      "precisions for TF-IDF+SVC, TF-IDF+LR, DistilBERT and "
                      "BiLSTM are 3-seed means; this CI is NOT a CI on the "
                      "3-seed-mean difference and must not be quoted as one.",
        })

    results = {
        "title": "Paired bootstrap CIs for text-test precision differences "
                 "(paper audit, Task 1)",
        "method": "Paired bootstrap of precision(B) - precision(A): 10,000 "
                  "resamples with replacement, seed 42, same resample "
                  "indices for both models (RandomState(42).randint, same "
                  "scheme as the repo's bootstrap functions). 95% "
                  "percentile CI. Precision is phishing-class precision.",
        "n_test": n,
        "n_test_positives": int(y_true.sum()),
        "n_test_negatives": int((y_true == 0).sum()),
        "n_resamples": N_RESAMPLES,
        "seed": SEED,
        "predictions_source": "results/baselines/baseline_results.json "
                              "(per-seed y_pred embedded in the JSON)",
        "labels_source": "results/splits.json + data/Phishing_Email.csv via "
                         "phishing_xai.baselines.load_splits",
        "verification": verification,
        "comparisons": comparisons,
        "caveat_seed42_vs_3seed_mean": "RoBERTa is single-seed 42. "
            "DistilBERT / TF-IDF+SVC / TF-IDF+LR / BiLSTM headline "
            "precisions in the paper are 3-seed means. Every CI below is a "
            "seed-42 paired comparison only; it does not test the "
            "3-seed-mean difference.",
        "mcnemar_note": "McNemar p-values are recomputed here for the "
            "inventory only. McNemar tests paired classification errors; it "
            "is not evidence about a precision difference and is never used "
            "as such in this audit.",
    }

    out_json = AUDIT_DIR / "bootstrap_precision_results.json"
    out_json.write_text(json.dumps(results, indent=1))
    print(f"wrote {out_json}")
    for comp in comparisons:
        b = comp["bootstrap"]
        print(
            f"{comp['id']}: obs diff {comp['observed_diff_b_minus_a']:+.4f} | "
            f"95% CI [{b['ci_low']:+.4f}, {b['ci_high']:+.4f}] | "
            f"excludes 0: {comp['ci_excludes_0']} | "
            f"McNemar p={comp['mcnemar_recomputed']['p_value']:.4g}"
        )


if __name__ == "__main__":
    main()
