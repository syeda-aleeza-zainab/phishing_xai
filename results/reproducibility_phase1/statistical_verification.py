"""Stage C (Phase 1) — independent statistical verification.

Read-only analysis. Reads already-saved per-example test predictions and
labels; writes ONLY into results/reproducibility_phase1/. No training, no
model code, no dataset, no historical record is modified.

What this script does, independently of results/paper_audit/bootstrap_precision.py:
  1. Rebuilds the test labels a second way (directly from results/splits.json
     test_indices + the deduplicated frame from phishing_xai.data, NOT via
     baselines.load_splits) and cross-checks the two label arrays agree.
  2. Verifies every y_pred used reproduces its stored precision/recall/F1
     to < 1e-9 (a mismatch aborts that comparison).
  3. Re-runs the paired bootstrap with the SAME resampling scheme the audit
     used (numpy RandomState(42).randint, fresh stream per comparison,
     10,000 resamples, same indices for both models) and compares the
     resulting CIs with results/paper_audit/bootstrap_precision_results.json
     to < 1e-9 (exact reproduction check).
  4. Re-runs the same comparisons with an INDEPENDENT RNG stream
     (numpy default_rng(42).integers) to confirm the CIs are not an
     artefact of one particular resample stream (Monte-Carlo agreement).
  5. Recomputes McNemar b/c/p independently (chi-square with continuity
     correction; exact two-sided binomial when b+c < 25) and compares with
     the audit file and with the values stored in baseline_results.json.
  6. Computes the MISSING direct DistilBERT-vs-SVC paired comparison
     (seed 42, same procedure, both RNG schemes).
  7. Compares the paper's quoted CIs (transcribed from the frozen 15-page
     IEEE PDF, ~/workspace/your_files/Phishing_XAI_IEEE_Report.pdf) with
     the recomputed CIs.

Positive class: label 1 = "Phishing Email" (src/phishing_xai/data.py
LABEL_MAP: {"Phishing Email": 1, "Safe Email": 0}). Precision is
phishing-class precision throughout. Direction is always
comparator minus reference, stated explicitly per comparison.

Usage (from the repo root; writes only into results/reproducibility_phase1/):
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \\
        results/reproducibility_phase1/statistical_verification.py
"""

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/home/hatch/workspace/phishing_xai_impl")
OUT_DIR = REPO / "results" / "reproducibility_phase1"
AUDIT_JSON = REPO / "results" / "paper_audit" / "bootstrap_precision_results.json"
BASELINE_JSON = REPO / "results" / "baselines" / "baseline_results.json"

N_RESAMPLES = 10_000
SEED = 42
TOL_METRIC = 1e-9       # y_pred must reproduce stored P/R/F1 within this
TOL_EXACT = 1e-9        # exact-scheme bootstrap must match the audit file
TOL_MC = 0.002          # independent-RNG CI endpoints must agree within this (proportions)

sys.path.insert(0, str(REPO / "src"))
from phishing_xai.data import load_data, deduplicate_data  # noqa: E402
from phishing_xai.baselines import load_splits  # noqa: E402


def precision(y_true, y_pred):
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    return tp / (tp + fp) if tp + fp > 0 else 0.0


def recall(y_true, y_pred):
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    return tp / (tp + fn) if tp + fn > 0 else 0.0


def f1(y_true, y_pred):
    p, r = precision(y_true, y_pred), recall(y_true, y_pred)
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def paired_bootstrap(y_true, pred_a, pred_b, n_resamples=N_RESAMPLES,
                     seed=SEED, rng_kind="legacy"):
    """Paired bootstrap CI for precision(B) - precision(A).

    rng_kind="legacy": numpy RandomState(seed).randint (the audit's scheme,
    same as the repo's own bootstrap functions). rng_kind="independent":
    numpy default_rng(seed).integers — a different stream, used only as a
    Monte-Carlo stability check.
    """
    n = len(y_true)
    if rng_kind == "legacy":
        rng = np.random.RandomState(seed)
        draw = lambda: rng.randint(0, n, size=n)  # noqa: E731
    elif rng_kind == "independent":
        rng = np.random.default_rng(seed)
        draw = lambda: rng.integers(0, n, size=n)  # noqa: E731
    else:
        raise ValueError(rng_kind)
    obs = precision(y_true, pred_b) - precision(y_true, pred_a)
    diffs = np.empty(n_resamples, dtype=float)
    degenerate = 0
    for i in range(n_resamples):
        idx = draw()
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
        "rng_kind": rng_kind,
    }


def mcnemar_independent(y_true, pred_a, pred_b):
    """Independent reimplementation of McNemar on paired errors.

    b = A wrong / B right; c = A right / B wrong. Chi-square with
    continuity correction; exact two-sided binomial when b+c < 25.
    """
    from scipy.stats import binomtest, chi2

    a_wrong = np.asarray(pred_a) != np.asarray(y_true)
    b_wrong = np.asarray(pred_b) != np.asarray(y_true)
    b = int((a_wrong & ~b_wrong).sum())
    c = int((~a_wrong & b_wrong).sum())
    n_disc = b + c
    if n_disc == 0:
        return {"b": b, "c": c, "statistic": 0.0, "p_value": 1.0}
    stat = float((abs(b - c) - 1.0) ** 2 / n_disc)
    if n_disc < 25:
        p = float(binomtest(min(b, c), n_disc, 0.5,
                            alternative="two-sided").pvalue)
    else:
        p = float(chi2.sf(stat, 1))
    return {"b": b, "c": c, "statistic": stat, "p_value": p}


def get_pred(doc, model, seed):
    for entry in doc["models"][model]["per_seed"]:
        if entry["seed"] == seed and entry.get("y_pred") is not None:
            return np.asarray(entry["y_pred"], dtype=int), entry
    raise KeyError(f"no y_pred for {model} seed {seed}")


def main():
    # --- 1. labels, rebuilt two independent ways -------------------------
    df = load_data(REPO / "data" / "Phishing_Email.csv")
    df = deduplicate_data(df, text_col="clean_text", label_col="label")
    df = df.reset_index(drop=True)
    df["email_id"] = df.index
    manifest = json.loads((REPO / "results" / "splits.json").read_text())
    test_ids = set(manifest["test_indices"])
    y_direct = df[df["email_id"].isin(test_ids)]["label"].to_numpy(dtype=int)
    splits = load_splits(data_path=REPO / "data" / "Phishing_Email.csv",
                         splits_path=REPO / "results" / "splits.json", seed=42)
    y_load = splits["test"]["label"].to_numpy(dtype=int)
    labels = {
        "n_test_direct_rebuild": int(len(y_direct)),
        "n_test_load_splits": int(len(y_load)),
        "n_test_positives_label1_phishing": int(y_direct.sum()),
        "n_test_negatives_label0_safe": int((y_direct == 0).sum()),
        "direct_rebuild_equals_load_splits": bool((y_direct == y_load).all()),
        "positive_class": "label 1 = Phishing Email (data.py LABEL_MAP)",
    }
    assert len(y_direct) == 3495 and int(y_direct.sum()) == 1322
    assert labels["direct_rebuild_equals_load_splits"]
    y_true = y_direct

    doc = json.loads(BASELINE_JSON.read_text())
    audit = json.loads(AUDIT_JSON.read_text())
    audit_by_id = {c["id"]: c for c in audit["comparisons"]}

    # --- 2. verify every y_pred reproduces its stored metrics ------------
    preds = {}
    verification = {}
    for model, seed in [("roberta_eval", 42), ("tfidf_svm", 42),
                        ("tfidf_lr", 42), ("tfidf_lr", 1),
                        ("distilbert", 42), ("bilstm", 42), ("cnn", 42)]:
        pred, entry = get_pred(doc, model, seed)
        preds[(model, seed)] = pred
        stored = entry["metrics"]
        p, r, f = precision(y_true, pred), recall(y_true, pred), f1(y_true, pred)
        ok = (abs(p - stored["precision"]) < TOL_METRIC
              and abs(r - stored["recall"]) < TOL_METRIC
              and abs(f - stored["f1"]) < TOL_METRIC)
        verification[f"{model}_seed{seed}"] = {
            "n": int(len(pred)),
            "precision_recomputed": p, "precision_stored": stored["precision"],
            "recall_recomputed": r, "recall_stored": stored["recall"],
            "f1_recomputed": f, "f1_stored": stored["f1"],
            "reproduces_stored_metrics": bool(ok),
        }
        assert ok, f"{model} seed {seed} y_pred does NOT reproduce stored metrics"
    # DistilBERT cross-check: standalone .npy equals embedded y_pred.
    distil_npy = np.load(REPO / "results" / "distilbert" / "seed_42" / "test_pred.npy")
    verification["distilbert_seed42_npy_equals_embedded_y_pred"] = bool(
        (distil_npy == preds[("distilbert", 42)]).all())

    # --- 3-5. re-run every audit comparison ------------------------------
    # Paper-quoted CIs (percentage points), transcribed from the frozen
    # 15-page IEEE PDF (Phishing_XAI_IEEE_Report.pdf), §V-B / verdict text.
    paper_quoted_pp = {
        "tfidf_svm_vs_roberta": (0.44, 2.17),
        "tfidf_lr_seed42_vs_roberta": (-0.73, 1.07),
        "distilbert_seed42_vs_roberta": (0.96, 2.64),
        "tfidf_svm_vs_bilstm": (0.30, 2.06),
    }
    comparisons_spec = [
        ("tfidf_svm_vs_roberta", "tfidf_svm", 42, "roberta_eval", 42),
        ("tfidf_lr_seed42_vs_roberta", "tfidf_lr", 42, "roberta_eval", 42),
        ("distilbert_seed42_vs_roberta", "distilbert", 42, "roberta_eval", 42),
        ("bilstm_vs_roberta", "bilstm", 42, "roberta_eval", 42),
        ("cnn_vs_roberta", "cnn", 42, "roberta_eval", 42),
        ("tfidf_svm_vs_bilstm", "tfidf_svm", 42, "bilstm", 42),
        ("tfidf_lr_seed1_vs_roberta", "tfidf_lr", 1, "roberta_eval", 42),
        # NEW: the missing direct comparison (both seed-42 y_pred exist).
        ("distilbert_seed42_vs_tfidf_svm_seed42", "distilbert", 42,
         "tfidf_svm", 42),
    ]
    comparisons = []
    for comp_id, model_b, seed_b, model_a, seed_a in comparisons_spec:
        pred_a, pred_b = preds[(model_a, seed_a)], preds[(model_b, seed_b)]
        boot_exact = paired_bootstrap(y_true, pred_a, pred_b, rng_kind="legacy")
        boot_indep = paired_bootstrap(y_true, pred_a, pred_b, rng_kind="independent")
        mc = mcnemar_independent(y_true, pred_a, pred_b)
        rec = {
            "id": comp_id,
            "model_a_reference": model_a, "seed_a": seed_a,
            "model_b_comparator": model_b, "seed_b": seed_b,
            "direction": f"precision({model_b}, seed {seed_b}) minus "
                         f"precision({model_a}, seed {seed_a})",
            "n": 3495,
            "positive_class": "label 1 = phishing",
            "precision_a": precision(y_true, pred_a),
            "precision_b": precision(y_true, pred_b),
            "observed_diff_b_minus_a": boot_exact["observed_diff"],
            "bootstrap_exact_scheme": boot_exact,
            "bootstrap_independent_rng": boot_indep,
            "ci_excludes_0_exact": bool(boot_exact["ci_low"] > 0
                                        or boot_exact["ci_high"] < 0),
            "mcnemar_recomputed_independent": mc,
            "prediction_files_used": [
                f"results/baselines/baseline_results.json models.{model_a}"
                f".per_seed[seed={seed_a}].y_pred",
                f"results/baselines/baseline_results.json models.{model_b}"
                f".per_seed[seed={seed_b}].y_pred",
            ],
            "labels_source": "results/splits.json test_indices + "
                             "data/Phishing_Email.csv (direct rebuild, "
                             "cross-checked against load_splits)",
            "status": "computed",
        }
        prior = audit_by_id.get(comp_id)
        if prior is not None:
            pb = prior["bootstrap"]
            rec["audit_file_bootstrap"] = pb
            rec["exact_reproduction"] = {
                "ci_low_abs_diff": abs(boot_exact["ci_low"] - pb["ci_low"]),
                "ci_high_abs_diff": abs(boot_exact["ci_high"] - pb["ci_high"]),
                "observed_diff_abs_diff": abs(boot_exact["observed_diff"]
                                              - pb["observed_diff"]),
                "reproduces_audit_exactly": bool(
                    abs(boot_exact["ci_low"] - pb["ci_low"]) < TOL_EXACT
                    and abs(boot_exact["ci_high"] - pb["ci_high"]) < TOL_EXACT
                    and abs(boot_exact["observed_diff"]
                            - pb["observed_diff"]) < TOL_EXACT),
            }
            pm = prior["mcnemar_recomputed"]
            rec["mcnemar_matches_audit_file"] = bool(
                mc["b"] == pm["b"] and mc["c"] == pm["c"]
                and abs(mc["p_value"] - pm["p_value"]) < 1e-9)
            rec["mcnemar_p_value_stored_in_baseline_results"] = (
                prior.get("mcnemar_p_value_stored_in_baseline_results"))
        else:
            rec["audit_file_bootstrap"] = None
            rec["exact_reproduction"] = None
            rec["mcnemar_matches_audit_file"] = None
            rec["mcnemar_p_value_stored_in_baseline_results"] = None
            rec["note"] = ("NEW comparison computed in this Stage C run; "
                           "absent from results/paper_audit/"
                           "bootstrap_precision_results.json.")
        rec["independent_rng_agreement"] = {
            "ci_low_abs_diff": abs(boot_indep["ci_low"] - boot_exact["ci_low"]),
            "ci_high_abs_diff": abs(boot_indep["ci_high"] - boot_exact["ci_high"]),
            "agrees_within_mc_tolerance": bool(
                abs(boot_indep["ci_low"] - boot_exact["ci_low"]) < TOL_MC
                and abs(boot_indep["ci_high"] - boot_exact["ci_high"]) < TOL_MC),
        }
        if comp_id in paper_quoted_pp:
            qlo, qhi = paper_quoted_pp[comp_id]
            rec["paper_quoted_ci_points"] = [qlo, qhi]
            rec["paper_quote_matches_recomputed"] = bool(
                abs(boot_exact["ci_low"] * 100 - qlo) < 0.005
                and abs(boot_exact["ci_high"] * 100 - qhi) < 0.005)
        comparisons.append(rec)
        print(f"{comp_id}: obs {boot_exact['observed_diff']*100:+.2f} pts | "
              f"exact CI [{boot_exact['ci_low']*100:+.2f}, "
              f"{boot_exact['ci_high']*100:+.2f}] | indep CI "
              f"[{boot_indep['ci_low']*100:+.2f}, {boot_indep['ci_high']*100:+.2f}] | "
              f"excl0={rec['ci_excludes_0_exact']} | McNemar p={mc['p_value']:.4g}")

    out = {
        "title": "Stage C (Phase 1) — independent statistical verification",
        "method": "Independent reimplementation. Paired bootstrap of "
                  "precision(B) - precision(A), 10,000 resamples, seed 42, "
                  "same resample indices for both models. Exact-scheme run "
                  "uses numpy RandomState(42).randint (the audit's scheme); "
                  "a second run uses numpy default_rng(42).integers as a "
                  "Monte-Carlo stability check. 95% percentile CI. "
                  "Precision is phishing-class precision (label 1).",
        "n_test": 3495,
        "n_resamples": N_RESAMPLES,
        "seed": SEED,
        "labels_verification": labels,
        "predictions_verification": verification,
        "comparisons": comparisons,
        "caveat_seed42_vs_3seed_mean": "RoBERTa ran once (seed 42). "
            "DistilBERT / TF-IDF+SVC / TF-IDF+LR / BiLSTM paper headline "
            "precisions are 3-seed means. Every CI here is a seed-42 paired "
            "comparison only; it is NOT a CI on a 3-seed-mean difference, "
            "and no paired CI on 3-seed-mean precision differences exists "
            "because RoBERTa has no second seed.",
        "mcnemar_note": "McNemar p-values are recomputed here for the "
            "inventory only. McNemar tests paired classification errors; "
            "it is never used as evidence about a precision difference.",
    }
    out_path = OUT_DIR / "statistical_verification.json"
    out_path.write_text(json.dumps(out, indent=1))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
