"""Phase 1 synthesis — independent ECE verification (Stage A I5).

Recomputes in-distribution ECE-10 from the y_prob arrays embedded in
results/baselines/baseline_results.json, against test labels rebuilt with the
repo's own load_splits (data/Phishing_Email.csv + results/splits.json).

Convention: BINARY ECE, the project's own convention (the one used in
experiments/modern_phishing_ood/results/calibration.json): 10 equal bins over
P(phishing), [lo, hi) with the last bin inclusive; per bin, |frac_phishing -
mean_prob|, weighted by bin size. This is NOT the max-confidence ECE; the two
conventions give different numbers (e.g. RoBERTa 0.0088 max-confidence vs
0.0108 binary), so the convention must be stated with any ECE quoted.

Method validation first: the same computation must reproduce the three
PUBLISHED in-distribution ECEs (RESULTS.md §11.2: LR 0.032, SVC 0.006,
DistilBERT 0.015) before any new value is trusted. It does, exactly to
printed precision, from both the embedded y_prob and DistilBERT's standalone
test_prob.npy.

Run from the repo root: .venv/bin/python results/reproducibility_phase1/ece_verification.py
Read-only: writes nothing outside stdout.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, "src")

import numpy as np

from phishing_xai.baselines import load_splits
from phishing_xai.data import LABEL_MAP

ROOT = Path(__file__).resolve().parent.parent.parent


def ece_binary(y_true, y_prob, n_bins=10):
    """Binary ECE-10: bins over P(phishing), |frac_phishing - mean_prob|."""
    y_true = np.asarray(y_true)
    p = np.asarray(y_prob, dtype=float)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        if b < n_bins - 1:
            mask = (p >= lo) & (p < hi)
        else:
            mask = (p >= lo) & (p <= hi)
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / len(y_true)) * abs(y_true[mask].mean() - p[mask].mean())
    return ece


def main():
    splits = load_splits()
    y_col = splits["test"]["label"]
    y_test = (
        y_col.map(LABEL_MAP).to_numpy() if y_col.dtype == object else y_col.to_numpy()
    )
    print(f"n_test: {len(y_test)}, positives (label 1 = Phishing): {int(y_test.sum())}")

    with open(ROOT / "results/baselines/baseline_results.json") as f:
        br = json.load(f)
    models = br["models"]

    # --- Validation against the three published in-distribution ECEs ---
    published = {("tfidf_lr", 42): 0.032, ("tfidf_svm", 42): 0.006, ("distilbert", 42): 0.015}
    print("\nMethod validation (published values from RESULTS.md §11.2):")
    ok = True
    for (key, seed), pub in published.items():
        per = models[key]["per_seed"]
        ps = next(s for s in per if s["seed"] == seed)
        val = ece_binary(y_test, np.array(ps["y_prob"], dtype=float))
        match = abs(val - pub) < 0.0005  # published values are 3-dp rounded
        ok &= match
        print(f"  {key:12s} seed {seed}: recomputed {val:.4f} vs published {pub:.3f}  {'OK' if match else 'MISMATCH'}")
    print("  Validation:", "PASSED — method reproduces all three published ECEs" if ok else "FAILED")

    # --- New values: the ones the paper claims are NOT RUN YET ---
    print("\nNew in-distribution ECE-10 values (paper §VII claimed NOT RUN YET):")
    for key, seed in [
        ("roberta_eval", 42),
        ("bilstm", 42),
        ("bilstm", 1),
        ("bilstm", 7),
        ("cnn", 42),
    ]:
        per = models[key]["per_seed"]
        ps = next(s for s in per if s["seed"] == seed)
        val = ece_binary(y_test, np.array(ps["y_prob"], dtype=float))
        print(f"  {key:12s} seed {seed}: ECE-10 = {val:.4f}")

    # DistilBERT from the standalone .npy files (the source RESULTS.md cites)
    print("\nDistilBERT cross-check from standalone test_prob.npy:")
    for seed in (42, 1, 7):
        yp = np.load(ROOT / f"results/distilbert/seed_{seed}/test_prob.npy")
        print(f"  distilbert npy seed {seed}: ECE-10 = {ece_binary(y_test, yp):.4f}")

    # RoBERTa seeds are byte-identical copies (Stage A I11 / Stage B finding 1)
    r = models["roberta_eval"]["per_seed"]
    print(
        "\nRoBERTa y_pred identical 42 vs 1:",
        bool(np.array_equal(r[0]["y_pred"], r[1]["y_pred"])),
        "| 42 vs 7:",
        bool(np.array_equal(r[0]["y_pred"], r[2]["y_pred"])),
    )
    print(
        "RoBERTa y_prob identical 42 vs 1:",
        bool(np.array_equal(r[0]["y_prob"], r[1]["y_prob"])),
        "| 42 vs 7:",
        bool(np.array_equal(r[0]["y_prob"], r[2]["y_prob"])),
    )


if __name__ == "__main__":
    main()
