"""Merge synthetic email batches, dedup, leakage-check vs test split, and split
into synthetic-train (augmentation) and synthetic-OOD-test (held out).

Generator: Muse model family (single generator family) via 4 subagent batches.
Split: stratified by label+category, seed 42, 50/50 per class.
Synthetic-OOD-test must NEVER be trained on or used for threshold fitting.
"""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
EXP = ROOT / "experiments" / "synthetic_ood"


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def main() -> None:
    rows = []
    for p in sorted((EXP / "raw").glob("gen_batch*.jsonl")):
        b = int(p.stem.replace("gen_batch", ""))
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                r["generator"] = "claude-model-family-subagent"
                r["batch"] = b
                r["text"] = (r["subject"] + "\n" + r["body"]).strip()
                rows.append(r)
    print(f"merged: {len(rows)}  labels={Counter(r['label'] for r in rows)}")
    print("categories:", dict(Counter(r["category"] for r in rows)))

    # exact dedup within synthetic (normalized subject+body)
    seen, deduped, exact_dups = {}, [], 0
    for r in rows:
        h = hashlib.md5(norm_text(r["text"]).encode()).hexdigest()
        if h in seen:
            exact_dups += 1
            continue
        seen[h] = r["id"]
        deduped.append(r)
    print(f"exact duplicates within synthetic removed: {exact_dups}; remaining {len(deduped)}")

    # near-duplicate check within synthetic + leakage vs original test split (TF-IDF cosine)
    from phishing_xai.data import deduplicate_data, load_data
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    df = deduplicate_data(load_data(ROOT / "data" / "Phishing_Email.csv"))
    splits = json.loads((ROOT / "results" / "splits.json").read_text())
    test_idx, train_idx, val_idx = splits["test_indices"], splits["train_indices"], splits["val_indices"]
    assert len(df) == 17513, len(df)
    for name, idx, n, lab in [("train", train_idx, 11215, {0: 7039, 1: 4176}),
                              ("val", val_idx, 2803, {0: 1765, 1: 1038}),
                              ("test", test_idx, 3495, {0: 2173, 1: 1322})]:
        sub = df.iloc[idx]
        assert len(sub) == n and Counter(sub["label"]) == Counter(lab), (name, len(sub), Counter(sub["label"]))
    print("split verification vs splits.json: OK (train 11215 / val 2803 / test 3495)")

    test_texts = df.iloc[test_idx]["clean_text"].tolist()
    test_hashes = {hashlib.md5(norm_text(t).encode()).hexdigest() for t in test_texts}
    exact_leak = [r["id"] for r in deduped
                  if hashlib.md5(norm_text(r["text"]).encode()).hexdigest() in test_hashes]
    print(f"exact normalized-text overlap with test split: {len(exact_leak)} {exact_leak}")

    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
    syn_texts = [norm_text(r["text"]) for r in deduped]
    X_syn = vec.fit_transform(syn_texts)
    # near-dup within synthetic
    S = cosine_similarity(X_syn)
    np.fill_diagonal(S, 0.0)
    max_within = S.max(axis=1)
    print(f"within-synthetic max cosine: mean={max_within.mean():.3f} p95={np.percentile(max_within,95):.3f} "
          f"max={max_within.max():.3f}; pairs>0.90: {int((S>0.90).sum()//2)}, pairs>0.80: {int((S>0.80).sum()//2)}")
    # leakage: synthetic vs test (fit vocab on synthetic; transform test)
    X_test = vec.transform([norm_text(t) for t in test_texts])
    # chunk to bound memory
    max_vs_test = np.zeros(len(deduped))
    for i in range(0, len(deduped), 100):
        sims = cosine_similarity(X_syn[i:i+100], X_test)
        max_vs_test[i:i+100] = sims.max(axis=1)
    print(f"synthetic-vs-test max cosine: mean={max_vs_test.mean():.3f} p95={np.percentile(max_vs_test,95):.3f} "
          f"max={max_vs_test.max():.3f}; >0.90: {int((max_vs_test>0.90).sum())}, >0.80: {int((max_vs_test>0.80).sum())}")
    for r, m in zip(deduped, max_vs_test):
        r["max_cosine_vs_test"] = round(float(m), 4)

    # stratified split by (label, category), seed 42, half to OOD-test
    rng = np.random.RandomState(42)
    train_rows, test_rows = [], []
    groups = {}
    for r in deduped:
        groups.setdefault((r["label"], r["category"]), []).append(r)
    for key in sorted(groups, key=str):
        g = groups[key][:]
        rng.shuffle(g)
        half = len(g) // 2
        for r in g[:half]:
            r["split"] = "synthetic_ood_test"
            test_rows.append(r)
        for r in g[half:]:
            r["split"] = "synthetic_train"
            train_rows.append(r)
    rng.shuffle(train_rows)
    rng.shuffle(test_rows)
    print(f"synthetic_train: {len(train_rows)} labels={Counter(r['label'] for r in train_rows)}")
    print(f"synthetic_ood_test: {len(test_rows)} labels={Counter(r['label'] for r in test_rows)}")

    def dump(rows_, path):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows_:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dump(train_rows, EXP / "synthetic_train.jsonl")
    dump(test_rows, EXP / "synthetic_ood_test.jsonl")
    dump(deduped, EXP / "synthetic_all.jsonl")

    words = [len(r["text"].split()) for r in deduped]
    meta = {
        "generator": "Muse model family (single generator family, 4 subagent batches)",
        "limitation": "Single-generator synthetic OOD; NOT real-world OOD; cross-generator evaluation with independent families remains future work.",
        "total_generated": len(rows),
        "exact_duplicates_removed": exact_dups,
        "total_retained": len(deduped),
        "label_counts": dict(Counter(str(r["label"]) for r in deduped)),
        "category_counts": dict(Counter(r["category"] for r in deduped)),
        "word_count": {"mean": float(np.mean(words)), "median": float(np.median(words)),
                       "min": int(np.min(words)), "max": int(np.max(words))},
        "leakage_check": {
            "exact_overlap_with_test_split": len(exact_leak),
            "synthetic_vs_test_max_cosine_mean": float(max_vs_test.mean()),
            "synthetic_vs_test_max_cosine_max": float(max_vs_test.max()),
            "n_above_0.90": int((max_vs_test > 0.90).sum()),
            "n_above_0.80": int((max_vs_test > 0.80).sum()),
            "within_synthetic_pairs_above_0.90": int((S > 0.90).sum() // 2),
            "within_synthetic_pairs_above_0.80": int((S > 0.80).sum() // 2),
        },
        "split": {"seed": 42, "stratified_by": "label+category",
                  "synthetic_train_n": len(train_rows), "synthetic_ood_test_n": len(test_rows),
                  "rule": "synthetic_ood_test NEVER trained on, NEVER used for threshold fitting"},
        "safety": "Fictional identities/companies; .example placeholder domains; no real URLs/payloads.",
    }
    (EXP / "synthetic_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
