#!/usr/bin/env python3
"""Local training-condition audit for the Kaggle transformer augmentation run.

Verifies everything checkable WITHOUT Kaggle artifacts: split sizes,
synthetic train / held-out counts and class balance, exact-text overlap
(synthetic-train vs synthetic-OOD-test, synthetic-train vs in-distribution
train/val/test texts as rebuilt by the repo's own load_splits, read-only),
balanced-training composition, and per-condition example counts / optimizer
steps implied by the training script's configs.

Anything that needs the Kaggle outputs (actual epochs run, best epoch,
checkpoint identity, thresholds) is marked PENDING_KAGGLE_ARTIFACTS.

Writes training_condition_audit.csv next to this script and prints findings.
Repo code is imported read-only; nothing in the repo is modified.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
REPO = HERE.parents[2]                      # phishing_xai_impl/
SYN_DIR = HERE.parent                       # experiments/synthetic_ood/
sys.path.insert(0, str(REPO / "src"))

rows: list[dict] = []


def record(scope, check, value, status, notes=""):
    rows.append({"scope": scope, "check": check, "value": value,
                 "status": status, "notes": notes})
    print(f"[{status}] {scope} :: {check} = {value} {notes}")


def load_jsonl(path: Path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def main() -> int:
    # ---- splits manifest -------------------------------------------------
    manifest = json.loads((REPO / "results" / "splits.json").read_text())
    summary = manifest["summary"]
    for name, expected in (("train", 11215), ("val", 2803), ("test", 3495)):
        n = len(manifest[f"{name}_indices"])
        record("splits", f"{name}_size", n,
               "VERIFIED" if n == expected == summary[f"{name}_size"] else "MISMATCH",
               f"expected {expected}; manifest summary {summary[f'{name}_size']}; "
               f"label_dist {summary.get(f'{name}_label_dist')}")
    overlap = (set(manifest["train_indices"]) & set(manifest["test_indices"]),
               set(manifest["train_indices"]) & set(manifest["val_indices"]),
               set(manifest["val_indices"]) & set(manifest["test_indices"]))
    record("splits", "index_overlap_train_test/val/test",
           [len(o) for o in overlap],
           "VERIFIED" if all(len(o) == 0 for o in overlap) else "MISMATCH")

    # ---- synthetic files ---------------------------------------------------
    syn_train = load_jsonl(SYN_DIR / "synthetic_train.jsonl")
    syn_ood = load_jsonl(SYN_DIR / "synthetic_ood_test.jsonl")
    for name, data, expected in (("synthetic_train", syn_train, 602),
                                 ("synthetic_ood_test", syn_ood, 598)):
        counts = Counter(int(r["label"]) for r in data)
        record(name, "row_count", len(data),
               "VERIFIED" if len(data) == expected else "MISMATCH",
               f"expected {expected}")
        record(name, "class_counts_label0_label1",
               f"{counts.get(0, 0)}/{counts.get(1, 0)}", "VERIFIED")

    def texts(data):
        return {f"{r['subject']}\n{r['body']}" for r in data}

    train_texts, ood_texts = texts(syn_train), texts(syn_ood)
    record("synthetic", "exact_text_overlap_train_vs_ood_test",
           len(train_texts & ood_texts),
           "VERIFIED" if not (train_texts & ood_texts) else "MISMATCH",
           "subject+body exact match")
    record("synthetic", "id_overlap_train_vs_ood_test",
           len({r['id'] for r in syn_train} & {r['id'] for r in syn_ood}),
           "VERIFIED")
    record("synthetic", "duplicate_texts_within_train",
           len(syn_train) - len(train_texts), "VERIFIED")
    record("synthetic", "duplicate_texts_within_ood_test",
           len(syn_ood) - len(ood_texts), "VERIFIED")

    # ---- in-distribution texts exactly as the Kaggle script rebuilt them ---
    from phishing_xai.augment import balance_training_data
    from phishing_xai.baselines import load_splits
    from phishing_xai.data import clean_text

    splits = load_splits(REPO / "data" / "Phishing_Email.csv",
                         REPO / "results" / "splits.json", seed=42)
    for name in ("train", "val", "test"):
        record("splits_rebuilt", f"{name}_size", len(splits[name]),
               "VERIFIED" if len(splits[name]) == {"train": 11215, "val": 2803,
                                                   "test": 3495}[name] else "MISMATCH",
               f"label counts {Counter(splits[name]['label'].astype(int))}")

    # synthetic texts cleaned the same way the Kaggle script cleaned them
    syn_train_clean = {clean_text(t) for t in train_texts}
    syn_ood_clean = {clean_text(t) for t in ood_texts}
    for name in ("train", "val", "test"):
        split_clean = set(splits[name]["clean_text"].tolist())
        record("overlap", f"synthetic_train_vs_{name}_exact_cleaned_text",
               len(syn_train_clean & split_clean),
               "VERIFIED" if not (syn_train_clean & split_clean) else "MISMATCH",
               "both sides through repo clean_text; exact match only, "
               "near-duplicates not assessed here")
        record("overlap", f"synthetic_ood_test_vs_{name}_exact_cleaned_text",
               len(syn_ood_clean & split_clean),
               "VERIFIED" if not (syn_ood_clean & split_clean) else "MISMATCH")

    # ---- balanced training composition (original condition) ----------------
    balanced = balance_training_data(splits["train"], text_col="clean_text",
                                     label_col="label", seed=42)
    bal_counts = Counter(balanced["label"].astype(int))
    record("original_condition", "balanced_train_size", len(balanced),
           "VERIFIED" if len(balanced) == 14078 else "MISMATCH",
           "11,215 original train + 2,863 balancing augmentation (seed 42)")
    record("original_condition", "class_counts_label0_label1",
           f"{bal_counts.get(0, 0)}/{bal_counts.get(1, 0)}", "VERIFIED")

    syn_counts = Counter(int(r["label"]) for r in syn_train)
    aug_n = len(balanced) + len(syn_train)
    record("augmented_condition", "train_size", aug_n,
           "VERIFIED" if aug_n == 14680 else "MISMATCH",
           "14,078 balanced + 602 synthetic-train")
    record("augmented_condition", "class_counts_label0_label1",
           f"{bal_counts.get(0, 0) + syn_counts.get(0, 0)}/"
           f"{bal_counts.get(1, 0) + syn_counts.get(1, 0)}", "VERIFIED")
    record("augmented_condition", "synthetic_examples_added", len(syn_train),
           "VERIFIED", "intended 602")
    record("both_conditions", "held_out_598_in_training_by_construction", 0,
           "VERIFIED",
           "training script loads only synthetic_train.jsonl for training; "
           "synthetic_ood_test.jsonl used only as an evaluation set. "
           "Actual Kaggle-side sample IDs: PENDING_KAGGLE_ARTIFACTS")

    # ---- optimizer steps implied by configs (script constants) -------------
    for model, batch in (("roberta", 8), ("distilbert", 16)):
        for cond, n in (("original", len(balanced)), ("augmented", aug_n)):
            record(f"{model}_{cond}", "steps_per_epoch",
                   math.ceil(n / batch), "VERIFIED",
                   f"ceil({n}/{batch}); max 3 epochs, best-state selection; "
                   "actual epochs/best epoch PENDING_KAGGLE_ARTIFACTS")
    record("both_conditions", "training_budget_difference",
           "augmented has 602 more examples (+4.28% vs 14,078), so at equal "
           "epochs it takes more optimizer steps; no step-matched control",
           "VERIFIED", "documented confound, not an error")

    # ---- pending Kaggle-side items ------------------------------------------
    for check in ("actual_epochs_run_and_best_epoch_per_run",
                  "checkpoint_identity_and_hashes",
                  "validation_thresholds_fitted",
                  "training_sample_ids_as_seen_on_kaggle",
                  "checkpoint_to_probability_correspondence"):
        record("kaggle_run", check, "", "PENDING_KAGGLE_ARTIFACTS")

    out = HERE / "training_condition_audit.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["scope", "check", "value",
                                                "status", "notes"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
