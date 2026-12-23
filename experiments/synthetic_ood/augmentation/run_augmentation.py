"""Stage 3: augmentation training (original-only vs original+synthetic), light models.

Protocol (matched to original baselines):
- Splits: phishing_xai.baselines.load_splits (load_data + deduplicate_data,
  results/splits.json): train 11,215 / val 2,803 / test 3,495.
- Preprocessing: phishing_xai.data.clean_text everywhere.
- Train-only synonym balancing: balance_training_data(seed=42) -> balanced
  train 14,078 (7,039/7,039), used for ALL conditions/seeds in this stage so
  the only varying factor is the synthetic addition (note: historical
  per-seed runs balanced with seed=seed; seed 42 here is per Stage-3 brief).
- Augmented: balanced train + synthetic_train.jsonl (602) appended.
  602 = 5.37% of original train (11,215), 4.10% of final training set
  (14,680). Synthetic text = clean_text(subject + "\\n" + body).
- augmented_x3 (TF-IDF only, optional dose variant): balanced + 3x synthetic
  (1,806 copies; 16.10% of original train, 11.37% of final 15,884).
- synthetic_ood_test (598) NEVER in training or threshold fitting.
- Thresholds: fit_threshold_for_recall on VALIDATION only (target recall
  0.90, original protocol); primary reporting at threshold 0.5.
- Best-state (torch): val precision s.t. val recall >= 0.85, patience 3
  (inside train_torch_classifier).
- TF-IDF params: recorded per-seed 'extra.params' from
  results/baselines/baseline_results.json (validation random-search winners).
- BiLSTM tuned config: results/bilstm/tuning.json best_params
  (emb 200, hidden 64, layers 2, dropout 0.5, lr 0.002, max_len 128,
  batch 16; epochs 8 max, patience 3).
- CNN config: emb 200, filters 128, kernels 3/4/5, dropout 0.3,
  max_len 256, lr 1e-3, batch 32, epochs 8, patience 3.
  CNN original-only REUSES Wave-1 checkpoint (cnn_retrain/), not retrained.
- Evaluation: in-distribution test (3,495), synthetic-OOD-test (598),
  PhishNChips core primary (2,000; clean_text(subject+"\\n"+body) from
  email_content JSON, label phish_label).
- CPU only, torch threads = 2.

Usage: .venv/bin/python run_augmentation.py --stage tfidf|bilstm|cnn|reuse_cnn
Results merge incrementally into results.json next to this script.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import torch

torch.set_num_threads(2)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
PROBS = OUT / "probs"
PROBS.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))

from phishing_xai.augment import balance_training_data  # noqa: E402
from phishing_xai.baselines import (  # noqa: E402
    TorchTrainConfig,
    build_tfidf_lr,
    build_tfidf_svm,
    build_torch_baseline,
    compute_metrics_full,
    fit_threshold_for_recall,
    load_baseline_model,
    load_splits,
    save_baseline_model,
)
from phishing_xai.data import clean_text  # noqa: E402
from phishing_xai.utils import set_seed  # noqa: E402

TFIDF_PARAMS = {
    "tfidf_lr": {
        42: {"C": 10.0, "ngram_range": (1, 2), "max_features": None},
        1: {"C": 10.0, "ngram_range": (1, 2), "max_features": 20000},
        7: {"C": 10.0, "ngram_range": (1, 1), "max_features": None},
    },
    "tfidf_svm": {
        42: {"C": 5.0, "ngram_range": (3, 6), "max_features": None},
        1: {"C": 2.0, "ngram_range": (2, 5), "max_features": 100000},
        7: {"C": 2.0, "ngram_range": (3, 5), "max_features": None},
    },
}
BILSTM_CONFIG = TorchTrainConfig(
    emb_dim=200, hidden=64, layers=2, dropout=0.5, max_len=128,
    max_vocab=30000, lr=0.002, epochs=8, batch_size=16, patience=3,
)
CNN_CONFIG = TorchTrainConfig(
    emb_dim=200, hidden=128, layers=2, dropout=0.3, max_len=256,
    max_vocab=30000, lr=1e-3, epochs=8, batch_size=32, patience=3,
)  # num_filters=128 default


def load_jsonl(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    texts = [clean_text(f"{r['subject']}\n{r['body']}") for r in rows]
    labels = [int(r["label"]) for r in rows]
    return rows, texts, labels


def load_phishnchips():
    import pandas as pd
    df = pd.read_csv(ROOT / "experiments/modern_phishing_ood/datasets/phishnchips_core_emails.csv")
    texts, labels = [], []
    for _, r in df.iterrows():
        c = json.loads(r["email_content"])
        texts.append(clean_text(f"{c.get('subject','')}\n{c.get('body','')}"))
        labels.append(int(r["phish_label"]))
    return texts, labels, df


def prepare():
    set_seed(42)
    splits = load_splits(ROOT / "data/Phishing_Email.csv", ROOT / "results/splits.json", seed=42)
    info = {}
    for name in ("train", "val", "test"):
        df = splits[name]
        info[name] = {"n": int(len(df)),
                      "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()}}
    assert info["train"]["n"] == 11215 and info["val"]["n"] == 2803 and info["test"]["n"] == 3495, info
    set_seed(42)
    balanced = balance_training_data(splits["train"], text_col="clean_text", label_col="label", seed=42)
    b_texts = balanced["clean_text"].tolist()
    b_labels = balanced["label"].astype(int).tolist()
    assert len(b_texts) == 14078 and b_labels.count(0) == 7039 and b_labels.count(1) == 7039
    _, syn_texts, syn_labels = load_jsonl(ROOT / "experiments/synthetic_ood/synthetic_train.jsonl")
    _, ood_texts, ood_labels = load_jsonl(ROOT / "experiments/synthetic_ood/synthetic_ood_test.jsonl")
    assert len(syn_texts) == 602 and len(ood_texts) == 598
    pnc_texts, pnc_labels, pnc_df = load_phishnchips()
    assert len(pnc_texts) == 2000
    eval_sets = {
        "test": (splits["test"]["clean_text"].tolist(), splits["test"]["label"].astype(int).tolist()),
        "synthetic_ood_test": (ood_texts, ood_labels),
        "phishnchips": (pnc_texts, pnc_labels),
    }
    for name, (_, labels) in eval_sets.items():
        np.save(PROBS / f"y_true_{name}.npy", np.asarray(labels, dtype=int))
    np.save(PROBS / "y_true_val.npy", splits["val"]["label"].astype(int).to_numpy())
    meta = {
        "splits": info,
        "balanced_train_n": len(b_texts),
        "balanced_label_counts": {"0": b_labels.count(0), "1": b_labels.count(1)},
        "synthetic_train_n": len(syn_texts),
        "synthetic_train_label_counts": {"0": syn_labels.count(0), "1": syn_labels.count(1)},
        "synthetic_ood_test_n": len(ood_texts),
        "synthetic_ood_test_label_counts": {"0": ood_labels.count(0), "1": ood_labels.count(1)},
        "phishnchips_n": len(pnc_texts),
        "phishnchips_label_counts": {"0": pnc_labels.count(0), "1": pnc_labels.count(1)},
        "phishnchips_columns": list(pnc_df.columns),
        "ratios": {
            "augmented": {"synthetic_n": 602, "final_train_n": 14680,
                          "pct_of_original_train_11215": 602 / 11215 * 100,
                          "pct_of_final_train": 602 / 14680 * 100},
            "augmented_x3": {"synthetic_copies": 1806, "final_train_n": 15884,
                             "pct_of_original_train_11215": 1806 / 11215 * 100,
                             "pct_of_final_train": 1806 / 15884 * 100},
        },
    }
    data = {
        "b_texts": b_texts, "b_labels": b_labels,
        "syn_texts": syn_texts, "syn_labels": syn_labels,
        "val_texts": splits["val"]["clean_text"].tolist(),
        "val_labels": splits["val"]["label"].astype(int).tolist(),
        "eval_sets": eval_sets, "meta": meta,
    }
    print("PREPARED", json.dumps(meta), flush=True)
    return data


def train_texts_for(condition, data):
    if condition == "original":
        return data["b_texts"], data["b_labels"]
    if condition == "augmented":
        return data["b_texts"] + data["syn_texts"], data["b_labels"] + data["syn_labels"]
    if condition == "augmented_x3":
        return (data["b_texts"] + data["syn_texts"] * 3,
                data["b_labels"] + data["syn_labels"] * 3)
    raise ValueError(condition)


def evaluate(model_name, condition, seed, predict_fn, data, extra):
    val_prob = predict_fn(data["val_texts"])
    np.save(PROBS / f"{model_name}_{condition}_seed{seed}_val_prob.npy", val_prob)
    thr = fit_threshold_for_recall(data["val_labels"], val_prob, target_recall=0.90)
    entry = {"model": model_name, "condition": condition, "seed": seed,
             "threshold_val": thr, "extra": extra, "eval": {}}
    for ds, (texts, labels) in data["eval_sets"].items():
        prob = predict_fn(texts)
        np.save(PROBS / f"{model_name}_{condition}_seed{seed}_{ds}_prob.npy", prob)
        entry["eval"][ds] = {
            "metrics_at_0.5": compute_metrics_full(labels, prob, threshold=0.5),
            "metrics_at_val_threshold": compute_metrics_full(labels, prob, threshold=thr["threshold"]),
        }
        m = entry["eval"][ds]["metrics_at_0.5"]
        print(f"RESULT {model_name} {condition} seed{seed} {ds}: "
              f"P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} "
              f"AUC={m['roc_auc']:.4f} FPR={m['false_positive_rate']:.4f} cm={m['confusion_matrix']}",
              flush=True)
    return entry


def save_entry(entry, meta):
    path = OUT / "results.json"
    doc = json.loads(path.read_text()) if path.exists() else {"meta": meta, "entries": []}
    doc["meta"] = meta
    key = (entry["model"], entry["condition"], entry["seed"])
    doc["entries"] = [e for e in doc["entries"]
                      if (e["model"], e["condition"], e["seed"]) != key] + [entry]
    path.write_text(json.dumps(doc, indent=2))
    print(f"SAVED {key} -> {path}", flush=True)


def already_done(model_name, condition, seed):
    path = OUT / "results.json"
    if not path.exists():
        return False
    doc = json.loads(path.read_text())
    return any((e["model"], e["condition"], e["seed"]) == (model_name, condition, seed)
               for e in doc["entries"])


def stage_tfidf(data):
    for model_name, builder in (("tfidf_lr", build_tfidf_lr), ("tfidf_svm", build_tfidf_svm)):
        for condition in ("original", "augmented", "augmented_x3"):
            texts, labels = train_texts_for(condition, data)
            for seed in (42, 1, 7):
                if already_done(model_name, condition, seed):
                    print(f"SKIP completed {model_name} {condition} seed{seed}", flush=True)
                    continue
                params = TFIDF_PARAMS[model_name][seed]
                t0 = time.perf_counter()
                set_seed(seed)
                model = builder(texts, labels, **params)
                train_s = time.perf_counter() - t0
                print(f"TRAINED {model_name} {condition} seed{seed} in {train_s:.1f}s params={params}", flush=True)
                extra = {"params": {k: (list(v) if isinstance(v, tuple) else v)
                                    for k, v in params.items()},
                         "train_seconds": train_s, "train_n": len(texts),
                         "n_params": model.n_params}
                entry = evaluate(model_name, condition, seed,
                                 lambda t, m=model: m.predict_proba(t)[:, 1], data, extra)
                save_entry(entry, data["meta"])


def stage_torch(data, kind, conditions):
    config = BILSTM_CONFIG if kind == "bilstm" else CNN_CONFIG
    for condition in conditions:
        if already_done(kind, condition, 42):
            print(f"SKIP completed {kind} {condition} seed42", flush=True)
            continue
        texts, labels = train_texts_for(condition, data)
        set_seed(42)
        t0 = time.perf_counter()
        model, train_info = build_torch_baseline(
            kind, texts, labels, data["val_texts"], data["val_labels"],
            config=config, seed=42, device=torch.device("cpu"))
        wall = time.perf_counter() - t0
        ckpt = OUT / f"best_{kind}_{condition}_seed42_cpu.pt"
        save_baseline_model(model, ckpt)
        print(f"TRAINED {kind} {condition} seed42 wall={wall:.1f}s info={json.dumps(train_info)}", flush=True)
        extra = {"config": {k: getattr(config, k) for k in
                            ("emb_dim", "hidden", "layers", "dropout", "max_len", "max_vocab",
                             "lr", "epochs", "batch_size", "patience", "num_filters", "weight_decay")},
                 "train_info": train_info, "train_wall_seconds": wall,
                 "train_n": len(texts), "n_params": model.n_params,
                 "checkpoint": str(ckpt),
                 "vocab_size": len(model.extra["_tokenizer"])}
        entry = evaluate(kind, condition, 42,
                         lambda t, m=model: m.predict_proba(t)[:, 1], data, extra)
        save_entry(entry, data["meta"])


def stage_reuse_cnn(data):
    ckpt = ROOT / "experiments/synthetic_ood/cnn_retrain/best_cnn_seed42_cpu.pt"
    model = load_baseline_model(ckpt, device=torch.device("cpu"))
    saved_test = np.load(ROOT / "experiments/synthetic_ood/cnn_retrain/cnn_seed42_test_prob.npy")
    test_texts, _ = data["eval_sets"]["test"]
    prob = model.predict_proba(test_texts)[:, 1]
    max_diff = float(np.max(np.abs(prob - saved_test)))
    print(f"CNN REUSE checkpoint test-prob max|diff| vs Wave-1 saved = {max_diff:.3e}", flush=True)
    wave1 = json.loads((ROOT / "experiments/synthetic_ood/cnn_retrain/cnn_seed42_cpu_metrics.json").read_text())
    extra = {"reused_wave1_checkpoint": str(ckpt),
             "test_prob_max_abs_diff_vs_wave1_saved": max_diff,
             "wave1_test_metrics_at_0.5": wave1["test_metrics_at_0.5"],
             "wave1_train_info": wave1["train_info"], "train_n": 14078,
             "note": "NOT retrained in Stage 3; evaluated on synthetic-OOD-test and PhishNChips with the Wave-1 checkpoint."}
    entry = evaluate("cnn", "original", 42,
                     lambda t, m=model: m.predict_proba(t)[:, 1], data, extra)
    save_entry(entry, data["meta"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["tfidf", "bilstm", "cnn", "reuse_cnn"])
    args = ap.parse_args()
    data = prepare()
    if args.stage == "tfidf":
        stage_tfidf(data)
    elif args.stage == "bilstm":
        stage_torch(data, "bilstm", ("original", "augmented"))
    elif args.stage == "cnn":
        stage_torch(data, "cnn", ("augmented",))
    else:
        stage_reuse_cnn(data)
    print("STAGE DONE", args.stage, flush=True)
