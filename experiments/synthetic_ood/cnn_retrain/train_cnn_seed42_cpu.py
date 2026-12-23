"""Retrain CNN baseline seed 42 on CPU, replicating scripts/run_baselines.py protocol.

Recorded historical config (results/baselines/baseline_results.json
models.cnn.per_seed[0].extra + run_baselines.py / TorchTrainConfig defaults):
emb_dim=200, hidden=128 (unused by CNN), layers=2 (unused by CNN),
max_len=256, max_vocab=30000 (vocab_size=30000), dropout=0.3, lr=1e-3,
epochs=8, batch_size=32, patience=3, num_filters=128, kernels (3,4,5),
AdamW(weight_decay=0), CrossEntropyLoss, train-only synonym balancing
(balance_training_data, seed=42), clean_text, results/splits.json splits,
early stopping / best-state by val precision s.t. val recall>=0.85,
val-fitted threshold at target recall 0.90.

Sequence mirrors run_baselines.main for --models cnn --seeds 42:
set_seed(42) -> load_splits -> set_seed(42) -> balance train ->
build_torch_baseline (tokenizer fit on balanced train, model init,
train_torch_classifier re-seeds internally) -> test/val probs.
Only deviation: device CPU (historical run was GPU) + torch threads=3.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(3)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from phishing_xai.augment import balance_training_data  # noqa: E402
from phishing_xai.baselines import (  # noqa: E402
    TorchTrainConfig,
    build_torch_baseline,
    compute_metrics_full,
    fit_threshold_for_recall,
    load_splits,
    save_baseline_model,
)
from phishing_xai.utils import set_seed  # noqa: E402

SEED = 42
t_start = time.perf_counter()

set_seed(SEED)  # args.seed default in run_baselines
splits = load_splits(ROOT / "data/Phishing_Email.csv", ROOT / "results/splits.json", seed=SEED)
split_info = {}
for name in ("train", "val", "test"):
    df = splits[name]
    split_info[name] = {
        "n": int(len(df)),
        "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()},
        "email_id_first5": [int(x) for x in df["email_id"].tolist()[:5]],
    }
print("SPLITS", json.dumps(split_info), flush=True)
assert split_info["train"]["n"] == 11215 and split_info["val"]["n"] == 2803 and split_info["test"]["n"] == 3495

val_texts = splits["val"]["clean_text"].tolist()
val_labels = splits["val"]["label"].astype(int).tolist()
test_texts = splits["test"]["clean_text"].tolist()
test_labels = splits["test"]["label"].astype(int).tolist()

set_seed(SEED)  # per-seed reset in run_baselines loop
t_aug = time.perf_counter()
aug_fallback = False
try:
    balanced = balance_training_data(splits["train"], text_col="clean_text", label_col="label", seed=SEED)
except Exception as exc:  # same fallback as _balanced_train, but recorded
    print(f"AUGMENTATION FAILED, fallback to unbalanced: {exc}", flush=True)
    aug_fallback = True
    balanced = splits["train"].copy().reset_index(drop=True)
aug_seconds = time.perf_counter() - t_aug
b_texts = balanced["clean_text"].tolist()
b_labels = balanced["label"].astype(int).tolist()
print(f"BALANCED train n={len(b_texts)} labels 0={b_labels.count(0)} 1={b_labels.count(1)} "
      f"aug_seconds={aug_seconds:.1f} fallback={aug_fallback}", flush=True)

config = TorchTrainConfig(
    emb_dim=200, hidden=128, layers=2, dropout=0.3, max_len=256,
    max_vocab=30000, lr=1e-3, epochs=8, batch_size=32, patience=3,
)  # num_filters=128, weight_decay=0.0 are TorchTrainConfig defaults
print("CONFIG", config, flush=True)

t_train = time.perf_counter()
model, train_info = build_torch_baseline(
    "cnn", b_texts, b_labels, val_texts, val_labels,
    config=config, seed=SEED, device=torch.device("cpu"),
)
train_wall = time.perf_counter() - t_train
print(f"TRAIN done wall={train_wall:.1f}s info={json.dumps(train_info)}", flush=True)
print(f"extra={ {k: v for k, v in model.extra.items() if not k.startswith('_')} } n_params={model.n_params}", flush=True)

test_prob = model.predict_proba(test_texts)[:, 1]
val_prob = model.predict_proba(val_texts)[:, 1]
test_metrics = compute_metrics_full(test_labels, test_prob, threshold=0.5)
val_metrics = compute_metrics_full(val_labels, val_prob, threshold=0.5)
thr = fit_threshold_for_recall(val_labels, val_prob, target_recall=0.90)
test_at_thr = compute_metrics_full(test_labels, test_prob, threshold=thr["threshold"])
print("TEST@0.5", json.dumps(test_metrics), flush=True)
print("VAL@0.5", json.dumps(val_metrics), flush=True)
print("THR_VAL", json.dumps(thr), flush=True)
print("TEST@VAL_THR", json.dumps(test_at_thr), flush=True)

ckpt = OUT / "best_cnn_seed42_cpu.pt"
save_baseline_model(model, ckpt)
sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()

np.save(OUT / "cnn_seed42_test_prob.npy", np.asarray(test_prob, dtype=np.float64))
np.save(OUT / "cnn_seed42_val_prob.npy", np.asarray(val_prob, dtype=np.float64))
np.save(OUT / "test_y_true.npy", np.asarray(test_labels, dtype=int))
np.save(OUT / "val_y_true.npy", np.asarray(val_labels, dtype=int))
np.save(OUT / "test_email_ids.npy", splits["test"]["email_id"].to_numpy(dtype=int))
np.save(OUT / "val_email_ids.npy", splits["val"]["email_id"].to_numpy(dtype=int))
np.save(OUT / "cnn_seed42_test_pred.npy", (np.asarray(test_prob) >= 0.5).astype(int))

hist = json.load(open(ROOT / "results/baselines/baseline_results.json"))["models"]["cnn"]["per_seed"][0]
out = {
    "model": "cnn", "seed": SEED, "device": "cpu", "torch_threads": torch.get_num_threads(),
    "torch_version": torch.__version__,
    "config": {
        "emb_dim": 200, "hidden_recorded_unused_by_cnn": 128, "layers_recorded_unused_by_cnn": 2,
        "num_filters": 128, "kernel_sizes": [3, 4, 5], "dropout": 0.3, "max_len": 256,
        "max_vocab": 30000, "vocab_size_actual": int(model.extra["vocab_size"]),
        "lr": 1e-3, "epochs": 8, "batch_size": 32, "patience": 3,
        "optimizer": "AdamW(weight_decay=0.0)", "loss": "CrossEntropyLoss",
        "augmentation": "train-only balance_training_data synonym balancing, seed=42",
        "augmentation_fallback_used": aug_fallback,
        "balanced_train_n": len(b_texts),
        "balanced_train_label_counts": {"0": b_labels.count(0), "1": b_labels.count(1)},
        "early_stopping": "best state by val precision s.t. val recall>=0.85, patience=3",
        "preprocessing": "phishing_xai.data.clean_text via load_data+deduplicate_data; splits=results/splits.json via load_splits (dedup-frame order)",
    },
    "splits": split_info,
    "train_info": train_info,
    "train_wall_seconds_incl_tokenizer_and_init": train_wall,
    "augmentation_seconds": aug_seconds,
    "total_wall_seconds": time.perf_counter() - t_start,
    "n_params": int(model.n_params),
    "checkpoint": str(ckpt), "checkpoint_sha256": sha,
    "checkpoint_size_mb": ckpt.stat().st_size / (1024 * 1024),
    "test_metrics_at_0.5": test_metrics,
    "val_metrics_at_0.5": val_metrics,
    "threshold_val_target_recall_0.90": thr,
    "test_metrics_at_val_threshold": test_at_thr,
    "historical_cnn_seed42": {
        "metrics_at_0.5": hist["metrics"], "extra": hist["extra"],
        "threshold_val": hist["threshold_val"],
        "metrics_at_val_threshold": hist["metrics_at_val_threshold"],
        "n_params": hist["n_params"], "train_seconds": hist["train_seconds"],
    },
    "delta_vs_historical_at_0.5": {
        k: test_metrics[k] - hist["metrics"][k]
        for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "false_positive_rate")
    },
}
(OUT / "cnn_seed42_cpu_metrics.json").write_text(json.dumps(out, indent=2))
print("SAVED", ckpt, sha, flush=True)
print("DONE total_wall", time.perf_counter() - t_start, flush=True)
