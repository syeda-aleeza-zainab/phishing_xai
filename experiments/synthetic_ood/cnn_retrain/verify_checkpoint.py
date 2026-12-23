"""Fresh-process verification: reload checkpoint, re-score test/val, compare probs."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(3)
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from phishing_xai.baselines import compute_metrics_full, load_baseline_model, load_splits  # noqa: E402

ckpt = OUT / "best_cnn_seed42_cpu.pt"
sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
model = load_baseline_model(ckpt, device=torch.device("cpu"))
splits = load_splits(ROOT / "data/Phishing_Email.csv", ROOT / "results/splits.json", seed=42)
res = {"checkpoint": str(ckpt), "sha256": sha, "n_params": int(model.n_params),
       "extra": {k: v for k, v in model.extra.items() if not k.startswith("_")}}
for name in ("test", "val"):
    texts = splits[name]["clean_text"].tolist()
    labels = splits[name]["label"].astype(int).tolist()
    prob = model.predict_proba(texts)[:, 1]
    saved = np.load(OUT / f"cnn_seed42_{name}_prob.npy")
    y = np.load(OUT / f"{name}_y_true.npy")
    ids = np.load(OUT / f"{name}_email_ids.npy")
    res[name] = {
        "n": int(len(prob)), "saved_shape": list(saved.shape),
        "max_abs_diff_vs_saved": float(np.max(np.abs(prob - saved))),
        "mean_abs_diff_vs_saved": float(np.mean(np.abs(prob - saved))),
        "y_true_matches_split": bool(np.array_equal(y, np.asarray(labels))),
        "email_ids_match_split": bool(np.array_equal(ids, splits[name]["email_id"].to_numpy())),
        "metrics_at_0.5": compute_metrics_full(labels, prob),
    }
print(json.dumps(res, indent=2))
(OUT / "verification.json").write_text(json.dumps(res, indent=2))
