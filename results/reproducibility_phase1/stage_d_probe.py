"""Stage D probe (Phase 1, read-only): attempt every artefact load the
complexity benchmark needs and record the exact outcome.

Deliberately does NOT call load_scorer() for baselines (a missing
checkpoint there silently FITS a model = training, which is prohibited),
and never calls any training or fitting function. Only the strict
loaders are used: load_trained_roberta, load_baseline_model,
load_distilbert_model - all of which raise FileNotFoundError on a
missing path instead of fitting.
"""
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

out = {
    "probe": "stage_d_artefact_probe",
    "environment": {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "nvidia_smi": shutil.which("nvidia-smi"),
    },
    "checks": [],
}

try:
    mem = Path("/proc/meminfo").read_text().splitlines()[0]
    out["environment"]["mem_total"] = mem
except Exception as exc:  # noqa: BLE001
    out["environment"]["mem_total_error"] = str(exc)

CHECKPOINTS = [
    ("roberta", "results/best_model.pt", "load_trained_roberta"),
    ("bilstm", "results/bilstm/best_bilstm.pt", "load_baseline_model"),
    ("cnn", "results/cnn/best_cnn.pt", "load_baseline_model"),
    ("distilbert", "results/distilbert/seed_42/best_distilbert.pt", "load_distilbert_model"),
    ("tfidf_lr", "results/baselines/best_tfidf_lr.pt", "load_baseline_model"),
    ("tfidf_svm", "results/baselines/best_tfidf_svm.pt", "load_baseline_model"),
]

for model, rel, loader_name in CHECKPOINTS:
    p = REPO / rel
    entry = {"model": model, "path": rel, "loader": loader_name,
             "exists": p.exists()}
    if not p.exists():
        entry["load_attempt"] = "not attempted (file absent)"
        entry["status"] = "BLOCKED: checkpoint/artefact file does not exist in repo"
    else:
        entry["size_bytes"] = p.stat().st_size
        entry["status"] = "file present (unexpected)"
    out["checks"].append(entry)

# Attempt the strict loaders for the three torch checkpoints that the
# latency protocol needs. Each must raise FileNotFoundError.
sys.path.insert(0, str(REPO / "scripts"))
from phishing_xai.baselines import (  # noqa: E402
    load_baseline_model,
    load_distilbert_model,
)
from run_multimodal_predict import load_trained_roberta  # noqa: E402

for model, rel, fn in [
    ("roberta", "results/best_model.pt", load_trained_roberta),
    ("bilstm", "results/bilstm/best_bilstm.pt", load_baseline_model),
    ("distilbert", "results/distilbert/seed_42/best_distilbert.pt", load_distilbert_model),
]:
    try:
        fn(REPO / rel)
        result = "UNEXPECTEDLY LOADED"
    except FileNotFoundError as exc:
        result = f"FileNotFoundError: {exc}"
    except Exception as exc:  # noqa: BLE001
        result = f"{type(exc).__name__}: {exc}"
    out["checks"].append({"model": model, "load_attempt": result,
                          "status": "BLOCKED" if "FileNotFoundError" in result else result})

# Any fitted sklearn / torch artefact anywhere in the repo (excluding .venv)?
found = []
for pat in ("*.pt", "*.pkl", "*.joblib", "*.safetensors", "*.bin"):
    for p in REPO.rglob(pat):
        if ".venv" in p.parts:
            continue
        found.append(str(p.relative_to(REPO)))
out["artefact_scan"] = {"patterns": ["*.pt", "*.pkl", "*.joblib", "*.safetensors", "*.bin"],
                        "found_outside_venv": found}

dest = REPO / "results" / "reproducibility_phase1" / "probe_results.json"
dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
print("wrote", dest)
