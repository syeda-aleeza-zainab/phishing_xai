"""Pairing check: do CTGAN structured records resemble the structured features
derived from the LLM-generated synthetic-train email bodies?

Per phase1_design, every LLM body should pair with a structured record; this
checks distributional compatibility (not 1:1 pairing). CTGAN was trained on
real training-partition features; synthetic bodies are modern AI-generated
emails, so differences are expected and reported honestly.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).parent))
from run_ctgan import derive_row  # noqa: E402
from phishing_xai.data import clean_text  # noqa: E402

EXP = ROOT / "experiments" / "synthetic_ood"

rows = [json.loads(l) for l in (EXP / "synthetic_train.jsonl").read_text().splitlines() if l.strip()]
body_feats = pd.DataFrame([derive_row(r["text"], clean_text(r["text"]), r["label"]) for r in rows])
ctgan = pd.read_csv(EXP / "ctgan" / "synthetic_ctgan_2000.csv")
real = pd.read_csv(EXP / "ctgan" / "real_train_features.csv")
print(f"body-derived rows={len(body_feats)} ctgan rows={len(ctgan)} real-train rows={len(real)}")
print("body label balance (phishing frac):", round(float(body_feats['label'].mean()), 3),
      "| ctgan:", round(float(ctgan['label'].mean()), 3),
      "| real train:", round(float(real['label'].mean()), 3))

cont = [c for c in body_feats.columns
        if pd.api.types.is_numeric_dtype(body_feats[c]) and body_feats[c].nunique() > 5 and c != "label"]
disc = [c for c in body_feats.columns if c not in cont and c != "label"]
report = {"n_body": len(body_feats), "n_ctgan": len(ctgan), "continuous_ks_body_vs_ctgan": {},
          "discrete_tvd_body_vs_ctgan": {}, "medians": {}}
for c in cont:
    if c not in ctgan.columns:
        continue
    ks = ks_2samp(body_feats[c].astype(float), ctgan[c].astype(float)).statistic
    report["continuous_ks_body_vs_ctgan"][c] = round(float(ks), 3)
    report["medians"][c] = {"body": float(body_feats[c].median()),
                            "ctgan": float(ctgan[c].median()),
                            "real_train": float(real[c].median()) if c in real else None}
for c in disc:
    if c not in ctgan.columns:
        continue
    p = body_feats[c].astype(str).value_counts(normalize=True)
    q = ctgan[c].astype(str).value_counts(normalize=True)
    idx = p.index.union(q.index)
    tvd = 0.5 * np.abs(p.reindex(idx, fill_value=0) - q.reindex(idx, fill_value=0)).sum()
    report["discrete_tvd_body_vs_ctgan"][c] = round(float(tvd), 3)

ks_vals = list(report["continuous_ks_body_vs_ctgan"].values())
tvd_vals = list(report["discrete_tvd_body_vs_ctgan"].values())
report["mean_ks"] = round(float(np.mean(ks_vals)), 3) if ks_vals else None
report["mean_tvd"] = round(float(np.mean(tvd_vals)), 3) if tvd_vals else None
report["verdict"] = ("Distributional pairing check only. CTGAN records were trained on real "
                     "training-partition features; LLM bodies are modern AI-generated emails. "
                     "Large KS on length features is expected (synthetic bodies are shorter than "
                     "the real corpus). Records are NOT yet used as augmentation input: CTGAN "
                     "quality gates (artefacts, label drift) were not passed; see ctgan/README.md.")
(EXP / "ctgan" / "pairing_check.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
