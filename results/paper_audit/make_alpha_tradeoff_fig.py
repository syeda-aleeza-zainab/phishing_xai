"""Build Fig. alpha_tradeoff_by_model.png from the stored ablation summaries.

Reads ONLY the three stored alpha_ablation.json summaries (means/SDs, n=49,
k=3, seed 42, magnitude-preserving variant -- the variant the paper quotes).
No training, no re-running, no invented values. The 95% CI bars are
auditor-computed normal approximations, mean +/- 1.96*SD/sqrt(49), from the
stored SDs; no CI is stored anywhere in the repo. Values are written to
alpha_tradeoff_data.json alongside this script with a source file per value.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path("/home/hatch/workspace/phishing_xai_impl")
SOURCES = {
    "roberta": REPO / "results/alpha_ablation.json",
    "bilstm": REPO / "results/bilstm/alpha_ablation.json",
    "distilbert": REPO / "results/distilbert/evals/alpha_ablation.json",
}
LABELS = {"roberta": "RoBERTa", "bilstm": "BiLSTM", "distilbert": "DistilBERT"}
VARIANT = "magnitude_preserving"
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
N = 49

data = {}
for model, path in SOURCES.items():
    blob = json.loads(path.read_text())
    assert blob["metadata"]["sample_count"] == N, path
    assert blob["metadata"]["k"] == 3, path
    assert blob["metadata"]["seed"] == 42, path
    assert blob["metadata"]["model"] == model, path
    summ = blob["summary"][VARIANT]
    data[model] = {
        "source_file": str(path),
        "variant": VARIANT,
        "n": N,
        "k": 3,
        "seed": 42,
        "alphas": [
            {
                "alpha": a,
                "comprehensiveness_mean": summ[str(a)]["comprehensiveness_mean"],
                "comprehensiveness_sd": summ[str(a)]["comprehensiveness_std"],
                "sufficiency_mean": summ[str(a)]["sufficiency_mean"],
                "sufficiency_sd": summ[str(a)]["sufficiency_std"],
            }
            for a in ALPHAS
        ],
    }

# Auditor-computed 95% CIs (normal approximation from stored SDs, NOT stored values)
def ci(mean, sd):
    half = 1.96 * sd / np.sqrt(N)
    return [mean - half, mean + half]

out = {
    "note": "Means/SDs copied verbatim from the source alpha_ablation.json files "
            "(magnitude-preserving variant, n=49, k=3, seed 42). No confidence "
            "interval is stored anywhere in the repo; ci95 values below are "
            "auditor-computed normal approximations, mean +/- 1.96*SD/sqrt(49). "
            "No selection criterion or composite score exists anywhere in the repo.",
    "variant": VARIANT,
    "n": N,
    "k": 3,
    "seed": 42,
    "models": {},
}
for model, d in data.items():
    out["models"][model] = {"source_file": d["source_file"], "alphas": []}
    for row in d["alphas"]:
        out["models"][model]["alphas"].append({
            **row,
            "comprehensiveness_ci95_auditor_computed": ci(row["comprehensiveness_mean"], row["comprehensiveness_sd"]),
            "sufficiency_ci95_auditor_computed": ci(row["sufficiency_mean"], row["sufficiency_sd"]),
        })

json_path = REPO / "results/paper_audit/alpha_tradeoff_data.json"
json_path.write_text(json.dumps(out, indent=2) + "\n")

# ---- Figure: two panels, means with auditor-computed 95% CI bars ----
plt.rcParams.update({"font.size": 10})
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharex=True)
colors = {"roberta": "#1f77b4", "bilstm": "#d62728", "distilbert": "#2ca02c"}
markers = {"roberta": "o", "bilstm": "s", "distilbert": "^"}

for model in ["roberta", "bilstm", "distilbert"]:
    rows = data[model]["alphas"]
    comp = [r["comprehensiveness_mean"] for r in rows]
    comp_err = [1.96 * r["comprehensiveness_sd"] / np.sqrt(N) for r in rows]
    suff = [r["sufficiency_mean"] for r in rows]
    suff_err = [1.96 * r["sufficiency_sd"] / np.sqrt(N) for r in rows]
    axes[0].errorbar(ALPHAS, comp, yerr=comp_err, marker=markers[model],
                     color=colors[model], label=LABELS[model], capsize=3, lw=1.6)
    axes[1].errorbar(ALPHAS, suff, yerr=suff_err, marker=markers[model],
                     color=colors[model], label=LABELS[model], capsize=3, lw=1.6)

axes[0].set_title("Comprehensiveness (higher = better)")
axes[0].set_ylabel("Comprehensiveness")
axes[1].set_title("Sufficiency (lower = better)")
axes[1].set_ylabel("Sufficiency")
for ax in axes:
    ax.set_xlabel("LITA blending weight α  (0 = pure Transformers-Interpret, 1 = pure LIME)")
    ax.set_xticks(ALPHAS)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
fig.suptitle("LITA alpha trade-off by model — magnitude-preserving variant (n = 49, k = 3, seed 42)",
             fontsize=11, fontweight="bold")
fig.tight_layout(rect=[0, 0.10, 1, 0.93])
fig.text(0.5, 0.01,
         "RoBERTa comprehensiveness peaks at α = 0.75 (0.1424, not 0.5); α = 0.5 gives the lowest sufficiency on all three models.\n"
         "Error bars: auditor-computed 95% CIs from stored SDs (mean ± 1.96·SD/√49); no CI is stored in the repo. "
         "All CIs overlap across α, so no weight is statistically established as best. "
         "No selection criterion was preregistered.",
         ha="center", fontsize=8, style="italic", wrap=True)
png1 = REPO.parent / "phishing_xai_ieee/figs/alpha_tradeoff_by_model.png"
png2 = Path("/home/hatch/workspace/goals/phishing-xai-research-paper-and-linkedin-post/files/phishing-xai-presentation/alpha_tradeoff_by_model.png")
fig.savefig(png1, dpi=200)
fig.savefig(png2, dpi=200)
print("wrote", png1)
print("wrote", png2)
print("wrote", json_path)
for model in ["roberta", "bilstm", "distilbert"]:
    rows = data[model]["alphas"]
    print(model, "comp:", [round(r["comprehensiveness_mean"], 4) for r in rows])
    print(model, "suff:", [round(r["sufficiency_mean"], 4) for r in rows])
