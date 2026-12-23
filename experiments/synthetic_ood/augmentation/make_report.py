"""Build REPORT.md (before/after table) from results.json. Run after training."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
doc = json.loads((OUT / "results.json").read_text())
entries = {(e["model"], e["condition"], e["seed"]): e for e in doc["entries"]}
MODELS = [("tfidf_lr", [42, 1, 7]), ("tfidf_svm", [42, 1, 7]),
          ("bilstm", [42]), ("cnn", [42])]
SETS = [("test", "In-distribution test (n=3,495)"),
        ("synthetic_ood_test", "Synthetic-OOD-test (n=598)"),
        ("phishnchips", "PhishNChips core primary (n=2,000)")]


def fmt(m):
    tn, fp = m["confusion_matrix"][0]
    fn, tp = m["confusion_matrix"][1]
    return (f"{m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | "
            f"{m['roc_auc']:.4f} | {m['false_positive_rate']:.4f} | "
            f"{tn}/{fp}/{fn}/{tp}")


lines = []
lines.append("# Stage 3 — Augmentation training: original-only vs original+synthetic (light models)\n")
lines.append("Threshold 0.5 primary. Confusion as TN/FP/FN/TP. Validation-fitted "
             "thresholds (target recall 0.90, validation only) and metrics at those "
             "thresholds are in `results.json`; probabilities in `probs/`.\n")
for ds, title in SETS:
    lines.append(f"## {title}\n")
    lines.append("| Model | Seed | Condition | Precision | Recall | F1 | ROC-AUC | FPR | TN/FP/FN/TP |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for model, seeds in MODELS:
        for seed in seeds:
            for cond in ("original", "augmented", "augmented_x3"):
                e = entries.get((model, cond, seed))
                if e is None:
                    if cond != "augmented_x3":
                        lines.append(f"| {model} | {seed} | {cond} | NOT RUN YET | | | | | |")
                    continue
                lines.append(f"| {model} | {seed} | {cond} | {fmt(e['eval'][ds]['metrics_at_0.5'])} |")
    lines.append("")
lines.append("## Deltas (augmented - original, F1 / recall at 0.5)\n")
lines.append("| Model | Seed | test dF1/dR | synthetic-OOD dF1/dR | PhishNChips dF1/dR |")
lines.append("|---|---|---|---|---|")
for model, seeds in MODELS:
    for seed in seeds:
        a, b = entries.get((model, "original", seed)), entries.get((model, "augmented", seed))
        if not a or not b:
            lines.append(f"| {model} | {seed} | NOT RUN YET | | |")
            continue
        cells = []
        for ds, _ in SETS:
            ma, mb = a["eval"][ds]["metrics_at_0.5"], b["eval"][ds]["metrics_at_0.5"]
            cells.append(f"{mb['f1']-ma['f1']:+.4f} / {mb['recall']-ma['recall']:+.4f}")
        lines.append(f"| {model} | {seed} | " + " | ".join(cells) + " |")
lines.append("")
(OUT / "tables.md").write_text("\n".join(lines))
print("\n".join(lines))
