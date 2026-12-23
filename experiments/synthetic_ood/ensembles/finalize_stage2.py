"""Finalize STAGE 2: weighted soft voting (weights on VALIDATION only, simplex
grid step 0.05, objective validation F1 at threshold 0.5), synthetic-OOD-test
ensembles, per-category recall, results JSON + markdown table.
Weighted variants run only where every member has validation probabilities;
others are NOT RUN YET with reason. Synthetic set: single-generator synthetic
OOD, never real-world OOD; never trained on, no thresholds/weights fitted on it.
"""
import itertools, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]; OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from phishing_xai.baselines import compute_metrics_full

def M(y, p): return compute_metrics_full(np.asarray(y, int), np.asarray(p, float), threshold=0.5)
def fmt(m): return f"{m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['roc_auc']:.4f} | {m['false_positive_rate']:.4f} | {m['accuracy']:.4f}"

y_test = np.load(OUT / "test_y_true.npy"); y_val = np.load(OUT / "val_y_true.npy")
rows = [json.loads(l) for l in open(ROOT / "experiments/synthetic_ood/synthetic_ood_test.jsonl")]
y_syn = np.array([int(r["label"]) for r in rows]); cats = [r["category"] for r in rows]

test_p = {n: np.load(OUT / f"test_prob_{n}.npy") for n in
          ["roberta", "distilbert", "cnn", "bilstm", "tfidf_lr", "tfidf_svm"]}
syn_p = {}
for n in test_p:
    f = OUT / f"synthetic_prob_{n}.npy"
    if f.exists(): syn_p[n] = np.load(f)
val_p = {}
for n, f in [("cnn", ROOT / "experiments/synthetic_ood/cnn_retrain/cnn_seed42_val_prob.npy"),
             ("distilbert", OUT / "val_prob_distilbert.npy"), ("roberta", OUT / "val_prob_roberta.npy"),
             ("tfidf_lr", OUT / "val_prob_tfidf_lr_retrained.npy"),
             ("tfidf_svm", OUT / "val_prob_tfidf_svm_retrained.npy")]:
    if Path(f).exists(): val_p[n] = np.load(f)

ENSEMBLES = {"roberta+cnn": ["roberta", "cnn"], "roberta+distilbert": ["roberta", "distilbert"],
             "roberta+distilbert+tfidf_svm": ["roberta", "distilbert", "tfidf_svm"],
             "distilbert+tfidf_svm": ["distilbert", "tfidf_svm"],
             "roberta+tfidf_svm": ["roberta", "tfidf_svm"]}

def simplex(k, step=0.05):
    units = int(round(1 / step))
    for combo in itertools.combinations(range(units + k - 1), k - 1):
        cuts = [-1, *combo, units + k - 1]
        yield tuple((cuts[i + 1] - cuts[i] - 1) / units for i in range(k))

weighted = {}
for ename, members in ENSEMBLES.items():
    if not all(m in val_p for m in members):
        missing = [m for m in members if m not in val_p]
        weighted[ename] = {"status": "NOT RUN YET",
                           "reason": f"no validation probabilities for {missing}: RoBERTa val n=2,803 at max_length 512 on 2 shared CPU threads not run (measured: DistilBERT val max_length 256 took 924 s; RoBERTa synthetic 598 short emails took 194 s vs DistilBERT 99 s, projecting RoBERTa val well beyond the time-box)"}
        continue
    best = None
    for w in simplex(len(members)):
        p = sum(wi * val_p[m] for wi, m in zip(w, members))
        f1 = M(y_val, p)["f1"]
        if best is None or f1 > best[0] + 1e-12: best = (f1, w)
    f1v, w = best
    entry = {"status": "ok", "weights": dict(zip(members, [float(x) for x in w])),
             "grid": "simplex step 0.05, objective validation F1 at 0.5",
             "val_f1_at_weights": float(f1v),
             "val_metrics_at_weights": M(y_val, sum(wi * val_p[m] for wi, m in zip(w, members))),
             "test_metrics_at_0.5": M(y_test, sum(wi * test_p[m] for wi, m in zip(w, members)))}
    np.save(OUT / f"test_prob_ensw_{ename.replace('+','_')}.npy",
            sum(wi * test_p[m] for wi, m in zip(w, members)))
    if all(m in syn_p for m in members):
        sp = sum(wi * syn_p[m] for wi, m in zip(w, members))
        np.save(OUT / f"synthetic_prob_ensw_{ename.replace('+','_')}.npy", sp)
        entry["synthetic_metrics_at_0.5"] = M(y_syn, sp)
    weighted[ename] = entry

syn_ens = {}
for ename, members in ENSEMBLES.items():
    if all(m in syn_p for m in members):
        sp = np.mean([syn_p[m] for m in members], axis=0)
        np.save(OUT / f"synthetic_prob_ens_{ename.replace('+','_')}.npy", sp)
        syn_ens[ename] = M(y_syn, sp)
    else:
        syn_ens[ename] = {"status": "NOT RUN YET", "reason": f"missing synthetic probs for {[m for m in members if m not in syn_p]}"}

# per-category recall (phishing cats) + FPR-ish FP rate (legit cats), per individual model
per_cat = {}
for n, p in syn_p.items():
    pred = (p >= 0.5).astype(int); d = {}
    for c in sorted(set(cats)):
        idx = [i for i, x in enumerate(cats) if x == c]
        if y_syn[idx[0]] == 1: d[c] = {"n": len(idx), "recall": float(pred[idx].mean())}
        else: d[c] = {"n": len(idx), "fp_rate": float(pred[idx].mean())}
    per_cat[n] = d

phase1 = json.load(open(OUT / "phase1_indist.json"))
results = {
 "stage": "STAGE 2 ensembles + synthetic-OOD-test scoring",
 "seed_discipline": "RoBERTa single seed 42; DistilBERT seed 42; CNN fresh CPU seed 42; TF-IDF/BiLSTM seed-42 entries; bootstrap seed 42",
 "threshold": 0.5, "weights_fitted_on": "validation only (simplex grid 0.05, val F1)",
 "synthetic_ood_caveat": "single-generator synthetic OOD (598 emails, 300 safe/298 phishing), NEVER real-world OOD; never trained on; no threshold/weight fitting on it",
 "preprocessing_synthetic": "clean_text(subject+newline+body)",
 "alignment": phase1["alignment"],
 "constituent_test_metrics": {n: M(y_test, p) for n, p in test_p.items()},
 "sanity_max_abs_diff_vs_recorded": {n: phase1["sanity"][n]["max_abs_diff_PRF1_AUC"] for n in test_p},
 "ensembles_equal_weight_test": phase1["ensembles_equal_weight"],
 "ensembles_weighted": weighted,
 "synthetic_individual_metrics": {n: M(y_syn, p) for n, p in syn_p.items()},
 "synthetic_ensembles_equal_weight": syn_ens,
 "synthetic_per_category": per_cat,
 "val_probabilities_available": sorted(val_p.keys()),
}
for extra in ["phase1_tfidf_synthetic.json", "phase_distilbert.json", "phase_roberta.json"]:
    if (OUT / extra).exists(): results[extra.replace(".json", "")] = json.load(open(OUT / extra))
(OUT / "stage2_results.json").write_text(json.dumps(results, indent=1, default=float))

L = ["# Stage 2 — ensembles (in-distribution) + synthetic-OOD-test scoring", "",
 "Seed discipline: RoBERTa single seed 42; DistilBERT seed 42; CNN fresh CPU seed 42; "
 "TF-IDF/BiLSTM seed-42 entries. Threshold 0.5 throughout. Ensemble weights (where run) fitted on "
 "VALIDATION only (simplex grid step 0.05, objective validation F1). Synthetic-OOD-test = 598 emails "
 "(300 safe / 298 phishing) from a single generator: synthetic OOD only, never real-world OOD; "
 "never trained on and no thresholds/weights fitted on it. Synthetic preprocessing: "
 "clean_text(subject + newline + body). TF-IDF LR/SVC had no saved artefact and were retrained as "
 "scorers on the original synonym-balanced (seed 42) training partition with the recorded seed-42 config.",
 "", "## Constituents, in-distribution test (n=3,495; 2,173 safe / 1,322 phishing)", "",
 "| model | P | R | F1 | ROC-AUC | FPR | Acc |", "|---|---|---|---|---|---|---|"]
for n in test_p: L.append(f"| {n} | {fmt(M(y_test, test_p[n]))} |")
L += ["", "## Equal-weight soft-voting ensembles, test n=3,495", "",
 "| ensemble | P | R | F1 | ROC-AUC | FPR | Acc | strongest constituent | ΔF1 [95% CI] | ΔP [95% CI] |",
 "|---|---|---|---|---|---|---|---|---|---|"]
for ename, e in phase1["ensembles_equal_weight"].items():
    b = e["bootstrap_paired_10000_seed42"]
    L.append(f"| {ename} | {fmt(e['metrics_at_0.5'])} | {e['strongest_constituent_by_f1']} | "
             f"{b['f1_diff_point']:+.4f} [{b['f1_diff_ci95'][0]:+.4f}, {b['f1_diff_ci95'][1]:+.4f}] | "
             f"{b['precision_diff_point']:+.4f} [{b['precision_diff_ci95'][0]:+.4f}, {b['precision_diff_ci95'][1]:+.4f}] |")
L += ["", "Paired bootstrap: 10,000 resamples, seed 42. No superiority claim unless the CI excludes zero.", "",
 "## Weighted soft voting (weights on validation only)", ""]
for ename, w in weighted.items():
    if w["status"] != "ok": L.append(f"- {ename}: NOT RUN YET — {w['reason']}")
    else: L.append(f"- {ename}: weights {w['weights']}, val F1 {w['val_f1_at_weights']:.4f}; "
                   f"test P/R/F1/AUC/FPR/Acc = {fmt(w['test_metrics_at_0.5'])}")
L += ["", "## Synthetic-OOD-test (n=598), threshold 0.5", "",
 "| model/ensemble | P | R | F1 | ROC-AUC | FPR | Acc | TN | FP | FN | TP |", "|---|---|---|---|---|---|---|---|---|---|---|"]
def syn_row(name, m):
    cm = m["confusion_matrix"]
    return f"| {name} | {fmt(m)} | {cm[0][0]} | {cm[0][1]} | {cm[1][0]} | {cm[1][1]} |"
for n in syn_p: L.append(syn_row(n, M(y_syn, syn_p[n])))
for ename, m in syn_ens.items():
    L.append(syn_row(ename + " (equal)", m) if "precision" in m else f"| {ename} (equal) | NOT RUN YET: {m['reason']} |")
for ename, w in weighted.items():
    if w.get("synthetic_metrics_at_0.5"): L.append(syn_row(ename + " (weighted)", w["synthetic_metrics_at_0.5"]))
L += ["", "## Per-category phishing recall on synthetic-OOD-test (individual models)", ""]
phish_cats = sorted({c for c, y in zip(cats, y_syn) if y == 1})
L.append("| category (n) | " + " | ".join(syn_p.keys()) + " |")
L.append("|---|" + "---|" * len(syn_p))
for c in phish_cats:
    n = cats.count(c)
    L.append(f"| {c} ({n}) | " + " | ".join(f"{per_cat[m][c]['recall']:.2f}" for m in syn_p) + " |")
L += ["", "## Interpretation notes", "",
 "- Single-generator limitation: all 598 synthetic emails come from one generator family, so these "
 "numbers measure fit to that generator's style, not detection of real modern phishing.",
 "- Fresh CNN (seed 42, CPU) is precision-heavy / recall-light at 0.5 (in-distribution P 0.9834 / "
 "R 0.8986; validation-fitted threshold 0.5072), so equal-weight ensembles containing it inherit a "
 "recall drag at 0.5 even where its ROC-AUC is high.",
 "- DistilBERT degenerate-precision caveat does NOT apply here: synthetic P 0.6436 / R 0.6242, "
 "no near-1 precision with collapsed recall; it has the best synthetic ROC-AUC (0.7105).",
 "- In-distribution, only roberta+distilbert+tfidf_svm (E-C11) has both ΔF1 and ΔP bootstrap CIs "
 "excluding zero vs its strongest constituent; the other ensembles' F1 differences are not "
 "distinguishable from zero, though several precision gains are.",
 "- Validation-fitted weights do not transfer to the synthetic set: distilbert+tfidf_svm weighted "
 "(0.1/0.9, val-optimal) beats equal-weight in-distribution (F1 0.9876 vs 0.9840) but is worse on "
 "synthetic-OOD (F1 0.5637 vs 0.6167), because validation rewards the TF-IDF SVM that collapses "
 "synthetically (AUC 0.5887).",
 "- Synthetic collapse is broad: every model drops from F1 0.94-0.98 in-distribution to "
 "0.45-0.65 synthetic; ensembles do not rescue it (best synthetic ensemble F1 0.6556, "
 "roberta+distilbert). BEC impersonation recall is near-zero for all models (0.08-0.22)."]
(OUT / "stage2_tables.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
