"""Kaggle: RoBERTa + DistilBERT fine-tuning, original-only vs original+synthetic.

STATUS: NOT RUN YET - owner approved this exact stage on 20 Dec 2026;
quota must still be checked on Kaggle before running (quota UNVERIFIED
from here). Prepared 2026-12-20 (Stage 3).

Design (same splits/protocol as Stage-3 light models):
- Splits: phishing_xai.baselines.load_splits (load_data + deduplicate_data,
  results/splits.json): train 11,215 / val 2,803 / test 3,495.
- clean_text preprocessing everywhere; train-only synonym balancing
  balance_training_data(seed=42) -> balanced train 14,078.
- Conditions: "original" (balanced 14,078) vs "augmented"
  (balanced + synthetic_train.jsonl 602 appended = 14,680;
  synthetic = 5.37% of original train, 4.10% of final training set;
  text = clean_text(subject + "\\n" + body)).
- synthetic_ood_test.jsonl (598) is NEVER trained on and NEVER used for
  threshold fitting. Thresholds fit on VALIDATION only
  (fit_threshold_for_recall, target recall 0.90); primary reporting at 0.5.
- RoBERTa (seed 42, both conditions): roberta-base, batch 8, lr 1e-5,
  epochs 3, max_length 256, weight_decay 0.01, patience 3, AMP;
  best-state by VALIDATION F1 via phishing_xai.train.train_model
  (its original protocol; tuned config from Stage B random search).
- DistilBERT (seeds 42/1/7, both conditions): distilbert-base-uncased,
  batch 16, lr 2e-5, epochs 3, max_length 256, weight_decay 0.01,
  patience 3, AMP; best-state by val precision s.t. val recall >= 0.85
  via phishing_xai.baselines.train_distilbert (its original protocol).
- Evaluation per trained model: test (3,495), synthetic-OOD-test (598),
  PhishNChips core (2,000; clean_text(subject+"\\n"+body), phish_label).
  Metrics P/R/F1/ROC-AUC/FPR + confusion at 0.5 and at val threshold.
- Saves per run: checkpoint, val/test/synthetic-OOD/PhishNChips
  probability .npy files, and one results.json (incremental, resumable:
  completed runs are skipped on re-run unless --force).

Expected Kaggle inputs (see README.md for upload steps): a dataset
containing the repo (src/, data/Phishing_Email.csv, results/splits.json)
plus synthetic_train.jsonl, synthetic_ood_test.jsonl and
phishnchips_core_emails.csv. Paths are auto-discovered under /kaggle/input
or given explicitly with --repo_root / --synthetic_dir / --phishnchips_csv.
Outputs go to /kaggle/working/augmentation_transformers/ by default.

Usage on Kaggle (GPU T4 x1 or P100, Internet ON for pretrained weights):
    python train_transformers_augmentation.py
    python train_transformers_augmentation.py --models distilbert --seeds 42
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROBERTA_CFG = dict(model_name="roberta-base", batch_size=8, lr=1e-5,
                   epochs=3, max_length=256, weight_decay=0.01, patience=3)
DISTILBERT_CFG = dict(model_name="distilbert-base-uncased", batch_size=16,
                      lr=2e-5, epochs=3, max_length=256,
                      weight_decay=0.01, patience=3)


def find_one(patterns, roots):
    for root in roots:
        for pat in patterns:
            hits = sorted(Path(root).rglob(pat)) if Path(root).exists() else []
            if hits:
                return hits[0]
    return None


def discover(args):
    roots = ["/kaggle/input", "."]
    repo_root = Path(args.repo_root) if args.repo_root else None
    if repo_root is None:
        splits = find_one(["splits.json"], roots)
        if splits is not None:
            repo_root = splits.parent.parent
    if repo_root is None or not (repo_root / "src/phishing_xai").exists():
        raise SystemExit("Repo not found: pass --repo_root pointing at the "
                         "uploaded repo root (containing src/, data/, results/).")
    syn_dir = Path(args.synthetic_dir) if args.synthetic_dir else None
    if syn_dir is None:
        f = find_one(["synthetic_train.jsonl"], roots + [str(repo_root)])
        syn_dir = f.parent if f else None
    if syn_dir is None:
        raise SystemExit("synthetic_train.jsonl not found: pass --synthetic_dir.")
    pnc = Path(args.phishnchips_csv) if args.phishnchips_csv else \
        find_one(["phishnchips_core_emails.csv"], roots + [str(repo_root)])
    if pnc is None:
        raise SystemExit("phishnchips_core_emails.csv not found: pass --phishnchips_csv.")
    return repo_root, syn_dir, pnc


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo_root", default=None)
    ap.add_argument("--synthetic_dir", default=None)
    ap.add_argument("--phishnchips_csv", default=None)
    ap.add_argument("--output_dir", default="/kaggle/working/augmentation_transformers")
    ap.add_argument("--models", nargs="+", default=["roberta", "distilbert"],
                    choices=["roberta", "distilbert"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None,
                    help="default: roberta [42], distilbert [42 1 7]")
    ap.add_argument("--conditions", nargs="+", default=["original", "augmented"],
                    choices=["original", "augmented"])
    ap.add_argument("--force", action="store_true", help="re-run completed runs")
    args = ap.parse_args()

    import numpy as np
    import pandas as pd
    import torch

    if not torch.cuda.is_available():
        print("WARNING: no CUDA device - this script is sized for a Kaggle GPU; "
              "CPU fine-tuning will be extremely slow.", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

    repo_root, syn_dir, pnc_csv = discover(args)
    print("repo_root:", repo_root, "\nsynthetic_dir:", syn_dir, "\nphishnchips:", pnc_csv)
    sys.path.insert(0, str(repo_root / "src"))

    from phishing_xai.augment import balance_training_data
    from phishing_xai.baselines import (compute_metrics_full,
                                        fit_threshold_for_recall, load_splits,
                                        train_distilbert)
    from phishing_xai.data import clean_text
    from phishing_xai.model import create_dataloader, load_tokenizer_and_model
    from phishing_xai.train import evaluate_dataloader, train_model
    from phishing_xai.utils import set_seed

    out = Path(args.output_dir)
    (out / "probs").mkdir(parents=True, exist_ok=True)
    results_path = out / "results.json"
    doc = json.loads(results_path.read_text()) if results_path.exists() else {"entries": []}

    # ---- data (identical protocol to Stage-3 light models) ----
    set_seed(42)
    splits = load_splits(repo_root / "data/Phishing_Email.csv",
                         repo_root / "results/splits.json", seed=42)
    assert (len(splits["train"]), len(splits["val"]), len(splits["test"])) == (11215, 2803, 3495)
    set_seed(42)
    balanced = balance_training_data(splits["train"], text_col="clean_text",
                                     label_col="label", seed=42)
    b_texts = balanced["clean_text"].tolist()
    b_labels = balanced["label"].astype(int).tolist()
    assert len(b_texts) == 14078

    def load_jsonl(name):
        rows = [json.loads(l) for l in open(syn_dir / name, encoding="utf-8")]
        return ([clean_text(f"{r['subject']}\n{r['body']}") for r in rows],
                [int(r["label"]) for r in rows])

    syn_texts, syn_labels = load_jsonl("synthetic_train.jsonl")
    ood_texts, ood_labels = load_jsonl("synthetic_ood_test.jsonl")
    assert len(syn_texts) == 602 and len(ood_texts) == 598

    pnc = pd.read_csv(pnc_csv)
    pnc_texts, pnc_labels = [], []
    for _, r in pnc.iterrows():
        c = json.loads(r["email_content"])
        pnc_texts.append(clean_text(f"{c.get('subject','')}\n{c.get('body','')}"))
        pnc_labels.append(int(r["phish_label"]))
    assert len(pnc_texts) == 2000

    val_texts = splits["val"]["clean_text"].tolist()
    val_labels = splits["val"]["label"].astype(int).tolist()
    eval_sets = {
        "test": (splits["test"]["clean_text"].tolist(),
                 splits["test"]["label"].astype(int).tolist()),
        "synthetic_ood_test": (ood_texts, ood_labels),
        "phishnchips": (pnc_texts, pnc_labels),
    }
    for name, (_, labels) in eval_sets.items():
        np.save(out / "probs" / f"y_true_{name}.npy", np.asarray(labels, dtype=int))
    np.save(out / "probs" / "y_true_val.npy", np.asarray(val_labels, dtype=int))

    train_by_condition = {
        "original": (b_texts, b_labels),
        "augmented": (b_texts + syn_texts, b_labels + syn_labels),
    }

    def predict(model, tokenizer, texts, batch_size, max_length):
        loader = create_dataloader(texts, [0] * len(texts), tokenizer,
                                   batch_size=batch_size * 2, shuffle=False,
                                   max_length=max_length)
        _, _, _, prob = evaluate_dataloader(model, loader, device)
        return np.asarray(prob, dtype=float)

    def evaluate_and_save(model_name, condition, seed, model, tokenizer,
                          cfg, train_info):
        val_prob = predict(model, tokenizer, val_texts,
                           cfg["batch_size"], cfg["max_length"])
        np.save(out / "probs" / f"{model_name}_{condition}_seed{seed}_val_prob.npy", val_prob)
        thr = fit_threshold_for_recall(val_labels, val_prob, target_recall=0.90)
        entry = {"model": model_name, "condition": condition, "seed": seed,
                 "config": cfg, "train_info": train_info,
                 "threshold_val": thr, "eval": {}}
        for ds, (texts, labels) in eval_sets.items():
            prob = predict(model, tokenizer, texts, cfg["batch_size"], cfg["max_length"])
            np.save(out / "probs" / f"{model_name}_{condition}_seed{seed}_{ds}_prob.npy", prob)
            entry["eval"][ds] = {
                "metrics_at_0.5": compute_metrics_full(labels, prob, threshold=0.5),
                "metrics_at_val_threshold": compute_metrics_full(
                    labels, prob, threshold=thr["threshold"]),
            }
            m = entry["eval"][ds]["metrics_at_0.5"]
            print(f"RESULT {model_name} {condition} seed{seed} {ds}: "
                  f"P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} "
                  f"AUC={m['roc_auc']:.4f} FPR={m['false_positive_rate']:.4f} "
                  f"cm={m['confusion_matrix']}", flush=True)
        key = (model_name, condition, seed)
        doc["entries"] = [e for e in doc["entries"]
                          if (e["model"], e["condition"], e["seed"]) != key] + [entry]
        results_path.write_text(json.dumps(doc, indent=2))
        print("SAVED", key, "->", results_path, flush=True)

    def already_done(model_name, condition, seed):
        return any((e["model"], e["condition"], e["seed"]) == (model_name, condition, seed)
                   for e in doc["entries"])

    plan = []
    if "roberta" in args.models:
        plan += [("roberta", c, s) for c in args.conditions
                 for s in (args.seeds or [42])]
    if "distilbert" in args.models:
        plan += [("distilbert", c, s) for c in args.conditions
                 for s in (args.seeds or [42, 1, 7])]
    print("PLAN:", plan, flush=True)

    for model_name, condition, seed in plan:
        if already_done(model_name, condition, seed) and not args.force:
            print(f"SKIP completed {model_name} {condition} seed{seed}", flush=True)
            continue
        texts, labels = train_by_condition[condition]
        run_dir = out / f"{model_name}_{condition}_seed{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        if model_name == "roberta":
            cfg = ROBERTA_CFG
            set_seed(seed)
            tokenizer, model = load_tokenizer_and_model(cfg["model_name"], num_labels=2,
                                                        device=device)
            train_loader = create_dataloader(texts, labels, tokenizer,
                                             batch_size=cfg["batch_size"], shuffle=True,
                                             max_length=cfg["max_length"])
            val_loader = create_dataloader(val_texts, val_labels, tokenizer,
                                           batch_size=cfg["batch_size"] * 2, shuffle=False,
                                           max_length=cfg["max_length"])
            test_texts, test_labels = eval_sets["test"]
            test_loader = create_dataloader(test_texts, test_labels, tokenizer,
                                            batch_size=cfg["batch_size"] * 2, shuffle=False,
                                            max_length=cfg["max_length"])
            summary = train_model(
                model, train_loader, val_loader, test_loader,
                epochs=cfg["epochs"], learning_rate=cfg["lr"],
                weight_decay=cfg["weight_decay"], use_amp=True,
                early_stopping_patience=cfg["patience"], device=device,
                output_dir=run_dir, checkpoint_name="best_roberta.pt", seed=seed)
            # train_model leaves `model` loaded with the best-val-F1 state.
            train_info = {"best_epoch": summary["best_epoch"],
                          "best_val_f1": summary["best_val_f1"],
                          "history": summary["history"],
                          "checkpoint": str(run_dir / "best_roberta.pt"),
                          "train_wall_seconds": time.perf_counter() - t0,
                          "train_n": len(texts),
                          "best_state_rule": "validation F1 (train_model, original RoBERTa protocol)"}
            tokenizer.save_pretrained(run_dir / "tokenizer")
            evaluate_and_save(model_name, condition, seed, model, tokenizer,
                              cfg, train_info)
        else:
            cfg = DISTILBERT_CFG
            result = train_distilbert(
                texts, labels, val_texts, val_labels,
                test_texts=None, test_labels=None,  # uniform eval below is the single test pass
                model_name=cfg["model_name"], batch_size=cfg["batch_size"],
                lr=cfg["lr"], epochs=cfg["epochs"], max_length=cfg["max_length"],
                weight_decay=cfg["weight_decay"], patience=cfg["patience"],
                seed=seed, device=device, output_dir=run_dir,
                checkpoint_name="best_distilbert.pt", save_best=True, use_amp=True)
            model, tokenizer = result.pop("_model"), result.pop("_tokenizer")
            train_info = {k: result.get(k) for k in
                          ("train_seconds", "epochs_run", "best_epoch",
                           "best_val_f1", "best_val_metrics", "floor_met",
                           "history", "n_params", "checkpoint")}
            train_info["train_wall_seconds"] = time.perf_counter() - t0
            train_info["train_n"] = len(texts)
            train_info["best_state_rule"] = ("val precision s.t. val recall>=0.85 "
                                             "(train_distilbert, original DistilBERT protocol)")
            evaluate_and_save(model_name, condition, seed, model, tokenizer,
                              cfg, train_info)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("ALL DONE ->", results_path, flush=True)


if __name__ == "__main__":
    main()
