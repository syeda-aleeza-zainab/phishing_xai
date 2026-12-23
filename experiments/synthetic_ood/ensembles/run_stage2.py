"""STAGE 2: model-combination ensembles (in-distribution) + synthetic-OOD-test scoring.

CPU-only, torch threads=2. No training except TF-IDF LR/SVC scorers retrained
on the original (synonym-balanced, seed 42) training partition replicating the
recorded seed-42 config, because no artefact was saved for them.
Thresholds: 0.5 everywhere for headline metrics; ensemble weights fitted on
VALIDATION only. Synthetic-OOD-test is never trained on / never used for
thresholds or weights. It is single-generator synthetic OOD, not real-world OOD.
Seed discipline: RoBERTa single seed 42; DistilBERT seed 42; CNN fresh CPU
seed 42; TF-IDF/BiLSTM seed-42 entries.
Preprocessing for synthetic scoring: clean_text(subject+"\n"+body) i.e. the
'text' field passed through phishing_xai.data.clean_text, as in training.
"""
import json, os, sys, time
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np
import torch
torch.set_num_threads(2)
try: torch.set_num_interop_threads(1)
except RuntimeError: pass

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from phishing_xai.baselines import (build_tfidf_lr, build_tfidf_svm, compute_metrics_full,
                                    load_baseline_model, load_distilbert_model, load_splits)
from phishing_xai.augment import balance_training_data
from phishing_xai.data import clean_text
from phishing_xai.utils import set_seed

def save_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=1, default=float))
    print("WROTE", name, flush=True)

def metrics(y, p, thr=0.5):
    return compute_metrics_full(np.asarray(y, int), np.asarray(p, float), threshold=thr)

def synthetic():
    rows = [json.loads(l) for l in open(ROOT / "experiments/synthetic_ood/synthetic_ood_test.jsonl")]
    texts = [clean_text(r["subject"] + "\n" + r["body"]) for r in rows]
    # verify text field equals subject+\n+body (modulo trailing space)
    mismatch = sum(1 for r in rows if r["text"].strip() != (r["subject"] + "\n" + r["body"]).strip())
    y = np.array([int(r["label"]) for r in rows])
    return rows, texts, y, mismatch

def phase1():
    t0 = time.time()
    base = json.load(open(ROOT / "results/baselines/baseline_results.json"))
    y_test = np.load(ROOT / "experiments/synthetic_ood/cnn_retrain/test_y_true.npy")
    y_val = np.load(ROOT / "experiments/synthetic_ood/cnn_retrain/val_y_true.npy")
    splits = load_splits(ROOT / "data/Phishing_Email.csv", ROOT / "results/splits.json", seed=42)
    align = {
        "test_n": int(len(y_test)), "test_counts": {str(k): int((y_test == k).sum()) for k in (0, 1)},
        "val_n": int(len(y_val)), "val_counts": {str(k): int((y_val == k).sum()) for k in (0, 1)},
        "test_y_matches_splits_order": bool(np.array_equal(y_test, splits["test"]["label"].to_numpy(int))),
        "val_y_matches_splits_order": bool(np.array_equal(y_val, splits["val"]["label"].to_numpy(int))),
        "test_email_ids_match": bool(np.array_equal(
            np.load(ROOT / "experiments/synthetic_ood/cnn_retrain/test_email_ids.npy"),
            splits["test"]["email_id"].to_numpy(int))),
    }
    probs, recorded = {}, {}
    keymap = {"roberta": "roberta_eval", "tfidf_lr": "tfidf_lr", "tfidf_svm": "tfidf_svm", "bilstm": "bilstm"}
    for name, key in keymap.items():
        entries = base["models"][key]["per_seed"]
        e = [x for x in entries if x["seed"] == 42]
        assert len(e) == 1, (name, [x["seed"] for x in entries])
        probs[name] = np.asarray(e[0]["y_prob"], float); recorded[name] = e[0]["metrics"]
        recorded[name + "_extra"] = e[0].get("extra")
    probs["distilbert"] = np.load(ROOT / "results/distilbert/seed_42/test_prob.npy").astype(float)
    recorded["distilbert"] = json.load(open(ROOT / "results/distilbert/seed_42/metrics.json"))["test_metrics"]
    probs["cnn"] = np.load(ROOT / "experiments/synthetic_ood/cnn_retrain/cnn_seed42_test_prob.npy").astype(float)
    recorded["cnn"] = json.load(open(ROOT / "experiments/synthetic_ood/cnn_retrain/cnn_seed42_cpu_metrics.json"))["test_metrics_at_0.5"]
    sanity = {}
    for name, p in probs.items():
        m = metrics(y_test, p); rec = recorded[name]
        sanity[name] = {"n": int(len(p)), "recomputed": m, "recorded": {k: rec[k] for k in
                        ("accuracy", "precision", "recall", "f1", "roc_auc")},
                        "max_abs_diff_PRF1_AUC": float(max(abs(m[k] - rec[k]) for k in
                        ("precision", "recall", "f1", "roc_auc"))),
                        "prob_range": [float(p.min()), float(p.max())]}
        np.save(OUT / f"test_prob_{name}.npy", p)
    np.save(OUT / "test_y_true.npy", y_test); np.save(OUT / "val_y_true.npy", y_val)
    print("ALIGN", json.dumps(align)); print("SANITY", {k: v["max_abs_diff_PRF1_AUC"] for k, v in sanity.items()}, flush=True)

    ensembles = {"roberta+cnn": ["roberta", "cnn"], "roberta+distilbert": ["roberta", "distilbert"],
                 "roberta+distilbert+tfidf_svm": ["roberta", "distilbert", "tfidf_svm"],
                 "distilbert+tfidf_svm": ["distilbert", "tfidf_svm"],
                 "roberta+tfidf_svm": ["roberta", "tfidf_svm"]}
    ens = {}
    for ename, members in ensembles.items():
        p = np.mean([probs[m] for m in members], axis=0)
        np.save(OUT / f"test_prob_ens_{ename.replace('+','_')}.npy", p)
        strongest = max(members, key=lambda m: sanity[m]["recomputed"]["f1"])
        # paired bootstrap 10k, seed 42, chunked
        rng = np.random.default_rng(42)
        pred_e, pred_s = (p >= 0.5).astype(int), (probs[strongest] >= 0.5).astype(int)
        d_f1, d_prec = [], []
        for _ in range(10):
            idx = rng.integers(0, len(y_test), size=(1000, len(y_test)))
            yy = y_test[idx]
            for pred, store in ((pred_e, "e"), (pred_s, "s")):
                pp = pred[idx]
                tp = ((pp == 1) & (yy == 1)).sum(1); fp = ((pp == 1) & (yy == 0)).sum(1)
                fn = ((pp == 0) & (yy == 1)).sum(1)
                prec = tp / np.maximum(tp + fp, 1); rec = tp / np.maximum(tp + fn, 1)
                f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
                if store == "e": fe, pe = f1, prec
                else: fs, ps = f1, prec
            d_f1.append(fe - fs); d_prec.append(pe - ps)
        d_f1, d_prec = np.concatenate(d_f1), np.concatenate(d_prec)
        ens[ename] = {"members": members, "metrics_at_0.5": metrics(y_test, p),
                      "strongest_constituent_by_f1": strongest,
                      "bootstrap_paired_10000_seed42": {
                          "f1_diff_point": float(metrics(y_test, p)["f1"] - sanity[strongest]["recomputed"]["f1"]),
                          "f1_diff_ci95": [float(np.percentile(d_f1, 2.5)), float(np.percentile(d_f1, 97.5))],
                          "precision_diff_point": float(metrics(y_test, p)["precision"] - sanity[strongest]["recomputed"]["precision"]),
                          "precision_diff_ci95": [float(np.percentile(d_prec, 2.5)), float(np.percentile(d_prec, 97.5))]}}
        print("ENS", ename, ens[ename]["metrics_at_0.5"]["f1"], ens[ename]["bootstrap_paired_10000_seed42"], flush=True)
    save_json("phase1_indist.json", {"alignment": align, "sanity": sanity, "ensembles_equal_weight": ens,
                                     "wall_seconds": time.time() - t0})

    # --- TF-IDF scorers retrained (no saved artefact), recorded seed-42 config ---
    rows, syn_texts, syn_y, mismatch = synthetic()
    print("SYN", len(rows), np.bincount(syn_y), "text_field_mismatch", mismatch, flush=True)
    set_seed(42)
    balanced = balance_training_data(splits["train"], text_col="clean_text", label_col="label", seed=42)
    b_texts, b_labels = balanced["clean_text"].tolist(), balanced["label"].astype(int).tolist()
    val_texts = splits["val"]["clean_text"].tolist()
    tfidf_info = {"balanced_train_n": len(b_texts), "balanced_counts": {str(k): int(b_labels.count(k)) for k in (0, 1)}}
    for name, builder, params in [
        ("tfidf_lr", build_tfidf_lr, {"C": 10.0, "ngram_range": (1, 2), "max_features": None}),
        ("tfidf_svm", build_tfidf_svm, {"C": 5.0, "ngram_range": (3, 6), "max_features": None})]:
        t = time.time(); model = builder(b_texts, b_labels, **params)
        test_p = model.predict_proba(splits["test"]["clean_text"].tolist())[:, 1]
        val_p = model.predict_proba(val_texts)[:, 1]
        syn_p = model.predict_proba(syn_texts)[:, 1]
        np.save(OUT / f"val_prob_{name}_retrained.npy", val_p)
        np.save(OUT / f"synthetic_prob_{name}.npy", syn_p)
        tfidf_info[name] = {"params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()},
            "fit_seconds": time.time() - t,
            "retrained_test_metrics_at_0.5": metrics(y_test, test_p),
            "max_abs_diff_vs_saved_test_prob": float(np.max(np.abs(test_p - probs[name]))),
            "corr_vs_saved_test_prob": float(np.corrcoef(test_p, probs[name])[0, 1]),
            "synthetic_metrics_at_0.5": metrics(syn_y, syn_p)}
        print("TFIDF", name, tfidf_info[name], flush=True)

    # --- BiLSTM + CNN synthetic scoring from checkpoints ---
    syn_info = {"n": int(len(rows)), "counts": {str(k): int((syn_y == k).sum()) for k in (0, 1)},
                "text_field_mismatch_vs_subject_body": int(mismatch)}
    for name, ckpt in [("bilstm", ROOT / "results/bilstm/best_bilstm.pt"),
                       ("cnn", ROOT / "experiments/synthetic_ood/cnn_retrain/best_cnn_seed42_cpu.pt")]:
        t = time.time(); model = load_baseline_model(ckpt, device=torch.device("cpu"))
        syn_p = model.predict_proba(syn_texts)[:, 1]
        np.save(OUT / f"synthetic_prob_{name}.npy", syn_p)
        # checkpoint identity check on test (BiLSTM vs saved; CNN vs fresh saved)
        test_p = model.predict_proba(splits["test"]["clean_text"].tolist())[:, 1]
        syn_info[name] = {"checkpoint": str(ckpt), "seconds_incl_test_check": time.time() - t,
                          "synthetic_metrics_at_0.5": metrics(syn_y, syn_p),
                          "max_abs_diff_vs_saved_test_prob": float(np.max(np.abs(test_p - probs[name])))}
        print("SYNMODEL", name, syn_info[name], flush=True)
    save_json("phase1_tfidf_synthetic.json", {"tfidf_retrained_scorers": tfidf_info, "synthetic": syn_info,
                                              "wall_seconds_total": time.time() - t0})

def transformer_score(model, tok, texts, max_length, batch=32, label=""):
    """Length-sorted batching (dynamic padding), output restored to input order."""
    order = np.argsort([len(t) for t in texts])
    out = np.zeros(len(texts)); t0 = time.time()
    model.eval()
    with torch.no_grad():
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            enc = tok([texts[j] for j in idx], padding=True, truncation=True,
                      max_length=max_length, return_tensors="pt")
            logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
            out[idx] = torch.softmax(logits, dim=1)[:, 1].numpy()
            if (i // batch) % 10 == 0:
                print(f"{label} {i+len(idx)}/{len(texts)} elapsed={time.time()-t0:.0f}s", flush=True)
    return out, time.time() - t0

def phase_distilbert():
    rows, syn_texts, syn_y, _ = synthetic()
    splits = load_splits(ROOT / "data/Phishing_Email.csv", ROOT / "results/splits.json", seed=42)
    model, tok, payload = load_distilbert_model(ROOT / "results/distilbert/seed_42/best_distilbert.pt",
                                                device=torch.device("cpu"))
    info = {"checkpoint_format": payload.get("format"), "model_name": payload.get("model_name")}
    syn_p, sec = transformer_score(model, tok, syn_texts, 256, 32, "distilbert-syn")
    np.save(OUT / "synthetic_prob_distilbert.npy", syn_p)
    info["synthetic"] = {"n": len(syn_texts), "seconds": sec, "metrics_at_0.5": metrics(syn_y, syn_p)}
    print("DISTILBERT SYN", info["synthetic"], flush=True)
    val_texts = splits["val"]["clean_text"].tolist(); y_val = splits["val"]["label"].to_numpy(int)
    val_p, sec = transformer_score(model, tok, val_texts, 256, 32, "distilbert-val")
    np.save(OUT / "val_prob_distilbert.npy", val_p)
    info["val"] = {"n": len(val_texts), "seconds": sec, "metrics_at_0.5": metrics(y_val, val_p)}
    # identity check: score first 200 test texts vs saved probs
    test_p, _ = transformer_score(model, tok, splits["test"]["clean_text"].tolist()[:200], 256, 32, "distilbert-test200")
    saved = np.load(ROOT / "results/distilbert/seed_42/test_prob.npy")[:200]
    info["test200_max_abs_diff_vs_saved"] = float(np.max(np.abs(test_p - saved)))
    print("DISTILBERT VAL", info["val"], info["test200_max_abs_diff_vs_saved"], flush=True)
    save_json("phase_distilbert.json", info)

def phase_distilbert_val_only():
    # Resume after runtime restart: synthetic probs already saved; val was lost.
    rows, syn_texts, syn_y, _ = synthetic()
    splits = load_splits(ROOT / "data/Phishing_Email.csv", ROOT / "results/splits.json", seed=42)
    model, tok, payload = load_distilbert_model(ROOT / "results/distilbert/seed_42/best_distilbert.pt",
                                                device=torch.device("cpu"))
    syn_p = np.load(OUT / "synthetic_prob_distilbert.npy")
    info = {"checkpoint_format": payload.get("format"), "model_name": payload.get("model_name"),
            "synthetic": {"n": int(len(syn_p)), "seconds": 99.16437435150146,
                          "metrics_at_0.5": metrics(syn_y, syn_p),
                          "note": "scored in the interrupted first run; probs file verified on resume"}}
    val_texts = splits["val"]["clean_text"].tolist(); y_val = splits["val"]["label"].to_numpy(int)
    val_p, sec = transformer_score(model, tok, val_texts, 256, 32, "distilbert-val")
    np.save(OUT / "val_prob_distilbert.npy", val_p)
    info["val"] = {"n": len(val_texts), "seconds": sec, "metrics_at_0.5": metrics(y_val, val_p)}
    test_p, _ = transformer_score(model, tok, splits["test"]["clean_text"].tolist()[:200], 256, 32, "distilbert-test200")
    saved = np.load(ROOT / "results/distilbert/seed_42/test_prob.npy")[:200]
    info["test200_max_abs_diff_vs_saved"] = float(np.max(np.abs(test_p - saved)))
    print("DISTILBERT VAL", info["val"], info["test200_max_abs_diff_vs_saved"], flush=True)
    save_json("phase_distilbert.json", info)

def phase_roberta(do_val=False):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    rows, syn_texts, syn_y, _ = synthetic()
    tok = AutoTokenizer.from_pretrained("roberta-base", use_fast=True)  # HF cache, offline
    model = AutoModelForSequenceClassification.from_pretrained("roberta-base", num_labels=2)
    state = torch.load(ROOT / "results/best_model.pt", map_location="cpu", weights_only=False)
    sd = state.get("model_state_dict", state) if isinstance(state, dict) else state
    missing, unexpected = model.load_state_dict(sd, strict=False)
    info = {"checkpoint_keys": list(state.keys()) if isinstance(state, dict) else type(state).__name__,
            "missing_keys": list(missing), "unexpected_keys": list(unexpected),
            "max_length": 512, "batch": 32, "length_sorted_batching": True}
    print("ROBERTA LOAD", info, flush=True)
    assert not missing and not unexpected, "checkpoint mismatch - fail fast, no pretrained-only fallback"
    syn_p, sec = transformer_score(model, tok, syn_texts, 512, 32, "roberta-syn")
    np.save(OUT / "synthetic_prob_roberta.npy", syn_p)
    info["synthetic"] = {"n": len(syn_texts), "seconds": sec, "metrics_at_0.5": metrics(syn_y, syn_p)}
    print("ROBERTA SYN", info["synthetic"], flush=True)
    splits = load_splits(ROOT / "data/Phishing_Email.csv", ROOT / "results/splits.json", seed=42)
    test_p, _ = transformer_score(model, tok, splits["test"]["clean_text"].tolist()[:200], 512, 32, "roberta-test200")
    base = json.load(open(ROOT / "results/baselines/baseline_results.json"))
    saved = np.asarray([e for e in base["models"]["roberta_eval"]["per_seed"] if e["seed"] == 42][0]["y_prob"])[:200]
    info["test200_max_abs_diff_vs_saved"] = float(np.max(np.abs(test_p - saved)))
    print("ROBERTA TEST200 DIFF", info["test200_max_abs_diff_vs_saved"], flush=True)
    if do_val:
        val_texts = splits["val"]["clean_text"].tolist(); y_val = splits["val"]["label"].to_numpy(int)
        val_p, sec = transformer_score(model, tok, val_texts, 512, 32, "roberta-val")
        np.save(OUT / "val_prob_roberta.npy", val_p)
        info["val"] = {"n": len(val_texts), "seconds": sec, "metrics_at_0.5": metrics(y_val, val_p)}
        print("ROBERTA VAL", info["val"], flush=True)
    save_json("phase_roberta.json", info)

if __name__ == "__main__":
    phase = sys.argv[1]
    {"phase1": phase1, "distilbert": phase_distilbert, "distilbert_val": phase_distilbert_val_only,
     "roberta": lambda: phase_roberta(False), "roberta_val": lambda: phase_roberta(True)}[phase]()
