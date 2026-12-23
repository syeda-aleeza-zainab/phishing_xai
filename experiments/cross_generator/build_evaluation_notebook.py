"""Build cross_generator_evaluation_kaggle.ipynb (23 Dec 2026, deadline tonight).

Inputs to attach on Kaggle (both private, own work):
  1. transformer_augmentation_kaggle output  (8 checkpoints + probs/)
  2. qwen-full-generation-kaggle output      (qwen_full_generation.jsonl)
GPU T4, Internet ON (pretrained config/tokenizer fallback). Est <1 GPU-h.
"""
import json
from pathlib import Path

EXCLUDED = ["qwen_full_" + n for n in
    "0011 0044 0077 0103 0141 0152 0173 0178 0181 0232 0302 0429 0487 0511 "
    "0530 0535 0551 0582 0810 0848 0849 0850 0889 0983 1001 1042 1049 1098 1122".split()] + \
    ["qwen_full_0205", "qwen_full_0217", "qwen_full_0311",
     "qwen_full_0017", "qwen_full_0250", "qwen_full_0872"]

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                           "outputs": [], "source": s})

md("# Cross-generator evaluation (Qwen frozen n=1,165)\n"
   "Attach inputs: **transformer_augmentation_kaggle** output (8 checkpoints) and "
   "**qwen-full-generation-kaggle** output (generation jsonl). GPU T4, Internet ON. "
   "Scores RoBERTa orig/aug seed42 + DistilBERT orig/aug seeds 42/1/7 on the frozen "
   "1,165 (35 audit exclusions applied in-notebook). Primary threshold 0.5. "
   "Also URL-masked sensitivity scoring. No retraining, no threshold fitting on this set.")

code(f'''
import json, re, csv, hashlib, time, warnings
from pathlib import Path
import numpy as np

EXCLUDED = set({EXCLUDED!r})
assert len(EXCLUDED) == 35
OUT = Path("/kaggle/working/cross_generator_evaluation"); OUT.mkdir(parents=True, exist_ok=True)
INPUT = Path("/kaggle/input")
print("inputs:", [str(p) for p in INPUT.iterdir()] if INPUT.exists() else "NONE")
''')

code('''
# --- locate generation jsonl + checkpoints under /kaggle/input ---
gen_files = sorted(INPUT.rglob("qwen_full_generation.jsonl"))
assert gen_files, "qwen_full_generation.jsonl not found - attach qwen-full-generation-kaggle output"
rows = [json.loads(l) for l in open(gen_files[0])]
assert len(rows) == 1200, len(rows)
frozen = [r for r in rows if r["sample_id"] not in EXCLUDED]
assert len(frozen) == 1165, len(frozen)
labels = np.array([1 if r["intended_label"] == "phishing" else 0 for r in frozen])
assert labels.sum() == 580 and (1 - labels).sum() == 585
print("frozen", len(frozen), "phishing", int(labels.sum()), "legitimate", int((1-labels).sum()))
with open(OUT / "cross_generator_frozen_1165.jsonl", "w") as f:
    for r in frozen:
        f.write(json.dumps({k: r[k] for k in
            ("sample_id","domain","intended_label","subject","body","length_band")}) + "\\n")

RUNS = [("roberta","original",42),("roberta","augmented",42)] + \\
       [("distilbert",c,s) for c in ("original","augmented") for s in (42,1,7)]
ckpt = {}
for model, cond, seed in RUNS:
    name = f"{model}_{cond}_seed{seed}"
    hits = sorted(INPUT.rglob(f"{name}/best_{model}.pt"))
    assert hits, f"checkpoint not found for {name} - attach transformer_augmentation_kaggle output"
    ckpt[name] = hits[0]
    print(name, hits[0])
saved_probs = sorted(INPUT.rglob("*_prob.npy"))
print("saved probs files in input:", len(saved_probs))
''')

code('''
# --- preprocessing: exact replica of phishing_xai.data.clean_text ---
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    try:
        from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)
            text = BeautifulSoup(text, "html.parser").get_text()
    except Exception:
        text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("\\r", " ")
    return re.sub(r"\\s+", " ", text).strip()

texts = [clean_text(f"{r['subject']}\\n{r['body']}") for r in frozen]
URL_RE = re.compile(r"https?://\\S+|www\\.\\S+|\\b[\\w-]+\\.(?:example|com|org|net|edu|io|co)(?:/\\S*)?", re.I)
texts_masked = [clean_text(URL_RE.sub(" url ", f"{r['subject']}\\n{r['body']}")) for r in frozen]
print("example:", texts[0][:160])
print("masked :", texts_masked[0][:160])
''')

code('''
# --- metrics (threshold 0.5 primary) ---
def metrics(y, p, thr=0.5):
    from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
    pred = (p >= thr).astype(int)
    tp = int(((pred==1)&(y==1)).sum()); fp = int(((pred==1)&(y==0)).sum())
    tn = int(((pred==0)&(y==0)).sum()); fn = int(((pred==0)&(y==1)).sum())
    prec = tp/(tp+fp) if tp+fp else 0.0; rec = tp/(tp+fn) if tp+fn else 0.0
    spec = tn/(tn+fp) if tn+fp else 0.0
    f1 = 2*prec*rec/(prec+rec) if prec+rec else 0.0
    bins = np.minimum((p*10).astype(int), 9); ece = 0.0
    for b in range(10):
        m = bins == b
        if m.sum(): ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return dict(precision=prec, recall=rec, f1=f1, fpr=fp/(fp+tn) if fp+tn else 0.0,
                specificity=spec, balanced_accuracy=(rec+spec)/2,
                accuracy=(tp+tn)/len(y), roc_auc=float(roc_auc_score(y,p)),
                pr_auc=float(average_precision_score(y,p)),
                brier=float(brier_score_loss(y,p)), ece10=float(ece),
                tp=tp, fp=fp, tn=tn, fn=fn)
''')

code('''
# --- checkpoint loading (robust: RoBERTa folders have no config) + inference ---
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoConfig
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device", device, torch.cuda.get_device_name(0) if device=="cuda" else "")

def load_run(name, path):
    model_name = "roberta-base" if name.startswith("roberta") else "distilbert-base-uncased"
    tok_dir = path.parent / "tokenizer"
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir) if tok_dir.exists() else model_name, use_fast=True)
    config = AutoConfig.from_pretrained(model_name, num_labels=2)
    model = AutoModelForSequenceClassification.from_config(config)
    obj = torch.load(path, map_location="cpu", weights_only=False)
    sd = obj
    if isinstance(obj, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                sd = obj[key]; break
    sd = {k.replace("module.", "", 1): v for k, v in sd.items() if torch.is_tensor(v)}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected, (name, unexpected[:5])
    assert len(missing) <= 2, (name, missing)  # position_ids buffer etc.
    return model.to(device).eval(), tokenizer, len(missing)

@torch.no_grad()
def predict(model, tokenizer, texts, batch=32):
    probs = []
    for i in range(0, len(texts), batch):
        enc = tokenizer(texts[i:i+batch], padding=True, truncation=True,
                        max_length=256, return_tensors="pt").to(device)
        logits = model(**enc).logits
        probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy().tolist())
    return np.asarray(probs, dtype=float)
''')

code('''
# --- score all 8 runs: frozen + URL-masked; determinism smoke on first 32 ---
t0 = time.time(); all_probs = {}; rows_out = []; ckpt_rows = []
for model, cond, seed in RUNS:
    name = f"{model}_{cond}_seed{seed}"; path = ckpt[name]
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    model_obj, tokenizer, n_missing = load_run(name, path)
    p = predict(model_obj, tokenizer, texts)
    p2 = predict(model_obj, tokenizer, texts[:32])
    det = float(np.max(np.abs(p[:32] - p2)))
    pm = predict(model_obj, tokenizer, texts_masked)
    np.save(OUT / f"{name}_crossgen_prob.npy", p)
    np.save(OUT / f"{name}_crossgen_urlmasked_prob.npy", pm)
    all_probs[name] = p; all_probs[name + "_urlmasked"] = pm
    for variant, pp in (("frozen", p), ("url_masked", pm)):
        m = metrics(labels, pp)
        rows_out.append({"run": name, "model": model, "condition": cond, "seed": seed,
                         "variant": variant, "n": len(labels), **m})
        print(f"RESULT {name} {variant}: P={m['precision']:.4f} R={m['recall']:.4f} "
              f"F1={m['f1']:.4f} FPR={m['fpr']:.4f} AUC={m['roc_auc']:.4f} "
              f"cm=tp{m['tp']}/fp{m['fp']}/tn{m['tn']}/fn{m['fn']}", flush=True)
    # per-domain (frozen, exploratory)
    for dom in sorted(set(r["domain"] for r in frozen)):
        idx = np.array([r["domain"] == dom for r in frozen])
        m = metrics(labels[idx], p[idx])
        rows_out.append({"run": name, "model": model, "condition": cond, "seed": seed,
                         "variant": f"domain:{dom}", "n": int(idx.sum()), **m})
    ckpt_rows.append({"run": name, "path": str(path), "sha256": sha,
                      "bytes": path.stat().st_size, "load_status": "loaded",
                      "missing_keys": n_missing, "determinism_max_diff_32": det,
                      "correspondence": "deterministic repeat verified; saved-prob recomputation "
                      "pending (eval texts for saved probs not in attached inputs)"})
    del model_obj
    if device == "cuda": torch.cuda.empty_cache()
print("elapsed_s", round(time.time()-t0, 1))
''')

code('''
# --- save tables ---
import pandas as pd
pd.DataFrame(rows_out).to_csv(OUT / "cross_generator_metrics.csv", index=False)
pd.DataFrame(ckpt_rows).to_csv(OUT / "cross_generator_checkpoint_verification.csv", index=False)
wide = pd.DataFrame({"sample_id": [r["sample_id"] for r in frozen],
                     "domain": [r["domain"] for r in frozen], "label": labels})
for k, v in all_probs.items():
    wide[k] = v
wide.to_csv(OUT / "cross_generator_per_example_probs.csv", index=False)
summary = {"n": 1165, "phishing": 580, "legitimate": 585, "threshold": 0.5,
           "max_length": 256, "preprocessing": "clean_text(subject+newline+body)",
           "runs": [f"{m}_{c}_seed{s}" for m, c, s in RUNS],
           "note": "intended labels; length/URL shortcut caveats in audit report"}
(OUT / "cross_generator_evaluation_summary.json").write_text(json.dumps(summary, indent=2))
print(pd.DataFrame(rows_out).query("variant in ['frozen','url_masked']")
      [["run","variant","precision","recall","f1","fpr","roc_auc"]].to_string(index=False))
print("DONE ->", OUT)
''')

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3",
      "language": "python", "name": "python3"},
      "language_info": {"name": "python", "version": "3.12"}},
      "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).parent / "cross_generator_evaluation_kaggle.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, len(cells), "cells")
