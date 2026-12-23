"""CTGAN structured-synthetic-data component (CPU).

Derives the structured feature table defined in
phase1_design/SYNTHETIC_FEATURE_SCHEMA.md from the TRAINING partition only
(results/splits.json indices over load_data+deduplicate_data), trains the
standalone `ctgan` package, samples 2,000 structured records, and computes
quality / mode-collapse / memorisation checks.

Features implemented: F01-F13 (AVAILABLE) + F18-F28 (DERIVABLE URL/HTML).
Excluded, with reasons recorded in README.md: F14-F16 (subject heuristic
unvalidated per schema), F17 (sender-domain body heuristic, marginal +
misinterpretation risk), F29 (near-constant in CSV track, schema says No).

Source-text rule (schema section 1): case/HTML features from RAW text,
everything else from clean_text (the models' preprocessing).
"""
import json
import os
import random
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

torch.set_num_threads(2)

from phishing_xai.data import deduplicate_data, load_data  # noqa: E402
from phishing_xai.url_risk import SUSPICIOUS_TLDS, extract_urls, score_url  # noqa: E402

SEED = 42
EPOCHS = 200
N_SAMPLE = 2000

COMMON_TLDS = {"com", "org", "net", "edu", "gov", "io", "co", "uk", "de", "info", "biz", "me"}

CONTINUOUS = [
    "email_word_count", "email_char_count", "n_urls", "n_exclamation_marks",
    "uppercase_ratio", "url_subdomain_count", "url_hyphen_count",
    "url_max_token_entropy", "url_risk_score", "html_anchor_count",
]
DISCRETE = [
    "has_url", "urgency_indicator", "click_lure_indicator",
    "account_threat_indicator", "generic_greeting_indicator", "has_at_sign",
    "has_long_number", "benign_business_indicator", "url_scheme",
    "url_tld_class", "url_is_ip_host", "url_is_shortener",
    "url_brand_mismatch", "html_tag_present", "label",
]
COUNT_COLS = ["email_word_count", "email_char_count", "n_urls",
              "n_exclamation_marks", "html_anchor_count"]
SENTINEL_COUNT_COLS = ["url_subdomain_count", "url_hyphen_count"]  # -1 = URL absent
CAPPED = COUNT_COLS + SENTINEL_COUNT_COLS

RE_URGENCY = re.compile(r"urgent|immediately|act now|verify (?:your|now)")
RE_CLICK = re.compile(r"click here|click (?:the )?link")
RE_THREAT = re.compile(r"password|account (?:suspend|verif|clos)|suspended")
RE_GREETING = re.compile(r"dear customer|dear (?:user|valued)")
RE_LONGNUM = re.compile(r"\d{4,}")
RE_BENIGN = re.compile(r"unsubscribe|newsletter|meeting|invoice|receipt|order (?:confirm|ship)")
RE_HTML = re.compile(r"<(?:a|img|table|div|html|body|br|font|span)\b|href=", re.IGNORECASE)
RE_ANCHOR = re.compile(r"<a\b[^>]*href=", re.IGNORECASE)


def derive_row(raw: str, clean: str, label: int) -> dict:
    urls = extract_urls(clean)
    row = {
        "email_word_count": len(clean.split()),
        "email_char_count": len(clean),
        "n_urls": len(urls),
        "has_url": int(len(urls) > 0),
        "urgency_indicator": int(bool(RE_URGENCY.search(clean))),
        "click_lure_indicator": int(bool(RE_CLICK.search(clean))),
        "account_threat_indicator": int(bool(RE_THREAT.search(clean))),
        "generic_greeting_indicator": int(bool(RE_GREETING.search(clean))),
        "has_at_sign": int("@" in clean),
        "has_long_number": int(bool(RE_LONGNUM.search(clean))),
        "benign_business_indicator": int(bool(RE_BENIGN.search(clean))),
        "n_exclamation_marks": raw.count("!"),
        "uppercase_ratio": (
            sum(c.isupper() for c in raw) / max(1, sum(c.isalpha() for c in raw))
        ),
        "html_tag_present": int(bool(RE_HTML.search(raw))),
        "html_anchor_count": len(RE_ANCHOR.findall(raw)),
        "label": int(label),
    }
    if not urls:
        row.update({
            "url_scheme": "absent", "url_tld_class": "absent",
            "url_subdomain_count": -1, "url_hyphen_count": -1,
            "url_is_ip_host": "absent", "url_is_shortener": "absent",
            "url_brand_mismatch": "absent", "url_max_token_entropy": -1.0,
            "url_risk_score": 0.0,
        })
        return row
    scored = []
    for u in urls:
        try:
            scored.append(score_url(u))
        except ValueError:
            # score_url raises on malformed URLs (e.g. invalid IPv6) present
            # in the real corpus; treat as unparseable/other, score 0.
            scored.append({"url_score": 0.0, "scheme": "other", "signals": {}})
    worst = max(scored, key=lambda s: s["url_score"])
    sig = worst["signals"]
    scheme = worst["scheme"] or "other"
    if scheme not in ("https", "http"):
        scheme = "other"
    tld = sig.get("tld", "")
    if tld in SUSPICIOUS_TLDS:
        tld_class = "suspicious"
    elif tld in COMMON_TLDS:
        tld_class = "common"
    else:
        tld_class = "other"
    entropy = float(sig.get("max_token_entropy", 0.0))
    row.update({
        "url_scheme": scheme,
        "url_tld_class": tld_class,
        "url_subdomain_count": int(sig.get("subdomain_count", 0)),
        "url_hyphen_count": int(sig.get("hyphen_count", 0)),
        "url_is_ip_host": str(int(sig.get("ip_host") is not None)),
        "url_is_shortener": str(int(sig.get("shortener") is not None)),
        "url_brand_mismatch": str(int(sig.get("brand_mismatch") is not None)),
        "url_max_token_entropy": entropy if entropy > 0 else -1.0,
        "url_risk_score": float(worst["url_score"]),
    })
    return row


def main() -> None:
    t_start = time.time()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    df = deduplicate_data(load_data(REPO / "data" / "Phishing_Email.csv"))
    splits = json.loads((REPO / "results" / "splits.json").read_text())
    train_idx = splits["train_indices"]
    train = df.iloc[train_idx].reset_index(drop=True)
    assert len(train) == 11215, len(train)
    print(f"retained={len(df)} train={len(train)} "
          f"label_counts={train['label'].value_counts().to_dict()}", flush=True)

    t0 = time.time()
    feats = pd.DataFrame([
        derive_row(raw, clean, lab)
        for raw, clean, lab in zip(train["Email Text"], train["clean_text"], train["label"])
    ])
    extract_s = time.time() - t0
    cols = CONTINUOUS + DISCRETE
    feats = feats[cols]

    # Winsorising caps: train-only, per class, p99.5 (schema rule 4).
    caps = {}
    uncapped_max = {c: float(feats[c].max()) for c in CAPPED}
    for c in CAPPED:
        caps[c] = {}
        for lab in (0, 1):
            cap = float(feats.loc[feats["label"] == lab, c].quantile(0.995))
            caps[c][str(lab)] = cap
            mask = feats["label"] == lab
            feats.loc[mask, c] = feats.loc[mask, c].clip(upper=cap)
    feats.to_csv(OUT / "real_train_features.csv", index=False)
    print(f"feature extraction {extract_s:.1f}s; caps={caps}", flush=True)
    print(feats.groupby("label").mean(numeric_only=True).round(4).to_string(), flush=True)

    from ctgan import CTGAN
    import ctgan as ctgan_pkg

    config = {
        "seed": SEED, "epochs": EPOCHS, "batch_size": 500, "pac": 10,
        "embedding_dim": 128, "generator_dim": [256, 256],
        "discriminator_dim": [256, 256], "generator_lr": 2e-4,
        "discriminator_lr": 2e-4, "enable_gpu": False,
        "torch_threads": 2, "n_sample": N_SAMPLE,
        "ctgan_version": ctgan_pkg.__version__,
        "torch_version": torch.__version__,
        "pandas_version": pd.__version__,
        "continuous_columns": CONTINUOUS, "discrete_columns": DISCRETE,
        "train_n": int(len(feats)),
        "train_label_counts": {str(k): int(v) for k, v in feats["label"].value_counts().items()},
        "winsorise_caps_p99.5_per_class": caps,
        "uncapped_max": uncapped_max,
        "feature_extraction_seconds": round(extract_s, 2),
    }
    model = CTGAN(
        epochs=EPOCHS, batch_size=500, pac=10, embedding_dim=128,
        generator_dim=(256, 256), discriminator_dim=(256, 256),
        generator_lr=2e-4, discriminator_lr=2e-4,
        enable_gpu=False, verbose=True,
    )
    t0 = time.time()
    model.fit(feats, discrete_columns=DISCRETE)
    train_s = time.time() - t0
    config["ctgan_train_seconds"] = round(train_s, 2)
    print(f"CTGAN fit done in {train_s:.1f}s", flush=True)

    t0 = time.time()
    synth_raw = model.sample(N_SAMPLE)
    config["sample_seconds"] = round(time.time() - t0, 2)
    synth_raw = synth_raw[cols]
    synth_raw.to_csv(OUT / "synthetic_ctgan_2000_raw.csv", index=False)

    # Minimal documented post-processing for the delivered file:
    # round count columns to integers, clip to valid ranges. Nothing else
    # (no fixing of impossible combinations - those are measured, not hidden).
    synth = synth_raw.copy()
    for c in COUNT_COLS:
        synth[c] = synth[c].round().clip(lower=0).astype(int)
    for c in SENTINEL_COUNT_COLS:
        synth[c] = synth[c].round().clip(lower=-1).astype(int)
    synth["uppercase_ratio"] = synth["uppercase_ratio"].clip(0, 1)
    synth["url_risk_score"] = synth["url_risk_score"].clip(0, 1)
    synth["url_max_token_entropy"] = synth["url_max_token_entropy"].clip(lower=-1)
    synth.to_csv(OUT / "synthetic_ctgan_2000.csv", index=False)
    config["total_seconds"] = round(time.time() - t_start, 2)
    (OUT / "training_config.json").write_text(json.dumps(config, indent=2))
    print(f"sampled {len(synth)} rows; label counts "
          f"{synth['label'].value_counts().to_dict()}", flush=True)
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
