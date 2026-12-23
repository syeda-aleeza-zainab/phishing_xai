"""Quality / mode-collapse / memorisation checks: real train features vs
CTGAN synthetic records. Writes quality_report.json + quality_tables.csv."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.neighbors import NearestNeighbors

OUT = Path(__file__).resolve().parent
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
rng = np.random.default_rng(42)


def ks(a, b):
    return float(stats.ks_2samp(a, b).statistic)


def tvd(a: pd.Series, b: pd.Series) -> float:
    cats = set(a.unique()) | set(b.unique())
    pa = a.value_counts(normalize=True)
    pb = b.value_counts(normalize=True)
    return float(0.5 * sum(abs(pa.get(c, 0) - pb.get(c, 0)) for c in cats))


def main():
    real = pd.read_csv(OUT / "real_train_features.csv", dtype={"url_is_ip_host": str,
                        "url_is_shortener": str, "url_brand_mismatch": str})
    synth = pd.read_csv(OUT / "synthetic_ctgan_2000.csv", dtype={"url_is_ip_host": str,
                         "url_is_shortener": str, "url_brand_mismatch": str})
    raw = pd.read_csv(OUT / "synthetic_ctgan_2000_raw.csv")
    report = {"n_real_train": len(real), "n_synth": len(synth)}

    # Label balance
    report["label_balance"] = {
        "real_phishing_rate": float(real["label"].mean()),
        "synth_phishing_rate": float(synth["label"].mean()),
        "real_counts": {str(k): int(v) for k, v in real["label"].value_counts().items()},
        "synth_counts": {str(k): int(v) for k, v in synth["label"].value_counts().items()},
    }

    # Marginals overall + by label
    rows = []
    for c in CONTINUOUS:
        r = {"feature": c, "type": "continuous",
             "ks_overall": ks(real[c], synth[c]),
             "real_median": float(real[c].median()), "synth_median": float(synth[c].median()),
             "real_mean": float(real[c].mean()), "synth_mean": float(synth[c].mean())}
        for lab in (0, 1):
            r[f"ks_label{lab}"] = ks(real.loc[real.label == lab, c],
                                     synth.loc[synth.label == lab, c])
            r[f"real_median_label{lab}"] = float(real.loc[real.label == lab, c].median())
            r[f"synth_median_label{lab}"] = float(synth.loc[synth.label == lab, c].median())
        rows.append(r)
    for c in DISCRETE:
        r = {"feature": c, "type": "discrete", "tvd_overall": tvd(real[c], synth[c]),
             "real_dist": {str(k): round(float(v), 4) for k, v in
                           real[c].value_counts(normalize=True).items()},
             "synth_dist": {str(k): round(float(v), 4) for k, v in
                            synth[c].value_counts(normalize=True).items()}}
        for lab in (0, 1):
            if c != "label":
                r[f"tvd_label{lab}"] = tvd(real.loc[real.label == lab, c],
                                           synth.loc[synth.label == lab, c])
        rows.append(r)
    report["marginals"] = rows
    pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, dict)}
                  for r in rows]).to_csv(OUT / "quality_tables.csv", index=False)
    cont_ks = [r["ks_overall"] for r in rows if r["type"] == "continuous"]
    disc_tvd = [r["tvd_overall"] for r in rows if r["type"] == "discrete"]
    report["marginal_summary"] = {
        "mean_ks_continuous": float(np.mean(cont_ks)), "max_ks_continuous": float(np.max(cont_ks)),
        "mean_tvd_discrete": float(np.mean(disc_tvd)), "max_tvd_discrete": float(np.max(disc_tvd)),
    }

    # Correlation difference (numeric cols: continuous + binary discrete)
    binary = [c for c in DISCRETE if set(real[c].unique()) <= {0, 1}]
    # Exclude constant columns (html_anchor_count is 0 for every train row).
    num_cols = [c for c in CONTINUOUS + binary if real[c].nunique() > 1]
    cr = real[num_cols].corr(method="spearman")
    cs = synth[num_cols].corr(method="spearman")
    diff = (cr - cs).abs()
    iu = np.triu_indices(len(num_cols), k=1)
    pairs = sorted(
        ((float(diff.iloc[i, j]), num_cols[i], num_cols[j],
          float(cr.iloc[i, j]), float(cs.iloc[i, j])) for i, j in zip(*iu)),
        reverse=True)
    report["correlation_spearman"] = {
        "mean_abs_diff": float(np.mean([p[0] for p in pairs])),
        "median_abs_diff": float(np.median([p[0] for p in pairs])),
        "max_abs_diff": pairs[0][0],
        "worst_5_pairs": [{"pair": [p[1], p[2]], "abs_diff": p[0],
                           "real_rho": p[3], "synth_rho": p[4]} for p in pairs[:5]],
        "named_pairs": {f"{a} x {b}": {"real_rho": float(cr.loc[a, b]),
                                       "synth_rho": float(cs.loc[a, b])}
                        for a, b in [("email_word_count", "n_urls"),
                                     ("urgency_indicator", "click_lure_indicator"),
                                     ("email_word_count", "has_url"),
                                     ("email_word_count", "email_char_count"),
                                     ("has_url", "label")]},
    }

    # Mode collapse / coverage / duplicates
    report["mode_collapse"] = {
        "synth_unique_row_fraction": float(len(synth.drop_duplicates()) / len(synth)),
        "synth_duplicated_rows": int(synth.duplicated().sum()),
        "real_unique_row_fraction": float(len(real.drop_duplicates()) / len(real)),
        "distinct_values": {c: {"real": int(real[c].nunique()),
                                "synth": int(synth[c].nunique())}
                            for c in CONTINUOUS + DISCRETE},
    }
    coverage = []
    for c in DISCRETE:
        rp = real[c].value_counts(normalize=True)
        sp = synth[c].value_counts(normalize=True)
        for val, p in rp.items():
            if p >= 0.01:
                coverage.append({"feature": c, "value": str(val),
                                 "real_rate": float(p),
                                 "synth_rate": float(sp.get(val, 0.0)),
                                 "ratio_synth_over_real": float(sp.get(val, 0.0) / p)})
    report["category_coverage_ge_1pct"] = coverage
    report["rare_canary_generic_greeting"] = {
        "real_rate_phishing": float(real.loc[real.label == 1, "generic_greeting_indicator"].mean()),
        "synth_rate_phishing": float(synth.loc[synth.label == 1, "generic_greeting_indicator"].mean()),
        "real_rate_overall": float(real["generic_greeting_indicator"].mean()),
        "synth_rate_overall": float(synth["generic_greeting_indicator"].mean()),
    }

    # Impossible combinations + boundary violations (delivered file and raw)
    def artefacts(df):
        return {
            "has_url0_but_n_urls_pos": int(((df.has_url == 0) & (df.n_urls > 0.5)).sum()),
            "has_url1_but_n_urls_zero": int(((df.has_url == 1) & (df.n_urls < 0.5)).sum()),
            "scheme_absent_xor_has_url0": int(((df.url_scheme == "absent") != (df.has_url == 0)).sum()),
            "tld_absent_xor_has_url0": int(((df.url_tld_class == "absent") != (df.has_url == 0)).sum()),
            "ip_host_absent_xor_has_url0": int(((df.url_is_ip_host.astype(str) == "absent") != (df.has_url == 0)).sum()),
            "negative_counts": int((df[["email_word_count", "email_char_count", "n_urls",
                                         "n_exclamation_marks", "html_anchor_count"]] < 0).any(axis=1).sum()),
            "uppercase_ratio_outside_0_1": int(((df.uppercase_ratio < 0) | (df.uppercase_ratio > 1)).sum()),
            "url_risk_outside_0_1": int(((df.url_risk_score < 0) | (df.url_risk_score > 1)).sum()),
            "char_count_lt_word_count": int((df.email_char_count < df.email_word_count).sum()),
            "rows_with_any_of_above": int((
                ((df.has_url == 0) & (df.n_urls > 0.5)) | ((df.has_url == 1) & (df.n_urls < 0.5)) |
                ((df.url_scheme == "absent") != (df.has_url == 0)) |
                ((df.url_tld_class == "absent") != (df.has_url == 0)) |
                ((df.url_is_ip_host.astype(str) == "absent") != (df.has_url == 0)) |
                (df.email_char_count < df.email_word_count)).sum()),
        }
    report["artefacts_delivered"] = artefacts(synth)
    report["artefacts_raw_before_postprocess"] = artefacts(raw)
    report["boundary_violations_delivered"] = {
        c: int(((synth[c] < real[c].min()) | (synth[c] > real[c].max())).sum())
        for c in CONTINUOUS}

    # Memorisation: exact match + NN distance vs real-to-real baseline.
    real_keys = set(map(tuple, real.astype(str).values))
    synth_keys = list(map(tuple, synth.astype(str).values))
    report["memorisation"] = {
        "exact_match_rows_vs_train": int(sum(k in real_keys for k in synth_keys)),
    }

    def encode(df):
        cont = df[CONTINUOUS].astype(float).copy()
        mu, sd = real[CONTINUOUS].mean(), real[CONTINUOUS].std().replace(0, 1)
        cont = ((cont - mu) / sd).clip(-5, 5)
        dummies = pd.get_dummies(df[DISCRETE].astype(str), columns=DISCRETE)
        return cont, dummies

    rc, rd = encode(real)
    sc, sd_ = encode(synth)
    sd_ = sd_.reindex(columns=rd.columns, fill_value=0)
    X_real = np.hstack([rc.values, rd.values.astype(float)])
    X_synth = np.hstack([sc.values, sd_.values.astype(float)])

    nn = NearestNeighbors(n_neighbors=1).fit(X_real)
    d_synth, _ = nn.kneighbors(X_synth)
    # Baseline: 2,000 held-out-style real rows vs the remaining real rows.
    idx = rng.permutation(len(real))
    hold, rest = idx[:2000], idx[2000:]
    nn2 = NearestNeighbors(n_neighbors=1).fit(X_real[rest])
    d_real, _ = nn2.kneighbors(X_real[hold])
    report["memorisation"].update({
        "encoding": "continuous z-scored (train mean/std, clipped +-5) + one-hot discrete; Euclidean",
        "synth_to_real_nn_distance": {
            "mean": float(d_synth.mean()), "median": float(np.median(d_synth)),
            "p5": float(np.percentile(d_synth, 5)), "min": float(d_synth.min())},
        "real_holdout_to_real_nn_distance_baseline": {
            "mean": float(d_real.mean()), "median": float(np.median(d_real)),
            "p5": float(np.percentile(d_real, 5)), "min": float(d_real.min()),
            "n_holdout": 2000, "n_reference": int(len(rest))},
        "frac_synth_nn_below_real_baseline_p5":
            float((d_synth.ravel() < np.percentile(d_real, 5)).mean()),
    })

    (OUT / "quality_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in
                      ["label_balance", "marginal_summary", "correlation_spearman",
                       "mode_collapse", "rare_canary_generic_greeting",
                       "artefacts_delivered", "artefacts_raw_before_postprocess",
                       "boundary_violations_delivered", "memorisation"]},
                     indent=2)[:6000])
    for r in rows:
        if r["type"] == "continuous":
            print(f"{r['feature']:26s} KS={r['ks_overall']:.3f} KS0={r['ks_label0']:.3f} "
                  f"KS1={r['ks_label1']:.3f} med real/synth={r['real_median']:.3g}/{r['synth_median']:.3g}")
        else:
            print(f"{r['feature']:26s} TVD={r['tvd_overall']:.3f} real={r['real_dist']} synth={r['synth_dist']}")


if __name__ == "__main__":
    main()
