"""Stage D verification + aggregation (Phase 1, read-only).

Re-reads every prior-run source JSON, asserts the headline values the
task brief cites, and writes the machine-readable benchmark record plus
CSV tables. Nothing here trains, fits, loads a checkpoint, or writes
outside results/reproducibility_phase1/.

If any assertion fails the script exits non-zero: a mismatch means a
source value changed and the report must not silently carry stale numbers.
"""
import csv
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
OUT = REPO / "results" / "reproducibility_phase1"
CSVDIR = OUT / "csv"
CSVDIR.mkdir(parents=True, exist_ok=True)

def load(rel):
    return json.loads((REPO / rel).read_text(encoding="utf-8"))

def approx(a, b, tol=1e-6):
    assert abs(a - b) <= tol, f"{a} != {b}"

rerun = load("results/rerun_latency/latency_explain_time.json")
dlat = load("results/distilbert/latency/latency_explain_time.json")
robust = load("results/robustness_rerun/baseline_results.json")
ladder = load("results/baselines/baseline_results.json")
sysrep = load("results/system_complexity_report.json")
dsum = load("results/distilbert/summary.json")
probe = load("results/reproducibility_phase1/probe_results.json")

# --- Assertions: canonical verified latencies (rerun_latency, 2026-11-19) ---
rl = rerun["latency_ms_per_email"]
approx(rl["roberta_gpu"]["latency_ms_per_email_median"], 15.495662500001117)
approx(rl["roberta_cpu"]["latency_ms_per_email_median"], 242.49847450002449)
approx(rl["bilstm_gpu"]["latency_ms_per_email_median"], 8.373501999926702)
approx(rl["bilstm_cpu"]["latency_ms_per_epoch_median"] if False else rl["bilstm_cpu"]["latency_ms_per_email_median"], 19.897559000014553)
assert rerun["gpu"] == "Tesla T4" and rerun["n_latency"] == 200 and rerun["batch_size"] == 1
assert rl["roberta_gpu"]["device"] == "gpu" and rl["roberta_cpu"]["device"] == "cpu"
assert rl["bilstm_gpu"]["device"] == "gpu" and rl["bilstm_cpu"]["device"] == "cpu"

# --- Assertions: second session (distilbert/latency, 2026-11-20) ---
dl = dlat["latency_ms_per_email"]
approx(dl["roberta_gpu"]["latency_ms_per_email_median"], 17.83351350002249)
approx(dl["roberta_cpu"]["latency_ms_per_email_median"], 234.5846454999787)
approx(dl["bilstm_gpu"]["latency_ms_per_email_median"], 8.218511000052331)
approx(dl["bilstm_cpu"]["latency_ms_per_email_median"], 18.183085499970275)
approx(dl["distilbert_gpu"]["latency_ms_per_email_median"], 9.073759999978392)
approx(dl["distilbert_cpu"]["latency_ms_per_email_median"], 118.61517900001672)
assert dlat["gpu"] == "Tesla T4"

# --- Assertions: explanation times ---
re_ = rerun["explanation_seconds_per_email"]
approx(re_["roberta_lita"]["median"], 30.86714004499993)
approx(re_["bilstm_lita_ig"]["median"], 1.8724162105000346)
de = dlat["explanation_seconds_per_email"]
approx(de["roberta_lita"]["median"], 34.035980316999996)
approx(de["bilstm_lita_ig"]["median"], 1.6607230970000728)
approx(de["distilbert_lita"]["median"], 15.692972198499888)
assert re_["roberta_lita"]["lime_samples"] == 1000 and re_["roberta_lita"]["n"] == 10

# --- Assertions: robustness refit (2026-11-19) ---
rm = robust["models"]
approx(rm["tfidf_lr"]["per_seed"][0]["latency_cpu_ms"]["latency_ms_per_email_median"], 1.0892905000048358)
approx(rm["tfidf_svm"]["per_seed"][0]["latency_cpu_ms"]["latency_ms_per_email_median"], 8.469151000099373)
approx(rm["cnn"]["per_seed"][0]["latency_cpu_ms"]["latency_ms_per_email_median"], 1.64777400004823)
approx(rm["cnn"]["per_seed"][0]["latency_gpu_ms"]["latency_ms_per_email_median"], 1.3329799999155512)
assert rm["tfidf_lr"]["per_seed"][0]["n_params"] == 955571
assert rm["tfidf_svm"]["per_seed"][0]["n_params"] == 3972261
assert rm["cnn"]["per_seed"][0]["n_params"] == 6308354

# --- Assertions: original ladder (results/baselines) ---
lm = ladder["models"]
assert lm["roberta_eval"]["per_seed"][0]["n_params"] == 124647170
assert lm["bilstm"]["per_seed"][0]["n_params"] == 6236034
assert lm["cnn"]["per_seed"][0]["n_params"] == 6308354
assert lm["tfidf_lr"]["per_seed"][0]["n_params"] == 40001
assert lm["tfidf_svm"]["per_seed"][0]["n_params"] == 3972261
# withdrawn ladder CPU figures (same defect class as CNN): bilstm cpu ~8.3, cnn cpu 1.42
bilstm_ladder_cpu = [p["latency_cpu_ms"]["latency_ms_per_email_median"] for p in lm["bilstm"]["per_seed"]]
assert all(8.0 < v < 8.8 for v in bilstm_ladder_cpu), bilstm_ladder_cpu
lr_ladder_cpu = [p["latency_cpu_ms"]["latency_ms_per_email_median"] for p in lm["tfidf_lr"]["per_seed"]]
svc_ladder_cpu = [p["latency_cpu_ms"]["latency_ms_per_email_median"] for p in lm["tfidf_svm"]["per_seed"]]
approx(lr_ladder_cpu[0], 1.0596524998618406); approx(lr_ladder_cpu[1], 0.9863904997473583); approx(lr_ladder_cpu[2], 1.2063049998687347)
approx(svc_ladder_cpu[0], 8.033478000015748); approx(svc_ladder_cpu[1], 8.832614000084504); approx(svc_ladder_cpu[2], 7.46785599994837)
approx(lm["cnn"]["per_seed"][0]["latency_cpu_ms"]["latency_ms_per_email_median"], 1.4207670001269435)

# --- Assertions: DistilBERT per-seed driver files (withdrawn ~9.5 ms CPU) ---
dmetrics = {}
for seed in (42, 1, 7):
    dmetrics[seed] = load(f"results/distilbert/seed_{seed}/metrics.json")
for seed, m in dmetrics.items():
    cpu_med = m["latency_ms_per_email"]["cpu"]["latency_ms_per_email_median"]
    assert 9.4 < cpu_med < 9.7, (seed, cpu_med)
    assert m["latency_ms_per_email"]["cpu"]["device"] == "cpu"  # label says cpu; model was still on CUDA

# --- Local config-only rebuild counts (from logs_param_counts.txt) ---
log = (OUT / "logs_param_counts.txt").read_text(encoding="utf-8")
def grab(pat):
    m = re.search(pat, log)
    assert m, pat
    return int(m.group(1))
local_counts = {
    "roberta": grab(r"roberta total params: (\d+)"),
    "distilbert": grab(r"distilbert total params: (\d+)"),
    "bilstm": grab(r"bilstm total params: (\d+)"),
    "cnn": grab(r"cnn total params: (\d+)"),
}
assert local_counts == {"roberta": 124646402, "distilbert": 66955010,
                        "bilstm": 6236034, "cnn": 6308354}, local_counts

# --- Derived TF-IDF vocabulary sizes (see report for the counting rules) ---
# LR (not calibrated): n_params = vocab + coef(vocab) + intercept(1)
lr_vocab_robust = (955571 - 1) // 2          # 477785
lr_vocab_ladder = (40001 - 1) // 2           # 20000
# SVC (CalibratedClassifierCV, 3-fold): n_params = 3 * (vocab + coef + intercept)
svc_vocab = (3972261 // 3 - 1) // 2          # 662043
assert 2 * lr_vocab_robust + 1 == 955571
assert 2 * lr_vocab_ladder + 1 == 40001
assert 3 * (2 * svc_vocab + 1) == 3972261

# --- Training times ---
distil_train = {s: dmetrics[s]["train_seconds"] for s in (42, 1, 7)}
bilstm_train = [p["train_seconds"] for p in lm["bilstm"]["per_seed"]]
bilstm_epochs = [p["extra"]["epochs_run"] for p in lm["bilstm"]["per_seed"]]

record = {
    "stage": "D computational complexity benchmark",
    "phase": "Phase 1 (Reproducibility and Computational Complexity Audit)",
    "repo_branch": "feature/multimodal-baselines",
    "repo_head": "6a23709",
    "generated_on": "2026-12-03",
    "this_machine": probe["environment"],
    "probe": probe,
    "protocol": {
        "input_examples": "First 200 test emails of the canonical split (n_test=3495), batch size 1; explanation timing on the same 10 Stage C test emails (email_1/17/18/25/27/29/30/37/42/44)",
        "latency_function": "baselines.measure_latency: warmup 5 untimed calls, then median of 200 single-email predict_proba calls; torch.cuda.synchronize() before timing starts and around every timed call when CUDA is present (current HEAD code, baselines.py:478-517)",
        "device_rule": "CPU and GPU measured separately on the same model with an explicit set_device() switch and a device assertion; the device label is recorded per entry from the device the model parameters actually sit on (baselines.baseline_device_type), never from a hardcoded label",
        "explanation_function": "baselines.explain_word_scores timed once per email (time.perf_counter), lime_samples=1000, seed 42",
        "hardware_prior_runs": "Kaggle notebook, Tesla T4 GPU (recorded in both latency JSONs as gpu=Tesla T4); CPU model of the Kaggle host was never recorded in any latency artefact",
        "hardware_this_machine": "CPU-only VM, 4 vCPUs, 8 GB RAM, torch 2.15.0+cpu, no CUDA, no nvidia-smi",
        "throughput_note": "Throughput values in this record are DERIVED as 1000/median_ms at batch size 1; no batched throughput was ever measured",
        "p90_p95_note": "P90/P95 were never recorded in any prior run (only median/mean/n_timed); they are NOT available and are not estimated here",
        "batch_sizes_note": "All prior latency measurements are batch size 1 only; no other batch size was ever measured",
    },
    "models": {},
}

def cell(status, value=None, source=None, note=None):
    c = {"status": status}
    if value is not None:
        c["value"] = value
    if source:
        c["source"] = source
    if note:
        c["note"] = note
    return c

VERIFIED_RERUN = "results/rerun_latency/latency_explain_time.json (2026-11-19, Tesla T4, median of 200, batch 1)"
VERIFIED_DLAT = "results/distilbert/latency/latency_explain_time.json (2026-11-20, Tesla T4, median of 200, batch 1)"
VERIFIED_ROBUST = "results/robustness_rerun/baseline_results.json (2026-11-19, seed-42 refit, n_timed=200)"
VERIFIED_LADDER = "results/baselines/baseline_results.json (original 3-seed ladder)"

record["models"]["roberta"] = {
    "full_name": "RoBERTa-base fine-tuned (roberta-base, 12 layers, hidden 768, vocab 50265, max_length 256)",
    "params_recorded": cell("verified_prior", 124647170, VERIFIED_LADDER,
        "counted on the fitted model on Kaggle (transformers 5.20.2, torch 2.11.0+cu130)"),
    "params_local_rebuild": cell("measured_here", local_counts["roberta"],
        "config-only instantiation on this machine (transformers 5.23.0, torch 2.15.0+cpu, no weights)",
        "768 fewer than the recorded count (0.0006%); cause not established from repo artefacts - checkpoint absent. Recorded value is canonical."),
    "trainable_params": cell("measured_here", local_counts["roberta"], "same config-only rebuild; all parameters trainable (no frozen layers)"),
    "checkpoint_size_mb_recorded": cell("verified_prior", 475.5714359283447, VERIFIED_LADDER,
        "on-disk .pt size recorded on Kaggle"),
    "checkpoint_size_mb_fp32_weights": cell("measured_here", 475.48828887939453,
        "params x 4 bytes from the local config-only rebuild; 0.083 MB below the recorded on-disk size (torch.save container overhead)"),
    "checkpoint_exists_locally": cell("blocked", False, "probe_results.json",
        "results/best_model.pt absent; zero .pt files anywhere in the repo outside .venv; checkpoint lives only as private Kaggle dataset v1 (syedaaleezazainab/phishing-xai-checkpoint)"),
    "latency_gpu_ms_median": cell("verified_prior", 15.495662500001117, VERIFIED_RERUN),
    "latency_cpu_ms_median": cell("verified_prior", 242.49847450002449, VERIFIED_RERUN),
    "latency_second_session": {"gpu_ms_median": 17.83351350002249, "cpu_ms_median": 234.5846454999787,
        "source": VERIFIED_DLAT, "status": "verified_prior",
        "note": "Second, independent measurement of the same checkpoint (20 Nov kernel). Both sessions are valid; the rerun values are the canonical ones used by the system-complexity report and the paper. See double-value explanation in the report."},
    "throughput_derived_per_s": {"gpu": round(1000 / 15.495662500001117, 1), "cpu": round(1000 / 242.49847450002449, 2)},
    "peak_memory": cell("blocked", None, None,
        "No peak-memory record exists for RoBERTa in any repo JSON (system_complexity_report S4 peak is null)"),
    "training_time": cell("blocked", None, None,
        "Training time was never recorded: results/metrics.json has no train_seconds and results/summary.json says final_training_and_test NOT RUN YET. Config known (batch 8, lr 1e-5, 3 epochs, max_length 256, AMP on, 14,078 balanced train rows) but no timing exists to report."),
    "explanation_lita_s_per_email_median": cell("verified_prior", 30.86714004499993, VERIFIED_RERUN,
        "n=10 emails, lime_samples=1000, LIME (2 passes, see report) + Transformers-Interpret; second session median 34.0360 s (" + VERIFIED_DLAT + ")"),
}

record["models"]["distilbert"] = {
    "full_name": "DistilBERT-base-uncased fine-tuned (6 layers, hidden 768, vocab 30522, max_length 256)",
    "params_recorded": cell("verified_prior", 66955010, "results/system_complexity_report.json (S3) + results/distilbert/summary.json"),
    "params_local_rebuild": cell("measured_here", local_counts["distilbert"],
        "config-only instantiation on this machine; EXACT match with the recorded count"),
    "trainable_params": cell("measured_here", local_counts["distilbert"], "same rebuild; all parameters trainable"),
    "checkpoint_size_mb_recorded": cell("verified_prior", 255.44833278656006, "results/system_complexity_report.json (S3)"),
    "checkpoint_size_mb_fp32_weights": cell("measured_here", 255.41309356689453, "params x 4 bytes from the local rebuild"),
    "checkpoint_exists_locally": cell("blocked", False, "probe_results.json",
        "results/distilbert/seed_42/best_distilbert.pt absent; checkpoint lives only as private Kaggle dataset v2 (syedaaleezazainab/phishing-xai-distilbert-checkpoint)"),
    "latency_gpu_ms_median": cell("verified_prior", 9.073759999978392, VERIFIED_DLAT),
    "latency_cpu_ms_median": cell("verified_prior", 118.61517900001672, VERIFIED_DLAT),
    "latency_gpu_3seed_mean_from_driver": {"value": 9.567535666690219,
        "source": "results/distilbert/seed_{42,1,7}/metrics.json (per-seed GPU medians 9.5473/9.5368/9.6185)",
        "status": "verified_prior",
        "note": "Training-driver GPU timing (3-seed mean). The dedicated latency-kernel value 9.0738 (seed 42) is canonical; the driver value is a second valid GPU measurement, not a contradiction."},
    "throughput_derived_per_s": {"gpu": round(1000 / 9.073759999978392, 1), "cpu": round(1000 / 118.61517900001672, 2)},
    "peak_memory_cpu_rss_mb_max3seeds": cell("verified_prior", 5586.140625, "results/distilbert/seed_{42,1,7}/metrics.json (per-seed 3090.13 / 5524.74 / 5586.14)"),
    "peak_memory_cuda_mb_max3seeds": cell("verified_prior", 1725.16015625, "same (per-seed 1719.91 / 1725.16 / 1725.16)"),
    "training_time_s_per_seed": cell("verified_prior", distil_train, "results/distilbert/seed_{42,1,7}/metrics.json",
        "mean 388.67 s; 3 epochs each, ~129.6 s/epoch; batch 16, lr 2e-5, max_length 256, weight_decay 0.01, patience 3, AMP on (use_amp=True); best_epoch 3/1/3; Tesla T4"),
    "explanation_lita_s_per_email_median": cell("verified_prior", 15.692972198499888, VERIFIED_DLAT,
        "n=10 emails, lime_samples=1000, LIME (2 passes) + Transformers-Interpret"),
}

record["models"]["bilstm"] = {
    "full_name": "BiLSTM, tuned (vocab 30000, emb_dim 200, hidden 64, 2 layers, dropout 0.5, max_len 128)",
    "params_recorded": cell("verified_prior", 6236034, VERIFIED_LADDER),
    "params_local_rebuild": cell("measured_here", local_counts["bilstm"],
        "BiLSTMClassifier(vocab_size=30000, emb_dim=200, hidden=64, layers=2) instantiated on this machine; EXACT match with the recorded count"),
    "trainable_params": cell("measured_here", local_counts["bilstm"], "same rebuild; all parameters trainable (embedding padding row is still a trainable parameter)"),
    "checkpoint_size_mb_recorded": cell("verified_prior", 23.78858184814453, VERIFIED_LADDER,
        "params x 4 bytes as computed by build_torch_baseline"),
    "checkpoint_exists_locally": cell("blocked", False, "probe_results.json",
        "results/bilstm/best_bilstm.pt absent; no saved baseline artefact exists anywhere in the repo"),
    "latency_gpu_ms_median": cell("verified_prior", 8.373501999926702, VERIFIED_RERUN),
    "latency_cpu_ms_median": cell("verified_prior", 19.897559000014553, VERIFIED_RERUN),
    "latency_second_session": {"gpu_ms_median": 8.218511000052331, "cpu_ms_median": 18.183085499970275,
        "source": VERIFIED_DLAT, "status": "verified_prior",
        "note": "Second, independent measurement of the same checkpoint (20 Nov kernel). Both sessions are valid; the rerun values are canonical. See double-value explanation in the report."},
    "throughput_derived_per_s": {"gpu": round(1000 / 8.373501999926702, 1), "cpu": round(1000 / 19.897559000014553, 1)},
    "peak_memory_cpu_rss_mb_max3seeds": cell("verified_prior", 2554.13671875, VERIFIED_LADDER + " (per-seed 2389.48 / 2495.87 / 2554.14)"),
    "peak_memory_cuda_mb": cell("verified_prior", 166.51611328125, VERIFIED_LADDER,
        "Identical value in all 3 seeds (166.51611328125) - recorded as-is; cannot be re-derived without rerunning. Flagged as suspicious in the report."),
    "training_time_s_per_seed": cell("verified_prior", bilstm_train, VERIFIED_LADDER,
        f"mean 135.80 s, std 38.88; epochs_run {bilstm_epochs} (early stopping, patience 3); batch 16, lr 0.002, max_len 128, Tesla T4"),
    "explanation_lita_ig_s_per_email_median": cell("verified_prior", 1.8724162105000346, VERIFIED_RERUN,
        "n=10 emails, lime_samples=1000, LIME (1 pass) + Captum integrated gradients (n_steps=50); second session median 1.6607 s (" + VERIFIED_DLAT + ")"),
}

record["models"]["cnn"] = {
    "full_name": "1D-CNN (vocab 30000, emb_dim 200, 128 filters, kernels 3/4/5, max_len 256)",
    "params_recorded": cell("verified_prior", 6308354, VERIFIED_LADDER + " and " + VERIFIED_ROBUST + " (identical)"),
    "params_local_rebuild": cell("measured_here", local_counts["cnn"],
        "CNNClassifier(vocab_size=30000, emb_dim=200, num_filters=128, kernel_sizes=(3,4,5)) instantiated on this machine; EXACT match with the recorded count"),
    "trainable_params": cell("measured_here", local_counts["cnn"], "same rebuild; all parameters trainable"),
    "checkpoint_size_mb_recorded": cell("verified_prior", 24.06446075439453, VERIFIED_LADDER,
        "params x 4 bytes as computed by build_torch_baseline"),
    "checkpoint_exists_locally": cell("blocked", False, "probe_results.json",
        "No CNN artefact was ever saved (run_baselines saves best-seed artefacts only for models in the ladder run; the CNN entry has no artefact path on disk)"),
    "latency_cpu_ms_median": cell("withdrawn", 1.64777400004823, VERIFIED_ROBUST,
        "WITHDRAWN: timed with the model still on CUDA - a second GPU measurement mislabelled CPU. Proven in results/paper_audit/cnn_latency_provenance_audit.md. No valid CNN CPU latency was ever measured."),
    "latency_gpu_ms_median": cell("unverified", 1.3329799999155512, VERIFIED_ROBUST,
        "UNVERIFIED: did run on GPU, but the executed measure_latency had no torch.cuda.synchronize(); must not be published as a verified GPU latency. No corrected value is offered."),
    "latency_ladder_cpu_ms_median": cell("withdrawn", 1.4207670001269435, VERIFIED_LADDER,
        "WITHDRAWN: same defect as the robustness value - ladder code also timed 'CPU' without switching off CUDA."),
    "throughput_derived_per_s": cell("blocked", None, None, "No valid latency exists, so no throughput can be derived."),
    "peak_memory_cpu_rss_mb": cell("verified_prior", 4087.67578125, VERIFIED_ROBUST + " (robustness kernel, seed 42; ladder run recorded 2289.97)"),
    "peak_memory_cuda_mb": cell("verified_prior", 213.4580078125, VERIFIED_ROBUST + " (identical value in the ladder run too - recorded as-is; cannot be re-derived without rerunning)"),
    "training_time_s": {"ladder_seed42": 31.8983612789998, "robustness_seed42": 36.04563733000009,
        "source": VERIFIED_LADDER + " and " + VERIFIED_ROBUST, "status": "verified_prior",
        "note": "Same config, 8 epochs each; two kernels differ by 4.15 s (13%). Per-epoch: 3.99 s (ladder) vs 4.51 s (robustness). Inner train_info timer differs again (30.05 s / 33.96 s). Run-to-run variation on shared Kaggle hardware; do not compare against other models' training times as if hardware were identical."},
    "explanation_time": cell("blocked", None, None,
        "Explanation time was never measured for the CNN (run_latency_explain_time.py covers RoBERTa LITA, BiLSTM LITA-IG and DistilBERT LITA only)."),
}

record["models"]["tfidf_lr"] = {
    "full_name": "TF-IDF (word 1-2 grams) + LogisticRegression (C=10)",
    "params_recorded_ladder": cell("verified_prior", 40001, VERIFIED_LADDER,
        "vocab 20,000 (max_features=20000) + coef 20,000 + intercept 1, counted by baselines._sklearn_n_params"),
    "params_recorded_robustness_refit": cell("verified_prior", 955571, VERIFIED_ROBUST,
        "Same C/ngram config but max_features=None: vocab 477,785 + coef 477,785 + intercept 1. The two runs fitted DIFFERENT vectorizers, so the counts differ legitimately."),
    "fitted_size_mb": {"ladder": 0.8869504928588867, "robustness_refit": 16.238176345825195,
        "source": VERIFIED_LADDER + " and " + VERIFIED_ROBUST, "status": "verified_prior",
        "note": "object_size_mb of the fitted pipeline (deep size incl. vocabulary dict and sparse coef). Size follows vocabulary size, not a neural-network weight count."},
    "feature_dimensionality": {"ladder_vocab": 20000, "robustness_refit_vocab": lr_vocab_robust,
        "status": "verified_prior", "note": "Derived from n_params via the _sklearn_n_params counting rule (see report)."},
    "checkpoint_exists_locally": cell("blocked", False, "probe_results.json",
        "No saved fitted TF-IDF pipeline exists in the repo (no .pkl/.pt artefact); refitting would be model training, which is prohibited in this stage."),
    "latency_cpu_ms_median": cell("verified_prior", 1.0892905000048358, VERIFIED_ROBUST,
        "sklearn runs on CPU only, so the CPU label is valid despite sharing the (buggy-for-torch) robustness kernel. Ladder 3-seed medians 1.0597/0.9864/1.2063 ms (mean 1.0841) agree."),
    "latency_gpu_ms_median": cell("blocked", None, None, "TF-IDF+LR has no GPU implementation; GPU latency is not applicable, not merely unmeasured."),
    "throughput_derived_per_s": {"cpu": round(1000 / 1.0892905000048358, 1)},
    "peak_memory_cpu_rss_mb": cell("verified_prior", 2276.2109375, VERIFIED_LADDER + " (max of 3 seeds; robustness seed-42 run recorded 2214.89)"),
    "peak_memory_cuda_mb": cell("verified_prior", 0.0, VERIFIED_LADDER),
    "training_time_s_per_seed": cell("verified_prior", [p["train_seconds"] for p in lm["tfidf_lr"]["per_seed"]], VERIFIED_LADDER,
        "mean 8.36 s, std 4.32 (11.40 / 3.42 / 10.25 - high seed variance, recorded as-is); robustness refit (max_features=None) 10.20 s. CPU fit on the Kaggle notebook host CPU (model not recorded)."),
    "explanation_time": cell("blocked", None, None,
        "Explanation time was never measured for TF-IDF+LR (the latency script does not time it; system_complexity_report S1 explanation_time is null)."),
}

record["models"]["tfidf_svm"] = {
    "full_name": "TF-IDF (char_wb 3-6 grams, min_df=2) + LinearSVC (C=5), sigmoid-calibrated (CalibratedClassifierCV, 3-fold on train only)",
    "params_recorded": cell("verified_prior", 3972261, VERIFIED_LADDER + " and " + VERIFIED_ROBUST + " (identical; same config in both runs)"),
    "params_counting_rule": "3 calibrated copies x (vocab 662,043 + coef 662,043 + intercept 1) = 3,972,261. The count includes the vocabulary AND three copies of the coefficient vector (one per calibration fold). It is not comparable to a neural-network parameter count.",
    "fitted_size_mb": cell("verified_prior", 54.806246757507324, VERIFIED_LADDER,
        "object_size_mb of the fitted calibrated classifier (deep size incl. 662k-entry vocabulary dict and 3 sparse coef vectors)"),
    "feature_dimensionality": {"vocab": svc_vocab, "status": "verified_prior",
        "note": "Derived from n_params via the counting rule above."},
    "checkpoint_exists_locally": cell("blocked", False, "probe_results.json",
        "No saved fitted TF-IDF pipeline exists in the repo; refitting would be model training, prohibited in this stage."),
    "latency_cpu_ms_median": cell("verified_prior", 8.469151000099373, VERIFIED_ROBUST,
        "sklearn runs on CPU only, so the CPU label is valid. Ladder 3-seed medians 8.0335/8.8326/7.4679 ms (mean 8.1113)."),
    "latency_gpu_ms_median": cell("blocked", None, None, "TF-IDF+SVC has no GPU implementation; GPU latency is not applicable."),
    "throughput_derived_per_s": {"cpu": round(1000 / 8.469151000099373, 1)},
    "peak_memory_cpu_rss_mb": cell("verified_prior", 4652.72265625, VERIFIED_LADDER + " (max of 3 seeds; robustness seed-42 run recorded 3963.57)"),
    "peak_memory_cuda_mb": cell("verified_prior", 0.0, VERIFIED_LADDER),
    "training_time_s_per_seed": cell("verified_prior", [p["train_seconds"] for p in lm["tfidf_svm"]["per_seed"]], VERIFIED_LADDER,
        "mean 109.44 s, std 19.65 (116.00 / 124.98 / 87.35); robustness refit 115.24 s. Includes 3-fold sigmoid calibration. CPU fit on the Kaggle notebook host CPU (model not recorded)."),
    "explanation_time": cell("blocked", None, None,
        "Explanation time was never measured for TF-IDF+SVC."),
}

record["validity_verdicts"] = {
    "valid_latencies": [
        "RoBERTa GPU 15.50 / CPU 242.50 ms (rerun_latency; second session 17.83 / 234.58 also valid)",
        "BiLSTM GPU 8.37 / CPU 19.90 ms (rerun_latency; second session 8.22 / 18.18 also valid)",
        "DistilBERT GPU 9.07 / CPU 118.62 ms (distilbert/latency)",
        "TF-IDF+LR CPU 1.09 ms, TF-IDF+SVC CPU 8.47 ms (robustness_rerun; sklearn is CPU-only so labels hold)",
    ],
    "withdrawn": [
        "CNN CPU 1.65 ms (robustness) and 1.42 ms (ladder): timed on CUDA, mislabelled CPU",
        "BiLSTM CPU 8.31 ms (ladder 3-seed mean; per-seed 8.66/8.15/8.11): timed on CUDA, mislabelled CPU",
        "DistilBERT CPU ~9.5 ms (training-driver per-seed files: 9.5886/9.5624/9.4896): timed on CUDA, mislabelled CPU",
    ],
    "unverified": [
        "CNN GPU 1.33 ms (robustness): ran on GPU but without torch.cuda.synchronize(); also 1.23 ms in the ladder file (same defect class)",
        "DistilBERT GPU 9.57 ms (3-seed training-driver mean): valid GPU measurement but from the training driver, not the dedicated latency kernel; the canonical GPU value is 9.07 ms",
    ],
    "not_measured": [
        "P90/P95 latency for every model (only median/mean/n_timed were ever recorded)",
        "Latency at any batch size other than 1",
        "GPU latency for TF-IDF+LR / TF-IDF+SVC (not applicable - no GPU implementation)",
        "Any CNN latency (no valid measurement exists)",
        "Explanation time for TF-IDF+LR, TF-IDF+SVC, CNN",
        "LIME-only and Transformers-Interpret-only times (only the combined LITA / LITA-IG times were timed)",
        "End-to-end pipeline latency (preprocessing + classification + explanation as one timed call)",
        "RoBERTa training time and peak memory (never recorded)",
        "CPU model of the Kaggle host for every CPU measurement",
    ],
}

record["blockers"] = [
    {"what": "All transformer/RNN GPU latency re-measurement", "blocker": "No CUDA device on this machine (torch.cuda.is_available() False, no nvidia-smi) and no checkpoint files locally"},
    {"what": "All transformer/RNN CPU latency re-measurement", "blocker": "No checkpoint files locally (results/best_model.pt, results/bilstm/best_bilstm.pt, results/distilbert/seed_42/best_distilbert.pt all absent; zero .pt files in the repo outside .venv)"},
    {"what": "TF-IDF+LR / TF-IDF+SVC CPU latency re-measurement", "blocker": "No saved fitted pipeline exists; refitting would be model training, prohibited in this stage"},
    {"what": "CNN latency (any device)", "blocker": "No CNN artefact was ever saved and every recorded CNN latency is withdrawn/unverified; needs a fresh GPU run of the fixed code"},
    {"what": "RoBERTa training time / peak memory", "blocker": "Never recorded in any repo artefact; cannot be recovered without retraining"},
    {"what": "P90/P95, batch-size > 1, end-to-end pipeline latency", "blocker": "Never measured in any prior run; needs a GPU machine with the checkpoints"},
    {"what": "FLOP counts", "blocker": "No FLOP measurement was ever run and no reliable FLOP value can be computed from the available artefacts for the full pipelines (tokenizer + model + explanation); see FLOP limitations section in the report - no values are invented"},
]

record["double_value_explanations"] = {
    "roberta_gpu_15.50_vs_17.83": "Two independent kernels measured the same checkpoint with the same protocol (measure_latency, median of 200, batch 1, warmup 5, Tesla T4): rerun_latency (19 Nov 2026, 18:33) gave 15.50 ms, distilbert/latency (20 Nov 2026, 11:12) gave 17.83 ms. Both are valid; the 15% gap is run-to-run variation on shared Kaggle hardware (different T4 instances, clock states, co-tenancy). The 15.50 value is canonical because the system-complexity report and the paper use it.",
    "roberta_cpu_242.50_vs_234.58": "Same two sessions, CPU side: 242.50 ms vs 234.58 ms (3% apart). Same explanation; 242.50 is canonical.",
    "bilstm_cpu_19.90_vs_18.18": "Same two sessions: 19.90 ms (19 Nov) vs 18.18 ms (20 Nov), 9% apart. Both valid; 19.90 is canonical (system report + paper). NOTE: neither is the withdrawn 8.31 ms ladder figure, which was a GPU measurement mislabelled CPU.",
    "bilstm_gpu_8.37_vs_8.22": "Same two sessions: 8.37 ms vs 8.22 ms (2% apart). Both valid; 8.37 is canonical.",
    "distilbert_gpu_9.07_vs_9.57": "9.07 ms is the dedicated latency-kernel measurement (seed-42 checkpoint, distilbert/latency, device switched properly). 9.57 ms is the mean of the three per-seed GPU medians recorded by the training driver (9.5473/9.5368/9.6185). Both are GPU measurements of the same model; the 5% gap is run-to-run plus per-seed variation. 9.07 is canonical.",
    "distilbert_cpu_118.62_vs_9.55": "NOT a double value: 118.62 ms is the true CPU latency (latency kernel, device switched to CPU). ~9.55 ms is the WITHDRAWN training-driver figure, timed while the model was still on CUDA - a second GPU measurement, not a CPU measurement.",
    "tfidf_lr_cpu_1.09_vs_1.06": "Robustness refit (max_features=None) 1.0893 ms vs ladder seed-42 (max_features=20000) 1.0597 ms. Different fitted vectorizers; both valid CPU measurements of their own fitted model. Ladder 3-seed mean 1.0841 ms.",
    "tfidf_svm_cpu_8.47_vs_8.03": "Robustness seed-42 8.4692 ms vs ladder seed-42 8.0335 ms (same config, different kernels). Both valid; ladder 3-seed mean 8.1113 ms.",
    "cnn_train_31.90_vs_36.05": "Same config, 8 epochs: ladder 31.90 s vs robustness 36.05 s (13% apart) on different kernels. Run-to-run variation; neither is canonical over the other.",
    "roberta_params_124647170_vs_124646402": "Recorded Kaggle count (transformers 5.20.2) vs local config-only rebuild (transformers 5.23.0): 768 parameters (0.0006%) apart. Cause not established from repo artefacts (checkpoint absent); recorded value is canonical. DistilBERT/BiLSTM/CNN rebuilds match their recorded counts exactly.",
    "tfidf_lr_params_40001_vs_955571": "NOT a discrepancy: different fitted vectorizers. Ladder used max_features=20000 (vocab 20,000); robustness refit used max_features=None (vocab 477,785). Both counts are correct for their own fitted model.",
}

record["still_needed_on_gpu_machine"] = [
    "Restore checkpoints: RoBERTa best_model.pt (Kaggle dataset syedaaleezazainab/phishing-xai-checkpoint v1), DistilBERT best_distilbert.pt (dataset syedaaleezazainab/phishing-xai-distilbert-checkpoint v2), BiLSTM best_bilstm.pt (no dataset published - must be retrained or re-saved from a rerun; the file was never uploaded), CNN (never saved - must be retrained with the fixed code)",
    "Run scripts/run_latency_explain_time.py with the fixed code (device switch + assertions + torch.cuda.synchronize): RoBERTa/BiLSTM/DistilBERT/CNN latency CPU+GPU, median of 200, batch 1, warmup 5; plus LITA/LITA-IG explanation time on the same 10 emails, lime_samples=1000",
    "Add P90/P95 and batch sizes 1/8/32 to measure_latency output (currently median/mean only, batch 1 only)",
    "Measure LIME-only and Transformers-Interpret-only times separately (currently only combined LITA time exists)",
    "Measure end-to-end latency as one timed call (clean_text preprocessing + tokenization + classification + explanation)",
    "Record the GPU model (nvidia-smi) AND the host CPU model in the output JSON for every run",
    "Record RoBERTa training time and peak memory if RoBERTa is ever retrained (currently unrecorded and unrecoverable)",
    "Save fitted TF-IDF pipelines (save_baseline_model) so their CPU latency can be re-measured without refitting",
    "Re-measure CNN latency from scratch - no valid CNN latency exists at all",
    "Optional: FLOP counting with a tool that instruments the actual executed graph (e.g. fvcore/DeepSpeed profiler) on the GPU machine, per model, at fixed max_length 256 - do not compare FLOP counts across architectures as a quality ranking (see report section 7)",
]

(OUT / "complexity_benchmark_results.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

# --- CSVs ---
def write_csv(name, header, rows):
    with open(CSVDIR / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

write_csv("model_complexity.csv",
    ["model", "architecture", "params_recorded", "params_local_rebuild_this_machine", "trainable_params",
     "checkpoint_size_mb_recorded", "checkpoint_size_mb_fp32_weights_local", "feature_dimensionality_or_vocab",
     "checkpoint_present_locally", "status"],
    [
        ["roberta", "roberta-base 12-layer transformer, hidden 768, vocab 50265", 124647170, 124646402, 124646402, 475.5714, 475.4883, "50265 (BPE vocab)", "no", "verified_prior + measured_here (768-param rebuild gap, see report)"],
        ["distilbert", "distilbert-base-uncased 6-layer transformer, hidden 768, vocab 30522", 66955010, 66955010, 66955010, 255.4483, 255.4131, "30522 (WordPiece vocab)", "no", "verified_prior + measured_here (exact match)"],
        ["bilstm", "BiLSTM emb 200, hidden 64, 2 layers, max_len 128, vocab 30000", 6236034, 6236034, 6236034, 23.7886, 23.7886, "30000 (train-split word vocab)", "no", "verified_prior + measured_here (exact match)"],
        ["cnn", "1D-CNN emb 200, 128 filters, kernels 3/4/5, max_len 256, vocab 30000", 6308354, 6308354, 6308354, 24.0645, 24.0645, "30000 (train-split word vocab)", "no", "verified_prior + measured_here (exact match)"],
        ["tfidf_lr", "TF-IDF word 1-2 grams + LogisticRegression C=10", "40001 (ladder) / 955571 (robustness refit)", "n/a - no fitted artefact", "n/a", "0.8870 (ladder) / 16.2382 (robustness)", "n/a", "20000 (ladder) / 477785 (robustness)", "no", "verified_prior (counts differ: different fitted vectorizers)"],
        ["tfidf_svm", "TF-IDF char_wb 3-6 grams + LinearSVC C=5, 3-fold sigmoid calibration", 3972261, "n/a - no fitted artefact", "n/a", 54.8062, "n/a", "662043 (x3 calibrated copies)", "no", "verified_prior"],
    ])

write_csv("latency_verification.csv",
    ["model", "device", "median_ms", "mean_ms", "n_timed", "batch_size", "warmup", "gpu_model", "source_file", "status", "note"],
    [
        ["roberta", "gpu", 15.4957, 18.5840, 200, 1, 5, "Tesla T4", "results/rerun_latency/latency_explain_time.json", "verified_prior", "canonical; second session 17.8335 ms"],
        ["roberta", "cpu", 242.4985, 282.5320, 200, 1, 5, "Tesla T4 host", "results/rerun_latency/latency_explain_time.json", "verified_prior", "canonical; second session 234.5846 ms; host CPU model not recorded"],
        ["roberta", "gpu", 17.8335, 20.8130, 200, 1, 5, "Tesla T4", "results/distilbert/latency/latency_explain_time.json", "verified_prior", "second session, 20 Nov"],
        ["roberta", "cpu", 234.5846, 272.7420, 200, 1, 5, "Tesla T4 host", "results/distilbert/latency/latency_explain_time.json", "verified_prior", "second session, 20 Nov"],
        ["distilbert", "gpu", 9.0738, 9.0506, 200, 1, 5, "Tesla T4", "results/distilbert/latency/latency_explain_time.json", "verified_prior", "canonical; training-driver 3-seed mean 9.5675 ms"],
        ["distilbert", "cpu", 118.6152, 101.4731, 200, 1, 5, "Tesla T4 host", "results/distilbert/latency/latency_explain_time.json", "verified_prior", "canonical; driver ~9.55 ms figure is WITHDRAWN (GPU mislabelled CPU)"],
        ["bilstm", "gpu", 8.3735, 7.7632, 200, 1, 5, "Tesla T4", "results/rerun_latency/latency_explain_time.json", "verified_prior", "canonical; second session 8.2185 ms"],
        ["bilstm", "cpu", 19.8976, 16.9228, 200, 1, 5, "Tesla T4 host", "results/rerun_latency/latency_explain_time.json", "verified_prior", "canonical; second session 18.1831 ms; ladder 8.31 ms is WITHDRAWN"],
        ["bilstm", "gpu", 8.2185, 7.8185, 200, 1, 5, "Tesla T4", "results/distilbert/latency/latency_explain_time.json", "verified_prior", "second session, 20 Nov"],
        ["bilstm", "cpu", 18.1831, 15.2489, 200, 1, 5, "Tesla T4 host", "results/distilbert/latency/latency_explain_time.json", "verified_prior", "second session, 20 Nov"],
        ["tfidf_lr", "cpu", 1.0893, 1.2068, 200, 1, 5, "n/a (sklearn CPU-only)", "results/robustness_rerun/baseline_results.json", "verified_prior", "ladder 3-seed medians 1.0597/0.9864/1.2063 ms"],
        ["tfidf_svm", "cpu", 8.4692, 10.2736, 200, 1, 5, "n/a (sklearn CPU-only)", "results/robustness_rerun/baseline_results.json", "verified_prior", "ladder 3-seed medians 8.0335/8.8326/7.4679 ms"],
        ["cnn", "cpu", 1.6478, 2.7088, 200, 1, 5, "not evidenced", "results/robustness_rerun/baseline_results.json", "WITHDRAWN", "timed on CUDA, mislabelled CPU (see cnn_latency_provenance_audit.md)"],
        ["cnn", "gpu", 1.3330, 1.3439, 200, 1, 5, "not evidenced", "results/robustness_rerun/baseline_results.json", "UNVERIFIED", "ran on GPU but no torch.cuda.synchronize()"],
        ["cnn", "cpu", 1.4208, 2.5454, 200, 1, 5, "not evidenced", "results/baselines/baseline_results.json", "WITHDRAWN", "ladder run, same defect as robustness value"],
        ["cnn", "gpu", 1.2333, 1.2613, 200, 1, 5, "not evidenced", "results/baselines/baseline_results.json", "UNVERIFIED", "ladder run, no synchronisation"],
    ])

write_csv("explanation_latency.csv",
    ["model", "method", "median_s_per_email", "mean_s_per_email", "std_s_per_email", "n_emails", "lime_samples", "lime_passes_per_email", "second_method", "source_file", "status"],
    [
        ["roberta", "lita", 30.8671, 36.6487, 22.8460, 10, 1000, 2, "Transformers-Interpret", "results/rerun_latency/latency_explain_time.json", "verified_prior"],
        ["roberta", "lita", 34.0360, 38.5307, 23.8074, 10, 1000, 2, "Transformers-Interpret", "results/distilbert/latency/latency_explain_time.json", "verified_prior (second session)"],
        ["distilbert", "lita", 15.6930, 14.3206, 5.1952, 10, 1000, 2, "Transformers-Interpret", "results/distilbert/latency/latency_explain_time.json", "verified_prior"],
        ["bilstm", "lita_ig", 1.8724, 1.7125, 0.4875, 10, 1000, 1, "Captum integrated gradients (n_steps=50)", "results/rerun_latency/latency_explain_time.json", "verified_prior"],
        ["bilstm", "lita_ig", 1.6607, 1.5426, 0.4563, 10, 1000, 1, "Captum integrated gradients (n_steps=50)", "results/distilbert/latency/latency_explain_time.json", "verified_prior (second session)"],
        ["tfidf_lr", "lime_coefficients", "", "", "", "", "", "", "", "", "not measured"],
        ["tfidf_svm", "n/a", "", "", "", "", "", "", "", "", "not measured"],
        ["cnn", "n/a", "", "", "", "", "", "", "", "", "not measured"],
    ])

write_csv("training_complexity.csv",
    ["model", "train_seconds", "epochs_run", "seconds_per_epoch", "batch_size", "lr", "max_length", "optimizer_or_notes", "hardware", "source_file", "status"],
    [
        ["roberta", "", 3, "", 8, "1e-5", 256, "AdamW, AMP on, 14078 balanced train rows", "Kaggle Tesla T4", "results/metrics.json (config only)", "blocked - training time never recorded"],
        ["distilbert", "388.27 / 388.63 / 389.11 (mean 388.67)", "3 / 3 / 3", "~129.6", 16, "2e-5", 256, "AdamW wd 0.01, patience 3, AMP on, best_epoch 3/1/3", "Kaggle Tesla T4", "results/distilbert/seed_{42,1,7}/metrics.json", "verified_prior"],
        ["bilstm", "159.38 / 157.10 / 90.92 (mean 135.80)", "7 / 7 / 4", "~22.8 / ~22.4 / ~22.7", 16, "0.002", 128, "Adam, early stopping patience 3", "Kaggle Tesla T4", "results/baselines/baseline_results.json", "verified_prior"],
        ["cnn", "31.90 (ladder) / 36.05 (robustness)", "8 / 8", "3.99 / 4.51", 32, "0.001", 256, "Adam, early stopping patience 3", "Kaggle Tesla T4", "results/baselines/baseline_results.json; results/robustness_rerun/baseline_results.json", "verified_prior (two kernels differ 13%)"],
        ["tfidf_lr", "11.40 / 3.42 / 10.25 (mean 8.36); robustness refit 10.20", "n/a", "n/a", "n/a", "n/a", "n/a", "LogisticRegression C=10; refit used max_features=None", "Kaggle notebook CPU (model not recorded)", "results/baselines/baseline_results.json; results/robustness_rerun/baseline_results.json", "verified_prior"],
        ["tfidf_svm", "116.00 / 124.98 / 87.35 (mean 109.44); robustness refit 115.24", "n/a", "n/a", "n/a", "n/a", "n/a", "LinearSVC C=5 + 3-fold sigmoid calibration", "Kaggle notebook CPU (model not recorded)", "results/baselines/baseline_results.json; results/robustness_rerun/baseline_results.json", "verified_prior"],
    ])

write_csv("memory.csv",
    ["model", "peak_cpu_rss_mb", "peak_cuda_mb", "fp32_weights_mb", "adamw_training_estimate_mb", "source_file", "status", "note"],
    [
        ["roberta", "", "", 475.49, "~1994 (weights+grads+Adam states, fp32 estimate, not measured)", "results/baselines/baseline_results.json (S4 peak null)", "blocked", "No peak-memory record exists for RoBERTa"],
        ["distilbert", "5586.14 (max of 3 seeds)", "1725.16 (max of 3 seeds)", 255.41, "~1071 (estimate, not measured)", "results/distilbert/seed_{42,1,7}/metrics.json", "verified_prior", "Peak RSS is whole-process memory, not model-only"],
        ["bilstm", "2554.14 (max of 3 seeds)", "166.52 (identical in all 3 seeds - flagged)", 23.79, "~100 (estimate, not measured)", "results/baselines/baseline_results.json", "verified_prior", "Peak RSS is whole-process memory, not model-only"],
        ["cnn", "4087.68 (robustness) / 2289.97 (ladder)", "213.46 (identical in both runs - flagged)", 24.06, "~101 (estimate, not measured)", "results/robustness_rerun/baseline_results.json; results/baselines/baseline_results.json", "verified_prior", "Peak RSS is whole-process memory, not model-only"],
        ["tfidf_lr", "2276.21 (max of 3 seeds); robustness 2214.89", 0.0, "n/a (fitted pipeline, not weights)", "n/a", "results/baselines/baseline_results.json; results/robustness_rerun/baseline_results.json", "verified_prior", "Peak RSS is whole-process memory, not model-only"],
        ["tfidf_svm", "4652.72 (max of 3 seeds); robustness 3963.57", 0.0, "n/a (fitted pipeline, not weights)", "n/a", "results/baselines/baseline_results.json; results/robustness_rerun/baseline_results.json", "verified_prior", "Peak RSS is whole-process memory, not model-only"],
    ])

print("All assertions passed.")
print("Wrote complexity_benchmark_results.json and", len(list(CSVDIR.glob('*.csv'))), "CSVs")
print("local_counts:", local_counts)
print("svc_vocab:", svc_vocab, "lr_vocab_robust:", lr_vocab_robust)
