# Task 5 — CNN latency provenance audit

Worker 3, final scientific audit, 2026-12-02. Repo HEAD `6a23709` (read-only audit;
no files modified, no training, no git operations — git history was NOT consulted,
per the task boundary; provenance was established from the kernel log and the
downloaded kernel repo snapshot instead).

## 1. The values and their exact source file

Published values: **CNN CPU 1.65 ms/email, GPU 1.33 ms/email** (median of 200, batch 1).

Exact source: `results/robustness_rerun/baseline_results.json`,
`models.cnn.per_seed[0]` (seed 42, single seed):

- `latency_cpu_ms`: median **1.64777400004823**, mean 2.708814825008403, `n_timed` 200.
- `latency_gpu_ms`: median **1.3329799999155512**, mean 1.3438833249983873, `n_timed` 200.
- Aggregate (`models.cnn.aggregate`): `latency_cpu_ms_median.mean` 1.64777400004823,
  `latency_gpu_ms_median.mean` 1.3329799999155512 (n = 1 seed, std 0.0).

The values in RESULTS.md and the paper (1.65 / 1.33) are the correct roundings of
these entries — the transcription is verified. The entries carry **no `device`
field, no GPU-model field, no timestamp, and no code-version field**. (For
comparison, the correctly measured latency files DO carry a device field:
`results/rerun_latency/latency_explain_time.json` and
`results/distilbert/latency/latency_explain_time.json` record `"device": "cpu"/"gpu"`
per entry.) The CNN model in the same entry: `n_params` 6,308,354, `size_mb` 24.06,
`train_seconds` 36.05, 8 epochs, best val F1 0.9665; `peak_memory_mb` CPU RSS
4087.68 MB, CUDA 213.46 MB — the CUDA peak shows GPU memory was allocated during
the run, but does not say which timing ran on which device.

## 2. The exact invocation (confirmed from the kernel log)

`~/workspace/kaggle_downloads/rerun_robustness/phishing-xai-rerun-robustness.log`,
kernel `phishing-xai-rerun-robustness`, 2026-11-19:

- Part A header: `=== Part A: refit route (tfidf_lr / tfidf_svm / cnn, seed 42, --robustness) ===`
- Command: `python scripts/run_baselines.py --models tfidf_lr tfidf_svm cnn --seeds 42
  --robustness --output_dir results/robustness_rerun --results_dir results`
- `Baseline output directory: /kaggle/working/results/robustness_rerun (device=cuda)`,
  2026-11-19 17:39:16; CNN section `=== cnn seed 42 ===` 18:03:26, 8 epochs, then
  `Baseline results -> /kaggle/working/results/robustness_rerun/baseline_results.json`.
- Repo mounted from Kaggle dataset `syedaaleezazainab/phishing-xai-repo-ah-6b1`
  (RESULTS.md §1: repo dataset v9/v10).
- The log contains **no "Tesla", "T4", or nvidia-smi line** — the "Tesla T4" hardware
  attribution for these CNN numbers comes only from RESULTS.md §1 / README prose
  about the rerun round generally, not from any artefact of this kernel.

The downloaded copy of that kernel's output
(`~/workspace/kaggle_downloads/rerun_robustness/results/robustness_rerun/baseline_results.json`)
is byte-identical in the CNN latency entries to the repo copy, and its CNN training
history matches the log's epoch lines (val F1 0.9519, 0.9335, 0.9621, …), confirming
the repo file is the kernel's output.

## 3. The exact code that executed — and it is the BUGGY version

The kernel's repo snapshot is preserved at
`~/workspace/kaggle_downloads/rerun_robustness/repo/`. Its CNN timing path is the
pre-fix code, NOT the current HEAD code:

| Step | Executed snapshot code | Current HEAD code (fix came later) |
|---|---|---|
| CNN built/trained | `build_torch_baseline(..., device=device)` with `device=cuda`; `device_holder = {"device": cuda}` (`baselines.py`, snapshot) | same |
| "CPU" timing | `evaluate_baseline(model, ...)` calls `measure_latency(model.predict_proba, ...)` **directly, with no `set_device(cpu)` and no assertion** (snapshot `baselines.py:1443-1472`); the calling block in snapshot `run_baselines.py` likewise has **no `set_device(cpu)` before `evaluate_baseline`** | `baselines.py:1982-1993` and `run_baselines.py` (torch branch) do `model.set_device(cpu)` + `assert_baseline_on_cpu(model)` first |
| GPU timing | `model.set_device(cuda)` then `measure_latency(...)` (snapshot `run_baselines.py:455-461`) — a no-op, since the holder was already cuda; `finally: set_device(cpu)` comes too late | same shape, but with `assert baseline_device_type(model) == "cuda"` |
| `measure_latency` | warmup 5, median of 200, batch 1 — **but NO `torch.cuda.synchronize()` anywhere** (snapshot `baselines.py:470-492`) | `baselines.py:478-517`: synchronise after warmup and around every timed call |
| `device` recorded | **none** — explains the missing `device` field in the JSON | `result["latency_cpu_ms"]["device"] = baseline_device_type(model)` |

Why this decides the verdict — the mechanism, verified in the snapshot code:
`BaselineModel.set_device` switches a mutable `_device_holder`, and
`torch_predict_proba` (snapshot `baselines.py:841-864`) does `model.to(device)` and
moves the input tensors to `device_holder["device"]` on every call. At the moment
the "CPU" timing ran, the holder still held **cuda** (training device; nothing had
moved it). So the 1.6478 ms "CPU" timing executed the model and its inputs **on CUDA**.

## 4. Verdict

- **CNN "CPU" 1.65 ms: PROVEN MISLABELLED — WITHDRAW.** It is a second GPU
  measurement carrying a CPU label, the same defect class as the already-withdrawn
  DistilBERT "CPU" ~9.5 ms and BiLSTM 8.31 ms figures (RESEARCH_AUDIT §8.1 B-2
  predicted exactly this: "Stored per-seed `latency_cpu_ms` for BiLSTM/CNN … is
  therefore suspect when the run was on GPU"). Corroboration from the numbers
  themselves: a true CPU time for a 6.3M-parameter CNN would be far above its GPU
  time (cf. BiLSTM true CPU 19.90 vs GPU 8.37 ms; RoBERTa CPU 242.50 vs GPU 15.50 ms),
  yet the "CPU" median (1.65 ms) sits in the GPU range, barely above the GPU median
  (1.33 ms), while its mean (2.71 ms) is double the GPU mean (1.34 ms) — consistent
  with two GPU-side timings under different conditions, not with a CPU/GPU pair.
  **No valid CNN CPU latency was ever measured. No corrected value is offered.**
- **CNN "GPU" 1.33 ms: UNVERIFIED as a synchronised GPU latency.** It did run on GPU
  (the holder was cuda), but the executed `measure_latency` had no
  `torch.cuda.synchronize()` before or around the timed calls. Mitigation, stated
  precisely: `torch_predict_proba` ends each call with `.cpu().numpy()`, which forces
  a device sync per call, so the figure is not pure kernel-launch time — but the
  timing protocol as executed lacks the explicit synchronisation the current code
  requires, and there is no per-call device record. It must not be published as a
  verified GPU latency. **No corrected value is offered.**
- This **resolves the open flag** in `CORRECTION_LOG.md` §10 and
  `RECONCILIATION_PREVIEW.md` §9.3 ("device switch could not be directly evidenced"):
  the switch is now directly evidenced — **it did not happen** for the CPU timing.
  Those documents' reasoning ("the JSON carries both `latency_cpu_ms` and
  `latency_gpu_ms`, which is consistent with a proper device switch") is refuted:
  the GPU block's `set_device(cuda)` is a no-op on an already-CUDA model, so the
  presence of both keys proves nothing about the CPU timing.
- **Hardware attribution:** "Tesla T4" for the CNN numbers is not evidenced in any
  artefact of this kernel (no GPU field in the JSON, no GPU line in the log). Do not
  restate it for the CNN row.

## 5. Other latency figures in the same sections — scope check

- **Unaffected (verified, correctly measured, device field present):** RoBERTa GPU
  15.50 / CPU 242.50 ms and BiLSTM GPU 8.37 / CPU 19.90 ms
  (`results/rerun_latency/latency_explain_time.json`); DistilBERT GPU 9.07 /
  CPU 118.62 ms (`results/distilbert/latency/latency_explain_time.json`).
- **Unaffected:** TF-IDF+LR CPU 1.09 ms and TF-IDF+SVC CPU 8.47 ms from the SAME
  robustness kernel — sklearn models have no torch module, `set_device` is a no-op,
  and they genuinely run on CPU, so their labels are valid despite sharing the kernel.
- **Unaffected arithmetic:** the 28.6× CPU multiple (242.50 / 8.47) and the
  Fig. 10 caption claim "TF-IDF+LR is the fastest model measured" both survive:
  LR 1.09 ms is still the smallest valid CPU figure even with the CNN row removed.
  But **Fig. 10 itself (fig3_latency.png) plots a CNN bar at 1.65 ms on the CPU axis**
  (`make_figs.py`: `lat = [..., ('CNN', 1.65), ...]`) — the bar must be dropped, not
  just the caption.
- **No propagation elsewhere:** `results/system_complexity_report.json` contains no
  CNN system row (systems S0–S4 only), so the complexity verdict does not use CNN
  latency. `README.md` line 36 (latency paragraph) states no CNN numbers — no README
  change needed. `results/RESULTS.md` §11.5 line 182 cites
  `results/robustness_rerun/baseline_results.json` as a latency verification source
  without stating CNN numbers; it needs only a note that the file's CNN entries are
  invalid (see §6.5).

## 6. Exact corrected wording

### 6.1 Paper — §V.E (`build_report.py:459`; DOCX §V.E)

- Original: "…TF-IDF+LR needs 1.09 ms on CPU and TF-IDF+SVC 8.47 ms; the CNN needs
  1.33 ms on GPU and 1.65 ms on CPU."
- Corrected: "…TF-IDF+LR needs 1.09 ms on CPU and TF-IDF+SVC 8.47 ms. No valid CNN
  latency is reported: the robustness-rerun kernel's CNN figures (1.33 ms GPU /
  1.65 ms CPU) are withdrawn — the 'CPU' figure was timed with the model still on
  CUDA, so it is a second GPU measurement, not a CPU measurement, and the GPU
  figure was timed without CUDA synchronisation, so it is unverified."
- Original (same paragraph): "The Table X values above come instead from the latency
  scripts that switch device properly before timing."
- Corrected: "The Table X values above come from the latency scripts that switch
  device properly before timing, except for the CNN row, which is removed: it came
  from the robustness-rerun kernel, whose executed code did not switch device
  before the CPU timing."
- Original (same paragraph): "Two earlier CPU figures must not be used: the
  DistilBERT final-training driver recorded a CPU median of about 9.5 ms per email
  in each per-seed metrics file while the model was still on CUDA, and the baseline
  ladder recorded a BiLSTM CPU median of 8.31 ms the same way, so both are second
  GPU measurements, not CPU measurements."
- Corrected: "Three earlier CPU figures must not be used: the DistilBERT
  final-training driver recorded a CPU median of about 9.5 ms per email while the
  model was still on CUDA, the baseline ladder recorded a BiLSTM CPU median of
  8.31 ms the same way, and the robustness-rerun kernel recorded a CNN CPU median
  of 1.65 ms the same way, so all three are second GPU measurements, not CPU
  measurements."

### 6.2 Paper — Table X (`build_report.py:460-468`; DOCX Table X)

- Original row: `['CNN', '1.33', '1.65', '—']`
- Corrected: **remove the CNN row entirely** (do not replace with dashes: "—" means
  "not measured", but a wrong measurement exists and must not be silently blanked).
  Add a table footnote: "CNN latency withdrawn: the robustness-rerun kernel reported
  1.33 ms (GPU) / 1.65 ms (CPU), but its 'CPU' timing ran on CUDA; no valid CNN CPU
  latency was measured and the GPU figure is unverified (no CUDA synchronisation)."
- Note: the table title "Latency (median of 200 emails, batch size 1, Tesla T4)"
  must lose the Tesla T4 hardware claim for the CNN row; since the remaining rows
  are evidenced as Tesla T4 (latency JSONs record the GPU), the title can stand
  once the CNN row is removed.

### 6.3 Paper — Fig. 10 (`build_report.py:469`; DOCX Fig. 10; source `make_figs.py`)

- Original caption: "Fig. 10. CPU inference latency per email (median of 200, log
  scale). RoBERTa is 28.6 times slower than TF-IDF+SVC on CPU; TF-IDF+LR is the
  fastest model measured."
- Corrected caption: "Fig. 10. CPU inference latency per email (median of 200, log
  scale). CNN omitted: no valid CNN CPU latency was measured. RoBERTa is 28.6 times
  slower than TF-IDF+SVC on CPU; TF-IDF+LR is the fastest model measured."
- The figure data (`make_figs.py`: `('CNN', 1.65)`) must drop the CNN bar to match.

### 6.4 `results/RESULTS.md` §8, line 65

- Original: "…Latency measured in the same kernel for the refit models only (median
  of 200, batch 1, CPU): TF-IDF+LR 1.09 ms/email, TF-IDF+SVC 8.47 ms/email, CNN
  1.65 ms/email CPU / 1.33 ms/email GPU."
- Corrected: "…Latency measured in the same kernel for the refit models only (median
  of 200, batch 1): TF-IDF+LR 1.09 ms/email CPU, TF-IDF+SVC 8.47 ms/email CPU.
  CNN latency WITHDRAWN: the kernel's 'CPU' 1.65 ms was timed on CUDA (see
  `results/paper_audit/cnn_latency_provenance_audit.md`); the 1.33 ms GPU figure was
  timed without CUDA synchronisation and is unverified. No valid CNN CPU latency
  was measured."

### 6.5 `results/RESULTS.md` §10, line 77

- Original: "…For reference, the refit baselines in the robustness kernel (CPU,
  median of 200): TF-IDF+LR 1.09 ms/email, TF-IDF+SVC 8.47 ms/email, CNN
  1.65 ms/email CPU / 1.33 ms/email GPU."
- Corrected: "…For reference, the refit baselines in the robustness kernel (CPU,
  median of 200): TF-IDF+LR 1.09 ms/email, TF-IDF+SVC 8.47 ms/email. CNN latency
  WITHDRAWN (same reason as §8): the kernel's 'CPU' 1.65 ms was timed on CUDA and
  the 1.33 ms GPU figure is unverified."
- §11.5 line 182 (no numbers to correct): add the note "The
  `results/robustness_rerun/baseline_results.json` CNN latency entries are invalid
  (CPU timing ran on CUDA); that file is not a verification source for CNN latency."

### 6.6 `README.md` — no change

The README latency paragraph (line 36) states no CNN numbers. No correction needed.

## 7. What was NOT done / limits

- No corrected CNN latency values are invented; re-measurement would require a GPU
  run of the fixed code, which was not run (and is outside this audit's scope).
- Git history was not consulted, per the task boundary. The executed code version was
  instead established from the preserved kernel repo snapshot and its log, which
  agree with the repo JSON on values, epoch history, and invocation.
- The current HEAD code already contains the device-switch fix (with assertions and
  `torch.cuda.synchronize`) — but the fix postdates the 19 Nov 2026 run and the JSON
  was never regenerated, so the fix does not rehabilitate the published numbers.
