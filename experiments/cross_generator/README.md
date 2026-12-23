# Cross-Generator Feasibility Pilot — README

Prepared 23 December 2026. **Pilot complete 23 December 2026**
(attempt 7: 36/36 emails, 0 failures, 906.7 s, GPU T4 x2).
Decision: **CONDITIONALLY READY** — see
`cross_generator_feasibility_report.md`. Full 1,200 generation
estimated at ~6.1 GPU-hours from measured 10.4 tokens/s (earlier
0.5-1.0 h estimate withdrawn); it requires Aleeza's explicit quota
approval and must not start before that. Conditions: live licence
verification, checkpoint inference correspondence, independent label
review.

## Files

- `qwen_feasibility_kaggle.ipynb` — pilot notebook (36 emails).
- `cross_generator_feasibility_report.md` — feasibility report and
  CONDITIONALLY READY decision (23 Dec 2026).
- `qwen_pilot_quality_review.csv` — single-reviewer review of all
  36 pilot emails.
- `results/cross_generator_feasibility/` — pilot artifacts
  (generation jsonl, runtime, checkpoint availability, environment
  manifest, summary JSON).
- `SHA256SUMS.txt` — hashes for deliverables and pilot files.
- `qwen_model_provenance.md` — independence/licence desk research,
  with TO VERIFY LIVE items.
- `cross_generator_generation_protocol.md` — full protocol summary.
- `build_notebook.py` — script that generated the notebook (kept for
  reproducibility; not needed on Kaggle).

## How to run on Kaggle (only after Aleeza approves the stage)

1. Check GPU quota live first and report it; pilot cost is unknown
   until measured (loading a ~10 GB model plus 36 short generations;
   do not assume the earlier 0.5–1.0 GPU-hour estimate).
2. Create a **new** notebook and import
   `qwen_feasibility_kaggle.ipynb`. Never re-run or copy-edit the old
   `transformer_augmentation_kaggle` notebook.
3. Settings: Accelerator GPU T4 (T4 x2 also works; model loads on
   GPU 0 only), Internet ON (~28 GB fp16 weight download).
4. Add Input: attach the previous notebook's output
   (`transformer_augmentation_kaggle`) so the checkpoint availability
   check can find `augmentation_transformers/` with the eight run
   folders. If it cannot be attached, the notebook records
   NOT_ATTACHED instead of failing.
5. Save & Run All (Commit). Do not run the full 1,200-example
   generation; this notebook only generates the 36-email pilot.
6. Download outputs from `/kaggle/working/cross_generator_feasibility/`:
   `qwen_pilot_generation.jsonl`, `qwen_runtime_measurements.csv`,
   `qwen_environment_manifest.txt`, `qwen_checkpoint_availability.csv`,
   `qwen_feasibility_summary.json`.
7. Then: pilot quality review, runtime/quota estimate from measured
   tokens/sec, feasibility decision (READY / CONDITIONALLY READY /
   NOT FEASIBLE), and discussion with ChatGPT before any full run.

## Expected outcomes and risks

- Model load may fail on a 16 GB T4 (14B at NF4 4-bit is ~7-8 GB
  plus overhead). The notebook captures the exact error and stops;
  quantization/model must not be switched silently beyond the
  documented deviation below.
- Four Kaggle attempts (23 Dec 2026) failed before generation:
  (1) missing `gptqmodel` AWQ backend; (2) `transformers`/`gptqmodel`
  version incompatibility (`_normalize_chat_messages`, 284.9 s);
  (3) exact pins failed building the `gptqmodel` wheel (import check
  stopped run at 58.8 s, quota 27h56m); (4) vLLM import failed
  (`libcudart.so.12` missing) after a 333 s install replaced
  torch/CUDA libraries (quota ~27h50m). Import checks stopped
  attempts 3-4 before the model download.
- **Stack changed to `transformers` + `bitsandbytes` NF4 4-bit**,
  avoiding the AWQ backend entirely. Install cell installs only
  `bitsandbytes` if missing; never pip-installs
  `transformers`/`torch`/`vllm` (that broke attempt 4); preinstalled
  versions recorded. **Deviation:** model is base
  `Qwen/Qwen2.5-14B-Instruct` (same family/weights lineage as the
  AWQ variant), quantized on load via `BitsAndBytesConfig` NF4,
  double-quant, fp16 compute, `device_map="cuda:0"`,
  `attn_implementation="eager"`. Independence unaffected. Costs:
  ~28 GB download (timed separately, disk checked) and slower
  `transformers` generation; both measured. Uncertainty:
  bitsandbytes availability/kernel support on Kaggle's image and
  T4 fit are unverified until the run.
- Pilot quality (coherence, label correctness, template repetition)
  is judged after the run; pilot emails are never an evaluation set.
- Checkpoint inference correspondence is not checked in this pilot
  (hashes/availability only; optional loadability cell default OFF).
