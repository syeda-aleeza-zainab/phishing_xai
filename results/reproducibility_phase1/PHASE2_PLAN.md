# Phase 2 Plan — Modern OOD Generalisation and Robustness

**Project:** Phishing Email Detection with XAI. **Repo:** `/home/hatch/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`. **Date:** 3 December 2026.

Phase 1 established the state of the evidence: the in-distribution arithmetic is sound (903/910 metric records reproduce exactly from stored predictions), but the study's generalisation claims rest on weak ground — every model collapses on recall on the modern OOD sets (best F1 0.3112), the replication headline is prose-only, RoBERTa ran once, and the BiLSTM checkpoint is lost. Phase 2 is the work that would turn this from a verified in-distribution result into a defensible claim about modern phishing. Nothing here is approved yet: every GPU item needs a Kaggle quota check and the owner's explicit go-ahead first, and no item runs on this CPU-only machine.

## Priority 1 — Recover the checkpoints and pin the environment (prerequisite for everything else)

Without checkpoints, Phase 2 cannot re-score anything; without a pinned environment, nothing it runs is exactly reproducible.

1. Download the two private Kaggle checkpoint datasets (RoBERTa v1, DistilBERT v2). Verify contents against the recorded parameter counts (124,647,170 / 66,955,010), record sha256 for every file, and place them at the paths the loaders expect (`results/best_model.pt`, `results/distilbert/seed_{42,1,7}/best_distilbert.pt`).
2. Decide the BiLSTM checkpoint: retrain from the tuned config (emb 200, hidden 64, 2 layers, dropout 0.5, lr 0.002, max_len 128, batch 16, patience 3) on a GPU and save the artefact, or formally record it as unrecoverable and drop BiLSTM re-scoring from the study's claims. Retraining is a new run, not a reproduction — label it as such.
3. Copy the RoBERTa tuning outputs from the out-of-repo staging copy into the repo (`results/tuning/best_params.json`, `results/tuning/results.json`) so batch 8 is sourced in-repo.
4. Record a `pip freeze` lockfile and the kernel identity for the GPU environment before any run; retire the transformers 4.57.0 reference in `README_SUBMISSION.md` or reconcile it.
5. Fix the deferred Phase 1 items that block clean re-runs: make `run_ablation.py` / `run_faithfulness.py` / `run_explain.py` fail fast on a missing checkpoint (owner decision — currently they warn but still run on untrained base weights); fix the verdict-generator BiLSTM clause (`run_system_complexity_report.py:1241–1244`) to the bootstrap CI and regenerate or remove the stale `text_only_verdict`; retire or fix `run_complexity_report.py` (old McNemar rule).

## Priority 2 — RoBERTa seeds 1 and 7 (the missing half of the headline comparison)

The single most consequential gap for the paper's central claim: every paired interval in the study is seed-42-only, and the stored RoBERTa "3-seed aggregate" is one run copied three times. Stage B §6 verdict: feasible, ~30–60 minutes per seed, 1–2 GPU-hours for both on a Tesla T4 (estimate, not measured; no RoBERTa training time is recorded anywhere).

1. Quota check + owner go-ahead first. No run without both.
2. Use the staged tuning file (batch 8 / lr 1e-5 / epochs 3, best val F1 0.9807) via `scripts/run_train.py --best_params_path <file> --seed {1,7}`.
3. Fix the two protocol decisions before launching and record them: (a) final training max_length — tuning used 256, `run_train.py` defaults to 512; replicate the final 512 to match seed 42 and record the choice; (b) whether seeds 1/7 vary the augmentation sample too or only the training seed, so the seed-to-seed comparison measures what it claims.
4. Record `train_seconds` and peak memory for both seeds (RoBERTa training time is currently unknown and unrecoverable otherwise).
5. On completion: replace the triplicated aggregate in `baseline_results.json` with the real three-seed values; compute paired bootstrap CIs on the 3-seed-mean precision differences (the comparison the paper currently cannot make); re-run the verdict generator and regenerate the system report.

## Priority 3 — A real modern OOD corpus (the study's central weakness)

The current OOD finding — all five models collapse on recall on PhishNChips (RoBERTa R 0.0280, DistilBERT R 0.0140, best F1 0.3112 for TF-IDF+LR) — is the paper's most important result, and it rests on a synthetic primary set (PhishNChips v5.2, synthetic stimuli around real verified URLs, not real inbox mail) plus 2007–08 human corpora and a 205-row PhishFuzzer slice. Phase 1 confirmed the numbers; Phase 2 must test whether the finding survives contact with real modern mail.

1. Find or build a real 2023+ phishing + legit email-body corpus. The 2026-11-19/20 search (14 candidates, 13 inspected) found no verified real-world corpus — this is a genuine research task, not a re-run. Options to evaluate: recent public phishing corpora with full bodies, LLM-generated phishing collections with documented provenance, and a legit-mail source matched for era and register. Record the search protocol this time (the paper's §III survey has no documented search protocol — a gap in itself).
2. Re-run all five models on the new set(s) with the same protocol (threshold 0.5; fitted-threshold and threshold-transfer analyses as in E37). Save prediction CSVs for every model × set, as the current OOD work does.
3. Test the calibration story Phase 1 completed: all five models are well calibrated in-distribution (ECE 0.006–0.032) and badly miscalibrated OOD (0.30–0.49). Check whether the same shift-induced pattern holds on real modern mail, and whether target-domain recalibration transfers at a usable operating point (the current transfer recovers recall to 0.81–0.85 only at FPR 0.35–0.70 — not usable).
4. Resolve the leakage question for the new sets with the same audit (exact + near-dup + MinHash + URL overlap) used for the current six sets, and close the still-unverified 288/3,727 (7.7%) paper-protocol leakage figure — either compute it from a located protocol or withdraw it.

## Priority 4 — Robustness: adversarial, homoglyph, and image-hidden phishing, plus the two no-op anomalies

Current robustness covers three perturbations (truncated / urls_removed / typo_synonym) at threshold 0.5 with no retraining. It is a start, not a robustness claim.

1. Re-check the two no-op anomalies before anything else: BiLSTM `truncated` F1/accuracy exactly equal to clean, and DistilBERT `urls_removed` F1/accuracy exactly equal to clean, on n=3,495. Re-run both perturbations with predictions saved; if they reproduce, explain them (e.g. the perturbation genuinely changes nothing for those models on this set); if they do not, correct the stored values.
2. Add the perturbations the paper's gaps section names and Phase 1 could not test: homoglyph / Unicode-confusable substitution, adversarial paraphrase, and image-hidden text (the multimodal extension's territory — text rendered as pixels with no extractable body). Save predictions per perturbation so the results are recomputable, which the current loaded-checkpoint robustness runs are not (F1 only).
3. Run the same perturbations on the new modern OOD set(s) from Priority 3, not only on the in-distribution test set.
4. Extend the protocol: report per-perturbation F1 drops with the same paired statistics used for OOD (McNemar on errors, bootstrap CIs on the metric differences), and record whether the ranking of models by robustness changes under attack — the current headline (DistilBERT loses least, worst F1 drop 0.51 pts) is a clean-set observation.

## Priority 5 — XAI faithfulness redo with checkpoints present and per-email records

The faithfulness results are the least trustworthy part of the study: RoBERTa/BiLSTM summaries exist without per-email records, were produced by scripts that silently fell back to untrained base weights, and cannot be proven to have used fine-tuned models.

1. With checkpoints restored (Priority 1), re-run the faithfulness benchmark (LIME / TI / LITA / random, k=1,3,5) and the LITA alpha ablation for RoBERTa, BiLSTM, and DistilBERT on the same sampled email ids, and save per-email records for all models (`faithfulness_records.jsonl`, `ablation_records.jsonl`, `global_explanations.json`) — DistilBERT is currently the only model with them.
2. Fix the set-size and parameterisation mismatch first: faithfulness used n=97 with 300 LIME samples, ablation n=49 with 200 LIME samples, and the sets are nested by construction but only DistilBERT's nesting is file-verifiable. Decide one sampling scheme, record the email ids, and make the ablation a strict subset of the faithfulness set with the same parameters so the two are directly comparable.
3. Resolve the max_length confusion (I8): the faithfulness run has three different max_lengths on record (128 in stored metadata and the script default, 256 in the notebook, 512 in the paper's truncation claim). Run with one stated value and record it in the output metadata, with the checkpoint hash alongside.
4. Re-test the headline XAI claims on the re-run numbers: "α=0.5 best balance on all three models" (already false — RoBERTa comp peaks at α=0.75, 0.1424), the LITA-vs-LIME/TI ordering per model, and the RoBERTa-vs-BiLSTM top-5 agreement (Jaccard 0.1004, Spearman −0.4974 on n=10).
5. Re-run the 10-email local explanations with the checkpoint recorded in the output, and re-run the multimodal faithfulness (E26) with its JSON saved — the current numbers exist only in prose.

## Priority 6 — Latency and complexity: close the measurement gaps

1. Re-measure CNN latency with the fixed code and a retrained checkpoint (Priority 1): no valid CNN latency exists (CPU 1.65 ms withdrawn, GPU 1.33 ms unverified).
2. Extend `measure_latency` to P90/P95 and batch sizes 1/8/32 before the run; time LIME-only and Transformers-Interpret-only separately; time one end-to-end call (preprocessing + classification + explanation) per email. Record `nvidia-smi` output and the host CPU model in every JSON.
3. Run the FLOP comparison properly if the owner wants it: one profiler, same machine, same fixed input distribution (fixed max_length, fixed batch size), counting convention stated, reported as a compute figure only — never as a quality ranking, and never mixed with explanation cost (Stage D §7).
4. Resolve the remaining competing values by re-measurement where they matter (RoBERTa GPU 15.50 vs 17.83 ms; BiLSTM CPU 19.90 vs 18.18 ms) or by labelling the non-canonical value as a second-session measurement in the source files.

## Priority 7 — Paper correction round (after Priorities 1–6 produce evidence)

Do not correct the paper from Phase 1 alone beyond the items already verified. Batch the corrections once the re-runs land:

1. The verified corrections: RoBERTa/BiLSTM in-distribution ECE (0.0108 / 0.0201) replacing the "NOT RUN YET" entry; the 321.03 s attribution in README/RESULTS (owner approval needed); the "28 tests" figure (already only in briefs, not in repo files); the verdict-generator BiLSTM clause (quote the generator verbatim or mark the quotation as edited).
2. The documented paper errors I2, I3, I6, I7, I13–I15, I17–I22 (see `REPRODUCTION_GAPS.md` §4) — each with its evidence, corrected only where a re-run or a source file settles the value (notably I17, which needs the robustness re-run).
3. The RoBERTa 3-seed aggregate: replace with real three-seed values after Priority 2, and add the paired 3-seed-mean CIs.
4. Remove or label the stale artifacts (`results/summary.json`, the contradictory robustness baseline JSON, `distilbert/summary.json` CPU 9.55 ms, `rerun_mm/verdicts.json`, the stale `text_only_verdict`) so no future reader cites them.

## Sequencing and gating

Order matters: Priority 1 first (nothing else can be re-scored without it); Priorities 2 and 5 need the checkpoints from Priority 1 and a GPU; Priority 3 (corpus search) can start in parallel with Priority 1 because it needs no GPU; Priority 4 needs the checkpoints for the loaded-model runs; Priority 6 needs the retrained CNN/BiLSTM; Priority 7 is last. Every GPU item needs, in order: quota check, owner go-ahead for that stage, lockfile recorded, then the run. A long brief is not consent to spend quota or to commit or push; pre-commit checks are shown to the owner first, with her explicit go-ahead for each specific commit, and no history rewrite. Report status only from a fresh live check with a timestamp.
