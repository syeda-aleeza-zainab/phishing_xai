# Phase 1 Changelog — Consistency Audit (10 December 2026)

**Repo:** `/home/hatch/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`.
**Scope:** research-integrity, results-reconciliation and documentation-consistency audit (brief "PHASE 1: RESEARCH INTEGRITY, RESULTS RECONCILIATION & DOCUMENTATION CONSISTENCY"). Phase 1 only; Phase 2 NOT started.

## Rules observed

No commit, push, merge, reset, rebase, or history rewrite. No model training, GPU jobs, hyperparameter tuning, Kaggle use, or Phase 2 experiments. No model architecture, weight, prediction, label, dataset, or experimental-metric file modified. Nothing deleted. Every file edited was backed up first to `results/reproducibility_phase1/backup_consistency_20261210/`. The IEEE paper was not edited.

## Files created

| File | What it is |
|---|---|
| `PHASE1_CONSISTENCY_AUDIT.md` | Main audit report: git state, file inventory, per-issue verdicts (C1–C7), registry summary, limitations. |
| `PHASE1_DISCREPANCY_REGISTER.md` | 18 discrepancies (D-01–D-18) with severity, original state, evidence, resolution, files changed, verification, remaining uncertainty. |
| `PHASE1_CHANGELOG.md` | This file. |
| `PHASE1_VALIDATION_REPORT.md` | QA report: fixes completed / discovered but not fixed / cannot be verified / tests executed / not executed / results preserved. |
| `results/canonical_results.json` | Canonical results registry v1: 482 records (474 VERIFIED, 6 UNVERIFIED, 1 HISTORICAL, 1 PARTIALLY VERIFIED). |
| `results/reproducibility_phase1/build_canonical_results.py` | Re-runnable builder for the registry (reads artifacts only; never trains or modifies artifacts). |
| `results/reproducibility_phase1/backup_consistency_20261210/` | Backups of all 12 files edited in this audit (RESULTS.md, README.md, CORRECTION_LOG.md, 4 Phase 1 docs, 2 EXPERIMENT_INVENTORY.md copies, IMPLEMENTATION_CHANGELOG.md, checkpoint_manifest.json, SHA256SUMS). |

## Files changed (surgical edits only)

| File | Change |
|---|---|
| `results/RESULTS.md` | §11.2 ECE "NOT RUN YET" replaced with verified values (RoBERTa 0.0108, BiLSTM 0.0201, CNN 0.0189) + provenance gap note; §11.6 item 5 seed fix (DistilBERT 3 seeds, not 1); §3 summary.json citation annotated (file deleted locally 2026-12-03); §11.7 duration 321.03 s → 239.49 s + current-tree test note. |
| `README.md` | "production-grade" removed from the opening line; stale verdict-generator note updated (generator fixed in closure); Test Suite duration 321.03 s → 239.49 s + current-tree test note. |
| `CORRECTION_LOG.md` | §11.10 item 1 (verdict-generator McNemar condition) marked DONE with dated resolution note; original text preserved. |
| `results/reproducibility_phase1/PHASE1_EXECUTIVE_SUMMARY.md` | Consistency addendum (2026-12-10) prepended; body preserved. |
| `results/reproducibility_phase1/REPRODUCIBILITY_AUDIT.md` | Consistency addendum (2026-12-10) prepended; body preserved. |
| `results/reproducibility_phase1/REPRODUCTION_GAPS.md` | Consistency addendum (2026-12-10) prepended; body preserved. |
| `results/reproducibility_phase1/EXPERIMENT_INVENTORY.md` | Consistency addendum (2026-12-10) inserted; body preserved. |
| `EXPERIMENT_INVENTORY.md` (top level) | Pointer note added: the Phase 1 inventory under `results/reproducibility_phase1/` is authoritative. |
| `results/reproducibility_phase1/IMPLEMENTATION_CHANGELOG.md` | Phase 1 consistency-audit entry appended. |
| `results/reproducibility_phase1/checkpoint_manifest.json` | BiLSTM seed 42 entry updated missing → verified (hash `dbdaf7aa…`, 25,553,742 B, 19 tensors, 6,236,034 params, match); `manifest_updates` array records the amendment. Manifest now 5 verified / 6 missing. |
| `results/reproducibility_phase1/SHA256SUMS` | BiLSTM line appended (`sha256sum -c` now 5/5 OK). |

## Verification performed in this audit

- ECE verification script re-run 2026-12-10 (CPU-only, exit 0; values reproduce exactly).
- All 5 checkpoints re-hashed before and after edits (identical; unchanged by the audit).
- BiLSTM checkpoint loaded read-only (`weights_only=True`): 19 tensors, 6,236,034 params (match).
- Targeted test subsets run twice 2026-12-10 (88 passed, 0 failed; 38.59 s and 90.61 s; CPU-only).
- All JSON created/touched validated (`json.tool`); builder script compiles.
- Post-edit searches run for the known outdated claims (see `PHASE1_VALIDATION_REPORT.md`).

## Deliberately NOT changed

- IEEE paper (frozen; errors queued for the paper-correction batch — owner decision).
- Stored result artifacts with known defects (RoBERTa duplicate 3-seed aggregate in `baseline_results.json` / `system_complexity_report.json`; DistilBERT 9.55 ms withdrawn latency in `distilbert/summary.json`; `robustness_rerun/baseline_results.json` contradiction; `rerun_mm/verdicts.json` old verdict) — documented, not modified.
- Historical log/doc bodies (corrected by dated addenda/notes, not rewriting).
- No top-level duplicate copies of the Phase 1 docs created.
- Full test suite not re-run (~20 min; targeted subsets only).
