# Phase 1 Discrepancy Register

**Repo:** `/home/hatch/workspace/phishing_xai_impl`, HEAD `6a23709`. **Date:** 10 December 2026.
**Rule:** every entry records the original state, the evidence inspected, the resolution, the files changed, the verification result, and the remaining uncertainty. Nothing here was silently "fixed" by rewriting history; historical documents were preserved and corrected by dated addenda or dated notes unless stated otherwise.

---

## D-01 — summary.json stale and deleted; generator would recreate it

- **Description:** `results/summary.json` was a stale skeleton dated 2026-10-20 reporting training/tuning/faithfulness as NOT RUN YET, long after those stages had run.
- **Severity:** Medium.
- **Original state:** File deleted locally 2026-12-03 during closure (approved deletion); still tracked in HEAD; backup copy at `results/reproducibility_phase1/backup_closure_20261203/results/summary.json`.
- **Evidence inspected:** `git status` (`D results/summary.json`); `git show HEAD:results/summary.json` (`report_generated_at: 2026-10-20 16:08:44`); `results/RESULTS.md:5` deletion pointer; `src/phishing_xai/report.py:446-452` (unconditionally writes `summary.json`); `scripts/make_report.py:1`; `README_SUBMISSION.md:75-77`; `docs/PROJECT_LOG.md:59,130,235-236`; `tests/test_report.py:1,66`.
- **Resolution:** No regeneration (it could not be honestly regenerated — no in-repo RoBERTa tuning or global-words artifact exists; the generator would mark tuning and global-words NOT RUN YET and overwrite the hand-maintained `RESULTS.md`). `RESULTS.md` remains the living summary. Registry record `CLAIM-SUMMARY-JSON` is HISTORICAL.
- **Files changed:** None for this issue (the deletion predates this audit; `RESULTS.md:5` pointer already existed).
- **Verification result:** Confirmed deleted in working tree, tracked in HEAD, backup exists. Generator hazard documented in `PHASE1_CONSISTENCY_AUDIT.md` §4 Issue 1.
- **Remaining uncertainty:** None on the deletion itself. The generator remains a footgun: anyone running `scripts/make_report.py` will recreate the stale file and overwrite `RESULTS.md`. A guard (refusing to overwrite, or removing the summary.json write) needs an owner decision.

## D-02 — ECE "NOT RUN YET" claim false (paper + RESULTS.md)

- **Description:** The paper (§VII) and `results/RESULTS.md` §11.2 claimed RoBERTa/BiLSTM in-distribution ECE was NOT RUN YET because "no saved per-email in-distribution test probabilities exist".
- **Severity:** High (a false "not done" claim about a headline calibration result).
- **Original state:** Paper `build_report.py:489` and `RESULTS.md:151` both stated NOT RUN YET.
- **Evidence inspected:** `results/baselines/baseline_results.json` (`y_prob` per seed, n=3,495, distinct from `y_pred`); `results/reproducibility_phase1/ece_verification.py` (117 lines, CPU-only, stdout only); re-run 2026-12-10 (exit 0) reproducing RoBERTa 0.0108, BiLSTM seed 42 0.0201, CNN 0.0189 exactly after method validation (LR 0.0316, SVC 0.0060, DistilBERT 0.0151); DistilBERT `.npy` cross-check (exact match); `REPRODUCIBILITY_AUDIT.md:95-118`, `PHASE1_EXECUTIVE_SUMMARY.md:19`.
- **Resolution:** `RESULTS.md` §11.2 corrected with the verified values, method, binning convention, and provenance gap (see D-03). Paper NOT edited (frozen in this phase).
- **Files changed:** `results/RESULTS.md`; `results/canonical_results.json` (8 ECE records).
- **Verification result:** ECE VERIFIED (binary ECE-10). Max-confidence ECE-10 differs (RoBERTa 0.0088); the binary convention must always be stated.
- **Remaining uncertainty:** None on the numbers. Paper correction queued for the paper-correction batch (owner decision).

## D-03 — RoBERTa ECE provenance gap (no checkpoint link in the probabilities file)

- **Description:** `baseline_results.json` records no checkpoint path, run/kernel ID, or timestamp for the RoBERTa probabilities; the three "seeds" are byte-identical copies of seed 42.
- **Severity:** Medium.
- **Original state:** Pre-existing; noted in Phase 1 but not closed.
- **Evidence inspected:** `results/baselines/baseline_results.json` (`roberta_eval` per-seed entries; only top-level `roberta.checkpoint_exists: true`); `ece_verification.py` output (`y_pred`/`y_prob` identical 42 vs 1 and 42 vs 7); manifest Stage C subset tests (200/200, 500/500 vs `results/best_model.pt`); matching n_params 124,647,170 / size 475.57 MB / best epoch 3 / val F1 0.9834.
- **Resolution:** Documented. ECE values are verified as arithmetic on stored probabilities, not as a fresh re-scoring from the checkpoint. Registry records carry the gap in `limitations`.
- **Files changed:** `results/RESULTS.md` (§11.2 provenance note); `results/canonical_results.json`.
- **Verification result:** Gap confirmed and bounded; it does not change the ECE numbers.
- **Remaining uncertainty:** Closable only by a fresh re-scoring from `results/best_model.pt` (GPU) or by recovering the kernel/run link from Kaggle records. Owner decision.

## D-04 — Phase 1 summaries claim "zero checkpoints / none recovered" (outdated)

- **Description:** `PHASE1_EXECUTIVE_SUMMARY.md` (L3, L9, L33, L45, L49, L55) and `REPRODUCIBILITY_AUDIT.md` (L5, L24, L47, L152-154, L168) state no `.pt` checkpoint exists in the repo, no hash is recorded, and BiLSTM is unrecoverable.
- **Severity:** Medium (the repo's own audit docs contradict the current checkout).
- **Original state:** True when written (3 Dec 2026, before the closure recovery was written up) but false now.
- **Evidence inspected:** `sha256sum -c results/reproducibility_phase1/SHA256SUMS` (5/5 OK, 2026-12-10); re-hashed all 5 checkpoints (match manifest); `results/bilstm/best_bilstm.pt` present (25,553,742 B, verified 2026-12-04); `BILSTM_COPIES_VERIFICATION.md`.
- **Resolution:** Bodies preserved as historical records; dated consistency addenda (2026-12-10) added to both documents listing the superseded lines and the current state. No body text rewritten.
- **Files changed:** `results/reproducibility_phase1/PHASE1_EXECUTIVE_SUMMARY.md`, `REPRODUCIBILITY_AUDIT.md` (addenda only).
- **Verification result:** Addenda verified present; superseded lines identified by line number.
- **Remaining uncertainty:** None. BiLSTM seeds 1/7 checkpoints remain missing (recorded in the manifest).

## D-05 — Checkpoint manifest BiLSTM entry stale (missing)

- **Description:** `checkpoint_manifest.json` listed BiLSTM `results/bilstm/best_bilstm.pt` as missing ("treat as unrecoverable") and `SHA256SUMS` had no BiLSTM line, although the checkpoint was verified 2026-12-04.
- **Severity:** Medium.
- **Original state:** Manifest generated 2026-12-02, before the 4 Dec recovery; entry stale, not wrong at the time.
- **Evidence inspected:** `BILSTM_COPIES_VERIFICATION.md` (17 byte-identical copies, predictions reproduced 3,495/3,495, F1 0.9658); file present at `results/bilstm/best_bilstm.pt`; hash re-measured 2026-12-10 (`dbdaf7aa…`); direct `weights_only=True` load: format `phishing_xai.baseline.v1`, 19 tensors, 6,236,034 params (match with recorded).
- **Resolution:** Manifest entry updated to verified (seed 42, size, hash, tensor/param counts, verifier, notes); `manifest_updates` array records the amendment; SHA256SUMS gained the BiLSTM line. Manifest now 5 verified / 6 missing.
- **Files changed:** `results/reproducibility_phase1/checkpoint_manifest.json`, `SHA256SUMS` (backups in `backup_consistency_20261210/`).
- **Verification result:** `diff` vs backup shows only the BiLSTM entry + `manifest_updates` changed; `sha256sum -c` 5/5 OK; both JSONs validate.
- **Remaining uncertainty:** None for seed 42. Seeds 1/7 remain missing.

## D-06 — Closure test claim 376 passed / 2 skipped has no saved log

- **Description:** Prior records claim the Phase 1 closure test suite was GREEN at 376 passed / 2 skipped in both the main and fresh lockfile venvs. No log or document in the repo records 376.
- **Severity:** Medium (a headline QA claim without evidence).
- **Original state:** Claim exists only in the task brief / prior-session record; repo-wide search for `376` in `.md`/`.log`/`.txt` returns zero test-count hits.
- **Evidence inspected:** `results/reproducibility_phase1/phase1_pytest.log` (351/2/353, 241.16 s); `results/finalization_pytest.log` (334/7/2/343, 239.49 s); `results/reproducibility_baseline_pytest.log` (326/7/0/333, 288.21 s); `TEST_SUITE_AUDIT.md` §5.6; per-file `--collect-only` counts (378 collected today); +25 test delta evidenced file-by-file (fallback-warning 8→19, new `test_require_checkpoint.py` 9, baselines 39→40, scorer-adapter 20→22, system-complexity 18→20); targeted re-run 2026-12-10 (88 passed, 0 failed).
- **Resolution:** Recorded as consistent-with-inventory, NOT log-verified, in the registry (`TEST-2026-12-03-CLOSURE`, UNVERIFIED), in `RESULTS.md` §11.7, in `README.md`, and in the Phase 1 addenda. The 351 and 334 figures remain the log-verified counts.
- **Files changed:** `results/RESULTS.md`, `README.md`, addenda, `results/canonical_results.json`.
- **Verification result:** Inventory arithmetic (378 collected) exactly supports 376+2; the pass count itself remains unverified.
- **Remaining uncertainty:** Needs a fresh full-suite run (~20 min, deliberately not run here) to log-verify. Owner may approve it or accept the inventory-consistent status.

## D-07 — Test duration 321.03 s misattributed to the finalization log

- **Description:** `README.md:16` and `results/RESULTS.md` §11.7 attached 321.03 s to the finalization-log run (334/7/2/343). The cited log says 239.49 s.
- **Severity:** Low (attribution error, not fabrication).
- **Original state:** 321.03 s is real but unlogged: Worker E's own validation re-run of the same suite with identical counts, recorded only in `CORRECTION_LOG.md:366`.
- **Evidence inspected:** `results/finalization_pytest.log` tail (239.49 s); `REPRODUCIBILITY_AUDIT.md` §4.1(c); `CORRECTION_LOG.md:366`; paper §IV-I correctly uses 239.49 s.
- **Resolution:** Both files now cite 239.49 s for the logged run and explain 321.03 s as the separate unlogged re-run.
- **Files changed:** `results/RESULTS.md`, `README.md`.
- **Verification result:** Post-edit search confirms no live claim of 321.03 s as the finalization-log duration; remaining mentions are correct historical attributions.
- **Remaining uncertainty:** None. Duration differences (239.49 vs 321.03 vs 506.15 s) are machine contention on shared CPUs, not suite changes.

## D-08 — Leakage 288/3,727 (7.7%) UNVERIFIED (retained)

- **Description:** The claim that 288 of 3,727 paper-protocol test emails duplicate training emails has no supporting artifact.
- **Severity:** High (must never be used as a confirmed finding).
- **Original state:** Labelled UNVERIFIED in all repo docs; paper presents it in several places.
- **Evidence inspected:** Repo-wide grep for `288`/`3,727`/`3727`/`7.7%`/`leakage` (136 numeric lines, 310 `leakage` lines in `.md`): all 288 mentions are qualified UNVERIFIED or are non-counts (durations, row indices, phone digits in email bodies); `LEAKAGE_RECONCILIATION.md` §1.1; no script/JSON/log computes a 288 overlap count.
- **Resolution:** Retained UNVERIFIED; registry record `CLAIM-LEAKAGE-288` is UNVERIFIED with the reason; no replacement percentage invented. First-200-char hash grouping vs campaign/sender/source leakage distinguished in the audit doc.
- **Files changed:** None for this issue.
- **Verification result:** Confirmed no supporting artifact exists.
- **Remaining uncertainty:** The figure can only be closed by computing it (needs the paper-protocol split, which is not in the repo) or withdrawing it. Owner decision (Phase 2 item).

## D-09 — Stored RoBERTa "3-seed aggregate" is invalid (duplicated seed 42)

- **Description:** `results/baselines/baseline_results.json` lists RoBERTa `per_seed` as 3 entries [42, 1, 7] with byte-identical `y_pred`/`y_prob`, and its aggregate reports precision mean 0.9690, std 0.0, n=3. `results/system_complexity_report.json` does the same.
- **Severity:** High (a duplicated run presented as independent seeds).
- **Original state:** Pre-existing; identified in Phase 1 (2 `invalid_aggregate` records in the 910-record recomputation).
- **Evidence inspected:** `ece_verification.py` re-run output (`y_pred`/`y_prob` identical 42 vs 1 and 42 vs 7); `REPRODUCIBILITY_AUDIT.md:122`; `EXPERIMENT_INVENTORY.md:163` (I11); `METRIC_RECOMPUTATION.md:24`.
- **Resolution:** Documented, not modified (historical artifacts). The canonical registry records seed 42 only as VERIFIED and the aggregate as HISTORICAL/UNVERIFIED with the invalidity stated. The paper correctly treats RoBERTa as single-seed everywhere.
- **Files changed:** `results/canonical_results.json` (records `TEXT-ROBERTA-AGG`, `TEXT-ROBERTA-EVAL-S42-*`).
- **Verification result:** Byte-identity re-confirmed 2026-12-10.
- **Remaining uncertainty:** None on the invalidity. Whether to repair the stored JSONs (regenerate with only seed 42) needs an owner decision; the files are historical artifacts.

## D-10 — RESULTS.md §11.6 said "DistilBERT 1 seed" (wrong)

- **Description:** `results/RESULTS.md:193` listed "DistilBERT 1 seed" among single-seed models. DistilBERT ran 3 seeds on text.
- **Severity:** Medium.
- **Original state:** Stale line contradicting `RESULTS.md:49`, `results/distilbert/summary.json` (n=3), and per-seed `metrics.json` files.
- **Evidence inspected:** `results/distilbert/summary.json` aggregate (n=3, P mean 0.98897, std 0.00221); per-seed `metrics.json` (42/1/7, distinct `test_prob.npy`).
- **Resolution:** Line corrected to "DistilBERT, BiLSTM and TF-IDF 3 seeds on text" with a dated correction note.
- **Files changed:** `results/RESULTS.md`.
- **Verification result:** Post-edit search: no remaining "DistilBERT 1 seed" claim outside the correction note itself.
- **Remaining uncertainty:** None.

## D-11 — Deployment wording: "production-grade" in README opening line

- **Description:** `README.md:3` opened with "A production-grade, reproducible refactoring…" while the same file states no model is deployment-ready on modern phishing.
- **Severity:** Medium (overclaim in the repo's opening line).
- **Original state:** "production-grade" present; zero hits for production-ready / real-world validated / fully leakage-free / universally reliable.
- **Evidence inspected:** Repo-wide sweep (6 hits total): `README.md:3` (overclaim), `README.md:20` + `docs/MULTIMODAL_NOTE.md:100,127` (corrective "No model is deployment-ready"), `docs/PROJECT_LOG.md:141` + `scripts/run_train.py:160` ("Leakage-Free" heading/comment), `src/phishing_xai/data.py:220,223` and `src/phishing_xai/report.py:230` ("zero leakage" docstrings/headings, scoped to the hash definition).
- **Resolution:** "production-grade" removed from `README.md:3`. The "Leakage-Free"/"zero leakage" headings and comments were deliberately left as historical log entries / code comments (prior decision recorded in `LEAKAGE_RECONCILIATION.md:225-229`); their scope is the first-200-char-hash definition only.
- **Files changed:** `README.md`.
- **Verification result:** Post-edit search: "production-grade" appears only in the changelog's record of its removal and in the backup copy.
- **Remaining uncertainty:** None on the wording. The `report.py` "Zero Leakage" generator heading remains a live footgun alongside D-01.

## D-12 — Stored DistilBERT latency 9.55 ms is a withdrawn mislabel

- **Description:** `results/distilbert/summary.json` aggregate carries `latency_cpu_ms_median` mean 9.55 ms — a mislabelled GPU timing (model never left CUDA). True CPU is 118.62 ms.
- **Severity:** Medium.
- **Original state:** Pre-existing; recorded in `EXPERIMENT_INVENTORY.md:164` (I12) and `REPRODUCTION_GAPS.md:89,102`.
- **Evidence inspected:** `results/distilbert/seed_42/metrics.json` (`latency_ms_per_email`: cpu median 9.5624, gpu 9.5473 — both ~9.5 ms, i.e. the "CPU" figure is a GPU timing); `results/distilbert/latency/latency_explain_time.json` (DistilBERT CPU 118.615 ms, GPU 9.074 ms); `RESULTS.md:10,198`.
- **Resolution:** Documented in the registry (latency records cite the verified file and flag the 9.55 ms value) and in this register. The stored file was NOT modified (result artifact).
- **Files changed:** `results/canonical_results.json`.
- **Verification result:** 118.62 ms confirmed from the DistilBERT latency file; 9.55 ms confirmed present in the stored summary.
- **Remaining uncertainty:** None on the values. Whether to repair the stored summary needs an owner decision.

## D-13 — Second latency measurement run differs from the 2026-11-19 rerun (new finding)

- **Description:** `results/distilbert/latency/latency_explain_time.json` is a second latency measurement run with different values from the 2026-11-19 rerun in `results/rerun_latency/latency_explain_time.json` (RoBERTa GPU 17.83 vs 15.50 ms, CPU 234.58 vs 242.50 ms; RoBERTa LITA 34.04 vs 30.87 s; BiLSTM LITA-IG 1.66 vs 1.87 s).
- **Severity:** Low (two stored measurements of the same quantities; neither was declared canonical).
- **Original state:** Undocumented until this audit's registry build.
- **Evidence inspected:** Both latency JSONs read in full (all keys/median values).
- **Resolution:** Both runs recorded as separate registry records (`LAT-RERUN1119-*` and `LAT-DISTKERNEL-*`) with run notes; neither declared canonical. `RESULTS.md` and the paper cite the 2026-11-19 rerun values.
- **Files changed:** `results/canonical_results.json`.
- **Verification result:** Values verified from both artifacts.
- **Remaining uncertainty:** Which run (if either) should be canonical for future citations. Owner decision. The BiLSTM 1.87 s/email paper claim (D-16) is additionally affected by provenance (see D-16).

## D-14 — robustness_rerun/baseline_results.json internally contradictory

- **Description:** Top-level `"status": "ok", "untrained_fallback": true` alongside `roberta: {"status": "NOT RUN YET", "reason": "RoBERTa metrics file not found: results/metrics.json"}` although `results/metrics.json` exists; `fairness.hyperparameter_search` says "~8 random trials" vs 10 in `RESULTS.md:33`.
- **Severity:** Low.
- **Original state:** Pre-existing; recorded in `EXPERIMENT_INVENTORY.md:171` (I21) and `REPRODUCTION_GAPS.md:73`.
- **Evidence inspected:** File read in full; `results/metrics.json` exists.
- **Resolution:** Documented (registry builder warning + this entry). File not modified (result artifact).
- **Files changed:** None.
- **Verification result:** Contradiction confirmed.
- **Remaining uncertainty:** The file's `roberta` NOT RUN YET entry is stale (RoBERTa robustness exists in `robustness_loaded.json`); the "~8 trials" figure conflicts with the 10-iteration record. No correction applied to the artifact.

## D-15 — rerun_mm/verdicts.json carries the old McNemar verdict (superseded)

- **Description:** `results/rerun_mm/verdicts.json` holds the old McNemar/LR verdict text and the 223.7x latency multiple (superseded by 222.6x).
- **Severity:** Low.
- **Original state:** Pre-existing; listed un-citable in `EXPERIMENT_INVENTORY.md:186` and `REPRODUCTION_GAPS.md:99`.
- **Evidence inspected:** File contents; `results/system_complexity_report.json` live `verdict` field (fixed bootstrap text).
- **Resolution:** Documented; file not modified (historical artifact). The live verdict is the regenerated one.
- **Files changed:** None.
- **Verification result:** Confirmed superseded; live verdict verified as the fixed bootstrap text.
- **Remaining uncertainty:** None.

## D-16 — Paper errors still present (not fixed; paper frozen in this phase)

- **Description:** (a) DistilBERT "1.34 GPU hours in total (388.7 seconds per seed)" — wrong and internally inconsistent (388.7 x 3 = 1,166 s = 0.32 GPU-hours, from `results/distilbert/summary.json` train_seconds mean 388.67, per-seed 388.27/388.63/389.11). (b) Validation P 0.9879 / R 0.8661 for the best DistilBERT configuration — unsourced; `results/distilbert/tuning/results.json` is absent (pair recorded only in prose, `decision.md:580`, Kernel 1 tuning, val F1 0.9230). (c) BiLSTM LITA 1.87 s/email presented as a tuned-checkpoint measurement — unverified (stored entry has no checkpoint field; cannot be proven tuned vs silent refit; closure fix makes the script return NOT RUN YET when no baseline artefact exists). (d) Paper §VII ECE "NOT RUN YET" — false (see D-02).
- **Severity:** High (published-paper errors).
- **Original state:** Present in the 15-page IEEE report (`build_report.py:380`, `:363`, `:461`, `:489`).
- **Evidence inspected:** `build_report.py` lines (read-only); `results/distilbert/summary.json`; `decision.md:580`; `results/rerun_latency/latency_explain_time.json` (stored 1.8724 s/email, no checkpoint field); `results/distilbert/latency/latency_explain_time.json` (second run: 1.66 s/email).
- **Resolution:** Documented as UNVERIFIED registry records (`CLAIM-PAPER-GPU-HOURS`, `CLAIM-PAPER-VAL-PR`, `CLAIM-PAPER-BILSTM-LAT`); paper NOT edited in this phase.
- **Files changed:** `results/canonical_results.json` (records only).
- **Verification result:** Each error re-confirmed against its source artifact.
- **Remaining uncertainty:** Correction requires the paper-correction batch and owner approval (show new DOCX/PDF for review first). Owner decision.

## D-17 — Phase 1 docs live under results/reproducibility_phase1/, not top level

- **Description:** The brief's §B names assumed top-level locations for the Phase 1 docs; they exist only under `results/reproducibility_phase1/` (except `EXPERIMENT_INVENTORY.md`, which exists in both places — top level is the older Phase 0 version without I1–I23).
- **Severity:** Low (location confusion, not a scientific error).
- **Original state:** As found 2026-12-10.
- **Evidence inspected:** File listing with sizes/mtimes (see audit §3).
- **Resolution:** Locations documented in the audit; pointer note added to top-level `EXPERIMENT_INVENTORY.md`; no duplicate top-level copies created (a second source of truth would be worse).
- **Files changed:** `EXPERIMENT_INVENTORY.md` (pointer note only).
- **Verification result:** Inventory table verified.
- **Remaining uncertainty:** None.

## D-18 — CORRECTION_LOG.md:527 stale verdict-generator line (fixed in this audit)

- **Description:** `CORRECTION_LOG.md:527` (§11.10 item 1) said "Verdict generator still uses McNemar p as a precision condition" although the generator was fixed in the closure (D1–D7) and the report regenerated 2026-12-03 01:25 PKT.
- **Severity:** Low.
- **Original state:** Stale since the closure; flagged but not fixed then (outside the D4 file list).
- **Evidence inspected:** `CORRECTION_LOG.md:526-536`; `results/system_complexity_report.json` live `verdict` (bootstrap text); grep "McNemar p = " count 0 in the regenerated report files (per closure record).
- **Resolution:** Item marked DONE with a dated resolution note; original text preserved as the historical record. File backed up first.
- **Files changed:** `CORRECTION_LOG.md`.
- **Verification result:** Edit verified; original wording retained below the marker.
- **Remaining uncertainty:** None.
