# 01 — GPU Environment Audit (Phase 1 design)

**Project:** Phishing Email Detection with XAI (reimplementation of Uddin, Mahiuddin & Sarker 2026)
**Repo:** `~/workspace/phishing_xai_impl`, branch `feature/multimodal-baselines`, HEAD `6a23709`
**Status:** DRAFT — Phase 1 design only. Inspection and planning; no training, no GPU use, no data generation, no commits, no pushes, no edits to any existing file.
**Audited:** 10 December 2026, ~19:30 PKT, by live re-inspection of this machine (commands below were re-run for this audit; outputs are quoted verbatim where short).
**Author track:** Environment, compute, GPU training protocol.

> Naming note: this work is **Phase 1 design**. The repo contains legacy files under
> `results/reproducibility_phase1/phase2_configs/` whose directory name is a legacy label retained as-is;
> that name is legacy. Those files are referred to below only by path, as draft configs
> marked DO NOT EXECUTE. Nothing in this document authorises executing them.

## 1. Verdict in one paragraph

This machine is **CPU-only and cannot train or score the transformer models on a GPU**.
There is no NVIDIA GPU, no NVIDIA driver, no CUDA toolkit, and the installed PyTorch is a
CPU-only build (`torch==2.15.0+cpu`, `torch.cuda.is_available() == False`). All GPU work in
Phase 1 design must therefore run on a cloud GPU — Kaggle Notebooks (primary: the project
already runs there, free T4, published weekly quota) or Google Colab (fallback: free T4,
no published quota, GPU not guaranteed). The local machine remains the right place for
CPU-only work: editing, tests, TF-IDF refits, leakage audits, and verification of
downloaded artefacts. The local environment is otherwise healthy and reproducible: the
pinned CPU lockfile matches the installed virtual environment, the full test suite has a
log-verified green baseline, and 5 of 11 checkpoint manifest entries verify against
SHA-256. Kaggle quota for this account is **UNVERIFIED** — it can only be checked by the
owner (see §9).

## 2. What was actually inspected

Every fact in §3–§8 comes from commands run on this machine on 10 December 2026 during
this audit, or from files read in the repo at HEAD `6a23709`. Nothing was executed, trained,
downloaded, or modified. Read-only commands used:

| Check | Command (as run) |
|---|---|
| OS / kernel | `uname -a`, `lsb_release -a`, `cat /etc/os-release`, `uname -r` |
| Python | `python3 --version`, `python3 -c "import sys; ..."` |
| PyTorch / CUDA (system Python) | `python3 -c "import torch; ..."` — `ModuleNotFoundError: No module named 'torch'` |
| PyTorch / CUDA (repo venv) | `.venv/bin/python -c "import torch, transformers, sklearn; ..."` |
| GPU driver | `which nvidia-smi` (not found), `nvidia-smi` (command not found), `ls /dev/nvidia*` (none), `lsmod \| grep -i nvidia/cuda` (no output) |
| CUDA toolkit | `ls /usr/local/cuda*`, `ls /usr/lib/cuda*` (none), `which nvcc` (not found) |
| CPU | `nproc`, `lscpu` |
| RAM / swap | `free -h`, `free -m` |
| Disk | `df -h / /tmp ~`, `df -h ~/workspace/phishing_xai_impl`, `du -sh` per tree |
| Packages | `.venv/bin/python -m pip list`, `.venv/bin/python -m pip check`, `cat .venv/pyvenv.cfg` |
| Requirements | `cat requirements.txt`, `requirements-lock.txt`, `requirements-kaggle.txt`, `requirements-colab.txt`, `pyproject.toml` |
| Kaggle CLI / credentials | `which kaggle`, `kaggle --version`, `ls -ld ~/.kaggle` (presence only; file contents never read) |
| Env vars | presence test only (`[ -v VAR ]`); no value was printed, read, or logged |
| Checkpoints | `find . -name "*.pt"`, `ls -lh`, `cat results/reproducibility_phase1/checkpoint_manifest.json`, `cat results/reproducibility_phase1/SHA256SUMS` |
| Data | `du -sh data/*`, `find data -type f`, `results/splits.json` counts |
| Legacy configs | `results/reproducibility_phase1/phase2_configs/P2-01 … P2-08` (JSON, read only) |
| Cloud GPU options | Public web search only (`browser.search`, 10 Dec 2026) — see §8. No account was accessed, no quota was checked, no sign-in was attempted. |

## 3. Operating system, kernel, CPU, RAM, disk

| Item | Observed value (10 Dec 2026, this audit) |
|---|---|
| OS | Ubuntu 24.04.5 LTS (Noble Numbat), `PRETTY_NAME="Ubuntu 24.04.5 LTS"` |
| Kernel | `7.0.0-56-generic` (`#1 SMP PREEMPT_DYNAMIC Mon Dec 7 13:13:59 UTC 2026`, x86_64) |
| Host | `htch-runtime`, KVM virtual machine (`Hypervisor vendor: KVM`, `Virtualization type: full`) |
| CPU | AMD EPYC 9D25 126-Core Processor, 4 vCPUs visible (`nproc` = 4, 1 socket, 4 cores, 1 thread/core) |
| CPU features | AVX2, AVX-512 (incl. `avx512f/bf16/vnni`), AES-NI, FMA — a modern x86-64 CPU, but only 4 vCPUs |
| Caches | L1d 96 KiB, L1i 64 KiB, L2 2 MiB, L3 32 MiB |
| RAM | 7.8 GiB total; at audit time 6.7 GiB used, 681 MiB free, **1.1 GiB available** (earlier check the same day: 1.7 GiB available — available memory varies with machine contention; treat ~1–2 GiB as the working headroom) |
| Swap | 1.0 GiB total, 416 MiB used, 607 MiB free — the machine is already swapping; do not plan memory-hungry local jobs |
| Root disk `/` | overlay, 7.5 GiB total, 226 MiB used, 7.3 GiB free — small; do not install large packages here |
| Home disk `/home/hatch` | 150 GiB total, 26 GiB used, **124 GiB free (18% used)** — the working disk; all repo, venv, data, and checkpoints live here |
| `/tmp` | tmpfs, **512 MiB total**, 6.4 MiB used, 506 MiB free — very small. `pip` installs and any tool using `/tmp` as scratch **will fail** without `TMPDIR` pointed at the large disk (verified 2026-12-03; see §6.3). Never write datasets, checkpoints, or model outputs to `/tmp`. |

### 3.1 What the local hardware can and cannot do

- **Can:** run the full pytest suite (~4–6 min CPU), refit TF-IDF baselines (seconds), run leakage audits, verify checkpoint hashes, edit code, build reports, run OCR/QR extraction tests.
- **Cannot:** train RoBERTa/DistilBERT on GPU (no GPU); train them on CPU in reasonable time (RoBERTa CPU inference alone is 242.50 ms/email — a single 3-epoch training pass over 14,078 rows would take hours per epoch on 4 vCPUs, and was never attempted); run LITA explanations at scale locally (30.87 s/email for RoBERTa).
- **Constraint to plan around:** 7.8 GiB RAM with ~1 GiB available means even CPU inference of RoBERTa (475 MB weights + activations) must be run one model at a time, and the test suite is the largest routine local job. Do not run model inference and the test suite concurrently.

## 4. GPU: none. Driver: none. CUDA: none.

| Check | Result |
|---|---|
| `which nvidia-smi` | not found |
| `nvidia-smi` | `command not found` |
| `ls /dev/nvidia*` | `No such file or directory` |
| `lsmod \| grep -i nvidia/cuda` | no output (no NVIDIA kernel module loaded) |
| `ls /usr/local/cuda*`, `ls /usr/lib/cuda*` | no such directories |
| `which nvcc` | not found |
| System Python `import torch` | `ModuleNotFoundError: No module named 'torch'` (torch is installed only inside the repo venv) |
| Repo venv torch | `torch 2.15.0+cpu`, `cuda_available False`, `cuda_version None`, `device_count 0` |
| `CUDA_VISIBLE_DEVICES` | NOT SET |

There is no GPU hardware on this machine, no driver to install one against (KVM guest with no
GPU passed through), and no CUDA toolkit. Installing a CUDA torch build locally would change
nothing — there is no device for it to address. **Do not attempt to "fix" this locally; the
fix is to run GPU stages on Kaggle/Colab (§8).**

## 5. Python and PyTorch environments

There are two Python environments on this machine. They must not be confused.

### 5.1 System Python (no project packages)

- `python3 --version` → `Python 3.12.3`
- Interpreter: `/usr/bin/python3` (GCC 13.3.0), `pip3` at `/usr/bin/pip3`
- `import torch` fails: torch is **not** installed system-wide. Any script run with bare
  `python3` that imports torch will fail; all project work must use the repo venv (§5.2).

### 5.2 Repo virtual environment `.venv` (the working environment)

- Created 19 Nov 2026: `python3 -m venv /home/hatch/workspace/phishing_xai_impl/.venv`
  (`home = /usr/bin`, `include-system-site-packages = false`, `version = 3.12.3`)
- Python 3.12.3; project installed editable (`phishing-xai 0.1.0`, location
  `/home/hatch/workspace/phishing_xai_impl`)
- Disk: `.venv` = **1.9 GiB**
- Key packages (full list verified by `.venv/bin/python -m pip list`, 10 Dec 2026; matches
  `requirements-lock.txt` — see §6):

| Package | Version | Note |
|---|---|---|
| torch | **2.15.0+cpu** | CPU-only build; `cuda.is_available() == False` |
| transformers | 5.23.0 | Note: repo minimums say `>=4.30.0`; lockfile pins 5.23.0 |
| transformers-interpret | 0.10.0 | TI explainer; needs transformers 4.x for full function, falls back to Captum on 5.x (see `src/phishing_xai/explain.py`) |
| captum | 0.9.0 | IG / fallback explainer |
| lime | 0.2.0.1 | |
| scikit-learn | 1.9.1 | |
| numpy | 2.5.5 | |
| pandas | 3.1.1 | |
| scipy | 1.18.1 | |
| nltk | 3.10.4 | |
| matplotlib | 3.11.2 | |
| seaborn | 0.13.2 | |
| pillow | 13.0.0 | |
| pytesseract | 0.3.13 | OCR wrapper (needs system tesseract, §5.3) |
| pyzbar | 0.1.9 | QR (needs system libzbar, §5.3) |
| pdfplumber | 0.11.10 | |
| PyMuPDF (`pymupdf`) | 2.1 | |
| qrcode | 8.2 | |
| python-docx | 1.2.0 | |
| pytest | 9.2.0 | |
| huggingface_hub | 2.4.0 | |
| safetensors | 0.8.0 | |
| **opencv-python-headless** | **ABSENT** | Declared in `pyproject.toml` / `requirements.txt` but not installed and not in the lockfile. Impact contained: `src/phishing_xai/extract.py` imports cv2 lazily as a guarded fallback (pyzbar first); suite passes without it. Add explicitly + regenerate lockfile only if OpenCV QR decoding becomes required rather than best-effort. |

- `pip check` output (10 Dec 2026): exactly one finding, as documented in the lockfile header:
  `transformers-interpret 0.10.0 requires ipython, which is not installed.`
  This is a known, deliberate exclusion (ipython 7.x does not support Python 3.12; ipython 8+
  violates the transformers-interpret pin). Do **not** install ipython to silence it.

### 5.3 System packages outside pip (OCR/QR)

| Tool | Version | Check |
|---|---|---|
| tesseract | **5.3.4** (leptonica 1.82.0) | `tesseract --version` |
| libzbar | `libzbar.so.0.3.0` (`/lib/x86_64-linux-gnu/libzbar.so.0`) | `ldconfig -p \| grep zbar` |

Both match the versions recorded in the lockfile header. On Kaggle these come from apt
(`apt-get install -y tesseract-ocr libzbar0`, per `notebooks/kaggle_run.ipynb` Cell 2);
OCR/QR behaviour depends on them, so any Kaggle lockfile must record their versions too.

## 6. Requirements and lockfiles

Four requirement files exist at the repo root, plus `pyproject.toml`. They serve different
machines and must not be mixed up.

### 6.1 `requirements.txt` — direct dependencies, unpinned minimums

Canonical source is `pyproject.toml` (`[project] dependencies` + `[multimodal]` +
`[dev]`); `requirements.txt` mirrors those groups. Install form:
`pip install -r requirements.txt` ≡ `pip install -e ".[multimodal,dev]"`.
Floors include `torch>=2.0.0`, `transformers>=4.30.0`, `transformers-interpret>=0.10.0`,
`lime>=0.2.0`, `captum>=0.7.0`, `scikit-learn>=1.3.0`, `pandas>=2.0.0`, `numpy>=1.24.0`,
`nltk>=3.8.1`, `beautifulsoup4>=4.12.0`, `matplotlib>=3.8.0`, `seaborn>=0.13.0`,
`tqdm>=4.66.0`, `scipy>=1.11.0`, `Pillow>=10.0.0`, plus multimodal (`pytesseract`,
`pdfplumber`, `PyMuPDF`, `pyzbar`, `opencv-python-headless`, `qrcode`, `python-docx`) and
dev (`pytest>=7.4.0`). Minimums only — never use this file to reproduce an exact
environment; that is the lockfile's job.

### 6.2 `requirements-lock.txt` — LOCAL / CPU lockfile (the reproducible local environment)

- Generated 2026-12-03 (Phase 1 closure, Decision 7) from the known-good local `.venv` by
  `.venv/bin/python -m pip freeze`.
- Pins: torch `2.15.0+cpu`, transformers `5.23.0`, scikit-learn `1.9.1`, numpy `2.5.5`,
  pytest `9.2.0`, pandas `3.1.1` (89 packages + editable `-e .`).
- **Verified in this audit:** the installed venv matches the lockfile (spot-checked key
  versions above; full `pip list` output recorded 10 Dec 2026; `pip check` shows only the
  one documented ipython finding).
- **CPU torch install trap (documented, verified 2026-12-03):** `torch==2.15.0+cpu` is
  published only on the PyTorch CPU wheel index, not PyPI. A plain install fails with
  `No matching distribution found for torch==2.15.0+cpu`. The required install is:
  `python3.12 -m venv <venv> && <venv>/bin/python -m pip install --upgrade pip`
  `<venv>/bin/python -m pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt`
  (PyPI stays primary; the CPU index supplies only the `+cpu` torch wheel.)
- **Do NOT use `pip install -r requirements-lock.txt` with deps:** it would try to satisfy
  transformers-interpret's ipython pin, which cannot be satisfied on Python 3.12.
- **Do NOT install this lockfile on Kaggle.** It would replace Kaggle's CUDA torch build
  with a CPU build.

### 6.3 `/tmp` trap (verified 2026-12-03)

`/tmp` is a 512 MB tmpfs. Without `TMPDIR`, pip installs fail with
`OSError: [Errno 28] No space left on device`. On this machine prefix installs with e.g.
`TMPDIR=/home/hatch/workspace/.pip_tmp` (any directory on the large disk). On a machine
where `/tmp` is on the main disk this is not needed.

### 6.4 `requirements-kaggle.txt` — Kaggle (GPU) minimums

- For a Kaggle notebook (GPU, Internet ON). Install: `pip install -r requirements-kaggle.txt`
  (see `notebooks/kaggle_run.ipynb` Cell 2).
- **No torch line, deliberately:** Kaggle pre-installs a CUDA torch build; reinstalling torch
  would waste time and can break the preinstalled stack. Same for the preinstalled scientific
  stack (numpy/pandas/scikit-learn/matplotlib/seaborn) — the minimums are already satisfied
  unless the image is older than the floor.
- `transformers>=4.36.0` minimum only, no upper bound. If the Kaggle image ships
  transformers 5.x, the code falls back to Captum automatically (`src/phishing_xai/explain.py`);
  do NOT force a downgrade in this file.
- Multimodal packages included; system tools via apt (`tesseract-ocr`, `libzbar0`).
- `tldextract` deliberately excluded (optional in `src/phishing_xai/url_risk.py`; offline
  fallback used when absent).

### 6.5 `requirements-colab.txt` — Colab minimums

- Uses Colab's pre-installed CUDA PyTorch. Same no-torch-line rule as Kaggle.
- `transformers>=4.36.0`, `captum`, `lime`, `transformers-interpret`, `scikit-learn`,
  `pandas`, `nltk`, `beautifulsoup4`, `matplotlib`, `seaborn`, `tqdm`, `pytest`, plus
  multimodal (`pytesseract`, `pdfplumber`, `PyMuPDF`, `pyzbar`, `Pillow`).
- Versions unpinned until installed and verified — **no Colab lockfile exists yet**.
  Creating one (`requirements-lock-colab.txt`) is a required step of the first approved
  Colab session, if Colab is ever used.

### 6.6 Lockfile gaps (what does not exist yet)

| Lockfile | Status |
|---|---|
| `requirements-lock.txt` (local CPU) | EXISTS, verified (§6.2) |
| `requirements-lock-kaggle.txt` (Kaggle CUDA) | **DOES NOT EXIST.** The lockfile header records it as "frozen from a Kaggle session; NOT created here — future approved session only". No Kaggle session may run training work until its lockfile is captured first (see file 15, GPU training protocol). |
| `requirements-lock-colab.txt` | DOES NOT EXIST. Same rule as Kaggle if Colab is used. |
| Historical Kaggle environment | torch 2.11, transformers 5.20.2 (from `results/RESULTS.md`, kernels 19–20 Nov 2026). Recorded, not pinned; the Kaggle image has moved on since. |

## 7. Checkpoint and dataset storage (local disk)

### 7.1 Checkpoints on disk

Total `results/` = **1.3 GiB**. Checkpoint files present (`.pt`, git-ignored, in-repo):

| File | Size | SHA-256 (from `results/reproducibility_phase1/SHA256SUMS`, manifest) | Manifest status |
|---|---|---|---|
| `results/best_model.pt` (RoBERTa, seed 42) | 498,672,794 B (475.57 MB) | `cb4748ca2f132877c03df83c007761453bcf816bb8480f6315cb86f54d760fb2` | verified (14 byte-identical copies, hash group H1; 201 tensors; 124,647,170 params) |
| `results/distilbert/seed_42/best_distilbert.pt` | 267,856,991 B (255.45 MB) | `ffe7fb1fa93872c2cfa4c9515d81ff2f3b0471abb4a874c50dcd4b0335929033` | verified (9 copies, H4; 104 tensors; 66,955,010 params) |
| `results/distilbert/seed_1/best_distilbert.pt` | 267,856,991 B (255.45 MB) | `f08b30e2b07a6222791f37d5b1dc11a73ac4e99b2dc5facf9f3ca04413dc9c52` | verified (4 copies, H5; 104 tensors; 66,955,010 params) |
| `results/distilbert/seed_7/best_distilbert.pt` | 267,856,991 B (255.45 MB) | `6ebd05076c802326f76b6cd01aa20db3e38ab8585e66ae45d5ddb2a2d3da85ca` | verified (4 copies, H6; 104 tensors; 66,955,010 params) |
| `results/bilstm/best_bilstm.pt` (BiLSTM, seed 42) | 25,553,742 B (24.37 MB) | `dbdaf7aabea598c4ca2f8c88f002866d39043ede9c23f2c6c634e3d691863bd5` | verified (17 byte-identical copies; 19 tensors; 6,236,034 params; predictions reproduced 3,495/3,495; re-hashed 10 Dec 2026, matches) |

Manifest: `results/reproducibility_phase1/checkpoint_manifest.json` (11 entries: **5 verified /
6 missing**). Missing (no file, no recovery except retrain/refit): RoBERTa
`results/checkpoints/latest_checkpoint.pt` (never present; use `results/best_model.pt`
instead), generic `results/best_distilbert.pt` (never existed; use per-seed files), CNN
(never saved — retrain required), BiLSTM-big (deliberately not saved), TF-IDF+LR and
TF-IDF+SVC (never saved; refit-on-demand, fast and deterministic). BiLSTM seeds 1 and 7
checkpoints remain missing. Two anomalies are excluded from the manifest (truncated
RoBERTa 22 MB copy, hash H2; a 4th DistilBERT weight set misfiled under a RoBERTa name,
hash H3) — neither is copied into the repo and neither is tested.

Hashes in the manifest are **observed provenance**, not upstream hashes: no reference hash
existed before the Phase 1 closure, so verification was cross-copy agreement plus Stage C
functional subset tests against stored predictions. There is no upstream hash list to compare
against; a fresh Kaggle download must be hash-checked against these values on receipt.

### 7.2 Data on disk

| Path | Size | Contents |
|---|---|---|
| `data/Phishing_Email.csv` | 50 MB | Primary dataset (18,650 raw rows; 17,513 retained after cleaning per `results/splits.json`) |
| `data/multimodal_eval/` | 15 MB | Multimodal evaluation `.eml` samples |
| `data/` total | 65 MB | |
| `results/` total | 1.3 GiB | Includes `results/distilbert/` 768 MB, `results/best_model.pt` 476 MB, `results/bilstm/` 26 MB |
| `.venv` | 1.9 GiB | |
| `src/`, `scripts/`, `tests/` | 856 KiB / 972 KiB / 1.7 MiB | |

Splits (`results/splits.json`): train 11,215 / val 2,803 / test 3,495; raw 18,650 rows;
16 nulls dropped, 533 conflicting rows dropped, 585 exact duplicates dropped; 17,513 unique
retained; 2,863 augmentation samples added to train only → final balanced train size 14,078.
Disk is not a constraint: 124 GiB free on `/home/hatch` holds the repo, all checkpoints,
and several future result sets. The constraint is GPU, not disk.

### 7.3 Working-tree state (for context, read-only)

`git status --short` at audit time shows 20 modified/deleted entries (including
`D results/summary.json` and modifications to `scripts/run_*.py`, `src/phishing_xai/baselines.py`,
`results/RESULTS.md`, `results/system_complexity_report.*`) — the uncommitted Phase 1 closure
state, not yet reconciled with main. No commit, push, or merge is part of Phase 1 design;
the reconciliation decision is the owner's and is out of scope for this audit.

## 8. Kaggle / cloud integration status

### 8.1 Kaggle CLI and credentials — presence only

| Item | Status (presence only; no value read, printed, or logged) |
|---|---|
| Kaggle CLI (`kaggle`) | **NOT INSTALLED** — `which kaggle` → not found; `kaggle --version` → exit 127, command not found |
| `~/.kaggle/` | EXISTS (`drwxrws---`, 22 Oct 2026). Contains one file, `kaggle.json` (73 bytes, mode `-rw-------`, dated 2026-10-21). Contents never read. |
| `KAGGLE_USERNAME` env var | NOT SET (in this shell) |
| `KAGGLE_KEY` env var | NOT SET (in this shell) |
| `KAGGLE_API_TOKEN` | NOT SET (in this shell) |
| Repo `.env` file | DOES NOT EXIST (`~/workspace/phishing_xai_impl/.env` absent) |
| `.env.example` | EXISTS — variable names only: `GEMINI_API_KEY`, `AZURE_ENDPOINT`, `AZURE_API_KEY` (no values in the example file beyond placeholders; nothing was copied here) |
| `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` / `OPENAI_API_KEY` | NOT SET (in this shell) |

The presence of `~/.kaggle/kaggle.json` means Kaggle API credentials exist on this machine
in the standard location, but **their validity was not tested** (testing them would be an
outward call and is not part of a read-only audit), and the Kaggle CLI is not installed, so
no Kaggle command can run from here until the CLI is installed. The historical Kaggle
datasets are recorded in the manifest: RoBERTa checkpoint dataset
`syedaaleezazainab/phishing-xai-checkpoint` v1, DistilBERT checkpoint dataset
`syedaaleezazainab/phishing-xai-distilbert-checkpoint` v2, repo dataset v8/v9/v10, results
dataset v7. Whether those datasets are still reachable, and what quota remains, is
**UNVERIFIED** and can only be established by the owner in a live Kaggle session.

### 8.2 Cloud GPU options (public documentation only, searched 10 Dec 2026)

No account was accessed. The figures below come from public web search results
(third-party guides summarising Kaggle's and Google's own documentation, checked
Nov–Dec 2026); they are **not** verified against the owner's account and must be
re-confirmed in the live session before any run is planned around them.

**Kaggle Notebooks (primary option — recommended)**

- Hardware: **GPU T4 x2** — two NVIDIA Tesla T4 cards, 16 GiB GDDR6 each. (Kaggle retired
  the P100 on 15 September 2026; a notebook asking for P100 now runs on T4 x2. The TPU
  option is TPU v5e-8.) Note: two cards are two separate 16 GiB devices — code written
  for one GPU uses one of them; using both needs explicit multi-GPU code, which this
  project does not have. Plan for **one 16 GiB T4**.
- Session: up to **12 hours** per session; interactive session idles out after ~20 minutes
  without activity; quota burns while a GPU session is open, not only while a cell runs
  (60-minute idle limit on GPU tips page).
- Weekly quota: **about 30 GPU-hours per week**, "30 hours or sometimes higher depending on
  demand and resources" (Kaggle's Efficient GPU usage tips page, as quoted by guides
  checked Nov 2026); resets weekly (Saturday 00:00 UTC per one guide). TPU ~20 h/week.
  **The owner's actual remaining quota is UNVERIFIED** — see §9.
- Session resources (GPU): 4 CPU cores, ~29 GiB RAM, 20 GiB auto-saved disk in
  `/kaggle/working` plus scratch wiped at session end.
- Availability is limited: at busy times a queue is possible; GPU access is not guaranteed
  at any given moment.
- Why primary: the project already runs there (all historical training, Nov 2026, on Tesla
  T4); the Kaggle notebook (`notebooks/kaggle_run.ipynb`) is the maintained GPU runner;
  the checkpoint datasets live there; `Save & Run All` runs a notebook to completion in
  the background (the browser can be closed); and the quota is published, so a week's work
  can be budgeted in advance.
- Historical environment on Kaggle: torch 2.11, transformers 5.20.2 (Nov 2026 kernels).
  The current image will differ — the first approved session must freeze
  `requirements-lock-kaggle.txt` before training (file 15 protocol).

**Google Colab, free tier (fallback option)**

- Hardware: usually one NVIDIA T4, 16 GiB — **not guaranteed**; Google does not promise a
  specific GPU, and at peak times only CPU may be available.
- Session: up to 12 hours; idle timeout reported ~30–90 minutes (Google publishes no
  number — "Runtimes will time out if you are idle"); execution stops when the browser
  is closed on the free tier (background execution is a paid feature).
- Quota: **not published**. Google's FAQ states Colab "does not publish these limits";
  usage limits are dynamic and fluctuate with demand and recent usage. Third-party
  estimates of ~15–30 GPU-hours/week are **unverified** and must not be planned around.
  Hitting the limit produces "You cannot currently connect to a GPU due to usage limits
  in Colab", with recovery reported from a day to five days.
- System RAM ~12–13 GiB on a free runtime; disk ~35–78 GiB ephemeral (wiped at session end);
  files survive only via Google Drive mount.
- Why fallback only: no published quota means no reliable budget; no background execution
  means the owner must keep the browser open; GPU type is not guaranteed, so a run
  measured as "T4" may land on different hardware. Colab is usable for a short,
  checkpointed pilot if Kaggle is unavailable, and the repo keeps `notebooks/colab_run.ipynb`
  and `requirements-colab.txt` for that case — but it must not be the plan of record.
- Paid Colab (Pro/Pro+) is out of scope for this design: no purchase is authorised or
  assumed. If the owner later considers it, that is a separate decision with its own cost.

**Options not recommended:** paid cloud VMs (no budget authorised), TPU (the codebase is
PyTorch/CUDA; TPU would need a port, and no TPU work has ever run in this project),
SageMaker Studio Lab / Lightning free tiers (not evaluated; no project history there).

### 8.3 Which GPU the historical numbers assume

All recorded GPU timings in the repo (latency, training seconds) were measured on a
**single Tesla T4** on Kaggle, Nov 2026. The T4 is a Turing card (2018), 16 GiB GDDR6,
320 GB/s, with FP16/INT8 tensor cores and **no BF16 support**. That matters for precision
planning: FP16 mixed precision is the available fast path on T4; BF16 is not hardware
accelerated on T4 (it will run, but without tensor-core speed). Any future run on different
hardware must record the GPU model in its output metadata and must not be silently averaged
with T4 numbers.

## 9. CPU-only verdict and cloud-GPU execution plan

### 9.1 Verdict

- **Local machine: CPU-only, permanently for this project.** No GPU, driver, or CUDA.
  Local work = code, tests, CPU refits, audits, verification, reporting.
- **GPU work: Kaggle T4 x2 (one 16 GiB T4 used) as plan of record; Colab free T4 as
  fallback only.** No GPU work starts without the gates in §9.2.
- **Quota: UNVERIFIED.** The published figure (~30 GPU-hours/week on Kaggle) is a guide,
  not the owner's balance. The owner's remaining quota, dataset reachability, and Kaggle
  credential validity are all unverified until the owner checks them live.

### 9.2 Execution plan (per GPU stage; detail in file 15)

1. **Owner checks quota first (no quota spent).** In Kaggle: account settings / notebook
   editor settings show remaining GPU hours; or, once the CLI is installed, `kaggle quota`
   (CLI install itself does not spend quota). Record: remaining hours, reset day, GPU type
   offered (T4 x2), session limit. If the CLI is installed locally, install it with pip
   in the normal way and authenticate with the existing `~/.kaggle/kaggle.json` — do not
   paste, print, or re-create credentials in chat.
2. **Auth check procedure (does not spend quota):** open Kaggle, confirm sign-in; open a
   new notebook, set Accelerator → GPU, Internet → ON; run one cell:
   `python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"`
   plus `!nvidia-smi`. Expected: CUDA torch, `Tesla T4`, `nvidia-smi` showing a T4.
   Then close the session promptly — an open GPU session burns quota even when idle.
   This check spends minutes of quota at most (session open time), not a training run;
   record the time spent.
3. **Attach inputs:** repo as a dataset (read-only under `/kaggle/input/`), checkpoint
   datasets v1/v2, data CSV. Copy repo to writable `/kaggle/working/` (per
   `notebooks/kaggle_run.ipynb` Cells 1–4).
4. **Freeze the environment BEFORE any training:** `pip freeze` → `requirements-lock-kaggle.txt`,
   record `nvidia-smi`, torch/transformers versions, tesseract/libzbar versions, and the
   Kaggle image/session ID in the run output. Install from `requirements-kaggle.txt` only;
   never install the local CPU lockfile on Kaggle.
5. **Verify checkpoints on receipt:** `sha256sum -c` against
   `results/reproducibility_phase1/SHA256SUMS`; load each checkpoint, confirm param counts
   (RoBERTa 124,647,170; DistilBERT 66,955,010; BiLSTM 6,236,034); confirm the 200-row and
   full 3,495-row prediction spot-checks match stored predictions. Fail fast on any
   mismatch — never silently fall back to untrained weights (see file 15).
6. **Run one stage at a time** under its own owner go-ahead (P2-02, P2-03, … — see file 15
   for the per-config gates). Record `train_seconds`, peak memory, GPU model, and lockfile
   hash in every output. Upload outputs back to the results dataset before closing the
   session; `/kaggle/working` scratch is wiped at session end, only the 20 GiB auto-saved
   disk and explicit dataset uploads survive.
7. **Colab fallback (only if Kaggle is unavailable):** same steps, but expect no published
   quota, no background execution, and a possibly different GPU — record the actual GPU
   model, freeze `requirements-lock-colab.txt`, and keep every run short and checkpointed
   (12-hour cap, idle disconnect).

## 10. Assumptions

1. The machine inspected is the machine the work will continue on (same VM, same home
   disk). If the VM is replaced, this audit must be re-run — the `/tmp` size, RAM, and
   venv are all properties of this VM image, not of the repo.
2. Kaggle's published quota (~30 GPU-hours/week, T4 x2) is taken from third-party guides
   summarising Kaggle's own pages (Nov–Dec 2026); it is a planning guide, not a verified
   account balance.
3. Historical GPU numbers (torch 2.11 / transformers 5.20.2, single T4) are treated as the
   reference hardware; future runs must state their own hardware and not be silently
   pooled with T4 numbers.
4. The `~/.kaggle/kaggle.json` file is assumed to belong to the owner and to be the
   credential for the account that owns the recorded datasets. Its validity is unverified.

## 11. What is UNVERIFIED (do not cite as fact)

| # | Item | Why unverified | How to verify |
|---|---|---|---|
| U-01 | Kaggle remaining GPU quota (owner's account) | No account access in this audit; CLI not installed; no quota command run | Owner checks Kaggle account settings / `kaggle quota` (see §9.2 step 1) |
| U-02 | Validity of `~/.kaggle/kaggle.json` | Contents never read; no API call made | Owner runs `kaggle datasets list` or opens Kaggle signed in |
| U-03 | Reachability of Kaggle datasets (checkpoints v1/v2, repo v8–v10, results v7) | No download attempted | Attach as notebook inputs in the first approved session; verify hashes on receipt |
| U-04 | Current Kaggle image (torch/transformers versions) | Last recorded Nov 2026 (torch 2.11 / transformers 5.20.2); image has moved on | Freeze `requirements-lock-kaggle.txt` in the first approved session |
| U-05 | Colab free-tier quota / GPU availability for this account | Google publishes no quota; third-party estimates only | Live Colab session only, if Colab is ever used |
| U-06 | RoBERTa peak CUDA memory | Never measured (`train_seconds` null; no peak-memory record for RoBERTa) | Measure in the first RoBERTa GPU run (file 15) |
| U-07 | RoBERTa training time per seed | `train_seconds` is null in all stored RoBERTa records | Measure in P2-02; planning estimate 30–60 min/seed (see file 02) |
| U-08 | Leakage figure 288/3,727 (7.7%) | No script, JSON, or log in the repo computes it (Phase 1 consistency audit) | P2-08 leakage audit (CPU-only) |
| U-09 | Second latency session (RoBERTa GPU 17.83 ms) | Recorded as unresolved (D-13); see file 02 §2.4 for the note in `verify_benchmark.py` attributing it to run-to-run variation | Re-measure latency with a named canonical run (P2-06) |
| U-10 | The 376-passed test-suite claim | No saved log; log-verified counts are 351 passed/2 skipped (Phase 1) and 334 passed/7 failed/2 skipped (finalization) | Fresh full-suite run with a saved log (owner decision, file 15) |

## 12. Owner decisions needed

1. **Confirm the Kaggle quota** (remaining hours + reset day) and that the Kaggle account
   and `~/.kaggle/kaggle.json` are valid — owner-only check, before any GPU stage is
   scheduled (§9.2 steps 1–2).
2. **Approve Kaggle as plan of record** (T4 x2, one T4 used) with Colab as fallback only —
   or direct a different platform, in which case this audit's §8.2 must be redone for it.
3. **Approve installing the Kaggle CLI locally** (for `kaggle quota` / dataset checks) or
   direct that all Kaggle checks happen in the browser/notebook only. Either is fine;
   no CLI install happens without this decision.
4. **Decide the checkpoint-recovery route** (P2-01): verify the 5 local verified checkpoints
   against the Kaggle datasets, or re-download — and whether the missing checkpoints
   (CNN; BiLSTM seeds 1/7) are retrained or recorded as not available. (Seed-42 BiLSTM is
   verified and needs no retrain.)
5. **Confirm the test-suite baseline:** accept the log-verified counts (351/2 and 334/7/2)
   as the baseline, or approve a fresh full-suite run to log-verify the 376-passed claim
   before GPU work starts.

## Appendix A — Full environment snapshot (commands and outputs, 10 Dec 2026)

```
$ uname -a
Linux htch-runtime 7.0.0-56-generic #1 SMP PREEMPT_DYNAMIC Mon Dec  7 13:13:59 UTC 2026 x86_64 GNU/Linux
$ lsb_release -a  →  Ubuntu 24.04.5 LTS, Release 24.04, Codename noble
$ python3 --version  →  Python 3.12.3
$ .venv/bin/python --version  →  Python 3.12.3
$ .venv/bin/python -c "import torch, transformers, sklearn; ..."
torch 2.15.0+cpu | cuda_available False | cuda_ver None | transformers 5.23.0 | sklearn 1.9.1 | device_count 0
$ which nvidia-smi  →  (not found) ; nvidia-smi  →  command not found
$ ls /dev/nvidia*  →  No such file or directory
$ nproc  →  4
$ free -h  →  Mem: 7.8Gi total, 6.7Gi used, 681Mi free, 1.1Gi available ; Swap: 1.0Gi total, 416Mi used
$ df -h  →  / (overlay) 7.5G, 7.3G avail ; /tmp (tmpfs) 512M, 506M avail ; /home/hatch 150G, 124G avail
$ .venv/bin/python -m pip check  →  transformers-interpret 0.10.0 requires ipython, which is not installed.
$ which kaggle  →  (not found) ; kaggle --version  →  exit 127
$ ls -ld ~/.kaggle  →  drwxrws--- ; contains kaggle.json (73 bytes, -rw-------, 2026-10-21) — contents not read
$ tesseract --version  →  tesseract 5.3.4, leptonica-1.82.0
$ ls /usr/lib/x86_64-linux-gnu/libzbar.so.0  →  present (libzbar.so.0.3.0)
$ git rev-parse --abbrev-ref HEAD  →  feature/multimodal-baselines ; git rev-parse --short HEAD  →  6a23709
$ du -sh  →  .venv 1.9G ; data 65M ; results 1.3G ; src 856K ; scripts 972K ; tests 1.7M
```

## Appendix B — Sources consulted in the repo (read-only)

- `requirements.txt`, `requirements-lock.txt`, `requirements-kaggle.txt`,
  `requirements-colab.txt`, `pyproject.toml`
- `results/RESULTS.md` (§10 latency, §11 OOD, test-suite counts)
- `results/system_complexity_report.json` / `.md` (params, train seconds, peak memory, latency)
- `results/splits.json` (split sizes)
- `results/reproducibility_phase1/checkpoint_manifest.json`, `SHA256SUMS`
- `results/reproducibility_phase1/phase2_configs/P2-01 … P2-08` (legacy draft configs)
- `results/reproducibility_phase1/verify_benchmark.py` (D-13 second latency session note)
- `notebooks/kaggle_run.ipynb` (Cells 1–4 setup), `notebooks/colab_run.ipynb`
- `PHASE1_CONSISTENCY_AUDIT.md`, `PHASE1_DISCREPANCY_REGISTER.md` (D-13, 376-passed claim)
- Public web search, 10 Dec 2026: Kaggle free GPU quota / T4 x2 / session limits;
  Google Colab free-tier GPU limits (see §8.2; third-party guides summarising Kaggle's and
  Google's own documentation — not verified against the owner's account).
