"""Regression tests for the CPU-latency device bug (tests/test_latency_device.py).

The bug: the latency drivers timed "CPU" latency while the model was still
on CUDA and then wrote a hardcoded ``"device": "cpu"`` label, so the stored
CPU figure was a second GPU measurement (DistilBERT "CPU" medians ~9.5 ms
in the per-seed metrics.json files, against the correctly measured 118.62 ms).

These tests FAIL on the old code and PASS on the fixed code:

* the static guards fail on the old code because no ``set_device(cpu)``
  precedes the CPU ``measure_latency`` call in either script or in
  ``evaluate_baseline``;
* the behavioural tests fail on the old code because ``evaluate_baseline``
  recorded no verified ``"device"`` key at all (and, on CUDA hardware,
  because the latency-phase calls actually ran on ``"cuda"``).

Tiny fixtures only: no GPU required, no internet, no real checkpoint, no
real data. CUDA-specific tests skip cleanly when no GPU is present.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from phishing_xai.baselines import (
    assert_baseline_on_cpu,
    baseline_device_type,
    build_distilbert_wrapper,
    build_torch_baseline,
    evaluate_baseline,
    measure_latency,
    TorchTrainConfig,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

TRAIN_TEXTS = [
    "verify your account now click here",
    "meeting rescheduled to friday morning",
    "urgent transfer funds immediately",
    "quarterly report attached for review",
    "claim your prize by clicking link",
    "lunch menu for tomorrow office",
    "password reset required confirm now",
    "team outing planned next week",
]
TRAIN_LABELS = [1, 0, 1, 0, 1, 0, 1, 0]
TEST_TEXTS = [
    "click here to verify account",
    "see you at the meeting tomorrow",
    "urgent wire transfer now",
    "notes from friday review",
]
TEST_LABELS = [1, 0, 1, 0]

CUDA_AVAILABLE = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="No CUDA device in this environment.")


def _segment_before(path: Path, start_marker: str, end_marker: str) -> str:
    """Source text between ``start_marker`` and the first ``end_marker`` after it."""
    src = path.read_text()
    start = src.index(start_marker)
    end = src.index(end_marker, start)
    return src[start:end]


def _tiny_bilstm(device: torch.device):
    """One-epoch BiLSTM on tiny data, exactly like tests/test_baselines.py."""
    config = TorchTrainConfig(emb_dim=8, hidden=8, layers=1, dropout=0.0,
                              max_len=16, max_vocab=1000, lr=1e-2, epochs=1,
                              batch_size=4, patience=1)
    model, _info = build_torch_baseline(
        "bilstm", TRAIN_TEXTS, TRAIN_LABELS, TRAIN_TEXTS, TRAIN_LABELS,
        config=config, seed=42, device=device,
    )
    return model


def _record_devices(model):
    """Wrap ``model.predict_proba`` to record (n_texts, device) per call.

    Returns the list of records. Latency-phase calls are the single-text
    ones (warm-up + timed); the metrics call passes the full list.
    """
    seen = []
    orig_predict = model.predict_proba

    def recording_predict(texts):
        seen.append((len(texts), baseline_device_type(model)))
        return orig_predict(texts)

    model.predict_proba = recording_predict
    return seen


# ---------------------------------------------------------------------------
# Static guards: the device switch must precede the CPU timing.
# These fail on the old code (no set_device(cpu) before the CPU timing)
# and pass on the fixed code, on any hardware.
# ---------------------------------------------------------------------------

def test_run_distilbert_final_cpu_timing_moves_wrapper_to_cpu():
    """run_distilbert_final.py switches the wrapper to CPU before CPU timing."""
    segment = _segment_before(
        REPO_ROOT / "scripts" / "run_distilbert_final.py",
        "def run_seed",
        'latency["cpu"] = measure_latency',
    )
    assert 'wrapper.set_device(torch.device("cpu"))' in segment
    assert "assert_baseline_on_cpu(wrapper)" in segment


def test_run_baselines_distilbert_cpu_timing_moves_wrapper_to_cpu():
    """run_baselines.py _fit_distilbert switches the wrapper to CPU before CPU timing."""
    segment = _segment_before(
        REPO_ROOT / "scripts" / "run_baselines.py",
        "def _fit_distilbert",
        'result["latency_cpu_ms"] = measure_latency',
    )
    assert 'wrapper.set_device(torch.device("cpu"))' in segment
    assert "assert_baseline_on_cpu(wrapper)" in segment


def test_evaluate_baseline_moves_model_to_cpu_before_latency():
    """evaluate_baseline switches the model to CPU before its CPU latency timing."""
    segment = _segment_before(
        REPO_ROOT / "src" / "phishing_xai" / "baselines.py",
        "def evaluate_baseline",
        "measure_latency(model.predict_proba",
    )
    assert 'model.set_device(torch.device("cpu"))' in segment
    assert "assert_baseline_on_cpu(model)" in segment


def test_no_hardcoded_cpu_label_in_latency_blocks():
    """Device labels in the latency blocks come from the real device, not a literal."""
    for path, cpu_marker in (
        (REPO_ROOT / "scripts" / "run_distilbert_final.py", 'latency["cpu"]["device"]'),
        (REPO_ROOT / "scripts" / "run_baselines.py", 'result["latency_cpu_ms"]["device"]'),
    ):
        src = path.read_text()
        idx = src.index(cpu_marker)
        label_line = src[idx:src.index("\n", idx)]
        rhs = label_line.split("=", 1)[1]  # the dict key itself says "cpu"; check the value
        assert '"cpu"' not in rhs and "'cpu'" not in rhs, (
            f"{path.name}: hardcoded CPU label: {label_line!r}"
        )
        assert "baseline_device_type(" in rhs


# ---------------------------------------------------------------------------
# Behavioural tests (CPU-only hardware): the recorded device label must be
# the verified device. These fail on the old code (no "device" key at all).
# ---------------------------------------------------------------------------

def test_evaluate_baseline_cpu_latency_label_is_real_device():
    """evaluate_baseline records a verified "cpu" device label for a torch model."""
    model = _tiny_bilstm(torch.device("cpu"))
    result = evaluate_baseline(model, TEST_TEXTS, TEST_LABELS, latency_n=4)
    latency = result["latency_cpu_ms"]
    assert latency["device"] == "cpu"
    assert latency["latency_ms_per_email_median"] is not None
    assert latency["n_timed"] == 4
    assert baseline_device_type(model) == "cpu"


def test_evaluate_baseline_latency_calls_run_on_cpu():
    """Every single-text (latency-phase) call inside evaluate_baseline runs on CPU."""
    model = _tiny_bilstm(torch.device("cpu"))
    seen = _record_devices(model)
    evaluate_baseline(model, TEST_TEXTS, TEST_LABELS, latency_n=4)
    latency_calls = [device for n_texts, device in seen if n_texts == 1]
    assert latency_calls, "expected single-text latency calls to be recorded"
    assert set(latency_calls) == {"cpu"}


def test_distilbert_wrapper_cpu_latency_label():
    """The DistilBERT wrapper path (the buggy script's path) records a real CPU label.

    Tiny randomly-initialised DistilBERT + stub tokenizer: no checkpoint
    download, no real data.
    """
    from transformers import DistilBertConfig, DistilBertForSequenceClassification

    class _StubTokenizer:
        def __call__(self, batch, padding=True, truncation=True, max_length=256,
                     return_tensors="pt"):
            n = len(batch)
            seq = 8
            return {
                "input_ids": torch.zeros((n, seq), dtype=torch.long),
                "attention_mask": torch.ones((n, seq), dtype=torch.long),
            }

    config = DistilBertConfig(
        vocab_size=100, dim=32, hidden_dim=64, n_layers=1, n_heads=2,
        num_labels=2, max_position_embeddings=64, seq_classif_dropout=0.0,
    )
    model = DistilBertForSequenceClassification(config)
    wrapper = build_distilbert_wrapper(
        model, _StubTokenizer(), device=torch.device("cpu"), max_length=16,
    )
    assert_baseline_on_cpu(wrapper)
    result = evaluate_baseline(wrapper, TEST_TEXTS, TEST_LABELS, latency_n=2)
    assert result["latency_cpu_ms"]["device"] == "cpu"
    assert result["latency_cpu_ms"]["n_timed"] == 2


def test_measure_latency_protocol_unchanged():
    """measure_latency still warms up, times n single calls, and reports median/mean.

    Guards the CUDA-synchronisation edit: the protocol (median of n,
    batch 1, warmup excluded from the timed count) is unchanged.
    """
    calls = []

    def _fake_predict(texts):
        calls.append(list(texts))
        return np.zeros((len(texts), 2))

    result = measure_latency(_fake_predict, ["a", "b", "c", "d"], n=4, warmup=2)
    assert len(calls) == 2 + 4  # warmup calls, then one timed call per text
    assert result["n_timed"] == 4
    assert result["latency_ms_per_email_median"] >= 0.0
    assert result["latency_ms_per_email_mean"] >= 0.0


# ---------------------------------------------------------------------------
# CUDA-gated tests: skip cleanly on CPU-only hardware. On a GPU these are
# the tests that fail on the old code (latency calls recorded "cuda" while
# labelled "cpu") and pass on the fixed code.
# ---------------------------------------------------------------------------

@needs_cuda
def test_cpu_latency_runs_on_cpu_when_model_starts_on_cuda():
    """A model trained on CUDA is timed on CPU by evaluate_baseline, not on CUDA."""
    model = _tiny_bilstm(torch.device("cuda"))
    assert baseline_device_type(model) == "cuda"
    seen = _record_devices(model)
    result = evaluate_baseline(model, TEST_TEXTS, TEST_LABELS, latency_n=4)
    latency_calls = [device for n_texts, device in seen if n_texts == 1]
    assert latency_calls, "expected single-text latency calls to be recorded"
    assert set(latency_calls) == {"cpu"}, (
        f"CPU latency was timed on {set(latency_calls)} — the CPU-latency bug"
    )
    assert result["latency_cpu_ms"]["device"] == "cpu"
    assert baseline_device_type(model) == "cpu"


@needs_cuda
def test_gpu_latency_timing_runs_on_cuda():
    """The GPU-timing pattern (set_device(cuda) -> time) really runs on CUDA."""
    model = _tiny_bilstm(torch.device("cpu"))
    model.set_device(torch.device("cuda"))
    assert baseline_device_type(model) == "cuda"
    seen = _record_devices(model)
    timed = measure_latency(model.predict_proba, TEST_TEXTS, n=4)
    assert timed["n_timed"] == 4
    assert set(device for _n, device in seen) == {"cuda"}
