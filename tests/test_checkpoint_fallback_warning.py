"""Regression tests: missing/corrupt checkpoints must fail fast.

Fail-fast (Phase 1 closure, Decision 2): the RoBERTa paths of
run_ablation.py, run_faithfulness.py and run_explain.py raise
FileNotFoundError naming the Kaggle dataset when results/best_model.pt
(or the given --checkpoint_path) is absent, BEFORE any Hugging Face
load, and raise RuntimeError for a present-but-corrupt checkpoint.
They never silently proceed on untrained roberta-base weights.

The only escape hatch is the explicit --allow-pretrained-fallback
opt-in (allow_untrained=True): it restores the historical UNTRAINED
warning path, and outputs must then record untrained_fallback=true.
These tests are hermetic: the HF model loader is monkeypatched away
and checkpoints are tiny temp files, so no download, GPU, dataset, or
real checkpoint is needed.
"""

import logging
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.run_ablation as ablation_mod
import scripts.run_explain as explain_mod
import scripts.run_faithfulness as faithfulness_mod

ROBERTA_SLUG = "syedaaleezazainab/phishing-xai-checkpoint"


class _ListHandler(logging.Handler):
    """Collect formatted log records emitted on one logger."""

    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture
def capture_log():
    """Attach a collecting handler to a module logger for one test."""
    handlers = []

    def _attach(module):
        handler = _ListHandler()
        module.logger.addHandler(handler)
        handlers.append((module, handler))
        return handler

    yield _attach

    for module, handler in handlers:
        module.logger.removeHandler(handler)


def _dummy_model():
    """Stand-in HF model: .to/.eval chain, load_state_dict recorded."""
    model = MagicMock()
    model.to.return_value = model
    return model


def _fake_loader(monkeypatch, module):
    """Stop load_tokenizer_and_model from touching HF: return dummies."""
    model = _dummy_model()
    monkeypatch.setattr(module, "load_tokenizer_and_model",
                        lambda *a, **k: (MagicMock(), model))
    return model


def _warnings(handler):
    return [r for r in handler.records if r.levelno >= logging.WARNING]


# ---------------------------------------------------------------------------
# run_ablation.py / run_faithfulness.py: load_model_and_tokenizer
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("module", [ablation_mod, faithfulness_mod])
def test_missing_checkpoint_raises_file_not_found(
        module, monkeypatch, tmp_path, capture_log):
    """Missing checkpoint -> FileNotFoundError naming path + dataset, no load."""
    _fake_loader(monkeypatch, module)
    handler = capture_log(module)
    missing = tmp_path / "missing.pt"

    with pytest.raises(FileNotFoundError) as excinfo:
        module.load_model_and_tokenizer(str(missing), torch.device("cpu"))

    message = str(excinfo.value)
    assert str(missing) in message
    assert ROBERTA_SLUG in message
    assert "v1" in message
    # No untrained model was ever used: no weights loaded, no warning
    # substituted for the error.
    assert not [r for r in _warnings(handler) if "UNTRAINED" in r.getMessage()]


@pytest.mark.parametrize("module", [ablation_mod, faithfulness_mod])
def test_missing_checkpoint_fails_before_hf_load(
        module, monkeypatch, tmp_path):
    """Missing checkpoint fails before load_tokenizer_and_model is called."""
    model = _dummy_model()
    calls = []

    def _recording_loader(*args, **kwargs):
        calls.append((args, kwargs))
        return (MagicMock(), model)

    monkeypatch.setattr(module, "load_tokenizer_and_model", _recording_loader)

    with pytest.raises(FileNotFoundError):
        module.load_model_and_tokenizer(
            str(tmp_path / "missing.pt"), torch.device("cpu"))

    assert calls == [], "HF loader must not run when the checkpoint is missing"
    model.load_state_dict.assert_not_called()


@pytest.mark.parametrize("module", [ablation_mod, faithfulness_mod])
def test_missing_checkpoint_with_allow_flag_warns_and_returns_untrained(
        module, monkeypatch, tmp_path, capture_log):
    """allow_untrained=True restores the old warning-and-continue path."""
    model = _fake_loader(monkeypatch, module)
    handler = capture_log(module)

    returned_model, _tok = module.load_model_and_tokenizer(
        str(tmp_path / "missing.pt"), torch.device("cpu"),
        allow_untrained=True)

    assert returned_model is model
    model.load_state_dict.assert_not_called()
    warnings = _warnings(handler)
    assert warnings, "expected an UNTRAINED warning with the opt-in flag"
    assert any("UNTRAINED" in r.getMessage() for r in warnings)
    assert any("NOT detection evidence" in r.getMessage() for r in warnings)


@pytest.mark.parametrize("module", [ablation_mod, faithfulness_mod])
def test_existing_checkpoint_loads_without_untrained_warning(
        module, monkeypatch, tmp_path, capture_log):
    """Existing checkpoint -> state dict loaded, no UNTRAINED warning."""
    model = _fake_loader(monkeypatch, module)
    handler = capture_log(module)
    ckpt = tmp_path / "best_model.pt"
    torch.save({"model_state_dict": {"w": torch.tensor([1.0])}}, ckpt)

    module.load_model_and_tokenizer(str(ckpt), torch.device("cpu"))

    model.load_state_dict.assert_called_once()
    loaded = model.load_state_dict.call_args.args[0]
    assert torch.equal(loaded["w"], torch.tensor([1.0]))
    assert not [r for r in _warnings(handler) if "UNTRAINED" in r.getMessage()]


@pytest.mark.parametrize("module", [ablation_mod, faithfulness_mod])
def test_existing_checkpoint_with_allow_flag_still_loads(
        module, monkeypatch, tmp_path, capture_log):
    """allow_untrained=True changes nothing when the checkpoint exists."""
    model = _fake_loader(monkeypatch, module)
    handler = capture_log(module)
    ckpt = tmp_path / "best_model.pt"
    torch.save({"model_state_dict": {"w": torch.tensor([1.0])}}, ckpt)

    module.load_model_and_tokenizer(
        str(ckpt), torch.device("cpu"), allow_untrained=True)

    model.load_state_dict.assert_called_once()
    assert not [r for r in _warnings(handler) if "UNTRAINED" in r.getMessage()]


@pytest.mark.parametrize("module", [ablation_mod, faithfulness_mod])
def test_corrupt_checkpoint_raises_not_fallback(
        module, monkeypatch, tmp_path, capture_log):
    """Present-but-corrupt checkpoint -> RuntimeError, never a fallback."""
    model = _fake_loader(monkeypatch, module)
    handler = capture_log(module)
    bad = tmp_path / "corrupt.pt"
    bad.write_bytes(b"this is not a torch checkpoint")

    with pytest.raises(RuntimeError) as excinfo:
        module.load_model_and_tokenizer(str(bad), torch.device("cpu"))

    assert "could not be loaded" in str(excinfo.value)
    assert str(bad) in str(excinfo.value)
    model.load_state_dict.assert_not_called()
    assert not [r for r in _warnings(handler) if "UNTRAINED" in r.getMessage()]


# ---------------------------------------------------------------------------
# run_explain.py: load_checkpoint_weights
# ---------------------------------------------------------------------------
def test_explain_missing_checkpoint_raises_file_not_found(tmp_path, capture_log):
    handler = capture_log(explain_mod)
    model = _dummy_model()
    missing = tmp_path / "missing.pt"

    with pytest.raises(FileNotFoundError) as excinfo:
        explain_mod.load_checkpoint_weights(
            model, str(missing), torch.device("cpu"))

    message = str(excinfo.value)
    assert str(missing) in message
    assert ROBERTA_SLUG in message
    model.load_state_dict.assert_not_called()
    assert not [r for r in _warnings(handler) if "UNTRAINED" in r.getMessage()]


def test_explain_no_checkpoint_path_raises_file_not_found(capture_log):
    handler = capture_log(explain_mod)
    model = _dummy_model()

    with pytest.raises(FileNotFoundError) as excinfo:
        explain_mod.load_checkpoint_weights(model, None, torch.device("cpu"))

    assert ROBERTA_SLUG in str(excinfo.value)
    model.load_state_dict.assert_not_called()
    assert not [r for r in _warnings(handler) if "UNTRAINED" in r.getMessage()]


def test_explain_missing_checkpoint_with_allow_flag_warns_and_returns_false(
        tmp_path, capture_log):
    handler = capture_log(explain_mod)
    model = _dummy_model()

    loaded = explain_mod.load_checkpoint_weights(
        model, str(tmp_path / "missing.pt"), torch.device("cpu"),
        allow_untrained=True)

    assert loaded is False
    model.load_state_dict.assert_not_called()
    assert any("UNTRAINED" in r.getMessage() for r in _warnings(handler))
    assert any("NOT detection evidence" in r.getMessage()
               for r in _warnings(handler))


def test_explain_no_checkpoint_path_with_allow_flag_warns_and_returns_false(
        capture_log):
    handler = capture_log(explain_mod)
    model = _dummy_model()

    loaded = explain_mod.load_checkpoint_weights(
        model, None, torch.device("cpu"), allow_untrained=True)

    assert loaded is False
    model.load_state_dict.assert_not_called()
    assert any("UNTRAINED" in r.getMessage() for r in _warnings(handler))


def test_explain_existing_checkpoint_loads_and_returns_true(tmp_path, capture_log):
    handler = capture_log(explain_mod)
    model = _dummy_model()
    ckpt = tmp_path / "ckpt.pt"
    torch.save({"model_state_dict": {"w": torch.tensor([2.0])}}, ckpt)

    loaded = explain_mod.load_checkpoint_weights(
        model, str(ckpt), torch.device("cpu"))

    assert loaded is True
    model.load_state_dict.assert_called_once()
    assert not [r for r in _warnings(handler) if "UNTRAINED" in r.getMessage()]


def test_explain_plain_checkpoint_dict_without_wrapper_key(tmp_path, capture_log):
    """A checkpoint saved as a bare state dict (no model_state_dict key)
    still loads: the helper falls back to the whole dict, as before."""
    capture_log(explain_mod)
    model = _dummy_model()
    ckpt = tmp_path / "bare.pt"
    torch.save({"w": torch.tensor([3.0])}, ckpt)

    assert explain_mod.load_checkpoint_weights(
        model, str(ckpt), torch.device("cpu")) is True
    model.load_state_dict.assert_called_once()
    loaded = model.load_state_dict.call_args.args[0]
    assert torch.equal(loaded["w"], torch.tensor([3.0]))


def test_explain_corrupt_checkpoint_raises(tmp_path, capture_log):
    """Present-but-truncated checkpoint -> RuntimeError, never a fallback."""
    handler = capture_log(explain_mod)
    model = _dummy_model()
    ckpt = tmp_path / "truncated.pt"
    torch.save({"model_state_dict": {"w": torch.tensor([4.0])}}, ckpt)
    raw = ckpt.read_bytes()
    ckpt.write_bytes(raw[: len(raw) // 2])

    with pytest.raises(RuntimeError) as excinfo:
        explain_mod.load_checkpoint_weights(
            model, str(ckpt), torch.device("cpu"))

    assert "could not be loaded" in str(excinfo.value)
    assert str(ckpt) in str(excinfo.value)
    model.load_state_dict.assert_not_called()
    assert not [r for r in _warnings(handler) if "UNTRAINED" in r.getMessage()]
