"""Unit tests for src/phishing_xai/checkpoint.py::require_checkpoint.

No conftest.py or pytest config puts src/ on sys.path in this repo
(verified 2026-12-03), so this file inserts it itself, mirroring the
pattern in tests/test_checkpoint_fallback_warning.py. The venv's
editable install also exposes src/, but these tests must not depend
on that.
"""

import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from phishing_xai.checkpoint import CHECKPOINT_SOURCES, require_checkpoint

ROBERTA_SLUG = "syedaaleezazainab/phishing-xai-checkpoint"
DISTILBERT_SLUG = "syedaaleezazainab/phishing-xai-distilbert-checkpoint"


def test_require_checkpoint_missing_raises(tmp_path):
    missing = tmp_path / "best_model.pt"

    with pytest.raises(FileNotFoundError) as excinfo:
        require_checkpoint(missing)

    message = str(excinfo.value)
    assert str(missing) in message
    assert ROBERTA_SLUG in message
    assert "v1" in message
    assert "results/best_model.pt" in message


def test_require_checkpoint_existing_file_returns_path(tmp_path):
    ckpt = tmp_path / "best_model.pt"
    torch.save({"w": torch.tensor([1.0])}, ckpt)

    assert require_checkpoint(ckpt) == ckpt
    assert require_checkpoint(str(ckpt)) == ckpt


def test_require_checkpoint_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError) as excinfo:
        require_checkpoint(tmp_path)

    assert "is a directory, not a file" in str(excinfo.value)
    assert ROBERTA_SLUG in str(excinfo.value)


def test_require_checkpoint_none_raises():
    with pytest.raises(FileNotFoundError) as excinfo:
        require_checkpoint(None)

    assert ROBERTA_SLUG in str(excinfo.value)
    assert "results/best_model.pt" in str(excinfo.value)


def test_require_checkpoint_distilbert_message_names_distilbert_dataset(tmp_path):
    missing = tmp_path / "best_distilbert.pt"

    with pytest.raises(FileNotFoundError) as excinfo:
        require_checkpoint(missing, kind="distilbert")

    message = str(excinfo.value)
    assert DISTILBERT_SLUG in message
    assert "v2" in message
    assert "best_distilbert.pt" in message
    assert ROBERTA_SLUG not in message


def test_require_checkpoint_allow_untrained_does_not_raise(tmp_path):
    assert require_checkpoint(tmp_path / "missing.pt", allow_untrained=True) is None
    assert require_checkpoint(None, allow_untrained=True) is None
    assert require_checkpoint(tmp_path, allow_untrained=True) is None


def test_require_checkpoint_allow_untrained_existing_returns_path(tmp_path):
    ckpt = tmp_path / "best_model.pt"
    torch.save({"w": torch.tensor([1.0])}, ckpt)

    assert require_checkpoint(ckpt, allow_untrained=True) == ckpt


def test_checkpoint_sources_mapping():
    assert CHECKPOINT_SOURCES["roberta"] == (
        ROBERTA_SLUG, "v1", "results/best_model.pt")
    assert CHECKPOINT_SOURCES["distilbert"] == (
        DISTILBERT_SLUG, "v2", "results/distilbert/seed_42/best_distilbert.pt")


def test_require_checkpoint_unknown_kind_raises():
    with pytest.raises(ValueError, match="Unknown checkpoint kind"):
        require_checkpoint("results/best_model.pt", kind="bilstm")
