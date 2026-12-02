"""Fail-fast gate for trained-checkpoint loading.

`require_checkpoint` checks that a trained checkpoint file exists *before*
any Hugging Face model is loaded, so a missing checkpoint fails loudly
instead of silently running on untrained base weights. It is torch-free
(`pathlib` + `typing` only): no torch, no transformers, no `phishing_xai`
imports, so it has no import cycle and is importable from scripts and
tests without a model load.

Kaggle versions baked in below were verified against the repo record on
2026-12-03 (decision.md:247, results/RESULTS.md:7,34 for RoBERTa v1;
decision.md:580 for DistilBERT v2). The Kaggle CLI is not installed in
this environment and both datasets are private, so the versions could not
be live-verified against Kaggle at implementation time; if a newer
version has since been published, update CHECKPOINT_SOURCES and the
messages here rather than silently pointing at a stale version.
"""

from pathlib import Path
from typing import Optional

# kind -> (Kaggle dataset slug, dataset version, default local path)
CHECKPOINT_SOURCES = {
    "roberta": (
        "syedaaleezazainab/phishing-xai-checkpoint",
        "v1",
        "results/best_model.pt",
    ),
    "distilbert": (
        "syedaaleezazainab/phishing-xai-distilbert-checkpoint",
        "v2",
        "results/distilbert/seed_42/best_distilbert.pt",
    ),
}

# Extra provenance recorded in the RoBERTa error message. The byte-exact
# size (498,672,794 B = 475.5714 MiB) is authoritative over the loose
# "~450 MB" prose found elsewhere in the repo.
_ROBERTA_DETAIL = (
    "best_model.pt, 498,672,794 bytes, best epoch 3, val F1 0.9834"
)
_DISTILBERT_DETAIL = (
    "best_distilbert.pt, seed-42 best-validation; "
    "local default results/distilbert/seed_42/best_distilbert.pt"
)


def require_checkpoint(
    path, *, kind: str = "roberta", allow_untrained: bool = False
) -> Optional[Path]:
    """Return the checkpoint path when it exists as a file.

    Raises FileNotFoundError naming the missing path and the Kaggle
    dataset to fetch it from when the checkpoint is absent, when `path`
    is None, or when the path is a directory rather than a file. With
    `allow_untrained=True` it does not raise: it returns the path when
    the file exists and None when it does not, leaving the caller to
    emit the UNTRAINED warning and record `untrained_fallback=true`.

    `kind` selects only the error message (which Kaggle dataset to
    fetch). It does not change load behaviour.
    """
    if kind not in CHECKPOINT_SOURCES:
        raise ValueError(
            f"Unknown checkpoint kind: {kind!r} "
            "(expected 'roberta' or 'distilbert')"
        )
    slug, version, default_path = CHECKPOINT_SOURCES[kind]
    detail = _ROBERTA_DETAIL if kind == "roberta" else _DISTILBERT_DETAIL
    remedy = (
        f"Download it from the private Kaggle dataset {slug} {version} "
        f"({detail}) and place it at {default_path}. Do NOT retrain. "
        "To run a pipeline smoke test on untrained base weights instead, "
        "pass --allow-pretrained-fallback "
        "(results will be labelled NOT detection evidence)."
    )

    if allow_untrained:
        if path is None:
            return None
        candidate = Path(path)
        return candidate if candidate.is_file() else None

    if path is None:
        raise FileNotFoundError(
            "Trained checkpoint not found: no checkpoint path given "
            f"(expected {default_path}). {remedy}"
        )
    candidate = Path(path)
    if candidate.is_dir():
        raise FileNotFoundError(
            f"Trained checkpoint not found: {candidate} is a directory, "
            f"not a file (expected {default_path}). {remedy}"
        )
    if not candidate.is_file():
        raise FileNotFoundError(
            f"Trained checkpoint not found: {candidate} "
            f"(expected {default_path}). {remedy}"
        )
    return candidate
