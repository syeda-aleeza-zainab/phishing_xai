"""CLI driver for computing LIME, Transformers-Interpret / Captum, and LITA explanations."""

import argparse
import pickle
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from phishing_xai.baselines import explain_word_scores, load_scorer
from phishing_xai.checkpoint import require_checkpoint
from phishing_xai.data import deduplicate_data, load_data
from phishing_xai.explain import (
    LimeExplainer,
    TransformerExplainer,
    aggregate_subword_attributions_to_words,
)
from phishing_xai.lita import build_hybrid_word_attributions, compute_lita_scores
from phishing_xai.model import load_tokenizer_and_model
from phishing_xai.utils import ensure_dir, get_device, get_logger, load_json, save_json, set_seed

logger = get_logger("run_explain")


def load_checkpoint_weights(model, checkpoint_path, device, allow_untrained: bool = False) -> bool:
    """Load fine-tuned weights into `model` when a checkpoint exists.

    Returns True when weights were loaded. When no checkpoint path is
    given, or the path does not exist, raises FileNotFoundError naming
    the Kaggle dataset to fetch the checkpoint from (checked before any
    model load by the caller; also enforced here for direct callers).
    With allow_untrained=True (explicit --allow-pretrained-fallback)
    the historical behaviour is restored instead: logs a loud UNTRAINED
    warning and returns False, and the caller then runs on untrained
    base weights, which is NOT detection evidence. A present-but-corrupt
    checkpoint raises RuntimeError.
    """
    if not allow_untrained:
        require_checkpoint(checkpoint_path)
    if checkpoint_path and Path(checkpoint_path).is_file():
        logger.info(f"Loading checkpoint weights from: {checkpoint_path}")
        try:
            chk = torch.load(checkpoint_path, map_location=device)
        except (OSError, RuntimeError, EOFError, IndexError, ValueError,
                pickle.UnpicklingError, zipfile.BadZipFile) as exc:
            # The tuple is wider than (OSError, RuntimeError, EOFError):
            # torch 2.15's weights-only unpickler raises IndexError on
            # garbage bytes, and truncated zip saves raise BadZipFile.
            # Every torch.load failure means the same thing here: the
            # file exists but is not a loadable checkpoint.
            raise RuntimeError(
                f"Checkpoint {checkpoint_path} exists but could not be loaded: {exc}. "
                "Re-download it from the private Kaggle dataset "
                "syedaaleezazainab/phishing-xai-checkpoint v1; do NOT retrain."
            ) from exc
        state_dict = chk.get("model_state_dict", chk)
        model.load_state_dict(state_dict)
        return True
    given = f" at {checkpoint_path}" if checkpoint_path else ""
    logger.warning(
        f"UNTRAINED MODEL - no checkpoint found{given}: using pretrained "
        "base weights. Explanations are NOT detection evidence."
    )
    return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate XAI explanations: LIME, TI, and LITA")
    parser.add_argument("--model_name", type=str, default="roberta-base", help="Model backbone (HF identifier; only used for --model roberta)")
    parser.add_argument("--model", choices=["roberta", "tfidf_lr", "bilstm"], default="roberta",
                        help="Scorer model (default: roberta). tfidf_lr/bilstm fit on the real train split; no checkpoint needed.")
    parser.add_argument("--checkpoint_path", type=str, default=None, help="Path to trained checkpoint (.pt). For --model roberta: a missing checkpoint raises FileNotFoundError (use --allow-pretrained-fallback to run on untrained roberta-base instead; results are then labelled NOT detection evidence). For --model tfidf_lr/bilstm: a saved baseline artefact (best_<model>.pt) is loaded instead of fitting; a RoBERTa .pt means fit on the real train split")
    parser.add_argument("--allow-pretrained-fallback", action="store_true", default=False, help="Allow running the RoBERTa path on untrained roberta-base when the checkpoint is missing (pipeline smoke test only; results are labelled NOT detection evidence)")
    parser.add_argument("--data_path", type=str, default="data/Phishing_Email.csv", help="Path to raw dataset")
    parser.add_argument("--splits_path", type=str, default="results/splits.json", help="Path to split manifest")
    parser.add_argument("--sample_text", type=str, default=None, help="Custom single text to explain")
    parser.add_argument("--num_samples", type=int, default=5, help="Number of test instances to explain")
    parser.add_argument("--lime_samples", type=int, default=1000, help="Perturbation sample count for LIME")
    parser.add_argument("--alpha", type=float, default=0.5, help="LITA alpha: weight for LIME (0.0 = pure TI, 1.0 = pure LIME)")
    parser.add_argument("--variant", type=str, default="magnitude_preserving", choices=["magnitude_preserving", "minmax"])
    parser.add_argument("--output_dir", type=str, default="results/explanations", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--debug", action="store_true", help="Debug mode: 2 samples, 100 LIME samples")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device()

    if args.debug:
        out_dir = Path(args.output_dir)
        if "debug" not in out_dir.parts:
            out_dir = Path("results/debug/explanations")
        args.output_dir = str(out_dir)
        args.num_samples = 2
        args.lime_samples = 30
        logger.info(f"Debug mode enabled: {args.num_samples} samples, {args.lime_samples} LIME samples.")

    out_dir = ensure_dir(args.output_dir)

    # 1. Determine samples to explain (no model needed for this step)
    texts_to_explain: List[Dict[str, Any]] = []
    if args.sample_text:
        texts_to_explain.append({"id": "custom_0", "text": args.sample_text, "true_label": None})
    else:
        df = load_data(args.data_path)
        df = deduplicate_data(df, text_col="clean_text", label_col="label")
        splits_path = Path(args.splits_path)
        if splits_path.exists():
            splits_data = load_json(splits_path)
            test_indices = splits_data.get("test_indices", [])
            test_df = df.iloc[test_indices]
            if args.debug:
                short_df = test_df[test_df["clean_text"].str.split().str.len() <= 40]
                selected_df = short_df.head(args.num_samples) if len(short_df) >= args.num_samples else test_df.head(args.num_samples)
            else:
                selected_df = test_df.head(args.num_samples)
        else:
            selected_df = df.head(args.num_samples)


        for idx, row in selected_df.iterrows():
            texts_to_explain.append({
                "id": f"email_{idx}",
                "text": str(row["clean_text"]),
                "true_label": int(row["label"]),
            })

    all_explanations: List[Dict[str, Any]] = []

    if args.model != "roberta":
        # Baseline scorer path: fitted on the real train split; the HF
        # model / TransformerExplainer are never loaded here.
        scorer = load_scorer(args.model, checkpoint=args.checkpoint_path, seed=args.seed)
        for item in texts_to_explain:
            text = item["text"]
            logger.info(f"Generating explanations for sample {item['id']} ({len(text.split())} words)...")
            probs = scorer.predict_proba([text])[0]
            pred_class = 1 if float(probs[1]) >= float(probs[0]) else 0
            words, lime_scores, second_scores, method_name = explain_word_scores(
                scorer, text, lime_samples=args.lime_samples, seed=args.seed,
            )
            alpha_eff = 1.0 if method_name == "lime_only" else args.alpha
            lita_scores = compute_lita_scores(
                lime_scores, second_scores, alpha=alpha_eff, variant=args.variant,
            )
            hybrid_words = [
                {
                    "word_idx": i,
                    "word": w,
                    "ti_score": float(s),
                    "lime_score": float(l),
                    "lita_score": float(ls),
                }
                for i, (w, l, s, ls) in enumerate(
                    zip(words, lime_scores, second_scores, lita_scores)
                )
            ]
            lime_top = sorted(
                zip(words, lime_scores), key=lambda t: -abs(t[1]),
            )[:15]
            all_explanations.append({
                "id": item["id"],
                "true_label": item["true_label"],
                "pred_label": int(pred_class),
                "probabilities": probs.tolist(),
                "lime_top_words": [[w, float(s)] for w, s in lime_top],
                "word_level_attributions": hybrid_words,
                "model": args.model,
                "explanation_method": method_name,
                "ti_available": method_name != "lime_only",
                "alpha_effective": float(alpha_eff),
            })
        output_file = out_dir / "explanations.json"
        save_json(
            {"explanations": all_explanations, "alpha": args.alpha,
             "variant": args.variant, "model": args.model,
             "untrained_fallback": False},
            output_file,
        )
        logger.info(f"Saved {len(all_explanations)} explanations to: {output_file}")
        return

    # 2. Load tokenizer and model (RoBERTa path). The checkpoint is
    # required BEFORE any Hugging Face load, so a missing checkpoint
    # fails before roberta-base is downloaded or loaded.
    allow_untrained = getattr(args, "allow_pretrained_fallback", False)
    require_checkpoint(args.checkpoint_path, allow_untrained=allow_untrained)
    tokenizer, model = load_tokenizer_and_model(args.model_name, num_labels=2, device=device)
    untrained_fallback = not load_checkpoint_weights(
        model, args.checkpoint_path, device, allow_untrained=allow_untrained
    )

    model.eval()

    # 3. Initialize explainers
    max_len = 64 if args.debug else 512
    lime_explainer = LimeExplainer(model, tokenizer, device=device, max_length=max_len)
    ti_explainer = TransformerExplainer(model, tokenizer, device=device)

    for item in texts_to_explain:
        text = item["text"]
        logger.info(f"Generating explanations for sample {item['id']} ({len(text.split())} words)...")

        # LIME explanation
        lime_words, pred_class, probs = lime_explainer.explain(
            text,
            num_features=15,
            num_samples=args.lime_samples,
        )

        # TI explanation & aggregation
        ti_raw = ti_explainer.explain_raw(text, target_class=pred_class)
        ti_words = aggregate_subword_attributions_to_words(text, ti_raw, tokenizer)

        # LITA hybrid
        hybrid_words = build_hybrid_word_attributions(
            word_attributions_ti=ti_words,
            word_attributions_lime=lime_words,
            alpha=args.alpha,
            variant=args.variant,
        )

        explanation_record = {
            "id": item["id"],
            "true_label": item["true_label"],
            "pred_label": int(pred_class),
            "probabilities": probs.tolist(),
            "lime_top_words": lime_words,
            "word_level_attributions": hybrid_words,
            "model": "roberta",
            "explanation_method": "lita",
            "ti_available": True,
            "alpha_effective": float(args.alpha),
        }
        all_explanations.append(explanation_record)

    output_file = out_dir / "explanations.json"
    save_json({"explanations": all_explanations, "alpha": args.alpha, "variant": args.variant, "model": "roberta", "untrained_fallback": untrained_fallback}, output_file)
    logger.info(f"Saved {len(all_explanations)} explanations to: {output_file}")


if __name__ == "__main__":
    main()
