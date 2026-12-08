import argparse
import csv
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import torch
import pandas as pd
from nltk.corpus import wordnet
from nltk.translate.bleu_score import corpus_bleu
from nltk.translate.meteor_score import meteor_score
from PIL import Image
from pycocoevalcap.cider.cider import Cider
from rouge_score import rouge_scorer
from torchvision.models import ResNet18_Weights
from tqdm import tqdm

from data_processing import load_caption_data
from data_processing.vocabulary import Vocabulary, tokenize
from models import build_models
from models.decoding import validate_decoding


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def generate_caption(image_path, transform, encoder, decoder, vocab, device,
                     beam_width=1, length_penalty=0.7):
    with Image.open(image_path) as image:
        image_tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)

    features = encoder(image_tensor)
    token_ids = decoder.generate(features, vocab.start_id, vocab.end_id,
                                beam_width=beam_width, length_penalty=length_penalty)
    return vocab.decode(token_ids[0].cpu().tolist())


def generate_blip_caption(image_path, captioner, beam_width=1, length_penalty=0.7):
    with Image.open(image_path) as image:
        return captioner.caption(image, beam_width=beam_width, length_penalty=length_penalty)


def calculate_metrics(references, predictions):
    # Preserve words missing from the model vocabulary in human references.
    reference_tokens = [[tokenize(caption) for caption in refs] for refs in references]
    prediction_tokens = [tokenize(caption) for caption in predictions]
    metrics = {}

    for n in range(1, 5):
        weights = tuple([1.0 / n] * n)
        metrics[f"BLEU-{n}"] = corpus_bleu(
            reference_tokens, prediction_tokens, weights=weights
        )

    meteor_scores = [
        meteor_score(refs, prediction)
        for refs, prediction in zip(reference_tokens, prediction_tokens)
    ]
    metrics["METEOR"] = sum(meteor_scores) / len(meteor_scores)

    # Take the best reference's ROUGE-L F1 for each image, then average.
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_scores = [
        max(scorer.score(ref, prediction)["rougeL"].fmeasure for ref in refs)
        for refs, prediction in zip(references, predictions)
    ]
    metrics["ROUGE-L"] = sum(rouge_scores) / len(rouge_scores)

    # Compute CIDEr over the whole test set to estimate document frequencies.
    cider_references = {
        index: [" ".join(tokens) for tokens in refs]
        for index, refs in enumerate(reference_tokens)
    }
    cider_predictions = {
        index: [" ".join(tokens)]
        for index, tokens in enumerate(prediction_tokens)
    }
    cider_score, _ = Cider().compute_score(cider_references, cider_predictions)
    metrics["CIDEr"] = float(cider_score)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved caption model.")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model", choices=["checkpoint", "blip"], default="checkpoint")
    parser.add_argument("--dataset", choices=["flickr8k", "flickr30k"],
                        help="Defaults to the checkpoint's training dataset, or Flickr8k for BLIP.")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--limit", type=int, help="Evaluate a small subset for a wiring check.")
    parser.add_argument("--beam-width", type=int, default=1)
    parser.add_argument("--length-penalty", type=float, default=0.7)
    args = parser.parse_args()
    try:
        validate_decoding(args.beam_width, args.length_penalty)
    except ValueError as error:
        parser.error(str(error))
    if args.model == "blip" and args.checkpoint is not None:
        parser.error("--checkpoint is for the locally trained CNN models")
    if args.limit is not None and args.limit < 2:
        parser.error("--limit must be at least 2 for corpus-level CIDEr")
    # Check this before spending time generating all test captions.
    wordnet.ensure_loaded()

    root = Path(__file__).resolve().parents[1]
    checkpoint_path = (args.checkpoint or root / "artifacts/checkpoints/cnn_lstm_best.pt").resolve()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    if args.model == "blip":
        from models.blip_model import BLIPCaptioner

        captioner = BLIPCaptioner(device)
        model_type = "blip"
        dataset_name = args.dataset or "flickr8k"
        predict = partial(generate_blip_caption, captioner=captioner,
                          beam_width=args.beam_width, length_penalty=args.length_penalty)
        model_metadata = {
            "model": "BLIP pretrained",
            "checkpoint": captioner.model_id,
            "pretrained_revision": captioner.revision,
            "checkpoint_epoch": "",
            "best_validation_loss": "",
        }
    else:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model_type = checkpoint.get("model_type", "cnn_lstm")
        dataset_name = args.dataset or checkpoint.get("dataset", "flickr8k")
        vocab = Vocabulary(checkpoint["word_to_id"])
        weights = ResNet18_Weights[checkpoint["encoder_weights"]]
        transform = weights.transforms()
        encoder, decoder = build_models(vocab, weights, model_type)
        if "encoder_state_dict" in checkpoint:
            encoder.load_state_dict(checkpoint["encoder_state_dict"])
        encoder = encoder.to(device).eval()
        decoder = decoder.to(device)
        decoder.load_state_dict(checkpoint["decoder_state_dict"])
        decoder.eval()
        predict = partial(generate_caption, transform=transform, encoder=encoder,
                          decoder=decoder, vocab=vocab, device=device,
                          beam_width=args.beam_width, length_penalty=args.length_penalty)
        model_metadata = {
            "model": (
                {"cnn_lstm": "CNN-LSTM", "cnn_attention_lstm": "CNN-Attention-LSTM"}[model_type]
                + (" (layer4 fine-tuned)" if checkpoint.get("fine_tune_layer4", False) else "")
            ),
            "checkpoint": str(checkpoint_path),
            "checkpoint_epoch": checkpoint["epoch"],
            "best_validation_loss": checkpoint["validation_loss"],
            "fine_tune_layer4": checkpoint.get("fine_tune_layer4", False),
            "source_checkpoint": checkpoint.get("source_checkpoint", ""),
            "training_dataset": checkpoint.get("dataset", "flickr8k"),
        }

    results_dir = args.output_dir or root / "results"
    if args.output_dir is None and dataset_name != "flickr8k":
        results_dir = results_dir / dataset_name
    fine_tuned = args.model == "checkpoint" and checkpoint.get("fine_tune_layer4", False)
    experiment_name = model_type + ("_finetuned" if fine_tuned else "")
    if args.output_dir is None and (model_type != "cnn_lstm" or fine_tuned):
        results_dir = results_dir / experiment_name
    if args.output_dir is None and args.beam_width > 1:
        results_dir = results_dir / f"beam_{args.beam_width}_lp_{args.length_penalty:g}"
    if args.output_dir is None and args.split != "test":
        results_dir = results_dir / args.split
    if args.output_dir is None and args.limit is not None:
        results_dir = results_dir / f"smoke_{args.limit}"
    results_dir.mkdir(parents=True, exist_ok=True)

    dataset, image_dir = load_caption_data(root / "data", dataset_name)
    evaluation_rows = dataset.loc[dataset["split"] == args.split]
    references_by_image = evaluation_rows.groupby("image", sort=True)["caption"].apply(list)
    if args.limit is not None:
        references_by_image = references_by_image.head(args.limit)
    if references_by_image.empty:
        raise ValueError(f"No {args.split} images were found in the saved split assignments.")

    if "image_path" in evaluation_rows.columns:
        image_paths = evaluation_rows.drop_duplicates("image").set_index("image")["image_path"]
    else:
        image_paths = pd.Series(references_by_image.index, index=references_by_image.index)
    image_names = references_by_image.index.tolist()
    references = references_by_image.tolist()

    # Exclude model loading and one warm-up prediction from measured latency.
    predict(image_dir / image_paths[image_names[0]])
    synchronize(device)

    predictions = []
    inference_times = []
    print(f"Device: {device} | Split: {args.split} | Images: {len(image_names)}", flush=True)

    predictions_path = results_dir / "generated_captions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["image", "prediction", "references", "inference_seconds"])

        for image_name, refs in tqdm(
            zip(image_names, references), total=len(image_names), desc="Evaluating"
        ):
            synchronize(device)
            started = perf_counter()
            prediction = predict(image_dir / image_paths[image_name])
            synchronize(device)
            elapsed = perf_counter() - started

            predictions.append(prediction)
            inference_times.append(elapsed)
            writer.writerow([
                image_name, prediction, json.dumps(refs, ensure_ascii=False), elapsed
            ])

    metrics = calculate_metrics(references, predictions)
    metrics["average_inference_seconds"] = sum(inference_times) / len(inference_times)

    result = {
        **model_metadata,
        "dataset": dataset_name,
        "split_protocol": "flickr30k_custom_80_10_10_seed42" if dataset_name == "flickr30k" else "flickr8k_holdout",
        "evaluation_split": args.split,
        "evaluated_images": len(image_names),
        "test_images": len(image_names) if args.split == "test" else 0,
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        ),
        "cpu_threads": torch.get_num_threads(),
        "max_generated_tokens": 30,
        "decoding": "greedy" if args.beam_width == 1 else "beam_search",
        "beam_width": args.beam_width,
        "length_penalty": args.length_penalty,
        **metrics,
    }

    metrics_path = results_dir / "metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(result))
        writer.writeheader()
        writer.writerow(result)

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print(f"\nPredictions saved to {predictions_path}")
    print(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
