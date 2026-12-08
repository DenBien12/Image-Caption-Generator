import argparse
import csv
from functools import partial
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights
from tqdm import tqdm

from data_processing.dataset import Flickr8kDataset, collate_captions
from data_processing import load_caption_data
from data_processing.vocabulary import Vocabulary
from models import build_models


def select_rows(captions, split, image_limit):
    rows = captions.loc[captions["split"] == split]
    image_names = rows["image"].drop_duplicates()

    if image_limit:
        image_names = image_names.sample(n=min(image_limit, len(image_names)), random_state=42)

    return rows.loc[rows["image"].isin(image_names)]


def run_epoch(encoder, decoder, loader, criterion, pad_id, device, optimizer=None):
    is_training = optimizer is not None
    encoder.train(is_training)
    decoder.train(is_training)
    total_loss = 0.0
    total_tokens = 0

    with torch.set_grad_enabled(is_training):
        for images, captions in tqdm(loader, desc="Train" if is_training else "Validation"):
            features = encoder(images.to(device))
            captions = captions.to(device)
            inputs, targets = captions[:, :-1], captions[:, 1:]

            logits = decoder(features, inputs)
            loss_sum = criterion(logits.flatten(0, 1), targets.reshape(-1))
            token_count = targets.ne(pad_id).sum().item()

            if is_training:
                optimizer.zero_grad()
                (loss_sum / token_count).backward()
                optimizer.step()

            total_loss += loss_sum.item()
            total_tokens += token_count

    return total_loss / total_tokens


def main():
    parser = argparse.ArgumentParser(description="Train and validate a Flickr caption model.")
    parser.add_argument("--dataset", choices=["flickr8k", "flickr30k"], default="flickr8k")
    parser.add_argument("--epochs", type=int, help="Maximum epochs. Defaults to 2 for Flickr8k and 20 for Flickr30k.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-images", type=int, default=256, help="Use 0 for the full split.")
    parser.add_argument("--val-images", type=int, default=64, help="Use 0 for the full split.")
    parser.add_argument("--model", choices=["cnn_lstm", "cnn_attention_lstm"], default="cnn_lstm")
    parser.add_argument("--output-dir", type=Path, help="Override the artifacts directory.")
    parser.add_argument("--finetune-from", type=Path,
                        help="Load a trained checkpoint and fine-tune ResNet layer4 and its decoder.")
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--decoder-lr", type=float,
                        help="Defaults to 1e-4 for fine-tuning and 1e-3 for fresh training.")
    parser.add_argument("--patience", type=int,
                        help="Early stopping patience. Defaults to 0 (disabled) for Flickr8k, 3 for Flickr30k.")
    parser.add_argument("--min-delta", type=float, default=0.001,
                        help="Minimum validation loss improvement to reset early stopping.")
    args = parser.parse_args()
    if args.epochs is None:
        args.epochs = 20 if args.dataset == "flickr30k" else 2
    if args.patience is None:
        args.patience = 3 if args.dataset == "flickr30k" else 0

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be at least 1")
    if args.train_images < 0 or args.val_images < 0:
        parser.error("Image limits must be 0 or greater")
    if args.patience < 0 or not 0 <= args.min_delta < float("inf"):
        parser.error("--patience and --min-delta must be non-negative and finite")
    if not 0 < args.encoder_lr < float("inf"):
        parser.error("--encoder-lr must be positive and finite")
    decoder_lr = args.decoder_lr
    if decoder_lr is None:
        decoder_lr = 1e-4 if args.finetune_from else 0.001
    if not 0 < decoder_lr < float("inf"):
        parser.error("--decoder-lr must be positive and finite")

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    artifacts = args.output_dir or root / "artifacts"
    captions, image_dir = load_caption_data(data_dir, args.dataset)
    source_checkpoint = None
    start_epoch = 0
    weights = ResNet18_Weights.DEFAULT
    if args.finetune_from:
        source_checkpoint = torch.load(args.finetune_from, map_location="cpu", weights_only=True)
        source_model = source_checkpoint.get("model_type", "cnn_lstm")
        if source_model != args.model:
            parser.error(f"The source checkpoint uses {source_model}. Pass --model {source_model}.")
        vocab = Vocabulary(source_checkpoint["word_to_id"])
        weights = ResNet18_Weights[source_checkpoint["encoder_weights"]]
        start_epoch = source_checkpoint["epoch"]
    else:
        vocab_name = "flickr30k_vocabulary.json" if args.dataset == "flickr30k" else "vocabulary.json"
        vocab = Vocabulary.load(root / "artifacts" / vocab_name)

    train_rows = select_rows(captions, "train", args.train_images)
    val_rows = select_rows(captions, "validation", args.val_images)

    transform = weights.transforms()
    train_set = Flickr8kDataset(train_rows, image_dir, vocab, transform)
    val_set = Flickr8kDataset(val_rows, image_dir, vocab, transform)
    collate = partial(collate_captions, pad_id=vocab.pad_id)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, collate_fn=collate)

    encoder, decoder = build_models(vocab, weights, args.model,
                                   fine_tune_layer4=args.finetune_from is not None)
    if source_checkpoint is not None:
        if "encoder_state_dict" in source_checkpoint:
            encoder.load_state_dict(source_checkpoint["encoder_state_dict"])
        decoder.load_state_dict(source_checkpoint["decoder_state_dict"])
    encoder = encoder.to(device).eval()
    decoder = decoder.to(device)
    parameter_groups = [{"params": decoder.parameters(), "lr": decoder_lr}]
    if args.finetune_from:
        parameter_groups.append({"params": encoder.backbone.layer4.parameters(), "lr": args.encoder_lr})
    optimizer = torch.optim.Adam(parameter_groups)
    scheduler = None
    if args.patience:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=1)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_id, reduction="sum")

    experiment_name = args.model + ("_finetuned" if args.finetune_from else "")
    if args.dataset != "flickr8k":
        experiment_name = f"{args.dataset}_{experiment_name}"
    checkpoint_path = artifacts / "checkpoints" / f"{experiment_name}_best.pt"
    history_path = artifacts / "logs" / f"{experiment_name}_history.csv"
    if args.finetune_from and args.finetune_from.resolve() == checkpoint_path.resolve():
        parser.error("Choose a different --output-dir to keep the source checkpoint.")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    stopping_best = float("inf")
    stale_epochs = 0

    print(f"Device: {device} | Train captions: {len(train_set)} | Val captions: {len(val_set)}")
    print(f"Dataset: {args.dataset} | Maximum epochs: {args.epochs} | Early stopping patience: {args.patience}")
    if args.finetune_from:
        print(f"Fine-tuning layer4 from epoch {start_epoch} | Encoder LR: {args.encoder_lr} | Decoder LR: {decoder_lr}")
    with history_path.open("w", newline="", encoding="utf-8") as history_file:
        history = csv.writer(history_file)
        history.writerow(["epoch", "train_loss", "validation_loss"])

        for epoch in range(start_epoch + 1, start_epoch + args.epochs + 1):
            train_loss = run_epoch(encoder, decoder, train_loader, criterion, vocab.pad_id, device, optimizer)
            val_loss = run_epoch(encoder, decoder, val_loader, criterion, vocab.pad_id, device)
            history.writerow([epoch, train_loss, val_loss])
            history_file.flush()
            print(f"Epoch {epoch} | Train loss: {train_loss:.4f} | Val loss: {val_loss:.4f}", flush=True)
            if scheduler is not None:
                scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    {
                        "epoch": epoch,
                        "validation_loss": val_loss,
                        "decoder_state_dict": decoder.state_dict(),
                        "encoder_state_dict": encoder.state_dict(),
                        "word_to_id": vocab.word_to_id,
                        "encoder_weights": weights.name,
                        "model_type": args.model,
                        "dataset": args.dataset,
                        "split_protocol": "flickr30k_custom_80_10_10_seed42" if args.dataset == "flickr30k" else "flickr8k_holdout",
                        "fine_tune_layer4": args.finetune_from is not None,
                        "source_checkpoint": str(args.finetune_from.resolve()) if args.finetune_from else "",
                        "encoder_lr": optimizer.param_groups[1]["lr"] if args.finetune_from else 0.0,
                        "decoder_lr": optimizer.param_groups[0]["lr"],
                    },
                    checkpoint_path,
                )
            if val_loss < stopping_best - args.min_delta:
                stopping_best = val_loss
                stale_epochs = 0
            else:
                stale_epochs += 1
            if args.patience and stale_epochs >= args.patience:
                print(f"Early stopping after {stale_epochs} epochs without sufficient improvement.", flush=True)
                break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    encoder.load_state_dict(checkpoint["encoder_state_dict"])
    decoder.load_state_dict(checkpoint["decoder_state_dict"])
    decoder.eval()
    print(f"\nBest validation loss: {checkpoint['validation_loss']:.4f} (epoch {checkpoint['epoch']})")

    sample_rows = val_rows.drop_duplicates("image").head(4)
    sample_set = Flickr8kDataset(sample_rows, image_dir, vocab, transform)
    images, targets = next(iter(DataLoader(sample_set, batch_size=4, collate_fn=collate)))
    with torch.inference_mode():
        predictions = decoder.generate(encoder(images.to(device)), vocab.start_id, vocab.end_id)

    for image_name, target, prediction in zip(sample_rows["image"], targets, predictions.cpu()):
        print(f"\nImage: {image_name}")
        print(f"Reference:  {vocab.decode(target)}")
        print(f"Prediction: {vocab.decode(prediction)}")


if __name__ == "__main__":
    main()
