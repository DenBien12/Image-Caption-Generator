import argparse
from functools import partial
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights

from data_processing.dataset import Flickr8kDataset, collate_captions
from data_processing.flickr8k import load_flickr8k
from data_processing.vocabulary import Vocabulary
from models.cnn_encoder import CNNEncoder
from models.lstm_decoder import LSTMDecoder


def main() -> None:
    parser = argparse.ArgumentParser(description="Overfit the CNN–LSTM on four Flickr8k examples.")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--random-encoder", action="store_true",
                        help="Run a wiring check without downloading pretrained weights.")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be at least 1")

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"
    captions = load_flickr8k(data_dir)
    train_rows = captions.loc[captions["split"] == "train"].drop_duplicates("image").head(4)
    vocab = Vocabulary.load(project_root / "artifacts" / "vocabulary.json")

    weights = ResNet18_Weights.DEFAULT
    dataset = Flickr8kDataset(train_rows, data_dir / "raw" / "Images", vocab, weights.transforms())
    loader = DataLoader(dataset, batch_size=4,
                        collate_fn=partial(collate_captions, pad_id=vocab.pad_id))
    images, captions = next(iter(loader))
    captions = captions.to(device)
    inputs, targets = captions[:, :-1], captions[:, 1:]

    encoder = CNNEncoder(weights=None if args.random_encoder else weights).to(device)
    decoder = LSTMDecoder(len(vocab), vocab.pad_id, feature_size=encoder.feature_size).to(device)
    features = encoder(images.to(device))
    optimizer = torch.optim.Adam(decoder.parameters(), lr=0.003)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_id)

    print(f"Device: {device} | Images: {len(images)} | Features: {tuple(features.shape)}", flush=True)
    decoder.train()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad()
        logits = decoder(features, inputs)
        loss = criterion(logits.reshape(-1, len(vocab)), targets.reshape(-1))
        loss.backward()
        optimizer.step()

        if step == 1 or step % 20 == 0 or step == args.steps:
            print(f"Step {step:3d} | Loss: {loss.item():.4f}", flush=True)

    decoder.eval()
    predictions = decoder.generate(features, vocab.start_id, vocab.end_id).cpu().tolist()
    for target, prediction in zip(captions.cpu().tolist(), predictions):
        print(f"Target:     {vocab.decode(target)}")
        print(f"Prediction: {vocab.decode(prediction)}")


if __name__ == "__main__":
    main()
