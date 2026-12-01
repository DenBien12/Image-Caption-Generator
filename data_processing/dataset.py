from collections.abc import Callable
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .vocabulary import Vocabulary


class Flickr8kDataset(Dataset):
    def __init__(self, captions: pd.DataFrame, image_dir: str | Path,
                 vocab: Vocabulary, transform: Callable[[Image.Image], torch.Tensor]):
        self.captions = captions.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.vocab = vocab
        self.transform = transform

    def __len__(self) -> int:
        return len(self.captions)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.captions.iloc[index]
        image_path = self.image_dir / row.get("image_path", row["image"])
        with Image.open(image_path) as image:
            image_tensor = self.transform(image.convert("RGB"))

        caption_ids = torch.tensor(self.vocab.encode(row["caption"]), dtype=torch.long)
        return image_tensor, caption_ids


def collate_captions(batch: list[tuple[torch.Tensor, torch.Tensor]], *,
                     pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    images, captions = zip(*batch)
    padded_captions = pad_sequence(captions, batch_first=True, padding_value=pad_id)
    return torch.stack(images), padded_captions
