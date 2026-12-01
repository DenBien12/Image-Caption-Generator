from pathlib import Path

from .flickr8k import load_flickr8k


def load_caption_data(data_dir: str | Path, dataset: str):
    data_dir = Path(data_dir)
    if dataset == "flickr8k":
        return load_flickr8k(data_dir), data_dir / "raw/Images"
    if dataset == "flickr30k":
        from .flickr30k import load_flickr30k

        return load_flickr30k(data_dir), data_dir
    raise ValueError(f"Unknown dataset: {dataset}")
