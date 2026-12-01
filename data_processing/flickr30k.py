"""Prepare Flickr30k while retaining the existing Flickr8k held-out images."""

import argparse
from pathlib import Path

import pandas as pd

from .flickr8k import load_flickr8k
from .vocabulary import Vocabulary


def image_id(filename: str) -> str:
    return Path(filename).stem.split("_", 1)[0]


def prepare_flickr30k(data_dir: str | Path) -> None:
    data_dir = Path(data_dir)
    source_dir = data_dir / "raw/flickr30k_images"
    image_dir = source_dir / "flickr30k_images"
    annotations = pd.read_csv(source_dir / "results.csv", sep="|", skipinitialspace=True)
    annotations.columns = annotations.columns.str.strip()

    # This release has a row whose caption was attached to comment_number.
    malformed = annotations["comment"].isna()
    recovered = annotations.loc[malformed, "comment_number"].astype(str).str.extract(
        r"^(\d+)\s+(.+)$"
    )
    if recovered.isna().any().any():
        raise ValueError("Found a missing caption that could not be recovered.")
    annotations.loc[malformed, "comment_number"] = recovered[0]
    annotations.loc[malformed, "comment"] = recovered[1]
    annotations["comment_number"] = pd.to_numeric(annotations["comment_number"], errors="raise")
    annotations["comment"] = annotations["comment"].str.strip()
    if annotations["comment"].eq("").any():
        raise ValueError("Flickr30k contains blank captions.")
    if annotations.duplicated(["image_name", "comment_number"]).any():
        raise ValueError("Flickr30k contains duplicate caption numbers.")
    if not annotations["comment_number"].isin(range(5)).all():
        raise ValueError("Expected caption numbers 0 through 4.")
    if not annotations.groupby("image_name").size().eq(5).all():
        raise ValueError("Expected five captions per Flickr30k image.")
    available = {path.name for path in image_dir.glob("*.jpg")}
    missing = set(annotations["image_name"]) - available
    if missing:
        raise FileNotFoundError(f"{len(missing)} Flickr30k images are missing.")

    flickr8k = load_flickr8k(data_dir)
    existing = flickr8k[["image", "split"]].drop_duplicates()
    existing["image_id"] = existing["image"].map(image_id)
    if existing["image_id"].duplicated().any():
        raise ValueError("The Flickr8k split contains duplicate image IDs.")
    existing = existing.set_index("image_id")

    prepared = annotations.rename(columns={"image_name": "image", "comment": "caption"})
    prepared["image_path"] = "raw/flickr30k_images/flickr30k_images/" + prepared["image"]
    ids = prepared["image"].map(image_id)
    prepared["split"] = ids.map(existing["split"]).fillna("train")
    prepared["image"] = ids.map(existing["image"]).fillna(prepared["image"])

    # Keep the original held-out photos and captions for comparable evaluation.
    train = prepared.loc[prepared["split"] == "train", ["image", "caption", "image_path", "split"]]
    held_out = flickr8k.loc[flickr8k["split"].isin(["validation", "test"])].copy()
    held_out["image_path"] = "raw/Images/" + held_out["image"]
    combined = pd.concat([train, held_out], ignore_index=True)
    splits = combined[["image", "split"]].drop_duplicates().sort_values("image")
    processed_dir = data_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    combined[["image", "caption", "image_path"]].to_csv(
        processed_dir / "flickr30k_captions.csv", index=False
    )
    splits.to_csv(processed_dir / "flickr30k_image_splits.csv", index=False)

    vocab = Vocabulary.build(train["caption"], min_freq=2)
    vocab.save(data_dir.parent / "artifacts/flickr30k_vocabulary.json")
    print(f"Recovered annotation rows: {int(malformed.sum())}")
    print(splits["split"].value_counts().to_string())
    print(f"Vocabulary size: {len(vocab)}")


def load_flickr30k(data_dir: str | Path) -> pd.DataFrame:
    data_dir = Path(data_dir)
    captions_path = data_dir / "processed/flickr30k_captions.csv"
    if not captions_path.exists():
        raise FileNotFoundError("Prepare Flickr30k first with python -m data_processing.flickr30k")
    captions = pd.read_csv(captions_path)
    splits = pd.read_csv(data_dir / "processed/flickr30k_image_splits.csv")
    if set(captions["image"]) != set(splits["image"]):
        raise ValueError("Flickr30k captions and saved split assignments disagree.")
    dataset = captions.merge(splits, on="image", how="left", validate="many_to_one")
    if not dataset["split"].isin(["train", "validation", "test"]).all():
        raise ValueError("Found an invalid Flickr30k split assignment.")

    original = load_flickr8k(data_dir)
    held_out = original.loc[original["split"].isin(["validation", "test"])]
    held_out_ids = set(held_out["image"].map(image_id))
    train_ids = set(dataset.loc[dataset["split"] == "train", "image"].map(image_id))
    if train_ids & held_out_ids:
        raise ValueError("Flickr30k training includes a held-out Flickr8k image.")
    columns = ["image", "caption", "split"]
    expected = held_out[columns].sort_values(columns).reset_index(drop=True)
    actual = dataset.loc[dataset["split"] != "train", columns].sort_values(columns).reset_index(drop=True)
    if not actual.equals(expected):
        raise ValueError("The held-out images or reference captions differ from Flickr8k.")
    return dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data")
    prepare_flickr30k(parser.parse_args().data_dir)
