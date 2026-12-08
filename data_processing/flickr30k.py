"""Prepare Flickr30k with custom image-level 80/10/10 splits (seed 42)."""

import argparse
from pathlib import Path

import pandas as pd

from .vocabulary import Vocabulary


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

    prepared = annotations.rename(columns={"image_name": "image", "comment": "caption"})
    prepared["image_path"] = "raw/flickr30k_images/flickr30k_images/" + prepared["image"]
    # Split unique images before attaching captions to prevent leakage.
    images = pd.Series(sorted(prepared["image"].unique())).sample(frac=1, random_state=42)
    train_count, validation_count = int(len(images) * 0.8), int(len(images) * 0.1)
    if min(train_count, validation_count, len(images) - train_count - validation_count) < 1:
        raise ValueError("Not enough Flickr30k images to create three nonempty splits.")
    splits = pd.DataFrame({"image": images.to_numpy(), "split": (
        ["train"] * train_count + ["validation"] * validation_count
        + ["test"] * (len(images) - train_count - validation_count)
    )}).sort_values("image")
    combined = prepared.merge(splits, on="image", validate="many_to_one")
    train = combined.loc[combined["split"] == "train"]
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

    if set(dataset["split"]) != {"train", "validation", "test"}:
        raise ValueError("Expected three nonempty Flickr30k splits.")
    if not dataset["image_path"].eq("raw/flickr30k_images/flickr30k_images/" + dataset["image"]).all():
        raise ValueError("Old Flickr30k preparation detected. Rerun python -m data_processing.flickr30k.")
    if not dataset.groupby("image").size().eq(5).all():
        raise ValueError("Expected five captions per Flickr30k image.")
    return dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data")
    prepare_flickr30k(parser.parse_args().data_dir)
