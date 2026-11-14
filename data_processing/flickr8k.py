from pathlib import Path

import pandas as pd


def load_flickr8k(data_dir: str | Path) -> pd.DataFrame:
    """Load Flickr8k captions and their saved image-level split assignments."""
    data_dir = Path(data_dir)

    captions = pd.read_csv(
        data_dir / "raw" / "captions.txt",
        usecols=["image", "caption"],
    )
    image_splits = pd.read_csv(
        data_dir / "processed" / "image_splits.csv",
        usecols=["image", "split"],
    )

    dataset = captions.merge(
        image_splits,
        on="image",
        how="left",
        validate="many_to_one",
    )

    missing_images = dataset.loc[dataset["split"].isna(), "image"].nunique()
    if missing_images:
        raise ValueError(
            f"{missing_images} captioned images are missing a split assignment."
        )

    return dataset