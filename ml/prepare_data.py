"""Prepare clean, deduplicated train/val/test CSVs from data(1).zip."""

import os
import io
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .paths import DATA

ZIP_PATH = Path(os.getenv("PROMPTGUARD_DATA_ZIP", DATA / "data(1).zip"))
OUT_DIR = DATA / "processed"

# Cap oversized single-domain benign datasets so the model doesn't overfit to math/API text.
BENIGN_SOURCE_CAPS = {
    "parsed_ArtOfProblemSolving.csv": 500,
    "benchmark_1500.csv": 500,
}
RANDOM_STATE = 42


def load_split(zip_path: Path, split: str) -> pd.DataFrame:
    """Load all non-empty CSV and Parquet files for a split ('train' or 'test')."""
    frames = []
    prefix = f"data/{split}/"

    with zipfile.ZipFile(zip_path) as zf:
        for info in sorted(zf.infolist(), key=lambda x: x.filename):
            if not info.filename.startswith(prefix) or info.is_dir() or info.file_size == 0:
                continue

            raw = zf.read(info.filename)
            if info.filename.endswith(".csv"):
                df = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
            elif info.filename.endswith(".parquet"):
                df = pd.read_parquet(io.BytesIO(raw))
            else:
                continue

            if "text" not in df.columns or "label" not in df.columns:
                print(f"Skipping {info.filename}: missing text/label columns ({list(df.columns)})")
                continue

            df = df[["text", "label"]].dropna().copy()
            df["text"] = df["text"].astype(str).str.strip()
            df = df[df["text"].str.len() > 0]
            df["label"] = df["label"].astype(int)
            df["source"] = Path(info.filename).name
            frames.append(df)

    return pd.concat(frames, ignore_index=True)


def cap_sources(df: pd.DataFrame, caps: dict[str, int]) -> pd.DataFrame:
    """Downsample specific oversized sources to prevent domain skew."""
    parts = []
    for source, group in df.groupby("source", sort=False):
        cap = caps.get(source)
        if cap is not None and len(group) > cap:
            group = group.sample(n=cap, random_state=RANDOM_STATE)
        parts.append(group)
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"Dataset archive not found: {ZIP_PATH}")

    raw_train = load_split(ZIP_PATH, "train")
    raw_test = load_split(ZIP_PATH, "test")

    # Deduplicate within each split.
    test_df = raw_test.drop_duplicates(subset=["text"]).reset_index(drop=True)
    train_df = raw_train.drop_duplicates(subset=["text"]).reset_index(drop=True)

    # Remove any test texts from train to prevent leakage (e.g. duplicate jailbreak.csv).
    test_texts = set(test_df["text"])
    leaked_count = train_df["text"].isin(test_texts).sum()
    train_df = train_df[~train_df["text"].isin(test_texts)].reset_index(drop=True)
    print(f"Removed {leaked_count} overlapping train/test rows.")

    # Balance oversized benign sources.
    train_df = cap_sources(train_df, BENIGN_SOURCE_CAPS)

    # Stratified 85/15 train/val split.
    train_split, val_split = train_test_split(
        train_df,
        test_size=0.15,
        stratify=train_df["label"],
        random_state=RANDOM_STATE,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_split.to_csv(OUT_DIR / "train.csv", index=False)
    val_split.to_csv(OUT_DIR / "val.csv", index=False)
    test_df.to_csv(OUT_DIR / "test.csv", index=False)

    print(f"Saved processed datasets to {OUT_DIR}/")
    print(f"  train.csv: {len(train_split)} rows | labels={train_split['label'].value_counts().to_dict()}")
    print(f"  val.csv:   {len(val_split)} rows | labels={val_split['label'].value_counts().to_dict()}")
    print(f"  test.csv:  {len(test_df)} rows | labels={test_df['label'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
