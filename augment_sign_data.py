"""Expand the small landmark dataset into a larger balanced CSV.

This script keeps the original labels and generates synthetic landmark rows
by adding small noise and scale variations to the existing samples.
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "sign_data.csv"
BACKUP_FILE = BASE_DIR / "data" / "sign_data_original.csv"
TARGET_SAMPLES_PER_CLASS = 80
RANDOM_SEED = 42


def augment_row(row: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Create a slightly perturbed landmark sample from one row."""
    features = row.astype(np.float32).copy()

    scale = rng.uniform(0.92, 1.08)
    noise = rng.normal(0.0, 0.025, size=features.shape).astype(np.float32)

    # Keep the wrist anchored at zero after augmentation.
    features[3:] = (features[3:] * scale) + noise[3:]
    features[0:3] = 0.0
    features[3:] = np.clip(features[3:], -1.0, 1.0)
    return features


def main() -> None:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Missing dataset: {DATA_FILE}")

    df = pd.read_csv(DATA_FILE)
    if df.empty or "label" not in df.columns:
        raise ValueError("sign_data.csv is empty or missing the label column")

    feature_columns = [column for column in df.columns if column != "label"]
    counts = Counter(df["label"])
    rng = np.random.default_rng(RANDOM_SEED)

    original_df = df.copy()
    augmented_rows = [original_df]

    for label, group in df.groupby("label", sort=True):
        label_features = group[feature_columns].to_numpy(dtype=np.float32)
        if len(label_features) == 0:
            continue

        needed = max(0, TARGET_SAMPLES_PER_CLASS - len(label_features))
        generated = []
        for _ in range(needed):
            base_row = label_features[rng.integers(0, len(label_features))]
            generated.append(augment_row(base_row, rng))

        if generated:
            augmented = pd.DataFrame(generated, columns=feature_columns)
            augmented["label"] = label
            augmented_rows.append(augmented)

    expanded_df = pd.concat(augmented_rows, ignore_index=True)
    expanded_df = expanded_df.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)

    if not BACKUP_FILE.exists():
        original_df.to_csv(BACKUP_FILE, index=False)

    expanded_df.to_csv(DATA_FILE, index=False)

    expanded_counts = Counter(expanded_df["label"])
    print(f"Saved expanded dataset to {DATA_FILE}")
    print(f"Original rows: {len(original_df)}")
    print(f"Expanded rows: {len(expanded_df)}")
    print("Per-class counts:")
    for label in sorted(expanded_counts):
        print(f"  {label}: {expanded_counts[label]}")


if __name__ == "__main__":
    main()
