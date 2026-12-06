"""Data loading and processing utilities.

This module intentionally keeps I/O (CSV loading) separate from pure data
transformations (train/validation split) to improve testability and reuse.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Optional, TypeAlias

import pandas as pd
from sklearn.model_selection import train_test_split

from src.logger import get_logger

logger = get_logger(__name__)

PathLike: TypeAlias = str | os.PathLike[str]


@dataclass(frozen=True, slots=True)
class TrainValSplitConfig:
    """Configuration for a train/validation split."""

    val_size: float = 0.2
    random_state: Optional[int] = None
    shuffle: bool = True

    def validate(self) -> None:
        if not (0.0 < self.val_size < 1.0):
            raise ValueError(f"val_size must be in (0, 1), got {self.val_size}")


def load_reference_data(filepath: PathLike = "reference.csv") -> pd.DataFrame:
    """Load reference data from a CSV file."""
    path = Path(filepath)
    logger.info(f"Loading reference data from {path}")
    return pd.read_csv(path)


def _coerce_dataframe(data: pd.DataFrame | PathLike) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data
    return load_reference_data(data)


def split_train_validation(
    data: pd.DataFrame | PathLike = "reference.csv",
    val_size: float = 0.2,
    random_state: Optional[int] = None,
    shuffle: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split reference data into train and validation sets.

    Args:
        data: A DataFrame to split, or a path to a CSV file to load.
        val_size: Fraction of data reserved for validation.
        random_state: Random seed for reproducibility.
        shuffle: Whether to shuffle before splitting.

    Returns:
        (train_df, val_df), both re-indexed from 0.
    """
    config = TrainValSplitConfig(
        val_size=val_size, random_state=random_state, shuffle=shuffle
    )
    config.validate()

    df = _coerce_dataframe(data)
    train_df, val_df = train_test_split(
        df,
        test_size=config.val_size,
        random_state=config.random_state,
        shuffle=config.shuffle,
    )

    logger.info(f"Train set: {len(train_df)} samples")
    logger.info(f"Validation set: {len(val_df)} samples")

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)
