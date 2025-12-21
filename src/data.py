"""
Data loading and processing utilities for AIMO Competition Solution.
"""

from typing import Tuple, Union

import pandas as pd
from sklearn.model_selection import train_test_split

from src.logger import get_logger

logger = get_logger(__name__)


def load_reference_data(filepath: str = "reference.csv") -> pd.DataFrame:
    """
    Load reference data from CSV file.
    
    Args:
        filepath: Path to CSV file
        
    Returns:
        DataFrame with problem data
    """
    logger.info(f"Loading reference data from {filepath}")
    return pd.read_csv(filepath)


def split_train_validation(
    data: Union[pd.DataFrame, str] = "reference.csv",
    val_size: float = 0.2,
    random_state: int = None,
    shuffle: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split reference data into train and validation sets.
    
    Args:
        data: DataFrame or path to CSV file
        val_size: Fraction of data for validation (default: 0.2)
        random_state: Random seed for reproducibility
        shuffle: Whether to shuffle before splitting
        
    Returns:
        Tuple of (train_df, val_df)
    """
    if isinstance(data, str):
        data = load_reference_data(data)
    
    train_df, val_df = train_test_split(
        data,
        test_size=val_size,
        random_state=random_state,
        shuffle=shuffle
    )
    
    logger.info(f"Train set: {len(train_df)} samples")
    logger.info(f"Validation set: {len(val_df)} samples")
    
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)
