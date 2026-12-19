import logging

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from production_app.config import settings

logger = logging.getLogger(__name__)


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load the Breast Cancer Wisconsin dataset."""
    logger.info("Loading Breast Cancer dataset")

    dataset = load_breast_cancer(as_frame=True)

    features = dataset.data
    target = dataset.target

    logger.info(
        "Dataset loaded successfully: %s rows, %s features",
        features.shape[0],
        features.shape[1],
    )

    return features, target


def inspect_data(
    features: pd.DataFrame,
    target: pd.Series,
) -> None:
    """Log basic information about the dataset."""
    logger.info("Features shape: %s", features.shape)
    logger.info("Target distribution:\n%s", target.value_counts())
    logger.info("Missing values: %s", features.isnull().sum().sum())


def split_data(
    features: pd.DataFrame,
    target: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split data into training and testing sets."""
    logger.info("Splitting dataset into training and testing sets")

    return train_test_split(
        features,
        target,
        test_size=settings.test_size,
        random_state=settings.random_state,
        stratify=target,
    )
