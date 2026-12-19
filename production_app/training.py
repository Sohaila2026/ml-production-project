import logging

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from production_app.config import settings
from production_app.preprocessing import create_preprocessor

logger = logging.getLogger(__name__)


def create_model_pipeline() -> Pipeline:
    """Create a complete preprocessing and classification pipeline."""
    return Pipeline(
        steps=[
            ("preprocessing", create_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=settings.random_state,
                ),
            ),
        ]
    )


def train_model(
    model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Pipeline:
    """Train the complete pipeline using training data only."""
    logger.info("Model training started")

    model.fit(X_train, y_train)

    logger.info("Model training completed successfully")

    return model
