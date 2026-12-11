import logging

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from production_app.config import MODEL_PATH

logger = logging.getLogger(__name__)


def save_model(model: Pipeline) -> None:
    """Save the fitted model pipeline."""
    try:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        logger.info("Model saved successfully to %s", MODEL_PATH)
    except OSError:
        logger.exception("Failed to save model")
        raise


def load_model() -> Pipeline:
    """Load a previously saved model pipeline."""
    try:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

        model = joblib.load(MODEL_PATH)
        logger.info("Model loaded successfully from %s", MODEL_PATH)

        return model

    except OSError, ValueError:
        logger.exception("Failed to load model")
        raise


def predict(
    model: Pipeline,
    features: pd.DataFrame,
) -> pd.Series:
    """Generate predictions using the loaded model."""
    logger.info("Generating predictions")

    predictions = model.predict(features)

    logger.info("Predictions generated successfully")

    return pd.Series(predictions, index=features.index)
