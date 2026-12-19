"""Save, load, and predict using the trained model."""

import logging

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from production_app.config import settings

logger = logging.getLogger(__name__)


def save_model(model: Pipeline) -> None:
    """Save the fitted model pipeline."""
    try:
        settings.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, settings.model_path)
        logger.info("Model saved successfully to %s", settings.model_path)

    except OSError:
        logger.exception("Failed to save model")
        raise


def load_model() -> Pipeline:
    """Load a previously saved model pipeline."""
    try:
        if not settings.model_path.exists():
            raise FileNotFoundError(
                f"Model not found. Run 'train' first: {settings.model_path}"
            )

        model = joblib.load(settings.model_path)

        logger.info("Model loaded successfully from %s", settings.model_path)
        return model

    except OSError, ValueError, EOFError:
        logger.exception("Failed to load model")
        raise


def predict(model: Pipeline, features: pd.DataFrame) -> int:
    """Generate a prediction for one sample."""
    if len(features) != 1:
        raise ValueError("Prediction requires exactly one sample.")

    logger.info("Generating prediction")

    prediction = int(model.predict(features)[0])

    logger.info("Prediction generated successfully: %d", prediction)

    return prediction
