import argparse
import logging

from production_app.data import inspect_data, load_data, split_data
from production_app.evaluation import evaluate_model
from production_app.logging_config import setup_logging
from production_app.model_service import load_model, predict, save_model
from production_app.training import create_model_pipeline, train_model

logger = logging.getLogger(__name__)


def train_and_evaluate() -> None:
    """Train, evaluate, save, and test the model pipeline."""
    logger.info("Training workflow started")

    features, target = load_data()
    inspect_data(features, target)

    X_train, X_test, y_train, y_test = split_data(features, target)

    model = create_model_pipeline()
    model = train_model(model, X_train, y_train)

    results = evaluate_model(model, X_test, y_test)

    save_model(model)

    logger.info("Model reloading test started")
    loaded_model = load_model()

    predictions = predict(loaded_model, X_test.head(5))

    logger.info("Sample predictions: %s", predictions)
    logger.info("Final accuracy: %.4f", results["accuracy"])


def predict_only() -> None:
    """Load the saved model and generate predictions without training."""
    logger.info("Prediction-only workflow started")

    features, target = load_data()
    _, X_test, _, _ = split_data(features, target)

    model = load_model()
    predictions = predict(model, X_test.head(5))

    logger.info("Sample predictions: %s", predictions)


def main() -> None:
    """Run the selected machine learning workflow."""
    parser = argparse.ArgumentParser(
        description="Production machine learning application"
    )
    parser.add_argument(
        "--predict-only",
        action="store_true",
        help="Load the saved model and predict without training",
    )
    args = parser.parse_args()

    setup_logging()
    logger.info("Application started")

    if args.predict_only:
        predict_only()
    else:
        train_and_evaluate()

    logger.info("Application completed successfully")


if __name__ == "__main__":
    main()
