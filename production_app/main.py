import logging

from production_app.data import inspect_data, load_data, split_data
from production_app.evaluation import evaluate_model
from production_app.logging_config import setup_logging
from production_app.model_service import load_model, predict, save_model
from production_app.training import create_model_pipeline, train_model

logger = logging.getLogger(__name__)


def main() -> None:
    """Run the complete machine learning workflow."""
    setup_logging()
    logger.info("Application started")

    # 1. Load data
    features, target = load_data()

    # 2. Inspect data
    inspect_data(features, target)

    # 3. Split data
    X_train, X_test, y_train, y_test = split_data(features, target)

    # 4. Create and train model pipeline
    model = create_model_pipeline()
    model = train_model(model, X_train, y_train)

    # 5. Evaluate model
    results = evaluate_model(model, X_test, y_test)

    # 6. Save fitted pipeline
    save_model(model)

    # 7. Reload saved model
    loaded_model = load_model()

    # 8. Predict using reloaded model
    predictions = predict(loaded_model, X_test.head(5))

    logger.info("Sample predictions: %s", predictions)
    logger.info("Final accuracy: %.4f", results["accuracy"])
    logger.info("Application completed successfully")


if __name__ == "__main__":
    main()
