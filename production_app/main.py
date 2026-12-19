import logging

from production_app.data import load_data, split_data
from production_app.evaluation import evaluate_model
from production_app.model_service import load_model, predict, save_model
from production_app.training import create_model_pipeline, train_model

logger = logging.getLogger(__name__)


def train_workflow() -> None:
    """Train, evaluate, and save the model."""
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    model = create_model_pipeline()
    train_model(model, X_train, y_train)

    evaluate_model(model, X_test, y_test)
    save_model(model)

    logger.info("Training workflow completed successfully.")


def predict_workflow() -> None:
    """Load the saved model and predict one sample."""
    model = load_model()

    X, _ = load_data()
    sample = X.iloc[[0]]

    result = predict(model, sample)

    class_names = {0: "malignant", 1: "benign"}
    logger.info("Prediction result: %s", class_names[result])


def main(command: str) -> int:
    """Run the selected workflow and handle expected errors."""
    try:
        if command == "train":
            train_workflow()
        elif command == "predict":
            predict_workflow()
        else:
            logger.error("Invalid command. Use 'train' or 'predict'.")
            return 1

    except FileNotFoundError as error:
        logger.error("%s", error)
        return 1

    except (ValueError, OSError) as error:
        logger.exception("Application error: %s", error)
        return 1

    return 0
