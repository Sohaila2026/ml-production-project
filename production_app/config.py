from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


MODEL_PATH = BASE_DIR / "models" / "classification_pipeline.joblib"

TEST_SIZE = 0.2
RANDOM_STATE = 42

ENVIRONMENT = "development"
LOG_LEVEL = "INFO"
