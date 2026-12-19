"""Manage application settings using environment variables."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    model_path: Path
    test_size: float
    random_state: int
    environment: str
    log_level: str


def load_settings() -> Settings:
    """Load application settings from the .env file."""
    load_dotenv(BASE_DIR / ".env")

    model_path = Path(os.getenv("MODEL_PATH", "models/classification_pipeline.joblib"))

    if not model_path.is_absolute():
        model_path = BASE_DIR / model_path

    return Settings(
        model_path=model_path,
        test_size=float(os.getenv("TEST_SIZE", "0.2")),
        random_state=int(os.getenv("RANDOM_STATE", "42")),
        environment=os.getenv("ENVIRONMENT", "development"),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
    )


settings = load_settings()
