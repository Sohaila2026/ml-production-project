"""Run with: uv run python run.py train
OR: uv run python run.py predict
"""

import logging
import sys

from production_app.logging_config import setup_logging
from production_app.main import main


def run() -> int:
    setup_logging()

    if len(sys.argv) != 2:
        logging.error("Use: uv run python run.py train OR uv run python run.py predict")
        return 1

    return main(sys.argv[1])


if __name__ == "__main__":
    raise SystemExit(run())
