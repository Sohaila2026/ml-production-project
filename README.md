
# From Notebook to Production Python

## Project Overview

This project demonstrates how to transform a machine learning experiment developed in a Jupyter Notebook into a structured and reusable Python application.

The project uses the Breast Cancer Wisconsin dataset and a Logistic Regression classifier to build a complete machine learning pipeline.

## Dataset

- Dataset: Breast Cancer Wisconsin
- Source: Scikit-learn built-in dataset
- Number of samples: 569
- Number of features: 30
- Target classes: Malignant and Benign

## Technologies Used

- Python
- Scikit-learn
- Pandas
- NumPy
- Joblib
- Matplotlib
- Seaborn
- Jupyter Notebook
- uv
- python-dotenv
- Ruff
- Black
- pre-commit
- Git

## Project Structure

```text
ml-production-project/
│
├── notebooks/
│   └── 01_exploration.ipynb
│
├── production_app/
│   ├── __init__.py
│   ├── config.py
│   ├── logging_config.py
│   ├── data.py
│   ├── preprocessing.py
│   ├── training.py
│   ├── evaluation.py
│   ├── model_service.py
│   └── main.py
│
├── models/
├── run.py
├── .env.example
├── .gitignore
├── .pre-commit-config.yaml
├── pyproject.toml
├── uv.lock
└── README.md
```

## Machine Learning Workflow

The application follows these steps:

1. Load the dataset.
2. Inspect the data.
3. Split the dataset into training and testing sets.
4. Create a preprocessing and classification pipeline.
5. Train the Logistic Regression model.
6. Evaluate model performance.
7. Save the fitted pipeline using Joblib.
8. Load the saved model.
9. Generate predictions using the loaded model.

## Data Preprocessing

The preprocessing pipeline includes:

- SimpleImputer using the median strategy.
- StandardScaler for feature scaling.

Preprocessing is fitted only on the training data through the Scikit-learn Pipeline to prevent data leakage.

## Model Performance

The Logistic Regression model achieved:

- Accuracy: 98.25%
- Precision (Malignant): 0.98
- Recall (Malignant): 0.98
- F1-score (Malignant): 0.98
- Precision (Benign): 0.99
- Recall (Benign): 0.99
- F1-score (Benign): 0.99

## Installation

Make sure Python and uv are installed.

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd ml-production-project
```

Install dependencies:

```bash
uv sync
```

Create your environment configuration file:

```powershell
Copy-Item .env.example .env
```

The `.env` file contains application settings such as:

- `MODEL_PATH`
- `TEST_SIZE`
- `RANDOM_STATE`
- `ENVIRONMENT`
- `LOG_LEVEL`

## Running the Application

### Training and Evaluation

Run the training workflow:

```bash
uv run python run.py train
```

This command loads the dataset, splits the data, trains the model, evaluates its performance, and saves the fitted pipeline.

### Prediction Only

After training and saving the model, run:

```bash
uv run python run.py predict
```

This command loads the saved model and generates a prediction without retraining.

If the model file does not exist, the application displays a clear error message instructing the user to train the model first.

## Configuration Management

Application settings are managed through environment variables using `python-dotenv`.

The `Settings` dataclass provides typed and immutable configuration settings.

The `.env.example` file provides a template for environment configuration.

## Code Quality

The project uses:

- Ruff for linting and formatting.
- Black for code formatting.
- pre-commit for automated code quality checks.

Run Ruff linting:

```bash
uv run ruff check .
```

Run Ruff formatting:

```bash
uv run ruff format .
```

Run Black formatting:

```bash
uv run black .
```

Run pre-commit hooks:

```bash
uv run pre-commit run --all-files
```

## Reproducibility

Dependencies are managed using uv. The `pyproject.toml` and `uv.lock` files help maintain a reproducible development environment.

## Important Note

This project is developed for educational purposes only. The model is not clinically validated and must not be used for medical diagnosis or clinical decision-making.
