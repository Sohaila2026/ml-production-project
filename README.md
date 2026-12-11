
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
- Ruff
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
8. Reload the saved model.
9. Generate predictions using the reloaded model.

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

## Running the Application

### Training and Evaluation

Run the complete workflow:

```bash
uv run python run.py
```

This command trains the model, evaluates it, saves the fitted pipeline, reloads it, and generates sample predictions.

### Prediction Only

After the model has been trained and saved, run:

```bash
uv run python run.py --predict-only
```

This mode loads the saved model and generates predictions without retraining.

## Code Quality

The project uses Ruff for linting and formatting and pre-commit hooks to check code before commits.

Run linting:

```bash
uv run ruff check .
```

Run formatting:

```bash
uv run ruff format .
```

Run pre-commit:

```bash
uv run pre-commit run --all-files
```

## Reproducibility

Dependencies are managed using uv. The `pyproject.toml` and `uv.lock` files help maintain a reproducible development environment.

## Important Note

This project is developed for educational purposes only. The model is not clinically validated and must not be used for medical diagnosis or clinical decision-making.
