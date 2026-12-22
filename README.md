# Telecom Customer Churn Project

## Project overview

This project uses telecom customer records to estimate which customers may leave the service. It includes an exploratory and model-comparison workflow, a trained prediction API, automated API tests, and a Docker setup.

The analysis compares Logistic Regression, class-weighted Logistic Regression, class-weighted Random Forest, XGBoost, and Logistic Regression with SMOTE. The final notebook evaluation uses tuned XGBoost on the held-out test set. The API serves a separate class-weighted Logistic Regression pipeline and reports its performance on validation data.

[Open the notebook in Google Colab](https://colab.research.google.com/github/aaradhya2712/churn-project/blob/main/notebooks/EDA.ipynb)

## Project structure

```text
churn-project/
├── data/
│   └── task2_churn.csv          # Raw telecom churn data
├── notebooks/
│   └── EDA.ipynb                # Exploratory analysis and model evaluation notebook
├── src/
│   ├── preprocess.py            # Shared feature engineering
│   ├── train.py                 # Train API Logistic Regression and choose threshold
│   └── evaluate.py              # Report API model validation metrics
├── app/
│   ├── main.py                  # FastAPI endpoints
│   └── schemas.py               # Pydantic request validation
├── tests/
│   └── test_api.py              # API tests
├── artifacts/
│   ├── churn_pipeline.joblib    # Saved API model pipeline
│   └── threshold.json           # Saved decision threshold
├── Dockerfile
├── requirements.txt
└── README.md
```

## Data and modeling

The target column is `Churn`: `Yes` means the customer left and `No` means they stayed. Charge columns are converted to numeric values. Numeric fields are imputed and scaled; categorical fields are imputed and one-hot encoded. Feature engineering adds charges per tenure month, a support indicator, and tenure groups.

The data is stratified into **70% training, 15% validation, and 15% test** with `random_state=42`. Training fits models, validation supports model and threshold choices, and test is reserved for the notebook’s final XGBoost evaluation.

The tuned XGBoost test evaluation reported **0.308 precision** and **0.965 recall** at the selected threshold. In everyday terms, it found about 97 of every 100 customers who churned; about 31 of every 100 customers it flagged actually churned. These results describe the tuned XGBoost model only.

The API uses a separately trained class-weighted Logistic Regression model. Its threshold is selected on validation data by maximizing estimated outreach value using the project assumptions of $8,000 benefit for a contacted churner and $500 cost for each contacted customer. The saved threshold is **0.22**. `evaluate.py` reports validation metrics for this API model, so the notebook’s XGBoost test results remain the one final test report.

## Model tracking visuals

The following MLflow images show the experiment comparison and model registry staging completed during the project.

![MLflow experiment comparison](reports/images/mlflow_experiment_comparison.png)

![MLflow model registry staging](reports/images/mlflow_model_registry_staging.png)

![Evidently drift summary](reports/images/data_drift_summary.png)


*Two of 18 columns (11.1%) showed drift; this is below the 50% threshold for overall dataset drift.*

[View the interactive drift report](https://aaradhya2712.github.io/churn-project/reports/data_drift_report.html)

## Setup

Use Python 3.13. Open a terminal in the `churn-project` directory and create an environment:

```bash
python -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Train and evaluate the API model

Run from the `churn-project` directory:

```bash
python -m src.train
python -m src.evaluate
```

Training saves the pipeline and chosen threshold in `artifacts/`. Evaluation prints validation precision, recall, ROC-AUC, PR-AUC, and a confusion matrix.

## Run the API

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API provides:

- `GET /health` for a service health check.
- `POST /predict` for a churn probability, a `Yes` or `No` prediction, the threshold, and up to three contributing features with their direction.

Pydantic validates allowed category values and numeric ranges. Open `http://127.0.0.1:8000/docs` for interactive API documentation.

## Run the tests

The six API tests cover health, valid prediction, invalid category, missing input, negative tenure, and zero tenure:

```bash
python -m pytest -q
```

## Run with Docker

With Docker installed, build and start the service from the `churn-project` directory:

```bash
docker build -t churn-api .
docker run --rm -p 8000:8000 churn-api
```

Then visit `http://127.0.0.1:8000/docs`. The container serves the API on port 8000.

## Business recommendations

1. Prioritize customers above the chosen risk threshold, then measure which outreach methods lead to retention.
2. Review the customer’s top contributing factors before selecting a retention offer; use the score to guide staff rather than as a guaranteed explanation.
3. Track contact cost, customers retained, and outreach capacity over time. Revisit the threshold when costs, benefits, or capacity change.

## Limitations

Predictions are estimates, not guarantees. The reported XGBoost metrics describe one held-out sample and do not measure the API Logistic Regression model. Validation performance may differ from future outcomes. Feature contributions show patterns learned from data and do not prove why a particular customer leaves.
