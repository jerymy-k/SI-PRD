# SI-PRD — Diabetes Risk Prediction (end-to-end MLOps)

Predicts a patient's **diabetes risk** from 8 clinical measurements, and serves the model through a **FastAPI** API and a **Streamlit** app. The whole lifecycle is automated: **Airflow** retrains the model every week, **MLflow** tracks the runs and holds the production model, and everything starts with **Docker Compose**.

## Highlights

- **Random Forest tuned with GridSearchCV** (94 % accuracy), trained on SMOTE-balanced data
- **Two pipelines in production**: a supervised risk classifier and a K-Means clustering pipeline (k = 2) that groups patients by clinical profile
- **MLflow Model Registry**: the API always loads the pipelines tagged `@production`, with a local `bundle.joblib` as fallback
- **Weekly Airflow DAG**: `extract → preprocess → retrain & register → reload API`, so a new model goes live without restarting anything
- **Validated API**: Pydantic ranges for every clinical field, physiological zeros treated as missing values, and a clear 422 error when there is not enough data to predict

## Architecture

```
data/raw ──► Airflow DAG (weekly) ──► src/train.py ──► MLflow (tracking + registry @production)
                                                              │
                                    FastAPI /predict ◄────────┘  ◄── Streamlit UI
```

| Service | Port | Role |
|---|---|---|
| MLflow | 5000 | Experiment tracking and Model Registry |
| API (FastAPI) | 8000 | `/predict`, `/health`, `/reload` |
| Streamlit | 8501 | Form for clinicians, calls the API |
| Airflow | 8080 | Weekly retraining DAG `retrain_diabetes_model` |

## ML pipeline (`src/`)

| Module | What it does |
|---|---|
| `preprocessing.py` | Loads the data, replaces physiological zeros (Glucose, BloodPressure, SkinThickness, Insulin, BMI) with NaN, **KNN imputation**, **StandardScaler** |
| `clustering.py` | **K-Means (k = 2)** and assignment of "risque élevé / risque faible" from clinical thresholds (e.g. Glucose > 126, BMI > 30) |
| `classification.py` | Train/test split, **SMOTE**, Logistic Regression / Decision Tree / Random Forest baselines, **GridSearchCV** on the Random Forest |
| `pipeline.py` | Builds the scikit-learn inference pipelines and exports them |
| `mlflow_utils.py` | Logs parameters, metrics and models, and registers the pipelines in the Model Registry |
| `train.py` | Entry point that runs the whole training, used by Airflow |

## API

```http
POST /predict
{
  "Pregnancies": 2, "Glucose": 148, "BloodPressure": 72, "SkinThickness": 35,
  "Insulin": 0, "BMI": 33.6, "DiabetesPedigreeFunction": 0.627, "Age": 50
}
```

```json
{ "risk_category": "...", "probability_high_risk": 0.0, "cluster": 0, "cluster_risk": "..." }
```

`GET /health` returns the model source (MLflow version or local bundle). `POST /reload` loads the latest production model after a retraining.

## Run it

```bash
docker compose up --build
```

Then open the API docs at http://localhost:8000/docs, the app at http://localhost:8501, MLflow at http://localhost:5000 and Airflow at http://localhost:8080.

To train locally without Docker:

```bash
pip install -r requirements.txt
python -m src.train
uvicorn app.main:app --reload
```

## Tech stack

Python · pandas · scikit-learn · imbalanced-learn (SMOTE) · MLflow · Apache Airflow · FastAPI · Pydantic · Streamlit · Docker Compose

## Author

**Mohamed Elkerymy** — [Portfolio](https://elkerymy.me) · [LinkedIn](https://www.linkedin.com/in/mohamed-elkerymy) · [GitHub](https://github.com/jerymy-k)
