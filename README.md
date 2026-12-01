# Open Banking Credit & Affordability Risk Scorer

An end-to-end production machine learning microservice that transforms raw Open Banking transaction streams into calibrated 12-month default probability scores, risk tiers, and human-readable regulatory reason codes.

Built to demonstrate production ML engineering principles—moving beyond exploratory notebooks into a type-validated, containerised, and CI-tested REST API service.

---

## 🏗️ System Architecture & Engineering Highlights

* **Zero Training-Serving Skew:** `src/features.py` encapsulates deterministic and rolling time-series cashflow feature engineering, imported identically by both offline training (`src/train.py`) and real-time inference (`src/api.py`).
* **Explainable Risk Decisioning:** Trains a calibrated `HistGradientBoostingClassifier` evaluated via ROC-AUC, Precision-Recall AUC, Brier Score, and global permutation importance, paired with deterministic rule-based reason codes (income volatility, net cash buffer trends, returned direct debits) aligned with FCA Consumer Duty explainability standards.
* **Production REST Microservice:** Served via **FastAPI** with strict **Pydantic** input/output schema validation, startup lifespan model caching, and a `/health` observability endpoint.
* **Automated Testing & CI/CD:** Verified via **Pytest** unit and integration tests (`tests/test_api.py`), containerised with a multi-layer **Docker** build, and automated via **GitHub Actions** (`.github/workflows/ci.yml`).

---

## 📂 Repository Structure

```text
openbanking-risk-scorer/
├── data/
│   └── generate_data.py        # Synthetic Open Banking transaction & default generator
├── models/
│   ├── risk_model.joblib       # Serialized model artifact & validation metadata
│   └── metrics.json            # Exported evaluation metrics & feature importances
├── src/
│   ├── features.py             # Shared feature engineering pipeline
│   ├── train.py                # Model training, calibration & permutation importance
│   └── api.py                  # FastAPI + Pydantic inference service
├── tests/
│   └── test_api.py             # Pytest suite (feature schema, /health, /predict, 422 validation)
├── .github/workflows/
│   └── ci.yml                  # GitHub Actions CI pipeline (train -> pytest -> docker build)
├── Dockerfile                  # Production container configuration
└── requirements.txt            # Pinned Python dependencies
```

---

## 🚀 Quickstart (Local Setup)

### 1. Install Dependencies
```bash
python -m pip install -r requirements.txt
```

### 2. Generate Data & Train Model Artifact
```bash
python data/generate_data.py
python -m src.train
```

### 3. Run the FastAPI Microservice
```bash
uvicorn src.api:app --reload
```
Once running, open **`http://127.0.0`** in your browser to interact with the live Swagger UI.

### 4. Run Automated Tests
```bash
python -m pytest -v
```

---

## 📡 Example API Request & Response

**Endpoint:** `POST /predict`

**Request Payload:**
```json
{
  "user_id": "USR_TEST_01",
  "transactions": [
    {"month": 1, "category": "income", "amount": 2400},
    {"month": 1, "category": "rent_bills", "amount": -1100},
    {"month": 1, "category": "gambling", "amount": -350},
    {"month": 1, "category": "returned_dd", "amount": -25},
    {"month": 2, "category": "income", "amount": 1800},
    {"month": 2, "category": "rent_bills", "amount": -1100},
    {"month": 2, "category": "returned_dd", "amount": -25}
  ]
}
```

**Response (`200 OK`):**
```json
{
  "user_id": "USR_TEST_01",
  "model_version": "v1.0.0",
  "default_probability": 0.4812,
  "risk_tier": "HIGH",
  "reason_codes": [
    "Multiple returned direct debits detected (2 months)",
    "Elevated gambling spend relative to income (8.3%)"
  ],
  "engineered_features": {
    "avg_monthly_income": 2100.0,
    "income_volatility_cv": 0.1429,
    "essential_to_income_ratio": 0.5238,
    "discretionary_to_income_ratio": 0.0,
    "net_cash_buffer_avg": 800.0,
    "recent_3m_cash_buffer_trend": 0.0,
    "gambling_spend_ratio": 0.0833,
    "returned_dd_count": 2
  }
}
```

---

## 🐳 Docker Deployment

```bash
docker build -t openbanking-risk-scorer .
docker run -p 8000:8000 openbanking-risk-scorer
```
