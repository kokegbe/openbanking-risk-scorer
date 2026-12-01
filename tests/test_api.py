import pandas as pd
from fastapi.testclient import TestClient

from src.api import app
from src.features import FEATURE_COLUMNS, build_user_features


def test_feature_engineering_output_schema():
    sample_tx = pd.DataFrame([
        {"user_id": "USR_001", "month": 1, "category": "income", "amount": 3000.0},
        {"user_id": "USR_001", "month": 1, "category": "rent_bills", "amount": -1000.0},
        {"user_id": "USR_001", "month": 2, "category": "income", "amount": 3000.0},
        {"user_id": "USR_001", "month": 2, "category": "groceries", "amount": -400.0},
    ])
    features = build_user_features(sample_tx)
    assert len(features) == 1
    assert all(col in features.columns for col in FEATURE_COLUMNS)
    assert features.loc[0, "avg_monthly_income"] == 3000.0
    assert features.loc[0, "income_volatility_cv"] == 0.0


def test_api_health_and_prediction():
    with TestClient(app) as client:
        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["status"] == "healthy"

        payload = {
            "user_id": "USR_TEST_99",
            "transactions": [
                {"month": 1, "category": "income", "amount": 2200.0},
                {"month": 1, "category": "rent_bills", "amount": -1100.0},
                {"month": 1, "category": "returned_dd", "amount": -25.0},
                {"month": 2, "category": "income", "amount": 1700.0},
                {"month": 2, "category": "returned_dd", "amount": -25.0},
            ],
        }
        pred_res = client.post("/predict", json=payload)
        assert pred_res.status_code == 200
        body = pred_res.json()
        assert 0.0 <= body["default_probability"] <= 1.0
        assert body["risk_tier"] in {"LOW", "MEDIUM", "HIGH"}
        assert len(body["reason_codes"]) >= 1


def test_api_rejects_invalid_category():
    with TestClient(app) as client:
        bad_payload = {
            "user_id": "USR_BAD",
            "transactions": [{"month": 1, "category": "unknown_category", "amount": 100.0}],
        }
        res = client.post("/predict", json=bad_payload)
        assert res.status_code == 422
