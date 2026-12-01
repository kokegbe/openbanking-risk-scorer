from contextlib import asynccontextmanager
from typing import Literal
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.features import FEATURE_COLUMNS, build_user_features

MODEL_PATH = "models/risk_model.joblib"
ml_artifacts: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load serialized model artifact once at startup rather than per request."""
    try:
        ml_artifacts["bundle"] = joblib.load(MODEL_PATH)
    except FileNotFoundError as exc:
        raise RuntimeError(f"Model artifact not found at {MODEL_PATH}. Run src.train first.") from exc
    yield
    ml_artifacts.clear()


app = FastAPI(
    title="Open Banking Credit & Affordability Risk API",
    description="Production microservice scoring Open Banking transaction streams for 12-month default risk.",
    version="1.0.0",
    lifespan=lifespan,
)


# --- Strict Pydantic Input & Output Schemas ---
class TransactionItem(BaseModel):
    month: int = Field(..., ge=1, le=24, description="Month index (e.g., 1 to 6)")
    category: Literal[
        "income", "rent_bills", "groceries", "discretionary", "gambling", "returned_dd"
    ]
    amount: float = Field(..., description="Transaction amount (+ for inflow, - for outflow)")


class PredictionRequest(BaseModel):
    user_id: str = Field(..., min_length=3, examples=["USR_9001"])
    transactions: list[TransactionItem] = Field(..., min_length=1)


class PredictionResponse(BaseModel):
    user_id: str
    model_version: str
    default_probability: float
    risk_tier: Literal["LOW", "MEDIUM", "HIGH"]
    reason_codes: list[str]
    engineered_features: dict[str, float | int]


def _generate_reason_codes(row: pd.Series) -> list[str]:
    """Generate FCA-aligned human-readable explanation codes from engineered features."""
    reasons = []
    if row["returned_dd_count"] >= 2:
        reasons.append(f"Multiple returned direct debits detected ({int(row['returned_dd_count'])} months)")
    if row["income_volatility_cv"] > 0.20:
        reasons.append(f"High month-to-month income volatility (CV={row['income_volatility_cv']:.2f})")
    if row["gambling_spend_ratio"] > 0.05:
        reasons.append(f"Elevated gambling spend relative to income ({row['gambling_spend_ratio']:.1%})")
    if row["net_cash_buffer_avg"] < 150:
        reasons.append(f"Thin average monthly net cash buffer (£{row['net_cash_buffer_avg']:.0f})")
    if row["recent_3m_cash_buffer_trend"] < -150:
        reasons.append("Deteriorating 3-month net cashflow trend")

    return reasons if reasons else ["Stable income and healthy net cashflow buffer"]


@app.get("/health")
def health_check() -> dict:
    bundle = ml_artifacts.get("bundle")
    return {
        "status": "healthy" if bundle else "unhealthy",
        "model_version": bundle["model_version"] if bundle else None,
        "validation_metrics": bundle["metrics"] if bundle else None,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_risk(payload: PredictionRequest) -> PredictionResponse:
    bundle = ml_artifacts.get("bundle")
    if not bundle:
        raise HTTPException(status_code=503, detail="Model artifact not loaded")

    # Convert validated Pydantic objects into DataFrame
    raw_rows = [
        {"user_id": payload.user_id, "month": tx.month, "category": tx.category, "amount": tx.amount}
        for tx in payload.transactions
    ]
    tx_df = pd.DataFrame(raw_rows)

    # Reuse exact training feature pipeline to guarantee zero training-serving skew
    feat_df = build_user_features(tx_df)
    X_infer = feat_df[FEATURE_COLUMNS]

    model = bundle["model"]
    prob = float(model.predict_proba(X_infer)[:, 1][0])

    if prob < 0.15:
        tier = "LOW"
    elif prob < 0.35:
        tier = "MEDIUM"
    else:
        tier = "HIGH"

    row_series = feat_df.iloc[0]
    reasons = _generate_reason_codes(row_series)

    return PredictionResponse(
        user_id=payload.user_id,
        model_version=bundle["model_version"],
        default_probability=round(prob, 4),
        risk_tier=tier,
        reason_codes=reasons,
        engineered_features=feat_df[FEATURE_COLUMNS].iloc[0].to_dict(),
    )
