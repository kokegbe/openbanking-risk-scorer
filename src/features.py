import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "avg_monthly_income",
    "income_volatility_cv",
    "essential_to_income_ratio",
    "discretionary_to_income_ratio",
    "net_cash_buffer_avg",
    "recent_3m_cash_buffer_trend",
    "gambling_spend_ratio",
    "returned_dd_count",
]


def build_user_features(tx_df: pd.DataFrame) -> pd.DataFrame:
    """Transforms raw Open Banking transaction logs into model-ready user features."""
    df = tx_df.copy()
    df["abs_amount"] = df["amount"].abs()

    # Monthly aggregations per user
    monthly = (
        df.pivot_table(
            index=["user_id", "month"],
            columns="category",
            values="abs_amount",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reset_index()
    )

    for col in ["income", "rent_bills", "groceries", "discretionary", "gambling", "returned_dd"]:
        if col not in monthly.columns:
            monthly[col] = 0.0

    monthly["essential_spend"] = monthly["rent_bills"] + monthly["groceries"]
    monthly["total_outflow"] = (
        monthly["essential_spend"]
        + monthly["discretionary"]
        + monthly["gambling"]
        + monthly["returned_dd"]
    )
    monthly["net_cashflow"] = monthly["income"] - monthly["total_outflow"]

    features = []
    for user_id, grp in monthly.groupby("user_id", sort=False):
        grp = grp.sort_values("month")
        avg_inc = grp["income"].mean()
        inc_std = grp["income"].std(ddof=0)
        inc_cv = inc_std / (avg_inc + 1e-6)

        essential_ratio = grp["essential_spend"].sum() / (grp["income"].sum() + 1e-6)
        discretionary_ratio = grp["discretionary"].sum() / (grp["income"].sum() + 1e-6)
        gambling_ratio = grp["gambling"].sum() / (grp["income"].sum() + 1e-6)
        returned_dd_count = (grp["returned_dd"] > 0).sum()

        net_buffer_avg = grp["net_cashflow"].mean()
        # Compare last 3 months vs earlier 3 months to detect deteriorating cashflow
        recent_buffer = grp.tail(3)["net_cashflow"].mean()
        earlier_buffer = grp.head(3)["net_cashflow"].mean()
        buffer_trend = recent_buffer - earlier_buffer

        features.append({
            "user_id": user_id,
            "avg_monthly_income": round(float(avg_inc), 2),
            "income_volatility_cv": round(float(inc_cv), 4),
            "essential_to_income_ratio": round(float(essential_ratio), 4),
            "discretionary_to_income_ratio": round(float(discretionary_ratio), 4),
            "net_cash_buffer_avg": round(float(net_buffer_avg), 2),
            "recent_3m_cash_buffer_trend": round(float(buffer_trend), 2),
            "gambling_spend_ratio": round(float(gambling_ratio), 4),
            "returned_dd_count": int(returned_dd_count),
        })

    return pd.DataFrame(features)
