import numpy as np
import pandas as pd


def generate_open_banking_data(n_users: int = 1500, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    tx_records = []
    labels = []

    categories = ["income", "rent_bills", "groceries", "discretionary", "gambling", "returned_dd"]

    for user_id in range(1, n_users + 1):
        base_income = rng.normal(2600, 650)
        base_income = max(1200, base_income)
        income_volatility = rng.uniform(0.02, 0.35)
        risk_propensity = rng.beta(2, 6)

        total_returned_dd = 0
        total_gambling = 0.0

        for month in range(1, 7):
            # Monthly salary inflow
            monthly_inc = max(800, rng.normal(base_income, base_income * income_volatility))
            tx_records.append({
                "user_id": f"USR_{user_id:04d}",
                "month": month,
                "category": "income",
                "amount": round(monthly_inc, 2)
            })

            # Essential bills
            rent = base_income * rng.uniform(0.32, 0.48)
            tx_records.append({
                "user_id": f"USR_{user_id:04d}",
                "month": month,
                "category": "rent_bills",
                "amount": round(-rent, 2)
            })

            # Groceries
            groceries = rng.uniform(220, 480)
            tx_records.append({
                "user_id": f"USR_{user_id:04d}",
                "month": month,
                "category": "groceries",
                "amount": round(-groceries, 2)
            })

            # Discretionary & Gambling driven by risk_propensity
            discretionary = base_income * rng.uniform(0.10, 0.35) * (1 + risk_propensity)
            tx_records.append({
                "user_id": f"USR_{user_id:04d}",
                "month": month,
                "category": "discretionary",
                "amount": round(-discretionary, 2)
            })

            if rng.random() < risk_propensity * 1.4:
                gamble_amt = rng.uniform(50, 500) * (1 + risk_propensity)
                total_gambling += gamble_amt
                tx_records.append({
                    "user_id": f"USR_{user_id:04d}",
                    "month": month,
                    "category": "gambling",
                    "amount": round(-gamble_amt, 2)
                })

            if rng.random() < risk_propensity * 0.9:
                total_returned_dd += 1
                tx_records.append({
                    "user_id": f"USR_{user_id:04d}",
                    "month": month,
                    "category": "returned_dd",
                    "amount": -25.0
                })

        # Ground-truth default probability driven by realistic financial distress signals
        logit = (
            -2.4
            + 2.8 * income_volatility
            + 0.65 * total_returned_dd
            + 0.0012 * total_gambling
            + rng.normal(0, 0.35)
        )
        prob_default = 1 / (1 + np.exp(-logit))
        default_12m = int(rng.random() < prob_default)

        labels.append({"user_id": f"USR_{user_id:04d}", "default_12m": default_12m})

    return pd.DataFrame(tx_records), pd.DataFrame(labels)


if __name__ == "__main__":
    tx_df, labels_df = generate_open_banking_data()
    tx_df.to_csv("data/transactions.csv", index=False)
    labels_df.to_csv("data/labels.csv", index=False)
    print(f"Generated {len(tx_df)} transactions for {len(labels_df)} users. Default rate: {labels_df['default_12m'].mean():.2%}")
