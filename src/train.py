import json
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from src.features import FEATURE_COLUMNS, build_user_features


def train_and_evaluate() -> None:
    tx_df = pd.read_csv("data/transactions.csv")
    labels_df = pd.read_csv("data/labels.csv")

    feat_df = build_user_features(tx_df)
    dataset = feat_df.merge(labels_df, on="user_id", how="inner")

    X = dataset[FEATURE_COLUMNS]
    y = dataset["default_12m"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.05,
        max_depth=4,
        l2_regularization=1.0,
        random_state=42,
    )
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)[:, 1]
    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
        "brier_score": round(float(brier_score_loss(y_test, probs)), 4),
    }

    # Global permutation importance for auditability / explainability
    perm = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42)
    importances = {
        col: round(float(imp), 4)
        for col, imp in sorted(
            zip(FEATURE_COLUMNS, perm.importances_mean), key=lambda x: x[1], reverse=True
        )
    }

    artifact = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "metrics": metrics,
        "feature_importances": importances,
        "model_version": "v1.0.0",
    }

    joblib.dump(artifact, "models/risk_model.joblib")
    with open("models/metrics.json", "w") as f:
        json.dump({"metrics": metrics, "feature_importances": importances}, f, indent=2)

    print("Training complete. Validation Metrics:", metrics)
    print("Top Risk Drivers:", importances)


if __name__ == "__main__":
    train_and_evaluate()
