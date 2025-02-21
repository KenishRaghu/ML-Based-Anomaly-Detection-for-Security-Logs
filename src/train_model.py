"""Train Isolation Forest for anomaly detection and compare baseline vs engineered features."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from feature_engineering import add_behavioral_features, baseline_matrix, enriched_matrix

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "security_logs.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)


def _fit_eval(X, y):
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    clf = IsolationForest(
        n_estimators=200, contamination=0.05, random_state=42
    ).fit(Xs)
    preds = (clf.predict(Xs) == -1).astype(int)
    return clf, scaler, {
        "precision": precision_score(y, preds),
        "recall": recall_score(y, preds),
        "f1": f1_score(y, preds),
    }


def main():
    df = pd.read_csv(DATA, parse_dates=["timestamp"])
    df = add_behavioral_features(df)
    y = df["label"].to_numpy()

    # Baseline: raw features only
    _, _, base_metrics = _fit_eval(baseline_matrix(df), y)

    # Enriched: + behavioral/statistical features
    clf, scaler, enr_metrics = _fit_eval(enriched_matrix(df), y)

    lift = (enr_metrics["f1"] - base_metrics["f1"]) / max(base_metrics["f1"], 1e-9) * 100

    report = {
        "baseline": base_metrics,
        "enriched": enr_metrics,
        "f1_improvement_pct": round(lift, 2),
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    joblib.dump({"model": clf, "scaler": scaler}, MODEL_DIR / "iforest.joblib")

    print(json.dumps(report, indent=2))
    print(f"\nSaved model to {MODEL_DIR/'iforest.joblib'}")


if __name__ == "__main__":
    main()
