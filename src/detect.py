"""Score new logs with the trained model and emit flagged events."""
from pathlib import Path

import joblib
import pandas as pd

from feature_engineering import add_behavioral_features, enriched_matrix

ROOT = Path(__file__).resolve().parent.parent


def detect(csv_path: Path, out_path: Path):
    bundle = joblib.load(ROOT / "models" / "iforest.joblib")
    df = add_behavioral_features(pd.read_csv(csv_path, parse_dates=["timestamp"]))
    X = bundle["scaler"].transform(enriched_matrix(df))
    df["anomaly_score"] = -bundle["model"].score_samples(X)
    df["is_anomaly"] = (bundle["model"].predict(X) == -1).astype(int)
    flagged = df[df["is_anomaly"] == 1].sort_values("anomaly_score", ascending=False)
    flagged.to_csv(out_path, index=False)
    print(f"Flagged {len(flagged)} / {len(df)} events -> {out_path}")


if __name__ == "__main__":
    detect(ROOT / "data" / "security_logs.csv", ROOT / "data" / "flagged.csv")
