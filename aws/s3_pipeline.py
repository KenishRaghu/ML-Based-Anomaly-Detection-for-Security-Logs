"""Scalable AWS data pipeline: pull logs from S3, score, push flagged events back.

Runs inside the Docker container. Falls back to local paths if AWS env vars are unset,
so the same image works in dev and prod.
"""
import os
from pathlib import Path

import boto3
import pandas as pd

from src.feature_engineering import add_behavioral_features, enriched_matrix
import joblib

ROOT = Path(__file__).resolve().parent.parent
BUCKET = os.getenv("S3_BUCKET")
INPUT_KEY = os.getenv("S3_INPUT_KEY", "raw/security_logs.csv")
OUTPUT_KEY = os.getenv("S3_OUTPUT_KEY", "flagged/anomalies.csv")


def _read_input():
    if not BUCKET:
        return pd.read_csv(ROOT / "data" / "security_logs.csv", parse_dates=["timestamp"])
    s3 = boto3.client("s3")
    local = ROOT / "data" / "_input.csv"
    s3.download_file(BUCKET, INPUT_KEY, str(local))
    return pd.read_csv(local, parse_dates=["timestamp"])


def _write_output(df: pd.DataFrame):
    local = ROOT / "data" / "flagged.csv"
    df.to_csv(local, index=False)
    if BUCKET:
        boto3.client("s3").upload_file(str(local), BUCKET, OUTPUT_KEY)
        print(f"Uploaded {len(df)} flagged events to s3://{BUCKET}/{OUTPUT_KEY}")
    else:
        print(f"[local mode] wrote {len(df)} flagged events to {local}")


def main():
    bundle = joblib.load(ROOT / "models" / "iforest.joblib")
    df = add_behavioral_features(_read_input())
    X = bundle["scaler"].transform(enriched_matrix(df))
    df["anomaly_score"] = -bundle["model"].score_samples(X)
    df["is_anomaly"] = (bundle["model"].predict(X) == -1).astype(int)
    _write_output(df[df["is_anomaly"] == 1].sort_values("anomaly_score", ascending=False))


if __name__ == "__main__":
    main()
