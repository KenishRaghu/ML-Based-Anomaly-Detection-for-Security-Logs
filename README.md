# ML-Based Anomaly Detection for Security Logs

Detects anomalous behavior in SIEM-style security logs using Scikit-learn, with a
correlation dashboard and a containerized AWS pipeline for reproducible deployment.

**Stack:** Python, Scikit-learn, Pandas, Matplotlib/Seaborn, Docker, AWS (S3 + boto3)

## Quickstart

```bash
pip install -r requirements.txt

python data/generate_logs.py          # synthetic SIEM logs
python src/train_model.py             # trains IsolationForest, prints baseline vs enriched metrics
python src/detect.py                  # score logs -> data/flagged.csv
python dashboard/dashboard.py         # writes dashboard/dashboard.png
```

## What each piece does

| File | Purpose |
|------|---------|
| `data/generate_logs.py` | Generates 10k synthetic auth/network events with injected anomalies |
| `src/feature_engineering.py` | Statistical + behavioral features (per-user z-scores, off-hours flag, IP rarity, burstiness) |
| `src/train_model.py` | Trains `IsolationForest`; reports baseline vs engineered feature F1 lift |
| `src/detect.py` | Scores logs and emits flagged anomalies |
| `dashboard/dashboard.py` | 4-panel dashboard: event-volume trend, top users, action-type mix, hour-of-day |
| `aws/s3_pipeline.py` | Pulls logs from S3, scores them, pushes flagged events back |
| `Dockerfile` | Containerized pipeline for reproducible deployment |

## Docker + AWS

```bash
docker build -t log-anomaly .

# Local mode (no S3)
docker run --rm -v $(pwd)/data:/app/data log-anomaly

# AWS mode
docker run --rm \
  -e S3_BUCKET=my-siem-bucket \
  -e S3_INPUT_KEY=raw/logs.csv \
  -e S3_OUTPUT_KEY=flagged/anomalies.csv \
  -e AWS_ACCESS_KEY_ID=... -e AWS_SECRET_ACCESS_KEY=... \
  log-anomaly
```

## Results

Feature engineering (per-user z-scores, off-hours, IP rarity, burstiness) delivers a
measurable F1 lift over raw features alone — see `models/metrics.json` after training.
