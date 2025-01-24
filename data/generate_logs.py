"""Generate synthetic SIEM-style security logs (auth + network events)."""
import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
N_NORMAL = 9500
N_ANOMALY = 500

USERS = [f"user{i:03d}" for i in range(50)]
# Each user has their own baseline bytes_sent mean -> z-scores become meaningful
USER_BYTES_MEAN = {u: RNG.uniform(800, 4000) for u in USERS}
SRC_IPS = [f"10.0.{RNG.integers(0,255)}.{RNG.integers(1,254)}" for _ in range(80)]
ACTIONS = ["login", "file_access", "api_call", "logout", "download"]


def _normal_rows(n):
    ts = pd.date_range("2025-01-01", periods=n, freq="min")
    users = RNG.choice(USERS, n)
    means = np.array([USER_BYTES_MEAN[u] for u in users])
    return pd.DataFrame({
        "timestamp": ts,
        "user": users,
        "src_ip": RNG.choice(SRC_IPS, n),
        "action": RNG.choice(ACTIONS, n, p=[0.35, 0.25, 0.2, 0.15, 0.05]),
        "bytes_sent": RNG.normal(means, 300).clip(min=50).astype(int),
        "failed_logins": RNG.poisson(0.2, n),
        "hour": ts.hour,
        "label": 0,
    })


def _anomaly_rows(n):
    """Stealthy anomalies: raw values overlap normal, but user-level behavior is off."""
    ts = pd.date_range("2025-03-01", periods=n, freq="30s")
    # Same IP prefix as normal (10.x) most of the time -> raw IP isn't a giveaway
    ips = []
    for _ in range(n):
        if RNG.random() < 0.7:
            ips.append(f"10.0.{RNG.integers(0,255)}.{RNG.integers(1,254)}")
        else:
            ips.append(f"203.0.{RNG.integers(0,255)}.{RNG.integers(1,254)}")
    return pd.DataFrame({
        "timestamp": ts,
        "user": RNG.choice(USERS, n),
        "src_ip": ips,
        "action": RNG.choice(ACTIONS, n, p=[0.35, 0.25, 0.2, 0.15, 0.05]),
        # Raw bytes sit inside the global normal range, but ~4x each user's own baseline
        "bytes_sent": RNG.normal(3000, 500, n).clip(min=50).astype(int),
        # Slight elevation - within poisson noise of normal users
        "failed_logins": RNG.poisson(1.2, n),
        # Mostly off-hours but not exclusively
        "hour": RNG.choice(list(range(24)), n, p=[0.12, 0.12, 0.12, 0.1, 0.08, 0.06] + [0.02]*17 + [0.06]),
        "label": 1,
    })


def main():
    out = Path(__file__).parent / "security_logs.csv"
    df = pd.concat([_normal_rows(N_NORMAL), _anomaly_rows(N_ANOMALY)], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out}")


if __name__ == "__main__":
    main()
