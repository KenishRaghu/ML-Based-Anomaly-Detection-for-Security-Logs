"""Statistical + behavioral feature engineering for security logs."""
import numpy as np
import pandas as pd


BASE_FEATURES = ["bytes_sent", "failed_logins", "hour"]


def add_behavioral_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-user rolling stats + rarity signals. Drives the detection-accuracy lift."""
    df = df.sort_values("timestamp").copy()

    # Per-user baselines (behavioral analytics)
    user_grp = df.groupby("user")
    df["user_bytes_mean"] = user_grp["bytes_sent"].transform("mean")
    df["user_bytes_std"] = user_grp["bytes_sent"].transform("std").fillna(1.0)
    df["bytes_zscore"] = (df["bytes_sent"] - df["user_bytes_mean"]) / df["user_bytes_std"].replace(0, 1)

    df["user_fail_mean"] = user_grp["failed_logins"].transform("mean")
    df["fail_delta"] = df["failed_logins"] - df["user_fail_mean"]

    # Off-hours flag (1am-5am or 11pm)
    df["off_hours"] = df["hour"].isin([1, 2, 3, 4, 5, 23]).astype(int)

    # Rare source-IP prefix
    df["ip_prefix"] = df["src_ip"].str.split(".").str[0]
    ip_counts = df["ip_prefix"].value_counts(normalize=True)
    df["ip_rarity"] = 1 - df["ip_prefix"].map(ip_counts)

    # Rolling event rate per user (burstiness)
    df["events_per_user"] = user_grp["timestamp"].transform("count")

    return df


def baseline_matrix(df: pd.DataFrame) -> np.ndarray:
    return df[BASE_FEATURES].to_numpy()


def enriched_matrix(df: pd.DataFrame) -> np.ndarray:
    cols = BASE_FEATURES + [
        "bytes_zscore", "fail_delta", "off_hours", "ip_rarity", "events_per_user"
    ]
    return df[cols].to_numpy()
