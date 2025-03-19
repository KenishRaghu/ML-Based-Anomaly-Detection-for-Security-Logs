"""Security event correlation dashboard: trends + anomaly breakdown across SIEM feeds."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
sns.set_theme(style="whitegrid")


def build(flagged_csv: Path, all_csv: Path, out_png: Path):
    flagged = pd.read_csv(flagged_csv, parse_dates=["timestamp"])
    allev = pd.read_csv(all_csv, parse_dates=["timestamp"])

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("SIEM Anomaly Detection Dashboard", fontsize=15, fontweight="bold")

    # 1) Event volume trend with anomalies overlaid
    allev.set_index("timestamp").resample("1h").size().plot(
        ax=axes[0, 0], label="All events", color="steelblue"
    )
    if not flagged.empty:
        flagged.set_index("timestamp").resample("1h").size().plot(
            ax=axes[0, 0], label="Anomalies", color="crimson"
        )
    axes[0, 0].set_title("Event Volume Over Time")
    axes[0, 0].legend()

    # 2) Top users flagged
    top_users = flagged["user"].value_counts().head(10)
    sns.barplot(x=top_users.values, y=top_users.index, ax=axes[0, 1], color="crimson")
    axes[0, 1].set_title("Top 10 Users by Anomaly Count")
    axes[0, 1].set_xlabel("Anomalies")

    # 3) Action-type correlation
    corr = flagged["action"].value_counts()
    axes[1, 0].pie(corr.values, labels=corr.index, autopct="%1.0f%%", startangle=90)
    axes[1, 0].set_title("Anomalous Action Types")

    # 4) Hour-of-day heat
    hr = flagged["hour"].value_counts().sort_index()
    sns.barplot(x=hr.index, y=hr.values, ax=axes[1, 1], color="darkorange")
    axes[1, 1].set_title("Anomalies by Hour of Day")
    axes[1, 1].set_xlabel("Hour")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_png, dpi=120)
    print(f"Dashboard saved to {out_png}")


if __name__ == "__main__":
    build(
        ROOT / "data" / "flagged.csv",
        ROOT / "data" / "security_logs.csv",
        ROOT / "dashboard" / "dashboard.png",
    )
