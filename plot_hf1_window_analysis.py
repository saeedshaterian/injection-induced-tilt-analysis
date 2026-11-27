
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
ANALYSIS_DIR = PROJECT_DIR / "analysis"
FIGURES_DIR = PROJECT_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = ANALYSIS_DIR / "HF1_detrended_window_metrics.csv"

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Cannot find analysis file: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

required_columns = {
    "Station",
    "Component",
    "Start_UTC",
    "Period",
    "Detrended_std_rad",
    "Detrended_P95_abs_rad",
}

missing = required_columns - set(df.columns)

if missing:
    raise ValueError(
        f"Missing required columns: {sorted(missing)}"
    )

df["Start_UTC"] = pd.to_datetime(
    df["Start_UTC"], utc=True
)

df = df.sort_values(
    ["Station", "Component", "Start_UTC"]
).reset_index(drop=True)


# --------------------------------------------------
# 2. Identify unusually high windows
# --------------------------------------------------

# Flag windows above the 90th percentile within each
# station/component group. This is an exploratory flag,
# not a statistical significance test.

df["P90_threshold_rad"] = (
    df.groupby(["Station", "Component"])["Detrended_std_rad"]
    .transform(lambda x: x.quantile(0.90))
)

df["Above_group_P90"] = (
    df["Detrended_std_rad"] > df["P90_threshold_rad"]
)

# Robust score based on median absolute deviation.
def robust_z_score(values):
    values = np.asarray(values, dtype=float)
    median = np.nanmedian(values)
    mad = np.nanmedian(np.abs(values - median))

    if not np.isfinite(mad) or mad == 0:
        return np.full(values.shape, np.nan)

    return 0.6745 * (values - median) / mad


df["Robust_z"] = (
    df.groupby(["Station", "Component"])["Detrended_std_rad"]
    .transform(robust_z_score)
)

df["Potential_outlier"] = df["Robust_z"].abs() >= 3.5

outlier_columns = [
    "Station",
    "Component",
    "Start_UTC",
    "Period",
    "Detrended_std_rad",
    "P90_threshold_rad",
    "Robust_z",
    "Potential_outlier",
]

outlier_file = ANALYSIS_DIR / "HF1_window_outlier_screen.csv"
df[outlier_columns].to_csv(outlier_file, index=False)


# --------------------------------------------------
# 3. Plot time series of window-level variability
# --------------------------------------------------

for component in ["R", "T"]:

    fig, axes = plt.subplots(
        2, 1,
        figsize=(13, 8),
        sharex=True,
    )

    for ax, station in zip(axes, ["A89", "A8B"]):

        subset = df[
            (df["Station"] == station)
            & (df["Component"] == component)
        ].copy()

        if subset.empty:
            ax.set_visible(False)
            continue

        ax.plot(
            subset["Start_UTC"],
            subset["Detrended_std_rad"],
            marker="o",
            markersize=3.5,
            linewidth=1,
            label="Detrended standard deviation",
        )

        # Mark injection interval.
        injection_start = pd.Timestamp(
            "2015-06-03T09:40:21Z"
        )
        injection_end = pd.Timestamp(
            "2015-06-03T15:35:28.8Z"
        )

        ax.axvspan(
            injection_start,
            injection_end,
            alpha=0.15,
            label="Injection interval",
        )

        # Mark potentially unusual windows.
        unusual = subset[subset["Potential_outlier"]]

        if not unusual.empty:
            ax.scatter(
                unusual["Start_UTC"],
                unusual["Detrended_std_rad"],
                marker="x",
                s=65,
                label="Potential outlier (robust score)",
            )

        ax.set_title(f"Station {station}, component {component}")
        ax.set_ylabel("Detrended standard deviation (rad)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")

    axes[-1].xaxis.set_major_formatter(
        mdates.DateFormatter("%H:%M", tz=mdates.UTC)
    )
    axes[-1].set_xlabel("Time (UTC)")

    fig.suptitle(
        f"HF1: 10-minute detrended signal variability - {component}",
        y=1.01,
    )

    fig.tight_layout()

    output_path = (
        FIGURES_DIR
        / f"HF1_detrended_window_variability_{component}.png"
    )

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved figure: {output_path}")


# --------------------------------------------------
# 4. Print flagged windows
# --------------------------------------------------

print("\n" + "=" * 72)
print("HF1 WINDOW OUTLIER SCREEN")
print("=" * 72)

flagged = df[
    df["Potential_outlier"]
].sort_values("Detrended_std_rad", ascending=False)

if flagged.empty:
    print(
        "No windows exceeded the exploratory robust-score threshold."
    )
else:
    print(
        flagged[outlier_columns].to_string(index=False)
    )

print("\nSaved outlier-screen file:")
print(outlier_file)

print("\nPlotting and screening completed.")
