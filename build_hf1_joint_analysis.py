from project_paths import HYDRAULIC_ROOT

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "analysis"

HYDRAULIC_FILE = Path(
    (HYDRAULIC_ROOT / 'hydraulic_data' / 'hf' / 'HF1_hydraulics_0.csv')
)

WINDOW_FILE = ANALYSIS / "HF1_eligible_analysis_windows.csv"
OUTPUT_FILE = ANALYSIS / "HF1_joint_tilt_hydraulic_metrics.csv"

columns = [
    "unix_time", "date", "time",
    "flow_l_min",
    "interval_pressure_MPa",
    "packer_pressure_MPa"
]

hyd = pd.read_csv(
    HYDRAULIC_FILE,
    sep=";",
    header=None,
    names=columns,
    low_memory=False
)

for col in [
    "unix_time",
    "flow_l_min",
    "interval_pressure_MPa",
    "packer_pressure_MPa"
]:
    hyd[col] = pd.to_numeric(hyd[col], errors="coerce")

hyd = hyd.dropna(subset=["unix_time"]).copy()
hyd = hyd.sort_values("unix_time")

windows = pd.read_csv(WINDOW_FILE)
windows["Start_UTC"] = pd.to_datetime(
    windows["Start_UTC"], utc=True
)
windows["End_UTC"] = pd.to_datetime(
    windows["End_UTC"], utc=True
)

hyd_time = hyd["unix_time"].to_numpy(dtype=float)
rows = []

signals = [
    "flow_l_min",
    "interval_pressure_MPa",
    "packer_pressure_MPa"
]

for _, window in windows.iterrows():
    start = window["Start_UTC"].timestamp()
    end = window["End_UTC"].timestamp()

    # Half-open interval avoids double-counting boundaries.
    i0 = np.searchsorted(hyd_time, start, side="left")
    i1 = np.searchsorted(hyd_time, end, side="left")

    segment = hyd.iloc[i0:i1]
    metrics = {}

    for signal in signals:
        values = segment[signal].to_numpy(dtype=float)
        values = values[np.isfinite(values)]

        metrics[f"{signal}_n"] = len(values)

        if len(values):
            metrics[f"{signal}_mean"] = float(np.mean(values))
            metrics[f"{signal}_std"] = float(np.std(values))
            metrics[f"{signal}_min"] = float(np.min(values))
            metrics[f"{signal}_max"] = float(np.max(values))
            metrics[f"{signal}_range"] = float(
                np.max(values) - np.min(values)
            )
        else:
            for metric in ["mean", "std", "min", "max", "range"]:
                metrics[f"{signal}_{metric}"] = np.nan

    rows.append({
        **window.to_dict(),
        **metrics
    })

result = pd.DataFrame(rows)
result.to_csv(OUTPUT_FILE, index=False)

print("\nHF1 JOINT TILT-HYDRAULIC ANALYSIS")
print("=" * 75)
print("Rows:", len(result))
print("Stations:", result["Station"].unique().tolist())

print("\nHydraulic sample counts:")
print(
    result[
        [
            "Station", "Component", "Start_UTC",
            "flow_l_min_n", "interval_pressure_MPa_n"
        ]
    ].head(12).to_string(index=False)
)

print("\nTop A89-R windows by detrended tilt variability:")
subset = result[
    (result["Station"] == "A89")
    & (result["Component"] == "R")
]

if "Detrended_std_rad" in subset.columns:
    subset = subset.sort_values(
        "Detrended_std_rad", ascending=False
    )

    print(
        subset[
            [
                "Start_UTC",
                "Detrended_std_rad",
                "flow_l_min_std",
                "interval_pressure_MPa_std",
                "interval_pressure_MPa_range"
            ]
        ].head(8).to_string(index=False)
    )
else:
    print("Detrended_std_rad column not found.")

print("\nSaved:", OUTPUT_FILE)
