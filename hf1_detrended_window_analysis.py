from project_paths import TILT_ROOT

from pathlib import Path

import numpy as np
import pandas as pd
from obspy import read, UTCDateTime
from scipy.signal import detrend


# --------------------------------------------------
# 1. Paths and settings
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = Path(
    (TILT_ROOT / '2021-007_Niemz-et-al_Data' / '2021-007_Niemz-et-al_Data' / 'tilt')
)

OUTPUT_DIR = PROJECT_DIR / "analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "A89": DATA_DIR / "A89_HF1_20000s_20s_tilt_RT.mseed",
    "A8B": DATA_DIR / "A8B_HF1_1333s_20s_tilt_RT.mseed",
}

INJECTION_START = UTCDateTime("2015-06-03T09:40:21")
INJECTION_END = UTCDateTime("2015-06-03T15:35:28.8")

PRE_POST_MINUTES = 30
WINDOW_SECONDS = 600  # 10 minutes


# --------------------------------------------------
# 2. Metrics
# --------------------------------------------------

def calculate_metrics(raw_data):
    """Calculate metrics before and after linear detrending."""

    data = np.asarray(raw_data, dtype=float)
    data = data[np.isfinite(data)]

    if len(data) < 3:
        return {
            "Samples": len(data),
            "Raw_mean_rad": np.nan,
            "Raw_std_rad": np.nan,
            "Detrended_std_rad": np.nan,
            "Detrended_RMS_rad": np.nan,
            "Detrended_P95_abs_rad": np.nan,
            "Detrended_range_rad": np.nan,
        }

    detrended_data = detrend(data, type="linear")

    return {
        "Samples": len(data),
        "Raw_mean_rad": float(np.mean(data)),
        "Raw_std_rad": float(np.std(data, ddof=0)),
        "Detrended_std_rad": float(np.std(detrended_data, ddof=0)),
        "Detrended_RMS_rad": float(
            np.sqrt(np.mean(detrended_data**2))
        ),
        "Detrended_P95_abs_rad": float(
            np.percentile(np.abs(detrended_data), 95)
        ),
        "Detrended_range_rad": float(
            np.max(detrended_data) - np.min(detrended_data)
        ),
    }


# --------------------------------------------------
# 3. Analysis interval
# --------------------------------------------------

analysis_start = INJECTION_START - PRE_POST_MINUTES * 60
analysis_end = INJECTION_END + PRE_POST_MINUTES * 60

rows = []

for station, file_path in FILES.items():

    print(f"\nProcessing station: {station}")
    print(f"File: {file_path}")

    if not file_path.exists():
        print("ERROR: File not found.")
        continue

    stream = read(str(file_path))

    for trace in stream:

        component = trace.stats.channel[-1].upper()

        if component not in ("R", "T"):
            continue

        segment = trace.slice(
            starttime=analysis_start,
            endtime=analysis_end,
        )

        if segment.stats.npts == 0:
            print(f"WARNING: Empty segment: {station} {component}")
            continue

        sampling_rate = float(segment.stats.sampling_rate)
        samples_per_window = int(round(
            WINDOW_SECONDS * sampling_rate
        ))

        signal = np.asarray(segment.data, dtype=float)
        trace_start = segment.stats.starttime

        for window_index, first in enumerate(
            range(0, len(signal), samples_per_window),
            start=1,
        ):

            last = first + samples_per_window

            # Keep only complete 10-minute windows.
            if last > len(signal):
                continue

            window_data = signal[first:last]

            window_start = trace_start + first / sampling_rate
            window_end = window_start + WINDOW_SECONDS

            # Assign a category only when the whole window
            # lies within that period.
            if window_end <= INJECTION_START:
                period = "Before injection"

            elif (
                window_start >= INJECTION_START
                and window_end <= INJECTION_END
            ):
                period = "During injection"

            elif window_start >= INJECTION_END:
                period = "After injection"

            else:
                period = "Boundary"

            metrics = calculate_metrics(window_data)

            rows.append({
                "Station": station,
                "Component": component,
                "Window_number": window_index,
                "Start_UTC": str(window_start),
                "End_UTC": str(window_end),
                "Period": period,
                **metrics,
            })


# --------------------------------------------------
# 4. Save window-level results
# --------------------------------------------------

if not rows:
    raise RuntimeError(
        "No windows analyzed. Check the data directory and filenames."
    )

window_df = pd.DataFrame(rows)

window_csv = OUTPUT_DIR / "HF1_detrended_window_metrics.csv"
window_df.to_csv(window_csv, index=False)


# --------------------------------------------------
# 5. Summarize by station, component, and period
# --------------------------------------------------

summary = (
    window_df
    .groupby(["Station", "Component", "Period"], sort=True)
    .agg(
        Number_of_windows=("Window_number", "count"),
        Median_raw_std_rad=("Raw_std_rad", "median"),
        Median_detrended_std_rad=("Detrended_std_rad", "median"),
        P90_detrended_std_rad=(
            "Detrended_std_rad",
            lambda x: x.quantile(0.90),
        ),
        Median_detrended_P95_abs_rad=(
            "Detrended_P95_abs_rad", "median"
        ),
        Median_detrended_RMS_rad=(
            "Detrended_RMS_rad", "median"
        ),
    )
    .reset_index()
)

period_order = {
    "Before injection": 0,
    "During injection": 1,
    "After injection": 2,
    "Boundary": 3,
}

summary["_order"] = summary["Period"].map(period_order)

summary = (
    summary
    .sort_values(["Station", "Component", "_order"])
    .drop(columns="_order")
)

summary_csv = OUTPUT_DIR / "HF1_detrended_window_summary.csv"
summary.to_csv(summary_csv, index=False)


# --------------------------------------------------
# 6. Print results
# --------------------------------------------------

print("\n" + "=" * 78)
print("HF1 DETRENDED WINDOW SUMMARY")
print("=" * 78)

print(summary.to_string(index=False))

print("\nSaved files:")
print(window_csv)
print(summary_csv)

print("\nAnalysis completed successfully.")
