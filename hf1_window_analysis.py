from project_paths import TILT_ROOT

from pathlib import Path

import numpy as np
import pandas as pd
from obspy import read, UTCDateTime


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = Path(
    (TILT_ROOT / '2021-007_Niemz-et-al_Data' / '2021-007_Niemz-et-al_Data' / 'tilt')
)
print("Tilt data directory:", DATA_DIR)
print("Directory exists:", DATA_DIR.exists())

if DATA_DIR.exists():
    print("Files found:")
    for file in DATA_DIR.glob("*HF1*"):
        print(file.name)

# If your dataset is stored elsewhere, update DATA_DIR
# to the actual folder containing the tilt MiniSEED files.

OUTPUT_DIR = PROJECT_DIR / "analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. HF1 file names
# --------------------------------------------------

FILES = {
    "A89": DATA_DIR / "A89_HF1_20000s_20s_tilt_RT.mseed",
    "A8B": DATA_DIR / "A8B_HF1_1333s_20s_tilt_RT.mseed",
}


# --------------------------------------------------
# 3. Injection interval and analysis settings
# --------------------------------------------------

# HF1 pressure and flow files indicate this interval.
# Times are UTC.
INJECTION_START = UTCDateTime("2015-06-03T09:40:21")
INJECTION_END = UTCDateTime("2015-06-03T15:35:28.8")

PRE_POST_MINUTES = 30
WINDOW_SECONDS = 600  # 10-minute windows


# --------------------------------------------------
# 4. Helper: summarize each 10-minute window
# --------------------------------------------------

def calculate_metrics(data):
    """Calculate descriptive metrics for one signal window."""

    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]

    if len(data) == 0:
        return {
            "Samples": 0,
            "Mean_rad": np.nan,
            "Std_rad": np.nan,
            "Min_rad": np.nan,
            "Max_rad": np.nan,
            "Range_rad": np.nan,
            "RMS_rad": np.nan,
            "P95_abs_rad": np.nan,
        }

    return {
        "Samples": len(data),
        "Mean_rad": float(np.mean(data)),
        "Std_rad": float(np.std(data, ddof=0)),
        "Min_rad": float(np.min(data)),
        "Max_rad": float(np.max(data)),
        "Range_rad": float(np.max(data) - np.min(data)),
        "RMS_rad": float(np.sqrt(np.mean(data**2))),
        "P95_abs_rad": float(np.percentile(np.abs(data), 95)),
    }


# --------------------------------------------------
# 5. Analyze the restricted time interval
# --------------------------------------------------

analysis_start = (
    INJECTION_START - PRE_POST_MINUTES * 60
)

analysis_end = (
    INJECTION_END + PRE_POST_MINUTES * 60
)

all_rows = []

for station, file_path in FILES.items():

    print(f"\nProcessing station: {station}")
    print(f"File: {file_path}")

    if not file_path.exists():
        print("WARNING: File not found. Skipping this station.")
        continue

    stream = read(str(file_path))

    for trace in stream:

        component = trace.stats.channel[-1].upper()

        # This analysis focuses on horizontal R and T components.
        if component not in ("R", "T"):
            continue

        # Convert boundaries to ObsPy UTCDateTime objects.
        segment = trace.slice(
            starttime=analysis_start,
            endtime=analysis_end,
        )

        if segment.stats.npts == 0:
            print(
                f"WARNING: No samples in requested interval "
                f"for {station} {component}"
            )
            continue

        sample_rate = float(segment.stats.sampling_rate)
        start_time = segment.stats.starttime

        print(
            f"  Component {component}: "
            f"{segment.stats.npts} samples, "
            f"{sample_rate:g} Hz"
        )

        # Split into consecutive 10-minute windows.
        samples_per_window = int(round(
            WINDOW_SECONDS * sample_rate
        ))

        if samples_per_window <= 0:
            continue

        data = segment.data.astype(float)

        for window_number, first in enumerate(
            range(0, len(data), samples_per_window),
            start=1,
        ):

            last = min(
                first + samples_per_window,
                len(data),
            )

            window_data = data[first:last]

            # Exclude incomplete windows to keep window lengths
            # comparable. Record their existence in the log.
            if len(window_data) < samples_per_window:
                continue

            window_start = (
                start_time + first / sample_rate
            )

            # The end is treated as exclusive for classification.
            window_end = (
                window_start + WINDOW_SECONDS
            )

            # Classify only windows wholly within one period.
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
                # Window overlaps an injection boundary.
                period = "Boundary"

            metrics = calculate_metrics(window_data)

            row = {
                "Station": station,
                "Component": component,
                "Window_number": window_number,
                "Start_UTC": str(window_start),
                "End_UTC": str(window_end),
                "Period": period,
                "Window_seconds": WINDOW_SECONDS,
                **metrics,
            }

            all_rows.append(row)


# --------------------------------------------------
# 6. Save window-level metrics
# --------------------------------------------------

if not all_rows:
    raise RuntimeError(
        "No windows were analyzed. Check DATA_DIR and file names."
    )

window_df = pd.DataFrame(all_rows)

window_output = (
    OUTPUT_DIR / "HF1_30min_window_metrics_corrected.csv"
)

window_df.to_csv(window_output, index=False)


# --------------------------------------------------
# 7. Summarize the windows by station/component/period
# --------------------------------------------------

valid_periods = [
    "Before injection",
    "During injection",
    "After injection",
    "Boundary",
]

summary_rows = []

for (station, component, period), group in window_df.groupby(
    ["Station", "Component", "Period"],
    sort=True,
):

    summary_rows.append({
        "Station": station,
        "Component": component,
        "Period": period,
        "Number_of_windows": len(group),
        "Median_std_rad": group["Std_rad"].median(),
        "P90_std_rad": group["Std_rad"].quantile(0.90),
        "Median_p95_abs_rad": group["P95_abs_rad"].median(),
        "Median_RMS_rad": group["RMS_rad"].median(),
    })

summary_df = pd.DataFrame(summary_rows)

# Keep periods in a consistent order.
period_order = {name: i for i, name in enumerate(valid_periods)}
summary_df["_period_order"] = summary_df["Period"].map(period_order)

summary_df = (
    summary_df
    .sort_values(
        ["Station", "Component", "_period_order"]
    )
    .drop(columns="_period_order")
)

summary_output = (
    OUTPUT_DIR / "HF1_30min_window_summary_corrected.csv"
)

summary_df.to_csv(summary_output, index=False)


# --------------------------------------------------
# 8. Print results
# --------------------------------------------------

print("\n" + "=" * 72)
print("CORRECTED HF1 WINDOW SUMMARY")
print("=" * 72)

if summary_df.empty:
    print("No summary rows were produced.")
else:
    print(summary_df.to_string(index=False))

print("\nSaved files:")
print(window_output)
print(summary_output)

print("\nAnalysis completed.")
