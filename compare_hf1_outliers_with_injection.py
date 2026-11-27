from project_paths import TILT_ROOT

from pathlib import Path

import numpy as np
import pandas as pd
from obspy import read, UTCDateTime


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

DATA_ROOT = Path(
    (TILT_ROOT / '2021-007_Niemz-et-al_Data' / '2021-007_Niemz-et-al_Data')
)

TILT_DIR = DATA_ROOT / "tilt"
INJECTION_DIR = DATA_ROOT / "injection_parameters"
ANALYSIS_DIR = PROJECT_DIR / "analysis"

OUTLIER_FILE = ANALYSIS_DIR / "HF1_window_outlier_screen.csv"

PRESSURE_FILE = INJECTION_DIR / "press_HF1_0.mseed"
FLOW_FILE = INJECTION_DIR / "back_correct_flow_HF1_0.mseed"

OUTPUT_FILE = ANALYSIS_DIR / "HF1_flagged_windows_pressure_flow.csv"

WINDOW_SECONDS = 600


# --------------------------------------------------
# 2. Helper functions
# --------------------------------------------------

def summarize(data):
    """Descriptive statistics; preserve negative values."""

    values = np.asarray(data, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {
            "n": 0,
            "mean": np.nan,
            "median": np.nan,
            "std": np.nan,
            "min": np.nan,
            "max": np.nan,
        }

    return {
        "n": len(values),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def get_trace_stats(trace, start, end):
    """Return statistics for the part of a trace inside a window."""

    segment = trace.slice(
        starttime=start,
        endtime=end,
        nearest_sample=False,
    )

    if segment.stats.npts == 0:
        return summarize([])

    return summarize(segment.data)


# --------------------------------------------------
# 3. Check input files
# --------------------------------------------------

for path in [
    OUTLIER_FILE,
    PRESSURE_FILE,
    FLOW_FILE,
]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

outliers = pd.read_csv(OUTLIER_FILE)

# Compare windows flagged by the robust-score screen.
flagged = outliers[outliers["Potential_outlier"]].copy()

if flagged.empty:
    raise RuntimeError("No flagged windows found in the input CSV.")


# --------------------------------------------------
# 4. Read pressure and flow records
# --------------------------------------------------

pressure_stream = read(str(PRESSURE_FILE))
flow_stream = read(str(FLOW_FILE))

pressure_trace = pressure_stream[0]
flow_trace = flow_stream[0]

print("Pressure trace:", pressure_trace.id)
print("Pressure sampling rate:", pressure_trace.stats.sampling_rate)
print("Pressure time range:",
      pressure_trace.stats.starttime, "to",
      pressure_trace.stats.endtime)

print("\nFlow trace:", flow_trace.id)
print("Flow sampling rate:", flow_trace.stats.sampling_rate)
print("Flow time range:",
      flow_trace.stats.starttime, "to",
      flow_trace.stats.endtime)


# --------------------------------------------------
# 5. Summarize injection data during each flagged window
# --------------------------------------------------

rows = []

for _, row in flagged.iterrows():

    start_timestamp = pd.Timestamp(row["Start_UTC"])
    start = UTCDateTime(start_timestamp.to_pydatetime())
    end = start + WINDOW_SECONDS

    pressure_stats = get_trace_stats(
        pressure_trace, start, end
    )

    flow_stats = get_trace_stats(
        flow_trace, start, end
    )

    rows.append({
        "Station": row["Station"],
        "Component": row["Component"],
        "Window_start_UTC": str(start),
        "Window_end_UTC": str(end),
        "Tilt_period": row["Period"],
        "Tilt_detrended_std_rad": row["Detrended_std_rad"],
        "Tilt_robust_z": row["Robust_z"],

        "Pressure_n": pressure_stats["n"],
        "Pressure_mean": pressure_stats["mean"],
        "Pressure_median": pressure_stats["median"],
        "Pressure_std": pressure_stats["std"],
        "Pressure_min": pressure_stats["min"],
        "Pressure_max": pressure_stats["max"],

        "Flow_n": flow_stats["n"],
        "Flow_mean": flow_stats["mean"],
        "Flow_median": flow_stats["median"],
        "Flow_std": flow_stats["std"],
        "Flow_min": flow_stats["min"],
        "Flow_max": flow_stats["max"],
    })


# --------------------------------------------------
# 6. Save and print results
# --------------------------------------------------

result = pd.DataFrame(rows)

result.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 88)
print("HF1 FLAGGED TILT WINDOWS WITH PRESSURE AND FLOW")
print("=" * 88)

with pd.option_context(
    "display.max_columns", None,
    "display.width", 240,
    "display.max_colwidth", 24,
):
    print(result.to_string(index=False))

print("\nSaved results to:")
print(OUTPUT_FILE)

print(
    "\nNote: pressure and flow units have not been assigned. "
    "Negative flow values are preserved."
)
