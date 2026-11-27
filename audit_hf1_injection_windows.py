from project_paths import TILT_ROOT

from pathlib import Path

import numpy as np
import pandas as pd
from obspy import read, UTCDateTime


# Paths
PROJECT_DIR = Path(__file__).resolve().parent

DATA_ROOT = Path(
    (TILT_ROOT / '2021-007_Niemz-et-al_Data' / '2021-007_Niemz-et-al_Data')
)

INJECTION_DIR = DATA_ROOT / "injection_parameters"
OUTPUT_DIR = PROJECT_DIR / "analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PRESSURE_FILE = INJECTION_DIR / "press_HF1_0.mseed"
FLOW_FILE = INJECTION_DIR / "back_correct_flow_HF1_0.mseed"

WINDOW_SECONDS = 600


def summarize_window(trace, start, end, signal_name):
    segment = trace.slice(
        starttime=start,
        endtime=end,
        nearest_sample=False,
    )

    values = np.asarray(segment.data, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {
            f"{signal_name}_n": 0,
            f"{signal_name}_mean": np.nan,
            f"{signal_name}_median": np.nan,
            f"{signal_name}_std": np.nan,
            f"{signal_name}_min": np.nan,
            f"{signal_name}_max": np.nan,
            f"{signal_name}_zero_pct": np.nan,
            f"{signal_name}_nonzero_pct": np.nan,
        }

    zero_pct = 100.0 * np.mean(values == 0)
    nonzero_pct = 100.0 * np.mean(values != 0)

    return {
        f"{signal_name}_n": len(values),
        f"{signal_name}_mean": float(np.mean(values)),
        f"{signal_name}_median": float(np.median(values)),
        f"{signal_name}_std": float(np.std(values)),
        f"{signal_name}_min": float(np.min(values)),
        f"{signal_name}_max": float(np.max(values)),
        f"{signal_name}_zero_pct": float(zero_pct),
        f"{signal_name}_nonzero_pct": float(nonzero_pct),
    }


# Read signals
pressure_stream = read(str(PRESSURE_FILE))
flow_stream = read(str(FLOW_FILE))

pressure = pressure_stream[0]
flow = flow_stream[0]

# Use the common recorded interval
start = max(pressure.stats.starttime, flow.stats.starttime)
end = min(pressure.stats.endtime, flow.stats.endtime)

rows = []
window_start = start

while window_start + WINDOW_SECONDS <= end:
    window_end = window_start + WINDOW_SECONDS

    p = summarize_window(
        pressure, window_start, window_end, "Pressure"
    )
    f = summarize_window(
        flow, window_start, window_end, "Flow"
    )

    rows.append({
        "Window_start_UTC": str(window_start),
        "Window_end_UTC": str(window_end),
        **p,
        **f,
    })

    window_start = window_end

result = pd.DataFrame(rows)

output_file = OUTPUT_DIR / "HF1_injection_10min_audit.csv"
result.to_csv(output_file, index=False)

print("\n" + "=" * 100)
print("HF1 PRESSURE AND FLOW: 10-MINUTE WINDOW AUDIT")
print("=" * 100)

with pd.option_context(
    "display.max_columns", None,
    "display.width", 240,
):
    print(result.to_string(index=False))

print("\nSaved:", output_file)
