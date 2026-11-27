from project_paths import TILT_ROOT

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from obspy import read

PROJECT_DIR = Path(__file__).resolve().parent

DATA_ROOT = Path(
    (TILT_ROOT / '2021-007_Niemz-et-al_Data' / '2021-007_Niemz-et-al_Data')
)

INJECTION_DIR = DATA_ROOT / "injection_parameters"
OUTPUT_DIR = PROJECT_DIR / "analysis"
FIGURE_DIR = PROJECT_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "Pressure": INJECTION_DIR / "press_HF1_0.mseed",
    "Flow": INJECTION_DIR / "back_correct_flow_HF1_0.mseed",
}


def get_zero_intervals(trace, signal_name):
    """Identify consecutive runs of exactly zero-valued samples."""
    values = np.asarray(trace.data, dtype=float)
    zero_mask = np.isfinite(values) & (values == 0)

    changes = np.diff(
        np.r_[False, zero_mask, False].astype(np.int8)
    )

    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    rows = []

    for start_idx, end_idx in zip(starts, ends):
        duration_seconds = (
            (end_idx - start_idx) * trace.stats.delta
        )

        # Report runs lasting at least 60 seconds.
        if duration_seconds >= 60:
            start_time = (
                trace.stats.starttime
                + start_idx * trace.stats.delta
            )
            end_time = (
                trace.stats.starttime
                + (end_idx - 1) * trace.stats.delta
            )

            rows.append({
                "Signal": signal_name,
                "Start_UTC": str(start_time),
                "End_UTC": str(end_time),
                "Duration_seconds": duration_seconds,
                "Duration_minutes": duration_seconds / 60,
                "Number_of_zero_samples": end_idx - start_idx,
            })

    return rows


traces = {}
time_axes = {}

for signal_name, file_path in FILES.items():
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    stream = read(str(file_path))
    trace = stream[0]
    traces[signal_name] = trace

    timestamps = (
        float(trace.stats.starttime.timestamp)
        + np.arange(trace.stats.npts) * trace.stats.delta
    )

    time_axes[signal_name] = pd.to_datetime(
        timestamps, unit="s", utc=True
    )

    values = np.asarray(trace.data, dtype=float)
    print(f"\n{signal_name}")
    print(f"  Samples: {len(values)}")
    print(f"  Sampling rate: {trace.stats.sampling_rate} Hz")
    print(f"  Exact-zero samples: {np.sum(values == 0)}")
    print(f"  Exact-zero percentage: "
          f"{100 * np.mean(values == 0):.2f}%")

# Identify sustained zero intervals.
interval_rows = []

for signal_name, trace in traces.items():
    interval_rows.extend(get_zero_intervals(trace, signal_name))

interval_df = pd.DataFrame(interval_rows)
interval_csv = OUTPUT_DIR / "HF1_sustained_zero_intervals.csv"
interval_df.to_csv(interval_csv, index=False)

print("\n" + "=" * 85)
print("SUSTAINED EXACT-ZERO INTERVALS (at least 60 seconds)")
print("=" * 85)

if interval_df.empty:
    print("No sustained exact-zero intervals found.")
else:
    print(interval_df.to_string(index=False))

print("\nSaved interval table:", interval_csv)

# Plot the complete pressure and flow records.
fig, axes = plt.subplots(
    2, 1, figsize=(15, 9), sharex=True
)

for ax, signal_name in zip(axes, ["Pressure", "Flow"]):
    trace = traces[signal_name]
    times = time_axes[signal_name]
    values = np.asarray(trace.data, dtype=float)

    ax.plot(times, values, linewidth=0.7)
    ax.set_ylabel(signal_name)
    ax.grid(True, alpha=0.3)

    # Shade sustained exact-zero intervals for visual inspection.
    subset = interval_df[
        interval_df["Signal"] == signal_name
    ] if not interval_df.empty else pd.DataFrame()

    for _, row in subset.iterrows():
        start = pd.to_datetime(row["Start_UTC"], utc=True)
        end = pd.to_datetime(row["End_UTC"], utc=True)
        ax.axvspan(start, end, alpha=0.18)

axes[-1].set_xlabel("Time (UTC)")
axes[-1].xaxis.set_major_formatter(
    mdates.DateFormatter("%H:%M", tz=mdates.UTC)
)

fig.suptitle(
    "HF1 Injection Parameters: Pressure, Flow and Sustained Zero Intervals"
)
fig.tight_layout()

figure_path = FIGURE_DIR / "HF1_pressure_flow_zero_intervals.png"
fig.savefig(figure_path, dpi=200, bbox_inches="tight")
plt.close(fig)

print("Saved figure:", figure_path)
