from project_paths import HYDRAULIC_ROOT

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "analysis"
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

HYDRAULIC_FILE = Path(
    (HYDRAULIC_ROOT / 'hydraulic_data' / 'hf' / 'HF1_hydraulics_0.csv')
)

EVENT_FILE = ANALYSIS / "HF1_hydraulic_events.csv"

COLUMNS = [
    "unix_time", "date", "time",
    "flow_l_min",
    "interval_pressure_MPa",
    "packer_pressure_MPa"
]

GAP_START = pd.Timestamp("2015-06-03T10:17:59Z")
GAP_END = pd.Timestamp("2015-06-03T13:44:07.800Z")

hyd = pd.read_csv(
    HYDRAULIC_FILE,
    sep=";",
    header=None,
    names=COLUMNS,
    low_memory=False
)

for col in [
    "unix_time",
    "flow_l_min",
    "interval_pressure_MPa"
]:
    hyd[col] = pd.to_numeric(hyd[col], errors="coerce")

hyd = hyd.dropna(
    subset=[
        "unix_time",
        "flow_l_min",
        "interval_pressure_MPa"
    ]
)

hyd["timestamp"] = pd.to_datetime(
    hyd["unix_time"],
    unit="s",
    utc=True
)

hyd = hyd[
    (hyd["timestamp"] < GAP_START)
    | (hyd["timestamp"] > GAP_END)
].sort_values("timestamp")

events = pd.read_csv(EVENT_FILE)
events["event_start_utc"] = pd.to_datetime(
    events["event_start_utc"], utc=True
)

top_events = events.sort_values(
    "max_abs_dP_5s_MPa",
    ascending=False
).head(5)

for i, (_, event) in enumerate(top_events.iterrows(), 1):
    t0 = event["event_start_utc"]

    segment = hyd[
        (hyd["timestamp"] >= t0 - pd.Timedelta(seconds=60))
        & (hyd["timestamp"] <= t0 + pd.Timedelta(seconds=120))
    ]

    if segment.empty:
        continue

    fig, axes = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True
    )

    axes[0].plot(
        segment["timestamp"],
        segment["interval_pressure_MPa"]
    )
    axes[0].axvline(t0, color="red", linestyle="--")
    axes[0].set_ylabel("Interval pressure (MPa)")
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        segment["timestamp"],
        segment["flow_l_min"]
    )
    axes[1].axvline(t0, color="red", linestyle="--")
    axes[1].set_ylabel("Flow (L/min)")
    axes[1].set_xlabel("UTC")
    axes[1].grid(alpha=0.3)

    fig.suptitle(
        f"HF1 hydraulic candidate event {i}\n"
        f"{t0.strftime('%Y-%m-%d %H:%M:%S UTC')}"
    )

    fig.autofmt_xdate()
    plt.tight_layout()

    output = FIGURES / f"HF1_hydraulic_event_{i:02d}.png"
    fig.savefig(output, dpi=200)
    plt.close(fig)

    print("Saved:", output)

print("\nHydraulic event plots completed.")
