from project_paths import HYDRAULIC_ROOT

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "analysis"
ANALYSIS.mkdir(exist_ok=True)

CYCLE_FILE = ANALYSIS / "HF1_injection_cycles_detected.csv"
METRIC_FILE = ANALYSIS / "HF1_cycle_tilt_metrics.csv"

HYD_FILE = Path(
    (HYDRAULIC_ROOT / 'hydraulic_data' / 'hf' / 'HF1_hydraulics_0.csv')
)

COLS = [
    "unix_time",
    "date",
    "time",
    "flow_l_min",
    "interval_pressure_MPa",
    "packer_pressure_MPa"
]

GAP_START = pd.Timestamp(
    "2015-06-03T10:17:59Z"
).timestamp()

GAP_END = pd.Timestamp(
    "2015-06-03T13:44:07.800Z"
).timestamp()

CHECKPOINTS = [60, 180, 300]
FLOW_THRESHOLD = 0.2
MAX_SAMPLE_GAP = 1.0
MIN_COVERAGE = 0.95

cycles = pd.read_csv(CYCLE_FILE)

for col in ["start_utc", "end_utc"]:
    cycles[col] = pd.to_datetime(
        cycles[col],
        format="mixed",
        utc=True
    )

cycles = cycles.sort_values(
    "start_utc"
).reset_index(drop=True)

metrics = pd.read_csv(METRIC_FILE)

selected = set(
    metrics[
        (metrics["Station"] == "A89")
        & (metrics["Component"] == "R")
        & (metrics["Quality"] == "PASS")
        & (metrics["Peak_pressure_MPa"] >= 5.0)
    ]["Cycle"]
)

hyd = pd.read_csv(
    HYD_FILE,
    sep=";",
    header=None,
    names=COLS,
    low_memory=False
)

for col in [
    "unix_time",
    "flow_l_min",
    "interval_pressure_MPa"
]:
    hyd[col] = pd.to_numeric(
        hyd[col],
        errors="coerce"
    )

hyd = hyd.dropna(
    subset=[
        "unix_time",
        "flow_l_min",
        "interval_pressure_MPa"
    ]
).sort_values("unix_time")

hyd = hyd.drop_duplicates("unix_time")

# Exclude the known invalid hydraulic interval.
hyd = hyd[
    (hyd["unix_time"] < GAP_START)
    | (hyd["unix_time"] > GAP_END)
].copy()

ht = hyd["unix_time"].to_numpy(dtype=float)
hq = hyd["flow_l_min"].to_numpy(dtype=float)
hp = hyd["interval_pressure_MPa"].to_numpy(dtype=float)


def evaluate_window(stop, duration, next_start):
    end = stop + duration

    if end >= next_start:
        return {
            "Status": "NEXT_CYCLE",
            "Max_flow_L_min": np.nan,
            "Positive_volume_L": np.nan,
            "Active_time_s": np.nan,
            "Pressure_start_MPa": np.nan,
            "Pressure_end_MPa": np.nan,
            "Pressure_range_MPa": np.nan,
            "Coverage": np.nan
        }

    if stop < GAP_START <= end:
        return {
            "Status": "DATA_GAP",
            "Max_flow_L_min": np.nan,
            "Positive_volume_L": np.nan,
            "Active_time_s": np.nan,
            "Pressure_start_MPa": np.nan,
            "Pressure_end_MPa": np.nan,
            "Pressure_range_MPa": np.nan,
            "Coverage": np.nan
        }

    # Include the nearest samples bracketing both boundaries.
    left = np.searchsorted(ht, stop, side="right") - 1
    right = np.searchsorted(ht, end, side="left")

    if left < 0 or right >= len(ht):
        return {"Status": "OUT_OF_RANGE"}

    t = ht[left:right + 1]
    q = hq[left:right + 1]
    p = hp[left:right + 1]

    if len(t) < 2 or np.any(np.diff(t) > MAX_SAMPLE_GAP):
        return {"Status": "DATA_GAP"}

    # Interpolate exact boundary values.
    internal = (t > stop) & (t < end)

    tw = np.concatenate(
        ([stop], t[internal], [end])
    )

    qw = np.interp(tw, t, q)
    pw = np.interp(tw, t, p)

    dt = np.diff(tw)

    volume = np.sum(
        0.5
        * (
            np.maximum(qw[:-1], 0)
            + np.maximum(qw[1:], 0)
        )
        * dt / 60.0
    )

    active = (
        (qw[:-1] > FLOW_THRESHOLD)
        | (qw[1:] > FLOW_THRESHOLD)
    )

    active_time = np.sum(dt[active])

    coverage = (
        len(tw) - 1
    ) / max(duration * 5.0, 1.0)

    status = (
        "FLOW_ACTIVITY"
        if np.max(qw) > FLOW_THRESHOLD
        else "LOW_FLOW"
    )

    return {
        "Status": status,
        "Max_flow_L_min": float(np.max(qw)),
        "Positive_volume_L": float(volume),
        "Active_time_s": float(active_time),
        "Pressure_start_MPa": float(pw[0]),
        "Pressure_end_MPa": float(pw[-1]),
        "Pressure_range_MPa": float(
            np.max(pw) - np.min(pw)
        ),
        "Coverage": float(coverage)
    }


rows = []

for i, cycle in cycles.iterrows():
    name = cycle["Cycle"]

    if name not in selected:
        continue

    stop = cycle["end_utc"].timestamp()

    next_start = (
        cycles.iloc[i + 1]["start_utc"].timestamp()
        if i + 1 < len(cycles)
        else np.inf
    )

    for duration in CHECKPOINTS:
        result = evaluate_window(
            stop, duration, next_start
        )

        rows.append({
            "Cycle": name,
            "Duration_s": duration,
            **result
        })

df = pd.DataFrame(rows)

output = (
    ANALYSIS
    / "HF1_post_injection_hydraulic_validation.csv"
)

df.to_csv(output, index=False)

print("\nHF1 POST-INJECTION HYDRAULIC VALIDATION")
print("=" * 120)

print(df.to_string(index=False))

print("\nStatus summary:")
print(df["Status"].value_counts().to_string())

print("\nSaved:", output)
