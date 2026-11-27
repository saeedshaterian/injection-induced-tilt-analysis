from project_paths import HYDRAULIC_ROOT, TILT_ROOT

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from obspy import read

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "analysis"
FIGURES = ROOT / "figures"

ANALYSIS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

CYCLE_FILE = ANALYSIS / "HF1_injection_cycles_detected.csv"
METRIC_FILE = ANALYSIS / "HF1_cycle_tilt_metrics.csv"

HYD_FILE = Path(
    (HYDRAULIC_ROOT / 'hydraulic_data' / 'hf' / 'HF1_hydraulics_0.csv')
)

TILT_FILE = Path(
    (TILT_ROOT / '2021-007_Niemz-et-al_Data' / '2021-007_Niemz-et-al_Data' / 'tilt' / 'A89_HF1_20000s_20s_tilt_RT.mseed')
)

HYD_COLUMNS = [
    "unix_time", "date", "time",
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

PRE_SECONDS = 60
POST_SECONDS = 60
MIN_COVERAGE = 0.95

CHECKPOINTS = [0, 10, 30, 60]

cycles = pd.read_csv(CYCLE_FILE)
metrics = pd.read_csv(METRIC_FILE)

for col in ["start_utc", "end_utc"]:
    cycles[col] = pd.to_datetime(
        cycles[col],
        format="mixed",
        utc=True
    )

selected = metrics[
    (metrics["Station"] == "A89")
    & (metrics["Component"] == "R")
    & (metrics["Quality"] == "PASS")
    & (metrics["Peak_pressure_MPa"] >= 5.0)
]["Cycle"].tolist()

cycles = cycles[
    cycles["Cycle"].isin(selected)
].sort_values("start_utc").reset_index(drop=True)

hyd = pd.read_csv(
    HYD_FILE,
    sep=";",
    header=None,
    names=HYD_COLUMNS,
    low_memory=False
)

for col in [
    "unix_time",
    "flow_l_min",
    "interval_pressure_MPa"
]:
    hyd[col] = pd.to_numeric(
        hyd[col], errors="coerce"
    )

hyd = hyd.dropna(
    subset=[
        "unix_time",
        "flow_l_min",
        "interval_pressure_MPa"
    ]
).sort_values("unix_time")

hyd = hyd.drop_duplicates("unix_time")

hyd = hyd[
    (hyd["unix_time"] < GAP_START)
    | (hyd["unix_time"] > GAP_END)
].copy()

ht = hyd["unix_time"].to_numpy(dtype=float)
hp = hyd["interval_pressure_MPa"].to_numpy(dtype=float)
hq = hyd["flow_l_min"].to_numpy(dtype=float)

stream = read(str(TILT_FILE))
r_traces = [
    tr for tr in stream
    if tr.stats.channel.endswith("R")
]

if len(r_traces) != 1:
    raise ValueError("Expected one A89-R trace.")

tr = r_traces[0]
fs = float(tr.stats.sampling_rate)

tv = np.ma.asarray(
    tr.data, dtype=float
).filled(np.nan)

tt = (
    tr.stats.starttime.timestamp
    + np.arange(len(tv)) / fs
)


def window_mean(times, values, center, half_width):
    mask = (
        (times >= center - half_width)
        & (times <= center + half_width)
    )

    v = values[mask]
    v = v[np.isfinite(v)]

    if len(v) == 0:
        return np.nan

    return float(np.mean(v))


def hydraulic_value(time):
    # No interpolation across large gaps.
    idx = np.searchsorted(ht, time)

    if idx == 0 or idx >= len(ht):
        return np.nan, np.nan

    left = idx - 1
    right = idx

    if ht[right] - ht[left] > 1.0:
        return np.nan, np.nan

    pressure = np.interp(
        time,
        ht[left:right + 1],
        hp[left:right + 1]
    )

    flow = np.interp(
        time,
        ht[left:right + 1],
        hq[left:right + 1]
    )

    return float(pressure), float(flow)


rows = []

for _, cycle in cycles.iterrows():
    name = cycle["Cycle"]
    start = cycle["start_utc"].timestamp()
    stop = cycle["end_utc"].timestamp()

    baseline_mask = (
        (tt >= start - PRE_SECONDS)
        & (tt < start)
    )

    baseline_values = tv[baseline_mask]
    baseline_values = baseline_values[
        np.isfinite(baseline_values)
    ]

    if len(baseline_values) < PRE_SECONDS * fs * MIN_COVERAGE:
        print(name, "SKIPPED: insufficient baseline")
        continue

    baseline = np.mean(baseline_values)

    checkpoints = {}

    for delay in CHECKPOINTS:
        target = stop + delay

        # +/- 2 seconds for tilt.
        tilt_value = window_mean(
            tt, tv, target, half_width=2.0
        )

        pressure, flow = hydraulic_value(target)

        checkpoints[delay] = {
            "tilt_nrad": (
                (tilt_value - baseline) * 1e9
                if np.isfinite(tilt_value)
                else np.nan
            ),
            "pressure_MPa": pressure,
            "flow_L_min": flow
        }

    theta_stop = checkpoints[0]["tilt_nrad"]
    theta_60 = checkpoints[60]["tilt_nrad"]

    if np.isfinite(theta_stop) and abs(theta_stop) > 1.0:
        recovery = (
            100 * (theta_stop - theta_60) / theta_stop
        )
    else:
        recovery = np.nan

    pressure_stop = checkpoints[0]["pressure_MPa"]
    pressure_60 = checkpoints[60]["pressure_MPa"]

    rows.append({
        "Cycle": name,
        "Volume_L": cycle["volume_L"],
        "Tilt_stop_nrad": theta_stop,
        "Tilt_10s_nrad": checkpoints[10]["tilt_nrad"],
        "Tilt_30s_nrad": checkpoints[30]["tilt_nrad"],
        "Tilt_60s_nrad": theta_60,
        "Pressure_stop_MPa": pressure_stop,
        "Pressure_10s_MPa": checkpoints[10]["pressure_MPa"],
        "Pressure_30s_MPa": checkpoints[30]["pressure_MPa"],
        "Pressure_60s_MPa": pressure_60,
        "Pressure_drop_60s_MPa": (
            pressure_stop - pressure_60
        ),
        "Recovery_60s_pct": recovery,
    })

    mask = (
        (tt >= stop - 10)
        & (tt <= stop + POST_SECONDS)
    )

    fig, ax1 = plt.subplots(figsize=(9, 5))

    ax1.plot(
        tt[mask] - stop,
        (tv[mask] - baseline) * 1e9,
        label="A89-R tilt"
    )
    ax1.set_xlabel("Time relative to injection stop (s)")
    ax1.set_ylabel("Tilt shift (nrad)")
    ax1.axvline(0, linestyle="--", color="black")

    ax2 = ax1.twinx()

    hmask = (
        (ht >= stop - 10)
        & (ht <= stop + POST_SECONDS)
    )

    ax2.plot(
        ht[hmask] - stop,
        hp[hmask],
        color="tab:red",
        alpha=0.7,
        label="Pressure"
    )
    ax2.set_ylabel("Pressure (MPa)")

    fig.suptitle(f"HF1 {name}: Post-injection response")
    fig.tight_layout()

    fig.savefig(
        FIGURES / f"HF1_{name}_post_injection.png",
        dpi=200
    )
    plt.close(fig)

result = pd.DataFrame(rows)

output = ANALYSIS / "HF1_post_injection_metrics.csv"
result.to_csv(output, index=False)

print("\nHF1 POST-INJECTION RESPONSE")
print("=" * 110)

if result.empty:
    print("No cycles analyzed.")
else:
    print(result.to_string(index=False))

print("\nSaved:", output)
