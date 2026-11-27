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

COLS = [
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

CHECKPOINTS = [0, 60, 180, 300, 600]
BASELINE_SECONDS = 60
WINDOW_HALF_WIDTH = 2.0
MIN_COVERAGE = 0.95

cycles_all = pd.read_csv(CYCLE_FILE)

for col in ["start_utc", "end_utc"]:
    cycles_all[col] = pd.to_datetime(
        cycles_all[col],
        format="mixed",
        utc=True
    )

cycles_all = cycles_all.sort_values(
    "start_utc"
).reset_index(drop=True)

metrics = pd.read_csv(METRIC_FILE)

selected = metrics[
    (metrics["Station"] == "A89")
    & (metrics["Component"] == "R")
    & (metrics["Quality"] == "PASS")
    & (metrics["Peak_pressure_MPa"] >= 5.0)
]["Cycle"].tolist()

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
]

ht = hyd["unix_time"].to_numpy(dtype=float)
hp = hyd["interval_pressure_MPa"].to_numpy(dtype=float)

stream = read(str(TILT_FILE))

r_traces = [
    tr for tr in stream
    if tr.stats.channel.endswith("R")
]

if len(r_traces) != 1:
    raise ValueError("Expected one A89-R trace")

tr = r_traces[0]
fs = float(tr.stats.sampling_rate)

tv = np.ma.asarray(
    tr.data, dtype=float
).filled(np.nan)

tt = (
    tr.stats.starttime.timestamp
    + np.arange(len(tv)) / fs
)


def tilt_window(center):
    mask = (
        (tt >= center - WINDOW_HALF_WIDTH)
        & (tt <= center + WINDOW_HALF_WIDTH)
    )

    values = tv[mask]
    values = values[np.isfinite(values)]

    if len(values) < 3:
        return np.nan

    return float(np.mean(values))


def pressure_at(target):
    idx = np.searchsorted(ht, target)

    if idx == 0 or idx >= len(ht):
        return np.nan

    left = idx - 1
    right = idx

    if ht[right] - ht[left] > 1.0:
        return np.nan

    return float(np.interp(
        target,
        ht[left:right + 1],
        hp[left:right + 1]
    ))


rows = []

for i, cycle in cycles_all.iterrows():
    name = cycle["Cycle"]

    if name not in selected:
        continue

    start = cycle["start_utc"].timestamp()
    stop = cycle["end_utc"].timestamp()

    next_start = (
        cycles_all.iloc[i + 1]["start_utc"].timestamp()
        if i + 1 < len(cycles_all)
        else np.inf
    )

    # Do not cross the known hydraulic zero-data gap.
    if stop < GAP_START:
        max_end = min(
            stop + 600,
            next_start,
            GAP_START
        )
    else:
        max_end = min(
            stop + 600,
            next_start
        )

    baseline_mask = (
        (tt >= start - BASELINE_SECONDS)
        & (tt < start)
    )

    baseline_values = tv[baseline_mask]
    baseline_values = baseline_values[
        np.isfinite(baseline_values)
    ]

    if len(baseline_values) < BASELINE_SECONDS * fs * MIN_COVERAGE:
        print(name, "SKIPPED: baseline coverage")
        continue

    baseline = float(np.mean(baseline_values))

    stop_tilt = tilt_window(stop)

    if not np.isfinite(stop_tilt):
        continue

    theta_stop = (stop_tilt - baseline) * 1e9
    pressure_stop = pressure_at(stop)

    for delay in CHECKPOINTS:
        target = stop + delay

        # Entire tilt averaging window must precede next event/gap.
        if target + WINDOW_HALF_WIDTH >= max_end and delay != 0:
            rows.append({
                "Cycle": name,
                "Delay_s": delay,
                "Tilt_nrad": np.nan,
                "Pressure_MPa": np.nan,
                "Recovery_pct": np.nan,
                "Status": "TRUNCATED"
            })
            continue

        theta = tilt_window(target)
        pressure = pressure_at(target)

        tilt_shift = (
            (theta - baseline) * 1e9
            if np.isfinite(theta) else np.nan
        )

        recovery = (
            100 * (theta_stop - tilt_shift) / theta_stop
            if np.isfinite(tilt_shift)
            and abs(theta_stop) > 1.0
            else np.nan
        )

        status = (
            "PASS"
            if np.isfinite(tilt_shift)
            and np.isfinite(pressure)
            else "MISSING_DATA"
        )

        rows.append({
            "Cycle": name,
            "Delay_s": delay,
            "Tilt_nrad": tilt_shift,
            "Pressure_MPa": pressure,
            "Recovery_pct": recovery,
            "Status": status
        })

    plot_mask = (
        (tt >= stop)
        & (tt <= max_end)
    )

    hyd_mask = (
        (ht >= stop)
        & (ht <= max_end)
    )

    fig, ax1 = plt.subplots(figsize=(10, 5))

    ax1.plot(
        tt[plot_mask] - stop,
        (tv[plot_mask] - baseline) * 1e9,
        label="A89-R tilt"
    )
    ax1.set_xlabel("Time after injection stop (s)")
    ax1.set_ylabel("Tilt shift (nrad)")

    ax2 = ax1.twinx()
    ax2.plot(
        ht[hyd_mask] - stop,
        hp[hyd_mask],
        color="tab:red",
        alpha=0.7,
        label="Pressure"
    )
    ax2.set_ylabel("Pressure (MPa)")

    fig.suptitle(
        f"HF1 {name}: Long-term post-injection response"
    )

    fig.tight_layout()
    fig.savefig(
        FIGURES / f"HF1_{name}_long_term_recovery.png",
        dpi=200
    )
    plt.close(fig)

result = pd.DataFrame(rows)

output = ANALYSIS / "HF1_long_term_recovery_metrics.csv"
result.to_csv(output, index=False)

print("\nHF1 LONG-TERM RECOVERY ANALYSIS")
print("=" * 100)

if result.empty:
    print("No valid cycles analyzed.")
else:
    print(result.to_string(index=False))

    print("\nStatus summary:")
    print(result["Status"].value_counts().to_string())

print("\nSaved:", output)
