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

CYCLES_FILE = ANALYSIS / "HF1_injection_cycles_detected.csv"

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

SELECTED = ["C02", "C06", "C07", "C08", "C09"]
CHECKPOINTS = [10, 60, 180, 300]

cycles = pd.read_csv(CYCLES_FILE)

for col in ["start_utc", "end_utc"]:
    cycles[col] = pd.to_datetime(
        cycles[col],
        format="mixed",
        utc=True
    )

cycles = cycles.sort_values(
    "start_utc"
).reset_index(drop=True)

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

# Known invalid zero-filled hydraulic interval.
gap_start = pd.Timestamp(
    "2015-06-03T10:17:59Z"
).timestamp()
gap_end = pd.Timestamp(
    "2015-06-03T13:44:07.800Z"
).timestamp()

hyd = hyd[
    (hyd["unix_time"] < gap_start)
    | (hyd["unix_time"] > gap_end)
]

ht = hyd["unix_time"].to_numpy(float)
hp = hyd["interval_pressure_MPa"].to_numpy(float)
hq = hyd["flow_l_min"].to_numpy(float)

stream = read(str(TILT_FILE))

r_traces = [
    tr for tr in stream
    if tr.stats.channel.endswith("R")
]

if len(r_traces) != 1:
    raise ValueError("Expected exactly one A89-R trace")

tr = r_traces[0]

tilt = np.asarray(
    np.ma.asarray(tr.data, dtype=float).filled(np.nan)
)

tilt_time = (
    tr.stats.starttime.timestamp
    + np.arange(len(tilt))
    / float(tr.stats.sampling_rate)
)


def tilt_mean(center, half_width=2.0):
    mask = (
        (tilt_time >= center - half_width)
        & (tilt_time <= center + half_width)
    )

    values = tilt[mask]
    values = values[np.isfinite(values)]

    if len(values) < 3:
        return np.nan

    return float(np.mean(values))


def pressure_median(t0, t1):
    mask = (ht >= t0) & (ht <= t1)

    values = hp[mask]

    if len(values) < 5:
        return np.nan

    return float(np.median(values))


def pressure_at(time):
    idx = np.searchsorted(ht, time)

    if idx == 0 or idx >= len(ht):
        return np.nan

    if ht[idx] - ht[idx - 1] > 1.0:
        return np.nan

    return float(
        np.interp(
            time,
            ht[idx - 1:idx + 1],
            hp[idx - 1:idx + 1]
        )
    )


rows = []

for i, cycle in cycles.iterrows():
    name = cycle["Cycle"]

    if name not in SELECTED:
        continue

    stop = cycle["end_utc"].timestamp()

    next_start = (
        cycles.iloc[i + 1]["start_utc"].timestamp()
        if i + 1 < len(cycles)
        else np.inf
    )

    p_pre = pressure_median(stop - 5, stop - 1)
    theta_stop = tilt_mean(stop)

    if not np.isfinite(p_pre) or not np.isfinite(theta_stop):
        print(name, "SKIPPED: missing reference data")
        continue

    valid_end = min(stop + 300, next_start - 2.0)

    if stop < gap_start:
        valid_end = min(valid_end, gap_start - 2.0)

    print(f"\n{name}: reference pressure = {p_pre:.3f} MPa")

    for delay in CHECKPOINTS:
        target = stop + delay

        if target + 2.0 >= valid_end:
            continue

        p = pressure_at(target)
        theta = tilt_mean(target)

        if not np.isfinite(p) or not np.isfinite(theta):
            continue

        rows.append({
            "Cycle": name,
            "Delay_s": delay,
            "Pressure_pre_MPa": p_pre,
            "Pressure_MPa": p,
            "Pressure_drop_MPa": p_pre - p,
            "Tilt_change_nrad": (
                (theta - theta_stop) * 1e9
            )
        })

    # Time-resolved data at 1-second intervals.
    times = np.arange(stop + 2, valid_end, 1.0)

    pressures = np.array([
        pressure_at(t) for t in times
    ])

    tilts = np.array([
        tilt_mean(t) for t in times
    ])

    dp = p_pre - pressures
    dtheta = (tilts - theta_stop) * 1e9

    valid = np.isfinite(dp) & np.isfinite(dtheta)

    if valid.sum() < 10:
        continue

    t_plot = times[valid] - stop

    fig, axes = plt.subplots(
        2, 1, figsize=(10, 8)
    )

    axes[0].plot(
        t_plot, dp[valid],
        label="Pressure drop (MPa)"
    )
    axes[0].set_ylabel("Pressure drop (MPa)")
    axes[0].set_xlabel("Time after stop (s)")
    axes[0].legend()

    axes[1].plot(
        t_plot, dtheta[valid],
        label="Tilt change (nrad)"
    )
    axes[1].set_ylabel("Tilt change (nrad)")
    axes[1].set_xlabel("Time after stop (s)")
    axes[1].legend()

    fig.suptitle(
        f"HF1 {name}: Pressure and Tilt relaxation"
    )

    fig.tight_layout()
    fig.savefig(
        FIGURES / f"HF1_{name}_pressure_tilt_relaxation.png",
        dpi=200
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.scatter(
        dp[valid],
        dtheta[valid],
        c=t_plot,
        cmap="viridis",
        s=12
    )

    ax.set_xlabel("Pressure drop (MPa)")
    ax.set_ylabel("Tilt change after stop (nrad)")
    ax.set_title(
        f"HF1 {name}: Tilt vs pressure drop"
    )

    fig.tight_layout()
    fig.savefig(
        FIGURES / f"HF1_{name}_tilt_vs_pressure_drop.png",
        dpi=200
    )
    plt.close(fig)

result = pd.DataFrame(rows)

output = ANALYSIS / "HF1_pressure_tilt_relaxation.csv"
result.to_csv(output, index=False)

print("\nHF1 PRESSURE-TILT RELAXATION")
print("=" * 110)

if result.empty:
    print("No valid observations")
else:
    print(result.to_string(index=False))

print("\nSaved:", output)
