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

PRE_SECONDS = 60
POST_SECONDS = 60
MIN_PRESSURE = 5.0

cycles = pd.read_csv(CYCLE_FILE)
metrics = pd.read_csv(METRIC_FILE)

for column in ["start_utc", "end_utc"]:
    cycles[column] = pd.to_datetime(
        cycles[column],
        format="mixed",
        utc=True
    )

valid = metrics[
    (metrics["Station"] == "A89")
    & (metrics["Component"] == "R")
    & (metrics["Quality"] == "PASS")
    & (metrics["Peak_pressure_MPa"] >= MIN_PRESSURE)
]

cycles = cycles[
    cycles["Cycle"].isin(valid["Cycle"])
].copy()

hyd = pd.read_csv(
    HYD_FILE,
    sep=";",
    header=None,
    names=HYD_COLUMNS,
    low_memory=False
)

for column in [
    "unix_time",
    "flow_l_min",
    "interval_pressure_MPa"
]:
    hyd[column] = pd.to_numeric(
        hyd[column],
        errors="coerce"
    )

hyd = hyd.dropna(
    subset=[
        "unix_time",
        "flow_l_min",
        "interval_pressure_MPa"
    ]
).sort_values("unix_time")

stream = read(str(TILT_FILE))

r_traces = [
    tr for tr in stream
    if tr.stats.channel.endswith("R")
]

if len(r_traces) != 1:
    raise ValueError(
        "Expected exactly one A89-R trace."
    )

trace = r_traces[0]

tilt_values = np.ma.asarray(
    trace.data, dtype=float
).filled(np.nan)

tilt_time = (
    trace.stats.starttime.timestamp
    + np.arange(len(tilt_values))
    / float(trace.stats.sampling_rate)
)

rows = []

for _, cycle in cycles.iterrows():
    name = cycle["Cycle"]
    start = cycle["start_utc"].timestamp()
    end = cycle["end_utc"].timestamp()

    h = hyd[
        (hyd["unix_time"] >= start)
        & (hyd["unix_time"] <= end)
    ].copy()

    if len(h) < 2:
        continue

    ht = h["unix_time"].to_numpy(dtype=float)
    q = h["flow_l_min"].to_numpy(dtype=float)
    p = h["interval_pressure_MPa"].to_numpy(dtype=float)

    dt = np.diff(ht)

    if np.any(dt <= 0) or np.any(dt > 1.0):
        print(name, "SKIPPED: hydraulic sampling gap")
        continue

    cumulative_volume = np.zeros(len(h))

    cumulative_volume[1:] = np.cumsum(
        0.5
        * (
            np.maximum(q[1:], 0)
            + np.maximum(q[:-1], 0)
        )
        * dt / 60
    )

    pre_mask = (
        (tilt_time >= start - PRE_SECONDS)
        & (tilt_time < start)
    )

    during_mask = (
        (tilt_time >= start)
        & (tilt_time <= end)
    )

    post_mask = (
        (tilt_time > end)
        & (tilt_time <= end + POST_SECONDS)
    )

    baseline_data = tilt_values[pre_mask]

    if len(baseline_data) < 50:
        print(name, "SKIPPED: insufficient baseline")
        continue

    if not np.all(np.isfinite(baseline_data)):
        print(name, "SKIPPED: invalid baseline")
        continue

    baseline = np.mean(baseline_data)

    selected_mask = during_mask | post_mask

    tt = tilt_time[selected_mask]
    yy = (tilt_values[selected_mask] - baseline) * 1e9

    valid_tilt = np.isfinite(yy)
    tt = tt[valid_tilt]
    yy = yy[valid_tilt]

    # Use only during-injection tilt for regression.
    inside = tt <= end

    x_time = tt[inside]
    y_tilt = yy[inside]

    if len(x_time) < 10:
        continue

    volume_at_tilt = np.interp(
        x_time, ht, cumulative_volume
    )

    pressure_at_tilt = np.interp(
        x_time, ht, p
    )

    # Descriptive linear relation within each cycle.
    slope, intercept = np.polyfit(
        volume_at_tilt, y_tilt, 1
    )

    fitted = slope * volume_at_tilt + intercept

    ss_res = np.sum((y_tilt - fitted) ** 2)
    ss_tot = np.sum((y_tilt - np.mean(y_tilt)) ** 2)

    r2 = (
        1 - ss_res / ss_tot
        if ss_tot > 0 else np.nan
    )

    rows.append({
        "Cycle": name,
        "N_tilt_samples": len(y_tilt),
        "Volume_L": cumulative_volume[-1],
        "Tilt_end_nrad": y_tilt[-1],
        "Slope_nrad_per_L": slope,
        "Intercept_nrad": intercept,
        "Within_cycle_R2": r2,
    })

    fig, axes = plt.subplots(
        3, 1,
        figsize=(10, 9),
        sharex=True
    )

    axes[0].plot(
        ht - start, p
    )
    axes[0].set_ylabel("Pressure (MPa)")

    axes[1].plot(
        ht - start, cumulative_volume
    )
    axes[1].set_ylabel("Cumulative volume (L)")

    axes[2].plot(
        tt - start, yy
    )
    axes[2].axvline(
        end - start,
        linestyle="--",
        color="black",
        label="Injection stop"
    )
    axes[2].set_ylabel("A89-R tilt shift (nrad)")
    axes[2].set_xlabel("Time since injection start (s)")
    axes[2].legend()

    fig.suptitle(
        f"HF1 {name}: Pressure, Volume and Tilt"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"HF1_{name}_temporal_response.png",
        dpi=200
    )
    plt.close(fig)

result = pd.DataFrame(rows)

output = ANALYSIS / "HF1_temporal_response_metrics.csv"
result.to_csv(output, index=False)

print("\nHF1 TEMPORAL RESPONSE ANALYSIS")
print("=" * 90)

if result.empty:
    print("No valid cycles were analyzed.")
else:
    print(result.to_string(index=False))

print("\nSaved:", output)
