from project_paths import HYDRAULIC_ROOT, TILT_ROOT

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from obspy import read, UTCDateTime

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "analysis"
FIGURES = ROOT / "figures"

ANALYSIS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

HYD_FILE = Path(
    (HYDRAULIC_ROOT / 'hydraulic_data' / 'hf' / 'HF1_hydraulics_0.csv')
)

TILT_FILE = Path(
    (TILT_ROOT / '2021-007_Niemz-et-al_Data' / '2021-007_Niemz-et-al_Data' / 'tilt' / 'A89_HF1_20000s_20s_tilt_RT.mseed')
)

EVENTS = {
    "E01": "2015-06-03T14:53:20Z",
    "E02": "2015-06-03T15:21:00Z",
}

PRE_SECONDS = 60
POST_SECONDS = 180

columns = [
    "unix_time", "date", "time",
    "flow_l_min",
    "interval_pressure_MPa",
    "packer_pressure_MPa",
]

hyd = pd.read_csv(
    HYD_FILE,
    sep=";",
    header=None,
    names=columns,
    low_memory=False,
)

for col in [
    "unix_time",
    "flow_l_min",
    "interval_pressure_MPa",
]:
    hyd[col] = pd.to_numeric(
        hyd[col], errors="coerce"
    )

hyd = hyd.dropna(
    subset=[
        "unix_time",
        "flow_l_min",
        "interval_pressure_MPa",
    ]
).sort_values("unix_time")

stream = read(str(TILT_FILE))
radial = [
    tr for tr in stream
    if tr.stats.channel.endswith("R")
][0]

rows = []

for event_id, event_utc in EVENTS.items():

    t0 = pd.Timestamp(event_utc)
    t0_unix = t0.timestamp()

    start = t0_unix - PRE_SECONDS
    end = t0_unix + POST_SECONDS

    h = hyd[
        (hyd["unix_time"] >= start)
        & (hyd["unix_time"] <= end)
    ].copy()

    if h.empty:
        print("No hydraulic data:", event_id)
        continue

    h["relative_s"] = (
        h["unix_time"] - t0_unix
    )

    # Compute injected volume from event onset.
    post_h = h[h["relative_s"] >= 0].copy()

    t = post_h["relative_s"].to_numpy()
    q = post_h["flow_l_min"].to_numpy()

    volume = np.zeros(len(t))

    if len(t) > 1:
        dt = np.diff(t)
        increments = (
            0.5 * (q[1:] + q[:-1]) * dt / 60
        )
        volume[1:] = np.cumsum(increments)

    post_h["volume_L"] = volume

    h["volume_L"] = np.nan
    h.loc[post_h.index, "volume_L"] = (
        post_h["volume_L"]
    )
    h.loc[h["relative_s"] < 0, "volume_L"] = 0.0

    # Read radial tilt for the same event window.
    t0_obspy = UTCDateTime(event_utc)
    segment = radial.slice(
        t0_obspy - PRE_SECONDS,
        t0_obspy + POST_SECONDS
    )

    tilt = np.ma.asarray(
        segment.data, dtype=float
    ).filled(np.nan)

    tilt_time = (
        np.arange(len(tilt))
        / float(segment.stats.sampling_rate)
        + float(segment.stats.starttime - t0_obspy)
    )

    baseline = np.nanmean(
        tilt[
            (tilt_time >= -60)
            & (tilt_time < 0)
        ]
    )

    tilt_nrad = (tilt - baseline) * 1e9

    # Maximum tilt after event onset.
    post_mask = (
        (tilt_time >= 0)
        & (tilt_time <= POST_SECONDS)
    )

    post_tilt = tilt_nrad[post_mask]
    post_time = tilt_time[post_mask]

    peak_index = np.nanargmax(post_tilt)
    peak_tilt = post_tilt[peak_index]
    peak_time = post_time[peak_index]

    total_volume = float(
        post_h["volume_L"].iloc[-1]
    )

    rows.append({
        "Event": event_id,
        "Event_UTC": event_utc,
        "Peak_tilt_nrad": peak_tilt,
        "Time_to_peak_s": peak_time,
        "Volume_180s_L": total_volume,
        "Peak_pressure_MPa": float(
            post_h["interval_pressure_MPa"].max()
        ),
        "Peak_flow_L_min": float(
            post_h["flow_l_min"].max()
        ),
    })

    fig, axes = plt.subplots(
        3, 1, figsize=(12, 9), sharex=True
    )

    axes[0].plot(
        h["relative_s"],
        h["interval_pressure_MPa"]
    )
    axes[0].set_ylabel("Pressure (MPa)")

    axes[1].plot(
        h["relative_s"],
        h["volume_L"]
    )
    axes[1].set_ylabel("Cumulative volume (L)")

    axes[2].plot(
        tilt_time, tilt_nrad
    )
    axes[2].set_ylabel("A89-R tilt (nrad)")
    axes[2].set_xlabel("Time relative to onset (s)")

    for ax in axes:
        ax.axvline(
            0, color="red", linestyle="--"
        )
        ax.grid(alpha=0.3)
        ax.set_xlim(-PRE_SECONDS, POST_SECONDS)

    fig.suptitle(
        f"HF1 {event_id}: Pressure, Volume and Tilt"
    )

    fig.tight_layout()

    output = FIGURES / (
        f"HF1_{event_id}_pressure_volume_tilt.png"
    )

    fig.savefig(output, dpi=200)
    plt.close(fig)

    print("Saved:", output.name)

results = pd.DataFrame(rows)

output_csv = (
    ANALYSIS / "HF1_injection_volume_tilt_metrics.csv"
)
results.to_csv(output_csv, index=False)

print("\nHF1 INJECTION-VOLUME RESPONSE")
print("=" * 75)
print(results.to_string(index=False))
print("\nSaved:", output_csv)
