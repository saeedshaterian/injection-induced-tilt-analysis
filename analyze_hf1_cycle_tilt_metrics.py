from project_paths import TILT_ROOT

from pathlib import Path
import numpy as np
import pandas as pd
from obspy import read

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "analysis"
ANALYSIS.mkdir(exist_ok=True)

CYCLE_FILE = ANALYSIS / "HF1_injection_cycles_detected.csv"
OUTPUT_FILE = ANALYSIS / "HF1_cycle_tilt_metrics.csv"

TILT_DIR = Path(
    (TILT_ROOT / '2021-007_Niemz-et-al_Data' / '2021-007_Niemz-et-al_Data' / 'tilt')
)

TILT_FILES = {
    "A89": TILT_DIR / "A89_HF1_20000s_20s_tilt_RT.mseed",
    "A8B": TILT_DIR / "A8B_HF1_1333s_20s_tilt_RT.mseed",
}

PRE_SECONDS = 60
POST_SECONDS = 60
MIN_COVERAGE = 0.95

cycles = pd.read_csv(CYCLE_FILE)
cycles["start_utc"] = pd.to_datetime(
    cycles["start_utc"],
    format="mixed",
    utc=True,
    errors="raise"
)

cycles["end_utc"] = pd.to_datetime(
    cycles["end_utc"],
    format="mixed",
    utc=True,
    errors="raise"
)
cycles = cycles.sort_values("start_utc").reset_index(drop=True)

streams = {
    station: read(str(path))
    for station, path in TILT_FILES.items()
}


def extract_values(trace, start, end):
    """Return finite samples in [start, end)."""
    t0 = trace.stats.starttime.timestamp
    fs = float(trace.stats.sampling_rate)

    values = np.ma.asarray(
        trace.data, dtype=float
    ).filled(np.nan)

    times = t0 + np.arange(len(values)) / fs

    mask = (
        (times >= start.timestamp())
        & (times < end.timestamp())
    )

    selected = values[mask]
    selected = selected[np.isfinite(selected)]

    expected = (end - start).total_seconds() * fs

    coverage = (
        len(selected) / expected
        if expected > 0 else 0.0
    )

    return selected, coverage


rows = []

for i, cycle in cycles.iterrows():
    start = cycle["start_utc"]
    end = cycle["end_utc"]

    pre_start = start - pd.Timedelta(seconds=PRE_SECONDS)
    post_end = end + pd.Timedelta(seconds=POST_SECONDS)

    previous_end = (
        cycles.iloc[i - 1]["end_utc"]
        if i > 0 else None
    )
    next_start = (
        cycles.iloc[i + 1]["start_utc"]
        if i < len(cycles) - 1 else None
    )

    pre_overlap = (
        previous_end is not None
        and pre_start < previous_end
    )

    post_overlap = (
        next_start is not None
        and post_end > next_start
    )

    for station, stream in streams.items():
        for component in ("R", "T"):
            matching = [
                tr for tr in stream
                if tr.stats.channel.endswith(component)
            ]

            if not matching:
                continue

            trace = matching[0]

            pre, pre_cov = extract_values(
                trace, pre_start, start
            )

            during, during_cov = extract_values(
                trace, start, end
            )

            post, post_cov = extract_values(
                trace, end, post_end
            )

            quality = []

            if pre_overlap:
                quality.append("PRE_OVERLAP")

            if post_overlap:
                quality.append("POST_OVERLAP")

            if min(
                pre_cov, during_cov, post_cov
            ) < MIN_COVERAGE:
                quality.append("LOW_COVERAGE")

            if not len(pre) or not len(during) or not len(post):
                quality.append("EMPTY_WINDOW")

            if "EMPTY_WINDOW" in quality:
                baseline = np.nan
                pre_std = np.nan
                end_shift = np.nan
                during_max = np.nan
                during_min = np.nan
                post_mean_shift = np.nan
                post_end_shift = np.nan
            else:
                baseline = float(np.mean(pre))
                pre_std = float(np.std(pre))

                # Mean of final 5 seconds during injection.
                fs = float(trace.stats.sampling_rate)
                n_end = max(1, int(round(5 * fs)))

                end_shift = float(
                    np.mean(during[-n_end:]) - baseline
                )

                during_max = float(
                    np.max(during) - baseline
                )
                during_min = float(
                    np.min(during) - baseline
                )

                post_mean_shift = float(
                    np.mean(post) - baseline
                )

                post_end_shift = float(
                    np.mean(post[-n_end:]) - baseline
                )

            volume = float(cycle["volume_L"])

            rows.append({
                "Cycle": cycle["Cycle"],
                "Station": station,
                "Component": component,
                "Start_UTC": start,
                "End_UTC": end,
                "Duration_s": cycle["duration_s"],
                "Volume_L": volume,
                "Peak_pressure_MPa": cycle["peak_pressure_MPa"],
                "Peak_flow_L_min": cycle["peak_flow_L_min"],
                "Pre_coverage": pre_cov,
                "During_coverage": during_cov,
                "Post_coverage": post_cov,
                "Pre_std_nrad": pre_std * 1e9,
                "End_shift_nrad": end_shift * 1e9,
                "During_max_nrad": during_max * 1e9,
                "During_min_nrad": during_min * 1e9,
                "Post_mean_shift_nrad": post_mean_shift * 1e9,
                "Post_end_shift_nrad": post_end_shift * 1e9,
                "End_shift_per_L_nrad_L": (
                    end_shift * 1e9 / volume
                    if volume > 0 else np.nan
                ),
                "Quality": (
                    "|".join(quality)
                    if quality else "PASS"
                ),
            })

result = pd.DataFrame(rows)
result.to_csv(OUTPUT_FILE, index=False)

print("\nHF1 ALL-CYCLE TILT RESPONSE")
print("=" * 95)

print("Cycles:", result["Cycle"].nunique())
print("Total channel-cycle combinations:", len(result))

print("\nQuality summary:")
print(result["Quality"].value_counts().to_string())

print("\nA89-R cycle metrics:")
subset = result[
    (result["Station"] == "A89")
    & (result["Component"] == "R")
]

print(
    subset[
        [
            "Cycle",
            "Volume_L",
            "Peak_pressure_MPa",
            "End_shift_nrad",
            "During_max_nrad",
            "Post_mean_shift_nrad",
            "End_shift_per_L_nrad_L",
            "Quality",
        ]
    ].to_string(index=False)
)

print("\nSaved:", OUTPUT_FILE)
