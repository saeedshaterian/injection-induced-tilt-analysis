from project_paths import HYDRAULIC_ROOT

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "analysis"
ANALYSIS.mkdir(exist_ok=True)

HYDRAULIC_FILE = Path(
    (HYDRAULIC_ROOT / 'hydraulic_data' / 'hf' / 'HF1_hydraulics_0.csv')
)

OUTPUT_FILE = ANALYSIS / "HF1_hydraulic_events.csv"

GAP_START = pd.Timestamp("2015-06-03T10:17:59Z")
GAP_END = pd.Timestamp("2015-06-03T13:44:07.800Z")

COLUMNS = [
    "unix_time",
    "date",
    "time",
    "flow_l_min",
    "interval_pressure_MPa",
    "packer_pressure_MPa",
]


def load_hydraulics():
    df = pd.read_csv(
        HYDRAULIC_FILE,
        sep=";",
        header=None,
        names=COLUMNS,
        low_memory=False,
    )

    for col in [
        "unix_time",
        "flow_l_min",
        "interval_pressure_MPa",
        "packer_pressure_MPa",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(
        subset=[
            "unix_time",
            "flow_l_min",
            "interval_pressure_MPa",
        ]
    ).copy()

    df["timestamp"] = pd.to_datetime(
        df["unix_time"],
        unit="s",
        utc=True,
    )

    df = df.sort_values("timestamp")
    df = df.drop_duplicates("timestamp")
    df = df.set_index("timestamp")

    # Exclude the suspicious all-zero interval.
    df = df[
        (df.index < GAP_START)
        | (df.index > GAP_END)
    ].copy()

    return df


def detect_events(df):
    signals = [
        "interval_pressure_MPa",
        "flow_l_min",
    ]

    sec = df[signals].resample("1s").median()

    # Five-second changes, requiring a continuous sequence
    # of available one-second samples.
    valid = sec[signals].notna().all(axis=1)
    valid_window = valid.rolling(6).sum().eq(6)

    sec["dP_5s"] = sec[
        "interval_pressure_MPa"
    ].diff(5)

    sec["dQ_5s"] = sec[
        "flow_l_min"
    ].diff(5)

    sec.loc[
        ~valid_window,
        ["dP_5s", "dQ_5s"]
    ] = np.nan

    threshold_p = sec["dP_5s"].abs().quantile(0.99)
    threshold_q = sec["dQ_5s"].abs().quantile(0.99)

    candidates = sec[
        (sec["dP_5s"].abs() > threshold_p)
        | (sec["dQ_5s"].abs() > threshold_q)
    ].copy()

    if candidates.empty:
        return pd.DataFrame(), threshold_p, threshold_q

    # Group nearby candidates into event clusters.
    group_id = (
        candidates.index.to_series()
        .diff()
        .gt(pd.Timedelta(seconds=30))
        .cumsum()
    )

    events = []

    for _, group in candidates.groupby(group_id):
        peak_p = group["dP_5s"].abs().idxmax()
        peak_q = group["dQ_5s"].abs().idxmax()

        events.append({
            "event_start_utc": group.index.min(),
            "event_end_utc": group.index.max(),
            "duration_s": (
                group.index.max() - group.index.min()
            ).total_seconds(),
            "peak_pressure_time_utc": peak_p,
            "peak_flow_time_utc": peak_q,
            "max_abs_dP_5s_MPa": group["dP_5s"].abs().max(),
            "max_abs_dQ_5s_L_min": group["dQ_5s"].abs().max(),
            "candidate_seconds": len(group),
        })

    return pd.DataFrame(events), threshold_p, threshold_q


def main():
    print("\nHF1 HYDRAULIC EVENT DETECTION")
    print("=" * 65)

    df = load_hydraulics()

    print("Valid hydraulic samples:", len(df))
    print("Start:", df.index.min())
    print("End:", df.index.max())

    events, threshold_p, threshold_q = detect_events(df)

    print("\nDetection thresholds:")
    print("Pressure:", threshold_p, "MPa / 5s")
    print("Flow:", threshold_q, "L/min / 5s")

    print("\nDetected event clusters:", len(events))

    if not events.empty:
        events.to_csv(OUTPUT_FILE, index=False)

        print("\nTop events:")
        print(
            events.sort_values(
                "max_abs_dP_5s_MPa",
                ascending=False,
            ).head(15).to_string(index=False)
        )

        print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
