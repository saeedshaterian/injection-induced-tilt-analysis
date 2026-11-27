from project_paths import HYDRAULIC_ROOT

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "analysis"
ANALYSIS.mkdir(exist_ok=True)

HYD_FILE = Path(
    (HYDRAULIC_ROOT / 'hydraulic_data' / 'hf' / 'HF1_hydraulics_0.csv')
)

OUTPUT = ANALYSIS / "HF1_injection_cycles_detected.csv"

COLUMNS = [
    "unix_time", "date", "time",
    "flow_l_min",
    "interval_pressure_MPa",
    "packer_pressure_MPa"
]

# Suspicious hydraulic-data interval: exclude completely.
GAP_START = pd.Timestamp(
    "2015-06-03T10:17:59Z"
).timestamp()

GAP_END = pd.Timestamp(
    "2015-06-03T13:44:07.800Z"
).timestamp()

# Preliminary detection settings, not physical constants.
FLOW_ON = 0.5          # L/min
FLOW_OFF = 0.2         # L/min
MIN_DURATION = 5.0    # seconds
MAX_SAMPLE_GAP = 1.0  # seconds
MIN_OFF_DURATION = 2.0  # seconds

df = pd.read_csv(
    HYD_FILE,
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
    df[col] = pd.to_numeric(
        df[col], errors="coerce"
    )

df = df.dropna(
    subset=[
        "unix_time",
        "flow_l_min",
        "interval_pressure_MPa"
    ]
).sort_values("unix_time")

df = df.drop_duplicates("unix_time")

df = df[
    (df["unix_time"] < GAP_START)
    | (df["unix_time"] > GAP_END)
].copy()

t = df["unix_time"].to_numpy(dtype=float)
q = df["flow_l_min"].to_numpy(dtype=float)
p = df["interval_pressure_MPa"].to_numpy(dtype=float)

cycles = []
active = False
start_idx = None
last_on_idx = None
off_start_idx = None


def save_cycle(i0, i1):
    if i1 <= i0:
        return

    tt = t[i0:i1 + 1]
    qq = q[i0:i1 + 1]
    pp = p[i0:i1 + 1]

    duration = tt[-1] - tt[0]

    if duration < MIN_DURATION:
        return

    dt = np.diff(tt)

    # Do not integrate across missing intervals.
    if np.any(dt <= 0) or np.any(dt > MAX_SAMPLE_GAP):
        return

    # Negative flow is not counted as injected volume.
    positive_flow = np.maximum(qq, 0.0)

    volume = np.sum(
        0.5
        * (positive_flow[1:] + positive_flow[:-1])
        * dt / 60.0
    )

    cycles.append({
        "start_utc": pd.to_datetime(
            tt[0], unit="s", utc=True
        ),
        "end_utc": pd.to_datetime(
            tt[-1], unit="s", utc=True
        ),
        "duration_s": duration,
        "volume_L": volume,
        "peak_pressure_MPa": np.max(pp),
        "peak_flow_L_min": np.max(qq),
        "mean_flow_L_min": np.mean(qq),
        "n_samples": len(tt),
    })


for i in range(len(t)):
    # Break a cycle if the sampling becomes discontinuous.
    if i > 0 and (t[i] - t[i - 1]) > MAX_SAMPLE_GAP:
        if active and last_on_idx is not None:
            save_cycle(start_idx, last_on_idx)

        active = False
        start_idx = None
        last_on_idx = None
        off_start_idx = None

    if not active:
        if q[i] >= FLOW_ON:
            active = True
            start_idx = i
            last_on_idx = i
            off_start_idx = None
    else:
        if q[i] >= FLOW_OFF:
            last_on_idx = i
            off_start_idx = None
        else:
            if off_start_idx is None:
                off_start_idx = i

            if t[i] - t[off_start_idx] >= MIN_OFF_DURATION:
                if last_on_idx is not None:
                    save_cycle(start_idx, last_on_idx)

                active = False
                start_idx = None
                last_on_idx = None
                off_start_idx = None

if active and last_on_idx is not None:
    save_cycle(start_idx, last_on_idx)

result = pd.DataFrame(cycles)

if not result.empty:
    result = result.sort_values(
        "start_utc"
    ).reset_index(drop=True)

    result.insert(
        0,
        "Cycle",
        [
            f"C{i:02d}"
            for i in range(1, len(result) + 1)
        ]
    )

    result.to_csv(OUTPUT, index=False)

print("\nHF1 INJECTION CYCLE DETECTION")
print("=" * 85)
print("Valid hydraulic samples:", len(df))
print("Flow ON threshold:", FLOW_ON, "L/min")
print("Flow OFF threshold:", FLOW_OFF, "L/min")
print("Detected cycles:", len(result))

if not result.empty:
    print("\nDetected cycles:")
    print(result.to_string(index=False))
    print("\nSaved:", OUTPUT)
else:
    print("No cycles passed detection criteria.")
