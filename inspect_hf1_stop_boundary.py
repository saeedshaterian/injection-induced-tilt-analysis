from project_paths import HYDRAULIC_ROOT

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "analysis"

CYCLES_FILE = ANALYSIS / "HF1_injection_cycles_detected.csv"

HYD_FILE = Path(
    (HYDRAULIC_ROOT / 'hydraulic_data' / 'hf' / 'HF1_hydraulics_0.csv')
)

COLS = [
    "unix_time", "date", "time",
    "flow_l_min",
    "interval_pressure_MPa",
    "packer_pressure_MPa"
]

SELECTED = ["C02", "C06", "C07", "C08", "C09"]

cycles = pd.read_csv(CYCLES_FILE)

cycles["end_utc"] = pd.to_datetime(
    cycles["end_utc"],
    format="mixed",
    utc=True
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

rows = []

for _, cycle in cycles.iterrows():
    name = cycle["Cycle"]

    if name not in SELECTED:
        continue

    stop = cycle["end_utc"].timestamp()

    local = hyd[
        (hyd["unix_time"] >= stop - 1)
        & (hyd["unix_time"] <= stop + 5)
    ].copy()

    local["relative_s"] = (
        local["unix_time"] - stop
    ).round(3)

    print(f"\n{name}: FLOW NEAR STOP")
    print(
        local[
            [
                "relative_s",
                "flow_l_min",
                "interval_pressure_MPa"
            ]
        ].to_string(index=False)
    )

    for offset in [0, 1, 2]:
        window = hyd[
            (hyd["unix_time"] >= stop + offset)
            & (hyd["unix_time"] <= stop + 300)
        ].copy()

        if window.empty:
            continue

        max_flow = window["flow_l_min"].max()

        max_idx = window["flow_l_min"].idxmax()
        peak_time = (
            hyd.loc[max_idx, "unix_time"] - stop
        )

        rows.append({
            "Cycle": name,
            "Start_offset_s": offset,
            "Max_flow_L_min": max_flow,
            "Peak_relative_time_s": peak_time,
            "Samples_above_0_2": int(
                (window["flow_l_min"] > 0.2).sum()
            )
        })

summary = pd.DataFrame(rows)

print("\nBOUNDARY INSPECTION SUMMARY")
print("=" * 90)
print(summary.to_string(index=False))

output = ANALYSIS / "HF1_stop_boundary_inspection.csv"
summary.to_csv(output, index=False)

print("\nSaved:", output)
