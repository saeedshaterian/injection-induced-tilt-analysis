from project_paths import HYDRAULIC_ROOT

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent
SOURCE = Path(
    (HYDRAULIC_ROOT / 'hydraulic_data' / 'hf' / 'HF1_hydraulics_0.csv')
)

OUT = PROJECT / "analysis"
OUT.mkdir(exist_ok=True)

columns = [
    "unix_time", "date", "time",
    "flow", "interval_pressure", "packer_pressure"
]

df = pd.read_csv(
    SOURCE, sep=";", names=columns,
    header=None, low_memory=False
)

for col in ["unix_time", "flow",
            "interval_pressure", "packer_pressure"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["unix_time"]).reset_index(drop=True)

signals = ["flow", "interval_pressure", "packer_pressure"]

all_zero = df[signals].eq(0).all(axis=1)

start = 1433326679.0  # 2015-06-03 10:17:59 UTC
end = 1433339047.8    # 2015-06-03 13:44:07.8 UTC

inside = df["unix_time"].between(
    start - 0.001, end + 0.001
)

print("Total rows:", len(df))
print("Rows inside suspected interval:", inside.sum())

print("\nExact zero percentages inside interval:")
for col in signals:
    print(col, 100 * df.loc[inside, col].eq(0).mean())

print("\nAll three zero inside:", all_zero[inside].sum())
print("All three zero outside:", all_zero[~inside].sum())

print("\nNonzero values inside interval:")
for col in signals:
    print(col, df.loc[inside & df[col].ne(0), col].count())

# Save a separate quality-control summary.
summary = pd.DataFrame({
    "metric": [
        "total_rows",
        "suspected_interval_rows",
        "all_three_zero_inside",
        "all_three_zero_outside",
    ],
    "value": [
        len(df),
        int(inside.sum()),
        int(all_zero[inside].sum()),
        int(all_zero[~inside].sum()),
    ]
})

output = OUT / "HF1_hydraulic_gap_validation.csv"
summary.to_csv(output, index=False)

print("\nSaved:", output)
