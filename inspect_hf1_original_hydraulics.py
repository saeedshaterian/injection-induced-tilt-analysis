from project_paths import HYDRAULIC_ROOT

from pathlib import Path
import pandas as pd

# Set this to the folder containing HF1_hydraulics files.
DATA_DIR = Path(
    (HYDRAULIC_ROOT)
)

matches = sorted(
    p for p in DATA_DIR.rglob("HF1_hydraulics_0*")
    if p.is_file()
)

if not matches:
    raise FileNotFoundError(
        "HF1_hydraulics_0 not found. Check DATA_DIR."
    )

file_path = matches[0]
print("Reading:", file_path)

columns = [
    "unix_time",
    "date",
    "time",
    "flow_l_min",
    "interval_pressure_MPa",
    "packer_pressure_MPa",
]

df = pd.read_csv(
    file_path,
    sep=";",
    header=None,
    names=columns,
    comment="#",
    low_memory=False,
)

# Remove an optional header row.
df["unix_time"] = pd.to_numeric(
    df["unix_time"], errors="coerce"
)
df = df.dropna(subset=["unix_time"]).copy()

for col in columns[3:]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["timestamp"] = pd.to_datetime(
    df["unix_time"], unit="s", utc=True
)

print("\nRows:", len(df))
print("Start:", df["timestamp"].min())
print("End:", df["timestamp"].max())

targets = [
    "2015-06-03 10:20:00",
    "2015-06-03 12:00:00",
    "2015-06-03 13:45:00",
]

for target in targets:
    t = pd.Timestamp(target, tz="UTC")

    subset = df[
        (df["timestamp"] >= t - pd.Timedelta(seconds=1))
        & (df["timestamp"] <= t + pd.Timedelta(seconds=1))
    ]

    print("\n" + "=" * 75)
    print("TARGET:", target, "UTC")
    print("=" * 75)

    if subset.empty:
        print("No data at this time in this file.")
    else:
        print(
            subset[
                [
                    "timestamp",
                    "flow_l_min",
                    "interval_pressure_MPa",
                    "packer_pressure_MPa",
                ]
            ].to_string(index=False)
        )
