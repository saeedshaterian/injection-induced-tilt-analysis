
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT = Path(__file__).resolve().parent
ANALYSIS = PROJECT / "analysis"

INPUT = ANALYSIS / "HF1_window_outlier_screen.csv"
OUTPUT = ANALYSIS / "HF1_tilt_event_quality_classification.csv"

df = pd.read_csv(INPUT)

gap_start = pd.Timestamp("2015-06-03T10:17:59Z")
gap_end_exclusive = pd.Timestamp("2015-06-03T13:44:08Z")

df["Start_UTC"] = pd.to_datetime(
    df["Start_UTC"], utc=True
)

# Original tilt analysis used 10-minute windows.
df["End_UTC"] = df["Start_UTC"] + pd.Timedelta(minutes=10)

def classify(row):
    start = row["Start_UTC"]
    end = row["End_UTC"]

    overlap_start = max(start, gap_start)
    overlap_end = min(end, gap_end_exclusive)

    overlap_seconds = max(
        0.0, (overlap_end - overlap_start).total_seconds()
    )

    if overlap_seconds == 0:
        quality = "outside_suspected_gap"
    elif overlap_seconds >= (end - start).total_seconds():
        quality = "inside_suspected_gap"
    else:
        quality = "partial_gap_overlap"

    return pd.Series({
        "Hydraulic_data_quality": quality,
        "Gap_overlap_seconds": overlap_seconds,
        "Gap_overlap_pct": (
            100 * overlap_seconds
            / (end - start).total_seconds()
        ),
    })

df = pd.concat([df, df.apply(classify, axis=1)], axis=1)

df.to_csv(OUTPUT, index=False)

print("\nHF1 TILT EVENT QUALITY CLASSIFICATION")
print("=" * 85)

columns = [
    "Station",
    "Component",
    "Start_UTC",
    "Hydraulic_data_quality",
    "Gap_overlap_pct",
]

print(df[columns].to_string(index=False))

print("\nClassification counts:")
print(df["Hydraulic_data_quality"].value_counts())

print("\nSaved:", OUTPUT)
