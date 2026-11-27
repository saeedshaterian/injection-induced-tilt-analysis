
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "analysis"

source = ANALYSIS / "HF1_tilt_event_quality_classification.csv"
df = pd.read_csv(source)

df["Start_UTC"] = pd.to_datetime(df["Start_UTC"], utc=True)
df["End_UTC"] = pd.to_datetime(df["End_UTC"], utc=True)

hydraulic_start = pd.Timestamp("2015-06-03T09:40:21Z")
hydraulic_end = pd.Timestamp("2015-06-03T15:35:28.8Z")

gap_start = pd.Timestamp("2015-06-03T10:17:59Z")
gap_end = pd.Timestamp("2015-06-03T13:44:08Z")

# Entire 10-minute window must be covered by hydraulic records.
covered = (
    (df["Start_UTC"] >= hydraulic_start)
    & (df["End_UTC"] <= hydraulic_end)
)

# Exclude any window overlapping the suspected gap.
overlaps_gap = (
    (df["Start_UTC"] < gap_end)
    & (df["End_UTC"] > gap_start)
)

df["Eligible_for_hydraulic_analysis"] = (
    covered & ~overlaps_gap
)

eligible = df[df["Eligible_for_hydraulic_analysis"]].copy()

output = ANALYSIS / "HF1_eligible_analysis_windows.csv"
eligible.to_csv(output, index=False)

print("\nHF1 ANALYSIS WINDOW ELIGIBILITY")
print("=" * 65)
print("Total windows:", len(df))
print("Eligible windows:", len(eligible))
print("Excluded windows:", len(df) - len(eligible))

print("\nEligible windows by station/component:")
print(
    eligible.groupby(["Station", "Component"])
    .size()
    .to_string()
)

print("\nEligible time ranges:")
for (station, component), group in eligible.groupby(
    ["Station", "Component"]
):
    print(
        station, component,
        group["Start_UTC"].min(),
        "to",
        group["End_UTC"].max()
    )

print("\nSaved:", output)
