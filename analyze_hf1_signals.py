from project_paths import TILT_ROOT

from pathlib import Path
import numpy as np
import pandas as pd
from obspy import read

base_dir = Path(
    (TILT_ROOT / '2021-007_Niemz-et-al_Data')
)
data_dir = base_dir / "2021-007_Niemz-et-al_Data"
tilt_dir = data_dir / "tilt"
injection_dir = data_dir / "injection_parameters"

tilt_files = {
    "A89": tilt_dir / "A89_HF1_20000s_20s_tilt_RT.mseed",
    "A8B": tilt_dir / "A8B_HF1_1333s_20s_tilt_RT.mseed",
}

pressure = read(str(injection_dir / "press_HF1_0.mseed"))[0]
injection_start = pressure.stats.starttime
injection_end = pressure.stats.endtime

# Compare a 30-minute pre-injection window with the injection period.
pre_start = injection_start - 30 * 60
pre_end = injection_start
inj_start = injection_start
inj_end = injection_end

rows = []

for station, file_path in tilt_files.items():
    stream = read(str(file_path))

    for component in ("R", "T"):
        traces = [
            tr for tr in stream
            if tr.stats.channel.endswith(component)
        ]

        if not traces:
            print(f"Missing {component} component for {station}")
            continue

        tr = traces[0]

        for period_name, start, end in [
            ("Pre-injection", pre_start, pre_end),
            ("During injection", inj_start, inj_end),
        ]:
            segment = tr.slice(start, end)
            values = np.asarray(segment.data, dtype=float)
            values = values[np.isfinite(values)]

            if values.size == 0:
                print(f"No data: {station} {component} {period_name}")
                continue

            rows.append({
                "Station": station,
                "Component": component,
                "Period": period_name,
                "Samples": values.size,
                "Mean (rad)": np.mean(values),
                "Std (rad)": np.std(values),
                "Min (rad)": np.min(values),
                "Max (rad)": np.max(values),
                "Range (rad)": np.ptp(values),
                "RMS (rad)": np.sqrt(np.mean(values ** 2)),
            })

results = pd.DataFrame(rows)

pd.set_option("display.width", 180)
pd.set_option("display.max_columns", None)

print("\nHF1 TILT SUMMARY")
print(results.to_string(index=False))

output_dir = Path("analysis")
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "HF1_tilt_summary.csv"
results.to_csv(output_file, index=False)

print("\nSummary saved to:", output_file.resolve())
