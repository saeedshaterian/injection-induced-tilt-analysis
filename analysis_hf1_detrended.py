from project_paths import TILT_ROOT

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import detrend
from obspy import read

base_dir = Path(
    (TILT_ROOT / '2021-007_Niemz-et-al_Data')
)
data_dir = base_dir / "2021-007_Niemz-et-al_Data"
tilt_dir = data_dir / "tilt"
injection_dir = data_dir / "injection_parameters"

pressure = read(
    str(injection_dir / "press_HF1_0.mseed")
)[0]

start = pressure.stats.starttime
end = pressure.stats.endtime

periods = {
    "Pre-injection": (start - 1800, start),
    "During injection": (start, end),
    "Post-injection": (end, end + 1800),
}

files = {
    "A89": tilt_dir / "A89_HF1_20000s_20s_tilt_RT.mseed",
    "A8B": tilt_dir / "A8B_HF1_1333s_20s_tilt_RT.mseed",
}

rows = []

for station, path in files.items():
    stream = read(str(path))

    for component in ("R", "T"):
        matching = [
            tr for tr in stream
            if tr.stats.channel.endswith(component)
        ]

        if not matching:
            continue

        trace = matching[0]

        for period_name, (t0, t1) in periods.items():
            segment = trace.slice(t0, t1)
            values = np.asarray(segment.data, dtype=float)
            values = values[np.isfinite(values)]

            if len(values) < 10:
                print("Insufficient data:", station, component, period_name)
                continue

            detrended = detrend(values, type="linear")

            rows.append({
                "Station": station,
                "Component": component,
                "Period": period_name,
                "Samples": len(values),
                "Raw_std_rad": np.std(values),
                "Detrended_std_rad": np.std(detrended),
                "Detrended_RMS_rad": np.sqrt(np.mean(detrended ** 2)),
                "Detrended_p95_abs_rad": np.percentile(
                    np.abs(detrended), 95
                ),
            })

results = pd.DataFrame(rows)

print("\nHF1 DETRENDED SUMMARY")
print(results.to_string(index=False))

out_dir = Path("analysis")
out_dir.mkdir(exist_ok=True)

out_file = out_dir / "HF1_detrended_summary.csv"
results.to_csv(out_file, index=False)

print("\nSaved:", out_file.resolve())
