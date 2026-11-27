from project_paths import TILT_ROOT

from pathlib import Path
import numpy as np
from obspy import read

# مسیر پوشه اصلی داده‌ها
base_dir = Path(
    (TILT_ROOT / '2021-007_Niemz-et-al_Data')
)

# پوشه داخلی مجموعه‌داده
data_dir = base_dir / "2021-007_Niemz-et-al_Data"

files_to_check = {
    "Tilt A89": data_dir / "tilt" / "A89_HF1_20000s_20s_tilt_RT.mseed",
    "Tilt A8B": data_dir / "tilt" / "A8B_HF1_1333s_20s_tilt_RT.mseed",
    "Injection pressure": data_dir / "injection_parameters" / "press_HF1_0.mseed",
    "Injection flow": data_dir / "injection_parameters" / "back_correct_flow_HF1_0.mseed",
}

def inspect_file(label, file_path):
    print("\n" + "=" * 75)
    print(label)
    print("File:", file_path.name)

    if not file_path.exists():
        print("ERROR: File not found:", file_path)
        return

    try:
        stream = read(str(file_path))
        print(stream)

        for i, tr in enumerate(stream):
            data = np.ma.asarray(tr.data)
            valid = data.compressed() if np.ma.isMaskedArray(data) else np.asarray(data).ravel()
            valid = valid[np.isfinite(valid)]

            print(f"\nTrace {i + 1}")
            print("ID:", tr.id)
            print("Start:", tr.stats.starttime)
            print("End:", tr.stats.endtime)
            print("Sampling rate (Hz):", tr.stats.sampling_rate)
            print("Interval (seconds):", tr.stats.delta)
            print("Number of samples:", tr.stats.npts)

            if valid.size:
                print("Minimum:", float(np.min(valid)))
                print("Maximum:", float(np.max(valid)))
                print("Mean:", float(np.mean(valid)))
            else:
                print("No valid numeric samples.")

    except Exception as exc:
        print("ERROR while reading:", repr(exc))

for label, path in files_to_check.items():
    inspect_file(label, path)

print("\nHF1 inspection completed.")
