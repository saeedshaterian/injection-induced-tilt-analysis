
"""Inspect HF1 MiniSEED trace metadata for station A89."""

from obspy import read
from project_paths import HF1_A89_FILE

st = read(str(HF1_A89_FILE))

print(st)
print("\nTrace details:")

for trace in st:
    print(f"Network: {trace.stats.network}")
    print(f"Station: {trace.stats.station}")
    print(f"Channel: {trace.stats.channel}")
    print(f"Start time: {trace.stats.starttime}")
    print(f"End time: {trace.stats.endtime}")
    print(f"Sampling rate: {trace.stats.sampling_rate} Hz")
    print(f"Number of samples: {trace.stats.npts}")
    print("Units: check the dataset documentation")
