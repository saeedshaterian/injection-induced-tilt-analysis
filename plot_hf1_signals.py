from project_paths import TILT_ROOT

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from obspy import read, UTCDateTime

# Dataset paths
base_dir = Path(
    (TILT_ROOT / '2021-007_Niemz-et-al_Data')
)
data_dir = base_dir / "2021-007_Niemz-et-al_Data"

tilt_dir = data_dir / "tilt"
injection_dir = data_dir / "injection_parameters"

# HF1 files
tilt_files = {
    "A89": tilt_dir / "A89_HF1_20000s_20s_tilt_RT.mseed",
    "A8B": tilt_dir / "A8B_HF1_1333s_20s_tilt_RT.mseed",
}

pressure_file = injection_dir / "press_HF1_0.mseed"
flow_file = injection_dir / "back_correct_flow_HF1_0.mseed"

# Read injection data
pressure = read(str(pressure_file))
flow = read(str(flow_file))

pressure_trace = pressure[0]
flow_trace = flow[0]

# Plot window: 30 minutes before and after injection
injection_start = pressure_trace.stats.starttime
injection_end = pressure_trace.stats.endtime

window_start = injection_start - 30 * 60
window_end = injection_end + 30 * 60

# Create figure
fig, axes = plt.subplots(
    4, 1, figsize=(14, 12), sharex=True
)

# Plot horizontal components R and T
for station, file_path in tilt_files.items():
    stream = read(str(file_path))
    stream_window = stream.slice(window_start, window_end)

    for component, ax in [("R", axes[0]), ("T", axes[1])]:
        traces = [
            tr for tr in stream_window
            if tr.stats.channel.endswith(component)
        ]

        for tr in traces:
            ax.plot(
                tr.times(type="matplotlib"),
                tr.data,
                linewidth=0.8,
                label=station
            )

axes[0].set_title("HF1: Radial component (R)")
axes[1].set_title("HF1: Transverse component (T)")

axes[0].set_ylabel("Tilt (rad)")
axes[1].set_ylabel("Tilt (rad)")

axes[0].legend()
axes[1].legend()

# Plot injection pressure
axes[2].plot(
    pressure_trace.times(type="matplotlib"),
    pressure_trace.data,
    linewidth=0.8
)
axes[2].set_title("HF1: Injection pressure")
axes[2].set_ylabel("Pressure (dataset units)")

# Plot corrected injection flow
axes[3].plot(
    flow_trace.times(type="matplotlib"),
    flow_trace.data,
    linewidth=0.8
)
axes[3].set_title("HF1: Back-corrected injection flow")
axes[3].set_ylabel("Flow (dataset units)")
axes[3].set_xlabel("Time (UTC)")

# Format time axis
for ax in axes:
    ax.axvline(
        injection_start.matplotlib_date,
        linestyle="--",
        linewidth=1,
        label="Injection start"
    )
    ax.axvline(
        injection_end.matplotlib_date,
        linestyle=":",
        linewidth=1,
        label="Injection end"
    )
    ax.grid(True, alpha=0.3)

axes[-1].xaxis.set_major_formatter(
    mdates.DateFormatter("%H:%M")
)
fig.autofmt_xdate()

fig.suptitle(
    "Hydraulic Fracturing Experiment HF1: Tilt and Injection Data",
    fontsize=14
)
fig.tight_layout()

# Save figure in the project folder
output_dir = Path("figures")
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "HF1_initial_signal_overview.png"
fig.savefig(output_file, dpi=200, bbox_inches="tight")

print("Figure saved to:", output_file.resolve())

plt.show()
