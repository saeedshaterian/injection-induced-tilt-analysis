from project_paths import TILT_ROOT

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from obspy import read, UTCDateTime

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "analysis"
FIGURES = ROOT / "figures"
ANALYSIS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

BASE = Path(
    (TILT_ROOT / '2021-007_Niemz-et-al_Data' / '2021-007_Niemz-et-al_Data' / 'tilt')
)

TILT_FILES = {
    "A89": BASE / "A89_HF1_20000s_20s_tilt_RT.mseed",
    "A8B": BASE / "A8B_HF1_1333s_20s_tilt_RT.mseed",
}

EVENTS = {
    "E01": "2015-06-03T14:53:20",
    "E02": "2015-06-03T15:21:00",
}

PRE_SECONDS = 60
POST_SECONDS = 180
RESPONSE_SECONDS = 60

rows = []

for station, file_path in TILT_FILES.items():
    stream = read(str(file_path))

    for component in ("R", "T"):
        traces = [
            tr for tr in stream
            if tr.stats.channel.endswith(component)
        ]

        if not traces:
            print("Missing:", station, component)
            continue

        tr = traces[0]
        sampling_rate = float(tr.stats.sampling_rate)

        print(
            station, component,
            "start:", tr.stats.starttime,
            "end:", tr.stats.endtime,
            "sampling rate:", sampling_rate
        )

        for event_id, event_time in EVENTS.items():
            t0 = UTCDateTime(event_time + "Z")
            start = t0 - PRE_SECONDS
            end = t0 + POST_SECONDS

            # Require complete nominal time coverage.
            if (
                tr.stats.starttime > start
                or tr.stats.endtime < end
            ):
                print(
                    "Insufficient coverage:",
                    station, component, event_id
                )
                continue

            segment = tr.slice(start, end)

            values = np.ma.asarray(
                segment.data, dtype=float
            ).filled(np.nan)

            times = (
                np.arange(len(values)) / sampling_rate
                + float(segment.stats.starttime - t0)
            )

            pre_mask = (times >= -60) & (times < 0)
            post_mask = (times >= 0) & (times < 60)

            pre = values[pre_mask]
            post = values[post_mask]

            pre = pre[np.isfinite(pre)]
            post = post[np.isfinite(post)]

            expected = int(RESPONSE_SECONDS * sampling_rate)

            if (
                len(pre) < expected * 0.95
                or len(post) < expected * 0.95
            ):
                print(
                    "Insufficient valid samples:",
                    station, component, event_id
                )
                continue

            baseline = float(np.mean(pre))
            baseline_corrected = values - baseline

            pre_std = float(np.std(pre))
            post_std = float(np.std(post))

            mean_shift = float(
                np.mean(post) - baseline
            )

            std_ratio = (
                post_std / pre_std
                if pre_std > 0 else np.nan
            )

            rows.append({
                "Event": event_id,
                "Event_UTC": event_time + "Z",
                "Station": station,
                "Component": component,
                "Sampling_rate_Hz": sampling_rate,
                "Pre_mean_rad": baseline,
                "Pre_std_rad": pre_std,
                "Post_mean_rad": float(np.mean(post)),
                "Post_std_rad": post_std,
                "Mean_shift_rad": mean_shift,
                "Std_ratio_post_pre": std_ratio,
                "Valid_pre_samples": len(pre),
                "Valid_post_samples": len(post),
            })

            fig, ax = plt.subplots(figsize=(11, 5))

            ax.plot(
                times,
                baseline_corrected,
                linewidth=0.9
            )
            ax.axvline(
                0, color="red",
                linestyle="--",
                label="Hydraulic event onset"
            )
            ax.axhline(
                0, color="gray",
                linewidth=0.7
            )

            ax.set_xlabel("Time relative to event (s)")
            ax.set_ylabel("Baseline-corrected tilt (rad)")
            ax.set_title(
                f"HF1 {event_id} | {station}-{component}"
            )
            ax.grid(alpha=0.3)
            ax.legend()

            fig.tight_layout()

            out = FIGURES / (
                f"HF1_{event_id}_{station}_{component}"
                "_tilt_response.png"
            )

            fig.savefig(out, dpi=200)
            plt.close(fig)

            print("Saved:", out.name)

results = pd.DataFrame(rows)

output = ANALYSIS / "HF1_event_tilt_response_metrics.csv"
results.to_csv(output, index=False)

print("\nHF1 EVENT-BASED TILT RESPONSE")
print("=" * 80)

if results.empty:
    print("No event/component passed coverage checks.")
else:
    print(results.to_string(index=False))

print("\nSaved:", output)
