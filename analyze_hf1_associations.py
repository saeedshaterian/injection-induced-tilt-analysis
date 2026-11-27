
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "analysis"

source = ANALYSIS / "HF1_joint_tilt_hydraulic_metrics.csv"
df = pd.read_csv(source)

df["Start_UTC"] = pd.to_datetime(df["Start_UTC"], utc=True)

tilt_col = "Detrended_std_rad"

predictors = [
    "interval_pressure_MPa_std",
    "interval_pressure_MPa_range",
    "flow_l_min_std",
]

required = [
    "Station", "Component", "Start_UTC",
    tilt_col, *predictors
]

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

rows = []

for (station, component), group in df.groupby(
    ["Station", "Component"]
):
    print(f"\n{'=' * 65}")
    print(f"{station} - {component}")
    print(f"{'=' * 65}")

    for predictor in predictors:
        subset = group[
            ["Start_UTC", tilt_col, predictor]
        ].replace([np.inf, -np.inf], np.nan).dropna()

        n = len(subset)

        if (
            n < 4
            or subset[tilt_col].nunique() < 2
            or subset[predictor].nunique() < 2
        ):
            rho, p_value = np.nan, np.nan
            rho_without_max = np.nan
        else:
            rho, p_value = spearmanr(
                subset[tilt_col], subset[predictor]
            )

            # Sensitivity check: remove the largest tilt window.
            reduced = subset.drop(
                index=subset[tilt_col].idxmax()
            )

            if (
                len(reduced) >= 4
                and reduced[tilt_col].nunique() >= 2
                and reduced[predictor].nunique() >= 2
            ):
                rho_without_max, _ = spearmanr(
                    reduced[tilt_col], reduced[predictor]
                )
            else:
                rho_without_max = np.nan

        rows.append({
            "Station": station,
            "Component": component,
            "Predictor": predictor,
            "N_windows": n,
            "Spearman_rho": rho,
            "Exploratory_p_value": p_value,
            "Rho_without_max_tilt_window": rho_without_max,
        })

        print(
            f"{predictor}: "
            f"n={n}, rho={rho:.3f}, "
            f"p={p_value:.4f}, "
            f"rho_without_max={rho_without_max:.3f}"
        )

result = pd.DataFrame(rows)

output = ANALYSIS / "HF1_exploratory_associations.csv"
result.to_csv(output, index=False)

print("\n" + "=" * 65)
print("COMPARISON ACROSS STATIONS AND COMPONENTS")
print("=" * 65)
print(result.to_string(index=False))

print("\nSaved:", output)
print(
    "\nNOTE: Exploratory correlations only. "
    "Overlapping stations/components and temporal "
    "dependence limit statistical inference."
)
