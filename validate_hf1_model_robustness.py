
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "analysis"
FIGURES = ROOT / "figures"

ANALYSIS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

INPUT = ANALYSIS / "HF1_cycle_tilt_metrics.csv"

df = pd.read_csv(INPUT)

data = df[
    (df["Station"] == "A89")
    & (df["Component"] == "R")
    & (df["Quality"] == "PASS")
    & (df["Peak_pressure_MPa"] >= 5.0)
].copy()

data = data.sort_values("Cycle").reset_index(drop=True)

TARGET = "End_shift_nrad"

MODELS = {
    "Volume_intercept": (["Volume_L"], True),
    "Volume_origin": (["Volume_L"], False),
    "Volume_Pressure_intercept": (
        ["Volume_L", "Peak_pressure_MPa"], True
    ),
    "Volume_Pressure_origin": (
        ["Volume_L", "Peak_pressure_MPa"], False
    ),
}


def design_matrix(frame, features, intercept):
    X = frame[features].to_numpy(dtype=float)
    if intercept:
        X = np.column_stack([np.ones(len(frame)), X])
    return X


def fit_model(frame, features, intercept):
    X = design_matrix(frame, features, intercept)
    y = frame[TARGET].to_numpy(dtype=float)

    beta, _, rank, singular_values = np.linalg.lstsq(
        X, y, rcond=None
    )

    condition = np.linalg.cond(X)

    return beta, rank, condition


def predict(frame, beta, features, intercept):
    X = design_matrix(frame, features, intercept)
    return X @ beta


def loco(frame, features, intercept):
    actual = frame[TARGET].to_numpy(dtype=float)
    predicted = np.full(len(frame), np.nan)

    for i in range(len(frame)):
        train = frame.drop(frame.index[i])
        test = frame.iloc[[i]]

        X_train = design_matrix(
            train, features, intercept
        )

        if np.linalg.matrix_rank(X_train) < X_train.shape[1]:
            return np.nan, np.nan

        beta, _, _ = fit_model(
            train, features, intercept
        )

        predicted[i] = predict(
            test, beta, features, intercept
        )[0]

    errors = actual - predicted

    rmse = np.sqrt(np.mean(errors ** 2))
    mae = np.mean(np.abs(errors))

    return rmse, mae


summary_rows = []
coefficient_rows = []

SCENARIOS = {
    "All": data,
    "Without_C02": data[data["Cycle"] != "C02"],
    "Without_C09": data[data["Cycle"] != "C09"],
}

for scenario_name, subset in SCENARIOS.items():
    for model_name, (features, intercept) in MODELS.items():
        n_parameters = len(features) + int(intercept)

        # Require at least one extra training observation
        # in every LOCO fold.
        if len(subset) - 1 <= n_parameters:
            continue

        beta, rank, condition = fit_model(
            subset, features, intercept
        )

        if rank < n_parameters:
            continue

        rmse, mae = loco(
            subset, features, intercept
        )

        summary_rows.append({
            "Scenario": scenario_name,
            "Model": model_name,
            "N_cycles": len(subset),
            "N_parameters": n_parameters,
            "LOCO_RMSE_nrad": rmse,
            "LOCO_MAE_nrad": mae,
            "Design_condition_number": condition,
        })

        names = (
            ["Intercept"] if intercept else []
        ) + features

        for name, value in zip(names, beta):
            coefficient_rows.append({
                "Scenario": scenario_name,
                "Model": model_name,
                "Parameter": name,
                "Coefficient": value,
            })


summary = pd.DataFrame(summary_rows)
coefficients = pd.DataFrame(coefficient_rows)

summary.to_csv(
    ANALYSIS / "HF1_robustness_summary.csv",
    index=False
)

coefficients.to_csv(
    ANALYSIS / "HF1_robustness_coefficients.csv",
    index=False
)

print("\nHF1 MODEL ROBUSTNESS ANALYSIS")
print("=" * 100)

print("\nLOCO robustness summary:")
print(summary.to_string(index=False))

print("\nCoefficients:")
print(coefficients.to_string(index=False))

# Additional leave-one-cycle-out coefficient stability
stability_rows = []

features = ["Volume_L", "Peak_pressure_MPa"]

for i in range(len(data)):
    train = data.drop(data.index[i])

    beta, rank, condition = fit_model(
        train, features, True
    )

    stability_rows.append({
        "Excluded_cycle": data.iloc[i]["Cycle"],
        "Intercept": beta[0],
        "Volume_coefficient": beta[1],
        "Pressure_coefficient": beta[2],
        "Condition_number": condition,
        "Rank": rank,
    })

stability = pd.DataFrame(stability_rows)

stability.to_csv(
    ANALYSIS / "HF1_coefficient_stability.csv",
    index=False
)

print("\nCoefficient stability:")
print(stability.to_string(index=False))

# Plot LOCO RMSE by scenario and model.
fig, ax = plt.subplots(figsize=(10, 6))

for model_name in MODELS:
    subset = summary[
        summary["Model"] == model_name
    ]

    ax.plot(
        subset["Scenario"],
        subset["LOCO_RMSE_nrad"],
        marker="o",
        label=model_name
    )

ax.set_ylabel("LOCO RMSE (nrad)")
ax.set_xlabel("Scenario")
ax.set_title("HF1 Model Robustness Across Scenarios")
ax.grid(alpha=0.25)
ax.legend()

fig.tight_layout()
fig.savefig(
    FIGURES / "HF1_model_robustness.png",
    dpi=200
)
plt.close(fig)

print("\nSaved robustness tables and figure.")
