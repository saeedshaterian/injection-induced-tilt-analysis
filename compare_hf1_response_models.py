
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

# Primary analysis: high-pressure cycles with PASS quality.
MIN_PRESSURE = 5.0

df = pd.read_csv(INPUT)

data = df[
    (df["Station"] == "A89")
    & (df["Component"] == "R")
    & (df["Quality"] == "PASS")
    & (df["Peak_pressure_MPa"] >= MIN_PRESSURE)
].copy()

data = data.sort_values("Cycle").reset_index(drop=True)

FEATURES = {
    "Volume": ["Volume_L"],
    "Pressure": ["Peak_pressure_MPa"],
    "Volume_Pressure": [
        "Volume_L",
        "Peak_pressure_MPa"
    ],
}

TARGET = "End_shift_nrad"


def fit_predict(X_train, y_train, X_test):
    """Ordinary least squares with intercept."""
    train_design = np.column_stack([
        np.ones(len(X_train)),
        X_train
    ])

    test_design = np.column_stack([
        np.ones(len(X_test)),
        X_test
    ])

    beta = np.linalg.lstsq(
        train_design, y_train, rcond=None
    )[0]

    prediction = test_design @ beta

    return prediction, beta


def loco_predictions(X, y):
    predictions = np.full(len(y), np.nan)

    for i in range(len(y)):
        train_mask = np.arange(len(y)) != i

        pred, _ = fit_predict(
            X[train_mask],
            y[train_mask],
            X[i:i + 1]
        )

        predictions[i] = pred[0]

    return predictions


if len(data) < 4:
    raise ValueError(
        "Insufficient valid cycles for this comparison."
    )

print("\nHF1 TILT RESPONSE MODEL COMPARISON")
print("=" * 85)

print("\nSelected cycles:")
print(data[
    [
        "Cycle",
        "Volume_L",
        "Peak_pressure_MPa",
        TARGET
    ]
].to_string(index=False))

y = data[TARGET].to_numpy(dtype=float)

summary_rows = []
prediction_rows = []

for model_name, feature_names in FEATURES.items():
    X = data[feature_names].to_numpy(dtype=float)

    # In-sample fit.
    fitted, beta = fit_predict(X, y, X)

    train_rmse = np.sqrt(
        np.mean((y - fitted) ** 2)
    )

    # Leave-one-cycle-out validation.
    predicted = loco_predictions(X, y)

    errors = y - predicted

    loco_rmse = np.sqrt(
        np.mean(errors ** 2)
    )

    loco_mae = np.mean(np.abs(errors))

    summary_rows.append({
        "Model": model_name,
        "N_cycles": len(data),
        "N_features": len(feature_names),
        "Train_RMSE_nrad": train_rmse,
        "LOCO_RMSE_nrad": loco_rmse,
        "LOCO_MAE_nrad": loco_mae,
        "Intercept": beta[0],
        "Volume_coefficient": (
            beta[1]
            if "Volume_L" in feature_names
            else np.nan
        ),
        "Pressure_coefficient": (
            beta[feature_names.index(
                "Peak_pressure_MPa"
            ) + 1]
            if "Peak_pressure_MPa" in feature_names
            else np.nan
        ),
    })

    for i, cycle in data.iterrows():
        prediction_rows.append({
            "Model": model_name,
            "Cycle": cycle["Cycle"],
            "Observed_nrad": y[i],
            "Predicted_nrad": predicted[i],
            "Error_nrad": errors[i],
        })

summary = pd.DataFrame(summary_rows)
predictions = pd.DataFrame(prediction_rows)

summary = summary.sort_values(
    "LOCO_RMSE_nrad"
).reset_index(drop=True)

summary.to_csv(
    ANALYSIS / "HF1_model_comparison.csv",
    index=False
)

predictions.to_csv(
    ANALYSIS / "HF1_model_loco_predictions.csv",
    index=False
)

print("\nModel comparison:")
print(summary.to_string(index=False))

print("\nLOCO predictions:")
print(predictions.to_string(index=False))

# Visualization
fig, ax = plt.subplots(figsize=(7, 6))

for model_name in FEATURES:
    subset = predictions[
        predictions["Model"] == model_name
    ]

    ax.scatter(
        subset["Observed_nrad"],
        subset["Predicted_nrad"],
        label=model_name,
        s=65
    )

all_values = np.concatenate([
    predictions["Observed_nrad"].to_numpy(),
    predictions["Predicted_nrad"].to_numpy()
])

limits = [
    np.nanmin(all_values),
    np.nanmax(all_values)
]

ax.plot(
    limits,
    limits,
    "k--",
    linewidth=1,
    label="Perfect prediction"
)

ax.set_xlabel("Observed tilt shift (nrad)")
ax.set_ylabel("LOCO predicted tilt shift (nrad)")
ax.set_title("HF1 A89-R: Leave-One-Cycle-Out Validation")
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

figure_path = FIGURES / "HF1_model_loco_comparison.png"
fig.savefig(figure_path, dpi=200)
plt.close(fig)

print("\nSaved model comparison, predictions and figure.")
