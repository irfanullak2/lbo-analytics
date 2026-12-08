import torch
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data/processed/experiment"
MODELS = ROOT / "models/experiment"

train = torch.load(
    DATA / "lbo_train.pt",
    map_location="cpu",
    weights_only=True
)

val = torch.load(
    DATA / "lbo_val.pt",
    map_location="cpu",
    weights_only=True
)

assert not set(train["tickers"]) & set(val["tickers"])


def prepare(data):

    history = data["x_hist"].clone()

    annual = history[:, -4:, :5].sum(dim=1)

    baseline = annual[:, [0, 1, 3, 4, 2]]
    baseline = baseline.unsqueeze(1).repeat(1, 2, 1)

    scale = annual[:, 0].abs().clamp(min=10.0)

    history[:, :, :5] /= scale[:, None, None]

    entry_ratio = data["entry_ebitda"] / scale

    residual = (
        data["targets"] - baseline
    ) / scale[:, None, None]

    X = np.column_stack([
        history.numpy().reshape(len(history), -1),
        entry_ratio.numpy()
    ])

    y = residual.numpy().reshape(len(history), -1)

    return X, y, baseline.numpy(), scale.numpy()


X_train, y_train, _, _ = prepare(train)

X_val, y_val, b_val, s_val = prepare(val)

y_std = np.maximum(y_train.std(axis=0), 1e-6)

alphas = [
    0.01, 0.1, 1, 10, 25,
    50, 100, 200, 500, 1000, 5000
]

variables = [
    "Revenue",
    "EBITDA",
    "CapEx",
    "Delta_NWC",
    "DA"
]

actual = val["targets"].numpy()

results = []

best_loss = float("inf")
best_alpha = None
best_model = None

for alpha in alphas:

    model = make_pipeline(
        StandardScaler(),
        Ridge(alpha=alpha)
    )

    model.fit(X_train, y_train / y_std)

    normalized_pred = model.predict(X_val)

    validation_loss = np.mean(
        (normalized_pred - y_val / y_std) ** 2
    )

    residual = (
        normalized_pred * y_std
    ).reshape(-1, 2, 5)

    predictions = (
        b_val + residual * s_val[:, None, None]
    )

    mae = np.abs(
        actual - predictions
    ).mean(axis=(0, 1))

    row = {
        "Alpha": alpha,
        "Validation_Loss": validation_loss
    }

    for name, error in zip(variables, mae):
        row[f"{name}_MAE"] = error

    results.append(row)

    if validation_loss < best_loss:

        best_loss = validation_loss
        best_alpha = alpha
        best_model = model

results_df = pd.DataFrame(results)

results_df.to_csv(
    DATA / "ridge_alpha_experiment.csv",
    index=False
)

joblib.dump({
    "model": best_model,
    "y_std": y_std,
    "scale_floor": 10.0,
    "target_order": variables,
    "alpha": best_alpha
}, MODELS / "ridge_residual_tuned.joblib")

print("\nRIDGE REGULARIZATION EXPERIMENT")
print("=" * 100)

print(results_df.round(4).to_string(index=False))

print("\nBest alpha:", best_alpha)
print("Best validation loss:", best_loss)

print("Independent test dataset not accessed.")
print("Previous models remain unchanged.")