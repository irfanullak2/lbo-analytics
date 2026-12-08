import torch
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "Data/processed/experiment"
MODELS = ROOT / "models/experiment"

MODELS.mkdir(parents=True, exist_ok=True)

# Load training and validation datasets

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

# Same financial representation as LSTM V2

def prepare(data):

    history = data["x_hist"].clone()

    annual = history[:, -4:, :5].sum(dim=1)

    baseline = annual[:, [0, 1, 3, 4, 2]]

    baseline = baseline.unsqueeze(1).repeat(1, 2, 1)

    scale = annual[:, 0].abs().clamp(min=10.0)

    history[:, :, :5] = (
        history[:, :, :5]
        / scale[:, None, None]
    )

    entry_ratio = data["entry_ebitda"] / scale

    residual = (
        data["targets"] - baseline
    ) / scale[:, None, None]

    X = np.column_stack([
        history.numpy().reshape(len(history), -1),
        entry_ratio.numpy()
    ])

    y = residual.numpy().reshape(len(history), -1)

    return (
        X,
        y,
        baseline.numpy(),
        scale.numpy()
    )


X_train, y_train, b_train, s_train = prepare(train)

X_val, y_val, b_val, s_val = prepare(val)

# Training-only target scaling

y_std = np.maximum(
    y_train.std(axis=0),
    1e-6
)

# Train Residual Ridge

model = make_pipeline(
    StandardScaler(),
    Ridge(alpha=100.0)
)

model.fit(
    X_train,
    y_train / y_std
)

# Convert predictions back to USD millions

residual = (
    model.predict(X_val) * y_std
).reshape(-1, 2, 5)

predictions = (
    b_val
    + residual * s_val[:, None, None]
)

actual = val["targets"].numpy()

# Evaluate forecasting performance

variables = [
    "Revenue",
    "EBITDA",
    "CapEx",
    "Delta_NWC",
    "DA"
]

results = []

for i, variable in enumerate(variables):

    y_true = actual[:, :, i].flatten()
    y_pred = predictions[:, :, i].flatten()

    results.append({
        "Variable": variable,
        "Model": "Ridge Residual",
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(
            mean_squared_error(y_true, y_pred)
        ),
        "R2": r2_score(y_true, y_pred),
        "Validation_Samples": len(actual)
    })

results_df = pd.DataFrame(results)

results_df.to_csv(
    DATA / "ridge_residual_validation_metrics.csv",
    index=False
)

model_path = MODELS / "ridge_residual.joblib"

joblib.dump({
    "model": model,
    "y_std": y_std,
    "scale_floor": 10.0,
    "target_order": variables
}, model_path)

print("\nRESIDUAL RIDGE TRAINING COMPLETE")
print("=" * 75)

print("Training input shape:", X_train.shape)
print("Training target shape:", y_train.shape)

print("\nVALIDATION PERFORMANCE")
print("=" * 75)

print(results_df.round(4).to_string(index=False))

print("\nModel saved:", model_path)
print("Independent test dataset not accessed.")
print("Previous models remain unchanged.")