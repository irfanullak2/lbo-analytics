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

# 1. Load training and validation datasets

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

# 2. Reproduce residual preprocessing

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

    return (
        X.astype(np.float64),
        y.astype(np.float64),
        baseline.numpy().astype(np.float64),
        scale.numpy().astype(np.float64)
    )


X_train, y_train, _, _ = prepare(train)

X_val, y_val, b_val, s_val = prepare(val)

# 3. Load selected Ridge model

original = joblib.load(
    MODELS / "ridge_residual_tuned.joblib"
)

alpha = original["alpha"]

y_std = np.asarray(
    original["y_std"],
    dtype=np.float64
)

# 4. Train numerically stable equivalent model

stable_model = make_pipeline(
    StandardScaler(),
    Ridge(
        alpha=alpha,
        solver="svd"
    )
)

stable_model.fit(
    X_train,
    y_train / y_std
)

# 5. Compare normalized predictions

original_pred = original["model"].predict(
    X_val.astype(np.float32)
).astype(np.float64)

stable_pred = stable_model.predict(X_val)

normalized_actual = y_val / y_std

original_loss = np.mean(
    (original_pred - normalized_actual) ** 2
)

stable_loss = np.mean(
    (stable_pred - normalized_actual) ** 2
)

difference = np.abs(
    original_pred - stable_pred
)

print("\nRIDGE NUMERICAL STABILITY CHECK")
print("=" * 70)

print("Selected alpha:", alpha)
print("Stable solver: SVD")
print("Precision: float64")

print("\nOriginal validation loss:", original_loss)
print("Stable validation loss:", stable_loss)

print(
    "Absolute loss difference:",
    abs(original_loss - stable_loss)
)

print(
    "Mean normalized prediction difference:",
    difference.mean()
)

print(
    "Maximum normalized prediction difference:",
    difference.max()
)

# 6. Convert predictions into USD millions

residual = (
    stable_pred * y_std
).reshape(-1, 2, 5)

predictions = (
    b_val + residual * s_val[:, None, None]
)

actual = val["targets"].numpy()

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
        "Model": "Stable Residual Ridge",
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(
            mean_squared_error(y_true, y_pred)
        ),
        "R2": r2_score(y_true, y_pred),
        "Validation_Samples": len(actual)
    })

results_df = pd.DataFrame(results)

print("\nVALIDATION PERFORMANCE")
print("=" * 70)

print(results_df.round(4).to_string(index=False))

# 7. Save separate verification artifacts

joblib.dump({
    "model": stable_model,
    "y_std": y_std,
    "scale_floor": 10.0,
    "target_order": variables,
    "alpha": alpha
}, MODELS / "ridge_residual_stable.joblib")

results_df.to_csv(
    DATA / "ridge_stable_validation_metrics.csv",
    index=False
)

print("\nStable Ridge model saved separately.")
print("Independent test dataset not accessed.")
print("Previous models remain unchanged.")