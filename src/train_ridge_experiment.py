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

# 2. Verify company separation

assert not set(train["tickers"]) & set(val["tickers"])

# 3. Prepare equivalent input information

def prepare_inputs(data):

    history = data["x_hist"].numpy().reshape(
        len(data["x_hist"]), -1
    )

    return np.column_stack([
        history,
        data["entry_ebitda"].numpy()
    ])


X_train = prepare_inputs(train)
X_val = prepare_inputs(val)

# 4. Prepare ten financial prediction targets

y_train = train["targets"].numpy().reshape(
    len(X_train), -1
)

y_val = val["targets"].numpy()

# 5. Train Ridge baseline

model = make_pipeline(
    StandardScaler(),
    Ridge(alpha=100.0)
)

model.fit(X_train, y_train)

# 6. Save experimental model

model_path = MODELS / "ridge_experiment.joblib"

joblib.dump(model, model_path)

# 7. Generate validation predictions

predictions = model.predict(X_val).reshape(
    -1, 2, 5
)

# 8. Calculate validation metrics

variables = [
    "Revenue",
    "EBITDA",
    "CapEx",
    "Delta_NWC",
    "DA"
]

results = []

for i, variable in enumerate(variables):

    actual = y_val[:, :, i].flatten()

    predicted = predictions[:, :, i].flatten()

    results.append({
        "Variable": variable,
        "Model": "Ridge",
        "MAE": mean_absolute_error(
            actual, predicted
        ),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted),
        "Validation_Samples": len(X_val)
    })

results_df = pd.DataFrame(results)

results_df.to_csv(
    DATA / "ridge_validation_metrics.csv",
    index=False
)

# 9. Print summary

print("\nRIDGE EXPERIMENT TRAINING COMPLETE")
print("=" * 65)

print("Training companies:", len(set(train["tickers"])))
print("Validation companies:", len(set(val["tickers"])))

print("Training input shape:", X_train.shape)
print("Training target shape:", y_train.shape)
print("Validation input shape:", X_val.shape)

print("\nVALIDATION PERFORMANCE")
print("=" * 65)

print(results_df.round(4).to_string(index=False))

print("\nModel saved:", model_path)
print("Independent test dataset not accessed.")
print("Original models remain unchanged.")