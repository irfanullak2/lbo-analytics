import torch
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data/processed/experiment"

val = torch.load(
    DATA / "lbo_val.pt",
    map_location="cpu",
    weights_only=True
)

# Latest four historical quarters

latest_annual = (
    val["x_hist"][:, -4:, :5]
    .sum(dim=1)
)

# Match experimental target order:
# Revenue, EBITDA, CapEx, Delta_NWC, DA

latest_annual = latest_annual[:, [0, 1, 3, 4, 2]]

# Repeat latest annual results for both forecast years

predictions = (
    latest_annual.unsqueeze(1)
    .repeat(1, 2, 1)
    .numpy()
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
        "Model": "Persistence",
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(
            mean_squared_error(y_true, y_pred)
        ),
        "R2": r2_score(y_true, y_pred),
        "Validation_Samples": len(actual)
    })

results_df = pd.DataFrame(results)

results_df.to_csv(
    DATA / "persistence_validation_metrics.csv",
    index=False
)

print("\nPERSISTENCE BENCHMARK")
print("=" * 70)
print(results_df.round(4).to_string(index=False))

print("\nIndependent test dataset not accessed.")
print("No trained models modified.")