import torch
import numpy as np
import pandas as pd

from pathlib import Path

from src.predictor_experiment import (
    load_models,
    predict_persistence,
    predict_ridge,
    predict_lstm
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data/processed/experiment"

# Load frozen independent test dataset

test = torch.load(
    DATA / "lbo_test.pt",
    map_location="cpu",
    weights_only=True
)

# Load previously generated predictions

saved = pd.read_csv(
    DATA / "final_test_predictions.csv"
)

ridge, lstm, engine = load_models()

variables = [
    "Revenue",
    "EBITDA",
    "CapEx",
    "Delta_NWC",
    "DA"
]

models = [
    "Persistence",
    "Residual Ridge",
    "Residual LSTM V2"
]

generated = {
    name: [] for name in models
}

n = len(test["x_hist"])

print("\nVERIFYING EXPERIMENTAL PREDICTOR")
print("=" * 70)

# Reproduce predictions for every test sample

for i in range(n):

    inputs = {
        "x_hist": test["x_hist"][i:i+1],
        "entry_ebitda": test["entry_ebitda"][i:i+1],
        "entry_revenue": test["entry_revenue"][i:i+1],
        "interest_rate": test["interest_rate"][i:i+1]
    }

    forecasts = {
        "Persistence": predict_persistence(inputs),
        "Residual Ridge": predict_ridge(ridge, inputs),
        "Residual LSTM V2": predict_lstm(lstm, inputs)
    }

    for name, forecast in forecasts.items():

        generated[name].append(
            np.column_stack([
                forecast[v] for v in variables
            ])
        )

    if (i + 1) % 50 == 0:
        print(f"Processed {i + 1}/{n}")

# Compare against frozen predictions

results = []

for name in models:

    frame = saved[
        saved["Model"] == name
    ].sort_values(["Sample", "Forecast_Year"])

    assert len(frame) == n * 2

    assert not frame.duplicated(
        ["Sample", "Forecast_Year"]
    ).any()

    assert np.array_equal(
        frame["Sample"].to_numpy(),
        np.repeat(np.arange(n), 2)
    )

    assert np.array_equal(
        frame["Forecast_Year"].to_numpy(),
        np.tile([1, 2], n)
    )

    expected = frame[
        [f"Predicted_{v}" for v in variables]
    ].to_numpy().reshape(n, 2, 5)

    actual = np.stack(generated[name])

    difference = np.abs(actual - expected)

    passed = np.allclose(
        actual,
        expected,
        rtol=1e-5,
        atol=0.01
    )

    results.append({
        "Model": name,
        "Samples": n,
        "Mean_Absolute_Difference": difference.mean(),
        "Max_Absolute_Difference": difference.max(),
        "Passed": passed
    })

results_df = pd.DataFrame(results)

print("\nPREDICTOR CONSISTENCY RESULTS")
print("=" * 100)

print(results_df.to_string(index=False))

results_df.to_csv(
    DATA / "predictor_consistency.csv",
    index=False
)

if not results_df["Passed"].all():

    raise ValueError(
        "Predictor consistency verification failed."
    )

print("\nAll predictor consistency checks passed.")
print("No models retrained or modified.")