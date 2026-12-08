import torch
import numpy as np
import pandas as pd

from pathlib import Path

from src.data_loader_experiment import prepare_model_inputs

from src.predictor_experiment import (
    load_models,
    predict_ridge,
    predict_lstm,
    validate_forecast
)

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "Data/processed/experiment"

# Load training data only

train = torch.load(
    DATA / "lbo_train.pt",
    map_location="cpu",
    weights_only=True
)

ridge, lstm, engine = load_models()

# Identify observed macroeconomic ranges

macro = train["x_hist"][:, :, 5:]

macro_min = macro.amin(dim=(0, 1))
macro_max = macro.amax(dim=(0, 1))

features = [
    "Interest_Rate",
    "Credit_Spread",
    "CPI",
    "Ind_Prod"
]

print("\nTRAINING MACROECONOMIC RANGES")
print("=" * 70)

for i, feature in enumerate(features):

    print(
        feature,
        "| Min:", round(macro_min[i].item(), 4),
        "| Max:", round(macro_max[i].item(), 4)
    )

print("\nTRAINING HISTORY END DATES")
print("=" * 70)

print(
    pd.Series(train["history_end"])
    .value_counts()
    .sort_index()
    .to_string()
)

# Use the latest actual training macro sequence

latest_index = max(
    range(len(train["history_end"])),
    key=lambda i: train["history_end"][i]
)

historical_macro = macro[latest_index:latest_index + 1]

print(
    "\nHistorical macro scenario:",
    train["history_end"][latest_index]
)

# Test selected companies

tickers = [
    "AAPL",
    "VRSN",
    "TTEK",
    "BLD",
    "AMZN"
]

rows = []

for ticker in tickers:

    inputs = prepare_model_inputs(ticker)

    original_history = inputs["x_hist"]

    # Count macroeconomic observations
    # outside the training ranges

    current_macro = original_history[:, :, 5:]

    outside = (
        (current_macro < macro_min)
        | (current_macro > macro_max)
    )

    print("\nCOMPANY:", ticker)
    print("=" * 70)

    print(
        "Latest quarter:",
        inputs["history"].index[-1].date()
    )

    print(
        "Out-of-range macro observations:",
        outside.sum().item(),
        "/ 32"
    )

    # Create a temporary counterfactual input

    historical_inputs = dict(inputs)

    historical_inputs["x_hist"] = (
        original_history.clone()
    )

    historical_inputs["x_hist"][:, :, 5:] = (
        historical_macro
    )

    scenarios = {
        "Original macro": inputs,
        "Historical macro": historical_inputs
    }

    for scenario, scenario_inputs in scenarios.items():

        forecasts = {
            "Ridge": predict_ridge(
                ridge, scenario_inputs
            ),
            "LSTM": predict_lstm(
                lstm, scenario_inputs
            )
        }

        for model, forecast in forecasts.items():

            warnings = validate_forecast(forecast)

            rows.append({
                "Ticker": ticker,
                "Scenario": scenario,
                "Model": model,
                "Revenue_Y1": forecast["Revenue"][0],
                "Revenue_Y2": forecast["Revenue"][1],
                "EBITDA_Y1": forecast["EBITDA"][0],
                "EBITDA_Y2": forecast["EBITDA"][1],
                "CapEx_Y1": forecast["CapEx"][0],
                "CapEx_Y2": forecast["CapEx"][1],
                "DA_Y1": forecast["DA"][0],
                "DA_Y2": forecast["DA"][1],
                "Plausible": not warnings,
                "Warnings": " | ".join(warnings)
            })

results = pd.DataFrame(rows)

print("\nMACROECONOMIC SHIFT DIAGNOSTIC")
print("=" * 110)

print(
    results.round(2).to_string(index=False)
)

print("\nPLAUSIBILITY SUMMARY")
print("=" * 70)

print(
    results.groupby(
        ["Model", "Scenario"]
    )["Plausible"].agg(
        ["sum", "count"]
    ).to_string()
)

results.to_csv(
    DATA / "macro_shift_diagnostic.csv",
    index=False
)

print("\nDiagnostic completed.")
print("No models retrained or modified.")
print("No original inputs modified.")
print("Independent test dataset not accessed.")