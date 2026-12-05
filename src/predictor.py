import torch
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from src.lstm_model import LBOForecasterNet
from src.lbo_engine import DifferentiableLBOEngine
from src.data_loader import prepare_model_inputs

ROOT = Path(__file__).resolve().parents[1]
MODELS_FOLDER = ROOT / "models"


def load_models():

    # Load trained Ridge Regression model
    ridge_model = joblib.load(
        MODELS_FOLDER / "ridge_financial_model.joblib"
    )

    # Load trained LSTM model
    lstm_model = LBOForecasterNet()

    lstm_model.load_state_dict(
        torch.load(
            MODELS_FOLDER / "best_lbo_forecaster.pt",
            map_location="cpu",
            weights_only=True
        ),
        strict=True
    )

    lstm_model.eval()

    # Initialize shared valuation engine
    lbo_engine = DifferentiableLBOEngine()
    lbo_engine.eval()

    return ridge_model, lstm_model, lbo_engine

def predict_ridge(ridge_model, inputs):

    # Prepare the 41 financial-only input features
    x_financial = np.column_stack([
        inputs["x_hist"][:, :, :5].numpy().reshape(1, -1),
        inputs["entry_ebitda"].numpy()
    ])

    predictions = ridge_model.predict(x_financial)[0]

    revenue_fc = np.maximum(predictions[0:2], 0.0)
    ebitda_fc = predictions[2:4]
    capex_fc = np.maximum(predictions[4:6], 0.0)
    da_fc = np.maximum(predictions[8:10], 0.0)

    nwc_ratio_fc = np.clip(
        predictions[6:8],
        -0.50,
        0.50
    )

    nwc_fc = nwc_ratio_fc * revenue_fc

    return {
        "Revenue": revenue_fc,
        "EBITDA": ebitda_fc,
        "CapEx": capex_fc,
        "Delta_NWC": nwc_fc,
        "NWC_Ratio": nwc_ratio_fc,
        "DA": da_fc,
        "Exit_Multiple": 10.0
    }   

def predict_lstm(lstm_model, inputs):

    lstm_model.eval()

    with torch.no_grad():

        (
            revenue_fc,
            ebitda_fc,
            capex_fc,
            nwc_ratio_fc,
            nwc_fc,
            da_fc,
            exit_mult
        ) = lstm_model(
            inputs["x_hist"],
            inputs["entry_ebitda"]
        )

    return {
        "Revenue": revenue_fc.cpu().numpy().flatten(),
        "EBITDA": ebitda_fc.cpu().numpy().flatten(),
        "CapEx": capex_fc.cpu().numpy().flatten(),
        "Delta_NWC": nwc_fc.cpu().numpy().flatten(),
        "NWC_Ratio": nwc_ratio_fc.cpu().numpy().flatten(),
        "DA": da_fc.cpu().numpy().flatten(),
        "Exit_Multiple": float(exit_mult.item())
    }

def validate_forecast(forecast):

    warnings = []

    revenue = forecast["Revenue"]
    ebitda = forecast["EBITDA"]

    # Check for invalid numerical values
    for metric, values in forecast.items():

        if not np.isfinite(values).all():
            warnings.append(
                f"{metric} contains invalid numerical values."
            )

    # Check each forecast year
    for year in range(len(revenue)):

        if revenue[year] <= 0:
            warnings.append(
                f"Year {year + 1}: Revenue is non-positive."
            )

        elif ebitda[year] > revenue[year]:
            warnings.append(
                f"Year {year + 1}: EBITDA margin exceeds 100%."
            )

        if forecast["CapEx"][year] < 0:
            warnings.append(
                f"Year {year + 1}: Negative CapEx."
            )

        if forecast["DA"][year] < 0:
            warnings.append(
                f"Year {year + 1}: Negative D&A."
            )

    return warnings

def calculate_lbo_returns(
    lbo_engine,
    forecast,
    inputs,
    entry_multiple,
    debt_multiple
):

    # Prevent valuation of unreliable forecasts
    warnings = validate_forecast(forecast)

    if warnings:
        return {
            "IRR": None,
            "MOIC": None,
            "Warnings": warnings,
            "Diagnostics": None,
            "Annual_Schedule": None
        }

    # Validate financing assumptions
    if not 0 <= debt_multiple < entry_multiple:
        raise ValueError(
            "Debt multiple must be non-negative "
            "and lower than entry multiple."
        )

    def make_tensor(value):
        return torch.as_tensor(
            value,
            dtype=torch.float32
        )

    with torch.no_grad():

        irr, moic, diagnostics, annual = lbo_engine(
            entry_ebitda=inputs["entry_ebitda"],
            entry_multiple=make_tensor([entry_multiple]),
            exit_multiple=make_tensor(
                [forecast["Exit_Multiple"]]
            ),
            initial_debt_multiple=make_tensor(
                [debt_multiple]
            ),
            interest_rate=inputs["interest_rate"],
            ebitda_forecast=make_tensor(
                forecast["EBITDA"]
            ).reshape(1, -1),
            capex_forecast=make_tensor(
                forecast["CapEx"]
            ).reshape(1, -1),
            nwc_change_forecast=make_tensor(
                forecast["Delta_NWC"]
            ).reshape(1, -1),
            da_forecast=make_tensor(
                forecast["DA"]
            ).reshape(1, -1),
            return_diagnostics=True,
            return_annual=True
        )

    # Convert summary diagnostics to Python values
    diagnostics = {
        key: value.item()
        for key, value in diagnostics.items()
    }

    # Prepare annual financial statement
    annual_schedule = []

    for year, record in enumerate(annual):

        row = {
            "Year": f"Year {year + 1}",
            "Revenue": float(forecast["Revenue"][year])
        }

        for key, value in record.items():

            number = value.item()

            row[key] = (
                number
                if np.isfinite(number)
                else None
            )

        annual_schedule.append(row)

    # Check financial distress
    if diagnostics["Financial_Distress"]:

        if diagnostics["Operating_Shortfall"] > 1e-5:
            warnings.append(
                "Operating cash shortfall: "
                f"${diagnostics['Operating_Shortfall']:,.2f}M."
            )

        if diagnostics["Mandatory_Shortfall"] > 1e-5:
            warnings.append(
                "Missed mandatory debt repayments: "
                f"${diagnostics['Mandatory_Shortfall']:,.2f}M."
            )

    # Prevent non-finite valuation results
    if not (
        torch.isfinite(irr).all().item()
        and torch.isfinite(moic).all().item()
    ):
        if not warnings:
            warnings.append(
                "Non-finite valuation results detected."
            )

    # Withhold unreliable valuations
    if warnings:
        return {
            "IRR": None,
            "MOIC": None,
            "Warnings": warnings,
            "Diagnostics": diagnostics,
            "Annual_Schedule": annual_schedule
        }

    return {
        "IRR": float(irr.item()),
        "MOIC": float(moic.item()),
        "Warnings": [],
        "Diagnostics": diagnostics,
        "Annual_Schedule": annual_schedule
    }


def compare_models(
    ticker,
    ridge_model,
    lstm_model,
    lbo_engine,
    entry_multiple=10.0,
    debt_multiple=5.0
):

    inputs = prepare_model_inputs(ticker)

    ridge_forecast = predict_ridge(
        ridge_model, inputs
    )

    lstm_forecast = predict_lstm(
        lstm_model, inputs
    )

    ridge_returns = calculate_lbo_returns(
        lbo_engine,
        ridge_forecast,
        inputs,
        entry_multiple,
        debt_multiple
    )

    lstm_returns = calculate_lbo_returns(
        lbo_engine,
        lstm_forecast,
        inputs,
        entry_multiple,
        debt_multiple
    )

    return {
        "Ticker": ticker,
        "Entry_EBITDA": inputs["entry_ebitda"].item(),
        "Interest_Rate": inputs["interest_rate"].item(),
        "History": inputs["history"],

        "Ridge": {
            "Forecast": ridge_forecast,
            **ridge_returns
        },

        "LSTM": {
            "Forecast": lstm_forecast,
            **lstm_returns
        }
    }