import torch
import joblib
import numpy as np

from pathlib import Path

from src.lstm_model_experiment import ResidualLSTM
from src.lbo_engine import DifferentiableLBOEngine
from src.data_loader_experiment import prepare_model_inputs

ROOT = Path(__file__).resolve().parents[1]

MODELS_FOLDER = ROOT / "models/experiment/final"

EXIT_MULTIPLE = 10.0
SCALE_FLOOR = 10.0

TARGETS = [
    "Revenue",
    "EBITDA",
    "CapEx",
    "Delta_NWC",
    "DA"
]


# 1. Load frozen models

def load_models():

    ridge_model = joblib.load(
        MODELS_FOLDER / "ridge_residual_stable.joblib"
    )

    lstm_model = ResidualLSTM()

    lstm_model.load_state_dict(
        torch.load(
            MODELS_FOLDER / "lstm_residual_v2.pt",
            map_location="cpu",
            weights_only=True
        ),
        strict=True
    )

    lstm_model.eval()

    lbo_engine = DifferentiableLBOEngine(
        tax_rate=0.25,
        mandatory_amort_pct=0.05,
        solver_steps=10
    )

    lbo_engine.eval()

    return ridge_model, lstm_model, lbo_engine


# 2. Shared residual preprocessing

def prepare_residual_inputs(inputs):

    history = inputs["x_hist"].clone()

    annual = history[:, -4:, :5].sum(dim=1)

    baseline = annual[:, [0, 1, 3, 4, 2]]

    baseline = baseline.unsqueeze(1).repeat(1, 2, 1)

    scale = annual[:, 0].abs().clamp(
        min=SCALE_FLOOR
    )

    history[:, :, :5] /= scale[:, None, None]

    entry_ratio = inputs["entry_ebitda"] / scale

    return history, entry_ratio, baseline, scale


# 3. Convert predictions into dashboard format

def format_forecast(prediction):

    prediction = np.asarray(prediction).reshape(2, 5)

    forecast = {
        name: prediction[:, i].copy()
        for i, name in enumerate(TARGETS)
    }

    # NWC ratio is for display only.
    # The model predicts monetary working capital.

    revenue = forecast["Revenue"]

    forecast["NWC_Ratio"] = np.divide(
        forecast["Delta_NWC"],
        revenue,
        out=np.full(2, np.nan),
        where=revenue > 0
    )

    forecast["Exit_Multiple"] = EXIT_MULTIPLE

    return forecast


# 4. Persistence benchmark

def predict_persistence(inputs):

    _, _, baseline, _ = prepare_residual_inputs(
        inputs
    )

    return format_forecast(
        baseline.numpy()
    )


# 5. Residual Ridge prediction

def predict_ridge(ridge_model, inputs):

    history, entry, baseline, scale = (
        prepare_residual_inputs(inputs)
    )

    X = np.column_stack([
        history.numpy().reshape(len(history), -1),
        entry.numpy()
    ]).astype(np.float64)

    residual = (
        ridge_model["model"].predict(X)
        * ridge_model["y_std"]
    ).reshape(-1, 2, 5)

    prediction = (
        baseline.numpy()
        + residual * scale.numpy()[:, None, None]
    )

    return format_forecast(prediction)


# 6. Residual LSTM prediction

def predict_lstm(lstm_model, inputs):

    history, entry, baseline, scale = (
        prepare_residual_inputs(inputs)
    )

    lstm_model.eval()

    with torch.no_grad():

        residual = (
            lstm_model(history, entry)
            * lstm_model.y_std
        )

        prediction = (
            baseline
            + residual * scale[:, None, None]
        )

    return format_forecast(
        prediction.cpu().numpy()
    )


# 7. Validate financial forecasts

def validate_forecast(forecast):

    warnings = []

    for metric in TARGETS:

        if not np.isfinite(forecast[metric]).all():

            warnings.append(
                f"{metric} contains invalid values."
            )

    for year in range(2):

        if forecast["Revenue"][year] <= 0:

            warnings.append(
                f"Year {year + 1}: Non-positive revenue."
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


# 8. Calculate LBO returns

def calculate_lbo_returns(
    lbo_engine,
    forecast,
    inputs,
    entry_multiple,
    debt_multiple
):

    warnings = validate_forecast(forecast)

    if not 0 <= debt_multiple < entry_multiple:

        raise ValueError(
            "Debt multiple must be non-negative "
            "and lower than entry multiple."
        )

    if warnings:

        return {
            "IRR": None,
            "MOIC": None,
            "Warnings": warnings,
            "Diagnostics": None,
            "Annual_Schedule": None,
            "Status": "Rejected"
        }

    def make_tensor(value):

        return torch.as_tensor(
            value,
            dtype=torch.float32
        )

    with torch.no_grad():

        irr, moic, diagnostics, annual = lbo_engine(
            entry_ebitda=inputs["entry_ebitda"],
            entry_multiple=make_tensor(
                [entry_multiple]
            ),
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

    diagnostics = {
        key: value.item()
        for key, value in diagnostics.items()
    }

    annual_schedule = []

    for year, record in enumerate(annual):

        row = {
            "Year": f"Year {year + 1}",
            "Revenue": float(
                forecast["Revenue"][year]
            )
        }

        for key, value in record.items():

            number = value.item()

            row[key] = (
                number
                if np.isfinite(number)
                else None
            )

        annual_schedule.append(row)

    status = "Valid"

    # Financial distress checks

    if diagnostics["Financial_Distress"]:

        status = "Distress"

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

    # Conventional exit valuation requires
    # positive exit EBITDA.

    elif forecast["EBITDA"][-1] <= 0:

        status = "Rejected"

        warnings.append(
            "Non-positive exit EBITDA."
        )

    elif not (
        torch.isfinite(irr).all().item()
        and torch.isfinite(moic).all().item()
    ):

        status = "Rejected"

        warnings.append(
            "Non-finite valuation results."
        )

    if status != "Valid":

        return {
            "IRR": None,
            "MOIC": None,
            "Warnings": warnings,
            "Diagnostics": diagnostics,
            "Annual_Schedule": annual_schedule,
            "Status": status
        }

    return {
        "IRR": float(irr.item()),
        "MOIC": float(moic.item()),
        "Warnings": [],
        "Diagnostics": diagnostics,
        "Annual_Schedule": annual_schedule,
        "Status": status
    }


# 9. Compare all forecasting approaches

def compare_models(
    ticker,
    ridge_model,
    lstm_model,
    lbo_engine,
    entry_multiple=10.0,
    debt_multiple=3.0
):

    inputs = prepare_model_inputs(ticker)

    forecasts = {
        "Persistence": predict_persistence(inputs),
        "Ridge": predict_ridge(ridge_model, inputs),
        "LSTM": predict_lstm(lstm_model, inputs)
    }

    results = {
        "Ticker": ticker,
        "Entry_Revenue": inputs["entry_revenue"].item(),
        "Entry_EBITDA": inputs["entry_ebitda"].item(),
        "Interest_Rate": inputs["interest_rate"].item(),
        "History": inputs["history"]
    }

    for name, forecast in forecasts.items():

        returns = calculate_lbo_returns(
            lbo_engine,
            forecast,
            inputs,
            entry_multiple,
            debt_multiple
        )

        results[name] = {
            "Forecast": forecast,
            **returns
        }

    return results