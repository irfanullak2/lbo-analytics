import torch
import numpy as np
import pandas as pd

from pathlib import Path
from src.lbo_engine import DifferentiableLBOEngine

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data/processed/experiment"

ENTRY_MULTIPLE = 10.0
DEBT_MULTIPLE = 3.0
EXIT_MULTIPLE = 10.0

# 1. Load frozen test dataset

test = torch.load(
    DATA / "lbo_test.pt",
    map_location="cpu",
    weights_only=True
)

predictions = pd.read_csv(
    DATA / "final_test_predictions.csv"
)

engine = DifferentiableLBOEngine(
    tax_rate=0.25,
    mandatory_amort_pct=0.05,
    solver_steps=10
)

engine.eval()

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

n = len(test["x_hist"])

assert n == 272

# 2. Shared financial assumptions

entry_ebitda = test["entry_ebitda"]

entry_multiple = torch.full(
    (n,), ENTRY_MULTIPLE
)

debt_multiple = torch.full(
    (n,), DEBT_MULTIPLE
)

exit_multiple = torch.full(
    (n,), EXIT_MULTIPLE
)

interest_rate = test["interest_rate"]

# 3. Evaluate financial forecasts

def evaluate(financials):

    financials = torch.as_tensor(
        financials,
        dtype=torch.float32
    )

    revenue = financials[:, :, 0]
    ebitda = financials[:, :, 1]
    capex = financials[:, :, 2]
    nwc = financials[:, :, 3]
    da = financials[:, :, 4]

    # Basic economic plausibility checks

    plausible = (
        torch.isfinite(financials).all(dim=(1, 2))
        & (revenue > 0).all(dim=1)
        & (capex >= 0).all(dim=1)
        & (da >= 0).all(dim=1)
    )

    irr = torch.full((n,), float("nan"))
    moic = torch.full((n,), float("nan"))

    distress = torch.zeros(
        n, dtype=torch.bool
    )

    if plausible.any():

        m = plausible

        with torch.no_grad():

            result_irr, result_moic, diag = engine(
                entry_ebitda[m],
                entry_multiple[m],
                exit_multiple[m],
                debt_multiple[m],
                interest_rate[m],
                ebitda[m],
                capex[m],
                nwc[m],
                da[m],
                return_diagnostics=True
            )

        irr[m] = result_irr
        moic[m] = result_moic

        distress[m] = diag["Financial_Distress"]

    # Positive exit EBITDA required for
    # conventional EBITDA-multiple valuation

    valid = (
        plausible
        & ~distress
        & (ebitda[:, -1] > 0)
        & torch.isfinite(irr)
        & torch.isfinite(moic)
    )

    status = np.full(
        n, "Rejected", dtype=object
    )

    status[distress.numpy()] = "Distress"
    status[valid.numpy()] = "Valid"

    irr[~valid] = float("nan")
    moic[~valid] = float("nan")

    return {
        "IRR": irr.numpy(),
        "MOIC": moic.numpy(),
        "Valid": valid.numpy(),
        "Distress": distress.numpy(),
        "Status": status
    }


# 4. Reference valuations using actual financials

reference = evaluate(test["targets"])

print("\nREFERENCE LBO SCENARIOS")
print("=" * 70)

print("Total scenarios:", n)
print("Valid:", reference["Valid"].sum())
print("Distress:", reference["Distress"].sum())
print(
    "Rejected:",
    (reference["Status"] == "Rejected").sum()
)

# 5. Evaluate each forecasting model

evaluations = {}
coverage_rows = []

for model_name in models:

    frame = predictions[
        predictions["Model"] == model_name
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

    assert frame["Ticker"].tolist() == [
        ticker
        for ticker in test["tickers"]
        for _ in range(2)
    ]

    actual = frame[
        [f"Actual_{v}" for v in variables]
    ].to_numpy().reshape(n, 2, 5)

    np.testing.assert_allclose(
        actual,
        test["targets"].numpy(),
        rtol=1e-5,
        atol=1e-4
    )

    forecast = frame[
        [f"Predicted_{v}" for v in variables]
    ].to_numpy().reshape(n, 2, 5)

    result = evaluate(forecast)

    evaluations[model_name] = result

    coverage_rows.append({
        "Model": model_name,
        "Scenarios": n,
        "Valid": result["Valid"].sum(),
        "Distress": result["Distress"].sum(),
        "Rejected": (
            result["Status"] == "Rejected"
        ).sum(),
        "Coverage_Pct": (
            result["Valid"].mean() * 100
        )
    })

# 6. Include reference coverage

coverage_rows.insert(0, {
    "Model": "Actual Financials",
    "Scenarios": n,
    "Valid": reference["Valid"].sum(),
    "Distress": reference["Distress"].sum(),
    "Rejected": (
        reference["Status"] == "Rejected"
    ).sum(),
    "Coverage_Pct": (
        reference["Valid"].mean() * 100
    )
})

coverage = pd.DataFrame(coverage_rows)

# 7. Common valid valuation subset

common = reference["Valid"].copy()

for result in evaluations.values():
    common &= result["Valid"]

print("\nCommon valid scenarios:", common.sum())

# 8. Compare IRR and MOIC errors

error_rows = []

for model_name, result in evaluations.items():

    pairwise = (
        reference["Valid"]
        & result["Valid"]
    )

    for subset_name, mask in [
        ("Pairwise Valid", pairwise),
        ("Common Valid", common)
    ]:

        if not mask.any():
            continue

        irr_error = (
            result["IRR"][mask]
            - reference["IRR"][mask]
        ) * 100

        moic_error = (
            result["MOIC"][mask]
            - reference["MOIC"][mask]
        )

        error_rows.append({
            "Model": model_name,
            "Subset": subset_name,
            "Samples": mask.sum(),
            "IRR_MAE_pp": np.abs(
                irr_error
            ).mean(),
            "IRR_RMSE_pp": np.sqrt(
                np.mean(irr_error ** 2)
            ),
            "MOIC_MAE": np.abs(
                moic_error
            ).mean(),
            "MOIC_RMSE": np.sqrt(
                np.mean(moic_error ** 2)
            )
        })

errors = pd.DataFrame(error_rows)

# 9. Financial distress classification

classification_rows = []

for model_name, result in evaluations.items():

    # Exclude scenarios where distress
    # cannot be meaningfully evaluated

    comparable = (
        (reference["Status"] != "Rejected")
        & (result["Status"] != "Rejected")
    )

    actual = reference["Distress"][comparable]
    predicted = result["Distress"][comparable]

    tp = np.sum(actual & predicted)
    tn = np.sum(~actual & ~predicted)
    fp = np.sum(~actual & predicted)
    fn = np.sum(actual & ~predicted)

    classification_rows.append({
        "Model": model_name,
        "Comparable": comparable.sum(),
        "True_Positive": tp,
        "True_Negative": tn,
        "False_Positive": fp,
        "False_Negative": fn,
        "Accuracy": (
            (tp + tn) / comparable.sum()
            if comparable.any()
            else np.nan
        ),
        "Precision": (
            tp / (tp + fp)
            if tp + fp > 0
            else np.nan
        ),
        "Recall": (
            tp / (tp + fn)
            if tp + fn > 0
            else np.nan
        )
    })

classification = pd.DataFrame(
    classification_rows
)

# 10. Save individual valuation results

details = pd.DataFrame({
    "Sample": np.arange(n),
    "Ticker": test["tickers"],
    "History_End": test["history_end"],
    "Reference_IRR": reference["IRR"],
    "Reference_MOIC": reference["MOIC"],
    "Reference_Status": reference["Status"],
    "Common_Valid": common
})

for name, result in evaluations.items():

    details[f"{name}_IRR"] = result["IRR"]
    details[f"{name}_MOIC"] = result["MOIC"]
    details[f"{name}_Status"] = result["Status"]

# 11. Save reports

coverage.to_csv(
    DATA / "final_lbo_coverage.csv",
    index=False
)

errors.to_csv(
    DATA / "final_lbo_errors.csv",
    index=False
)

classification.to_csv(
    DATA / "final_lbo_distress.csv",
    index=False
)

details.to_csv(
    DATA / "final_lbo_scenarios.csv",
    index=False
)

# 12. Print results

print("\nLBO VALUATION COVERAGE")
print("=" * 85)
print(coverage.round(4).to_string(index=False))

print("\nLBO RETURN FORECASTING ERRORS")
print("=" * 100)
print(errors.round(4).to_string(index=False))

print("\nFINANCIAL DISTRESS CLASSIFICATION")
print("=" * 100)
print(
    classification.round(4).to_string(index=False)
)

print("\nLBO evaluation completed.")
print("No models retrained or modified.")