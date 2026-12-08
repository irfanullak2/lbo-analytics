import numpy as np
import pandas as pd

from pathlib import Path

from src.predictor_experiment import (
    load_models,
    compare_models
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data/processed/experiment"

ENTRY_MULTIPLE = 10.0
DEBT_MULTIPLE = 3.0

# 1. Load experimental company universe

universe = pd.read_csv(
    DATA / "categorized_universe.csv",
    dtype={"Ticker": str}
)

assert universe["Ticker"].is_unique

screened = pd.read_csv(
    DATA / "screened_lbo_candidates.csv",
    dtype={"Ticker": str}
)

screened_tickers = set(screened["Ticker"])

assert screened_tickers <= set(universe["Ticker"])

ridge, lstm, engine = load_models()

models = [
    "Persistence",
    "Ridge",
    "LSTM"
]

model_labels = {
    "Persistence": "Persistence",
    "Ridge": "Residual Ridge",
    "LSTM": "Residual LSTM V2"
}

records = []
runtime_errors = []

print("\nEXPERIMENTAL VALUATION COVERAGE")
print("=" * 75)

print("Eligible companies:", len(universe))
print("Screened companies:", len(screened_tickers))

# 2. Evaluate every company once

for i, company in enumerate(
    universe.itertuples(index=False),
    start=1
):

    ticker = company.Ticker

    try:

        result = compare_models(
            ticker,
            ridge,
            lstm,
            engine,
            entry_multiple=ENTRY_MULTIPLE,
            debt_multiple=DEBT_MULTIPLE
        )

        for model in models:

            output = result[model]

            records.append({
                "Ticker": ticker,
                "Model": model_labels[model],
                "Screened": ticker in screened_tickers,
                "Latest_Quarter": company.Latest_Quarter,
                "Status": output["Status"],
                "IRR": output["IRR"],
                "MOIC": output["MOIC"],
                "Warnings": " | ".join(
                    output["Warnings"]
                )
            })

    except Exception as error:

        runtime_errors.append({
            "Ticker": ticker,
            "Error": str(error)
        })

        for model in models:

            records.append({
                "Ticker": ticker,
                "Model": model_labels[model],
                "Screened": ticker in screened_tickers,
                "Latest_Quarter": company.Latest_Quarter,
                "Status": "Runtime_Error",
                "IRR": np.nan,
                "MOIC": np.nan,
                "Warnings": str(error)
            })

    if i % 50 == 0:

        print(f"Processed {i}/{len(universe)}")

# 3. Create detailed results

details = pd.DataFrame(records)

assert len(details) == len(universe) * 3

assert not details.duplicated(
    ["Ticker", "Model"]
).any()

assert details["Status"].isin([
    "Valid",
    "Distress",
    "Rejected",
    "Runtime_Error"
]).all()

# 4. Summarize valuation coverage

groups = {
    "Screened LBO candidates":
        details.loc[details["Screened"]],

    "Expanded eligible":
        details,

    "Additional eligible":
        details.loc[~details["Screened"]]
}

summary = []

for universe_name, frame in groups.items():

    for model_name in model_labels.values():

        subset = frame.loc[
            frame["Model"] == model_name
        ]

        total = len(subset)

        valid = (
            subset["Status"] == "Valid"
        ).sum()

        distress = (
            subset["Status"] == "Distress"
        ).sum()

        rejected = (
            subset["Status"] == "Rejected"
        ).sum()

        errors = (
            subset["Status"] == "Runtime_Error"
        ).sum()

        assert total == (
            valid + distress + rejected + errors
        )

        summary.append({
            "Universe": universe_name,
            "Model": model_name,
            "Companies": total,
            "Valid": valid,
            "Distress": distress,
            "Rejected": rejected,
            "Runtime_Errors": errors,
            "Coverage_Pct":
                100 * valid / total
                if total else np.nan
        })

coverage = pd.DataFrame(summary)

# 5. Compare valid valuations across models

status_table = details.pivot(
    index="Ticker",
    columns="Model",
    values="Status"
)

common_valid = (
    status_table == "Valid"
).all(axis=1)

print("\nCOMMON VALID VALUATIONS")
print("=" * 75)

print(
    "All three models valid:",
    common_valid.sum()
)

print(
    "All three valid among screened:",
    common_valid.loc[
        common_valid.index.isin(screened_tickers)
    ].sum()
)

# 6. Save results

details.to_csv(
    DATA / "universe_valuation_details.csv",
    index=False
)

coverage.to_csv(
    DATA / "universe_valuation_coverage.csv",
    index=False
)

pd.DataFrame(
    runtime_errors,
    columns=["Ticker", "Error"]
).to_csv(
    DATA / "universe_runtime_errors.csv",
    index=False
)

# 7. Print final coverage

print("\nVALUATION COVERAGE RESULTS")
print("=" * 110)

print(
    coverage.round(4).to_string(index=False)
)

print("\nRUNTIME ERRORS:", len(runtime_errors))

if runtime_errors:

    print(
        pd.DataFrame(runtime_errors)
        .head(10)
        .to_string(index=False)
    )

print("\nEVALUATION COMPLETED")
print("Output folder:", DATA)
print("Original website files remain unchanged.")
print("No models retrained or modified.")