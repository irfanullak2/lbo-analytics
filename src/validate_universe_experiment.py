from pathlib import Path
from collections import Counter

import pandas as pd
import torch

from src.data_loader_experiment import prepare_model_inputs

ROOT = Path(__file__).resolve().parents[1]

COMPANIES = ROOT / "Data/raw/companies_clean"
OUTPUT = ROOT / "Data/processed/experiment"

OUTPUT.mkdir(parents=True, exist_ok=True)

company_files = sorted(COMPANIES.glob("*.csv"))

eligible = []
rejected = []

print("\nEXPERIMENTAL COMPANY UNIVERSE")
print("=" * 70)

print("Total cleaned company datasets:", len(company_files))

# 1. Validate every cleaned company

for i, file in enumerate(company_files, start=1):

    ticker = file.stem

    try:

        inputs = prepare_model_inputs(ticker)

        history = inputs["history"]
        x_hist = inputs["x_hist"]

        if x_hist.shape != (1, 8, 9):

            raise ValueError(
                "Incorrect historical input shape."
            )

        if not torch.isfinite(x_hist).all():

            raise ValueError(
                "Invalid numerical model inputs."
            )

        entry_revenue = inputs["entry_revenue"].item()
        entry_ebitda = inputs["entry_ebitda"].item()

        eligible.append({
            "Ticker": ticker,
            "Historical_Quarters": len(history),
            "Latest_Quarter": history.index[-1].date(),
            "LTM_Revenue": entry_revenue,
            "LTM_EBITDA": entry_ebitda,
            "LTM_EBITDA_Margin": (
                entry_ebitda / entry_revenue
            ),
            "Interest_Rate": inputs["interest_rate"].item()
        })

    except Exception as error:

        rejected.append({
            "Ticker": ticker,
            "Reason": str(error),
            "Reason_Category": str(error).removeprefix(
                f"{ticker} "
            )
        })

    if i % 100 == 0:

        print(
            f"Processed {i}/{len(company_files)}"
        )

# 2. Create eligibility tables

eligible_df = pd.DataFrame(
    eligible,
    columns=[
        "Ticker",
        "Historical_Quarters",
        "Latest_Quarter",
        "LTM_Revenue",
        "LTM_EBITDA",
        "LTM_EBITDA_Margin",
        "Interest_Rate"
    ]
)

rejected_df = pd.DataFrame(
    rejected,
    columns=[
        "Ticker",
        "Reason",
        "Reason_Category"
    ]
)

eligible_df = eligible_df.sort_values(
    "Ticker"
).reset_index(drop=True)

# 3. Compare with original website universe

original_eligible = set(
    pd.read_csv(
        ROOT / "Data/processed/eligible_companies.csv"
    )["Ticker"]
)

original_screened = set(
    pd.read_csv(
        ROOT / "Data/processed/screened_lbo_candidates.csv"
    )["Ticker"]
)

new_eligible = set(eligible_df["Ticker"])

eligible_df["Previously_Eligible"] = (
    eligible_df["Ticker"].isin(original_eligible)
)

eligible_df["Previously_Screened"] = (
    eligible_df["Ticker"].isin(original_screened)
)

# 4. Save experimental universe

eligible_df.to_csv(
    OUTPUT / "eligible_companies.csv",
    index=False
)

rejected_df.to_csv(
    OUTPUT / "rejected_companies.csv",
    index=False
)

# 5. Print final results

print("\nELIGIBILITY RESULTS")
print("=" * 70)

print("Cleaned datasets:", len(company_files))
print("Eligible companies:", len(eligible_df))
print("Rejected companies:", len(rejected_df))

print(
    "Eligibility rate:",
    f"{len(eligible_df) / len(company_files):.2%}"
)

print("\nCOMPARISON WITH ORIGINAL WEBSITE")
print("=" * 70)

print("Original eligible:", len(original_eligible))
print("New eligible:", len(new_eligible))

print(
    "Common companies:",
    len(original_eligible & new_eligible)
)

print(
    "Newly eligible:",
    len(new_eligible - original_eligible)
)

print(
    "Previously eligible but now excluded:",
    len(original_eligible - new_eligible)
)

print(
    "Previously screened and still eligible:",
    len(original_screened & new_eligible)
)

# 6. Rejection reasons

print("\nREJECTION REASONS")
print("=" * 70)

reasons = Counter(
    rejected_df["Reason_Category"]
)

for reason, count in reasons.most_common():

    print(f"{count:4d} | {reason}")

# 7. Reporting freshness

print("\nLATEST AVAILABLE FINANCIAL QUARTERS")
print("=" * 70)

print(
    eligible_df["Latest_Quarter"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nFIRST 10 ELIGIBLE COMPANIES")
print("=" * 70)

print(
    eligible_df.head(10).to_string(index=False)
)

print("\nDATASET EXPORT COMPLETED")

print("Output folder:", OUTPUT)
print("Original eligibility files remain unchanged.")
print("No models retrained or modified.")