from pathlib import Path
from collections import Counter

import pandas as pd
import torch

from src.data_loader import prepare_model_inputs

ROOT = Path(__file__).resolve().parents[1]

company_folder = ROOT / "Data/raw/companies"

company_files = sorted(company_folder.glob("*.csv"))

eligible = []
rejected = []

print("Total company datasets:", len(company_files))

for i, file in enumerate(company_files, start=1):

    ticker = file.stem

    try:

        inputs = prepare_model_inputs(ticker)

        if not torch.isfinite(inputs["x_hist"]).all():
            raise ValueError("Invalid numerical model inputs")

        eligible.append(ticker)

    except Exception as error:

        rejected.append({
            "Ticker": ticker,
            "Reason": str(error)
        })

    if i % 100 == 0:
        print(f"Processed {i}/{len(company_files)}")

print("\nVALIDATION RESULTS")
print("-" * 40)

print("Total companies:", len(company_files))
print("Eligible companies:", len(eligible))
print("Rejected companies:", len(rejected))

print(
    "Eligibility rate:",
    f"{len(eligible) / len(company_files):.2%}"
)

screened = set(
    pd.read_csv(
        ROOT / "Data/processed/screened_lbo_candidates.csv"
    )["Ticker"]
)

print(
    "Eligible screened candidates:",
    len(screened.intersection(eligible))
)

print(
    "Eligible additional companies:",
    len(set(eligible) - screened)
)

print(
    "First 20 eligible companies:",
    eligible[:20]
)

print("\nFirst 10 rejected companies:")

for row in rejected[:10]:
    print(row["Ticker"], "-", row["Reason"])

# Export validated company universe
eligible_df = pd.DataFrame({
    "Ticker": eligible
})

eligible_df["Screened_LBO_Candidate"] = (
    eligible_df["Ticker"].isin(screened)
)

eligible_df = eligible_df.sort_values(
    "Ticker"
).reset_index(drop=True)

eligible_df.to_csv(
    ROOT / "Data/processed/eligible_companies.csv",
    index=False
)

# Export rejected companies for diagnostics
rejected_df = pd.DataFrame(rejected)

rejected_df.to_csv(
    ROOT / "Data/processed/rejected_companies.csv",
    index=False
)

print("\nDATASET EXPORT COMPLETED")

print("Eligible company records:", len(eligible_df))
print("Rejected company records:", len(rejected_df))

print("Saved: Data/processed/eligible_companies.csv")
print("Saved: Data/processed/rejected_companies.csv")