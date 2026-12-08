import numpy as np
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "Data/raw/simfin"
PROCESSED = ROOT / "Data/processed"
OUTPUT = ROOT / "Data/raw/companies_clean"

OUTPUT.mkdir(parents=True, exist_ok=True)

MAX_RELATIVE_ERROR = 0.05

# Load corrected financial audit

audit = pd.read_csv(
    PROCESSED / "financial_data_audit.csv"
)

audit["Period_End"] = pd.to_datetime(
    audit["Period_End"]
)

# Load original cash flow statement

cf = pd.read_csv(
    SOURCE / "us-cashflow-quarterly.csv",
    sep=";"
)

cf["Period_End"] = pd.to_datetime(
    cf["Report Date"]
)

components = [
    "Net Income/Starting Line",
    "Depreciation & Amortization",
    "Non-Cash Items",
    "Change in Working Capital"
]

reported = "Net Cash from Operating Activities"

for col in components + [reported]:
    cf[col] = pd.to_numeric(
        cf[col],
        errors="coerce"
    )

# Calculate relative reconciliation error

cf["Reconciliation_Error"] = (
    cf[components].sum(axis=1, min_count=4)
    - cf[reported]
).abs()

cf["Reconciliation_Scale"] = (
    cf[components].abs()
    .sum(axis=1, min_count=4)
    .clip(lower=1e6)
)

cf["Relative_Error"] = (
    cf["Reconciliation_Error"]
    / cf["Reconciliation_Scale"]
)

# Merge quality diagnostics

audit = audit.merge(
    cf[["Ticker", "Period_End", "Relative_Error"]],
    on=["Ticker", "Period_End"],
    how="left",
    validate="one_to_one"
)

# Apply explicit quality rules

audit["Negative_Revenue"] = (
    audit["Revenue"] < 0
)

audit["Material_Reconciliation_Error"] = (
    audit["Relative_Error"] > MAX_RELATIVE_ERROR
)

audit["Reconciliation_Unavailable"] = (
    audit["Relative_Error"].isna()
)

required = [
    "Revenue",
    "EBITDA",
    "DA",
    "CapEx",
    "Delta_NWC"
]

audit["Finite_Values"] = np.isfinite(
    audit[required].to_numpy(dtype=float)
).all(axis=1)

audit["Training_Ready"] = (
    audit["Complete_Record"]
    & audit["Finite_Values"]
    & ~audit["Negative_Revenue"]
    & ~audit["Material_Reconciliation_Error"]
)

# Save quality audit

audit.to_csv(
    PROCESSED / "training_data_quality_audit.csv",
    index=False
)

# Export clean company datasets

columns = ["Period_End"] + required

company_count = 0
record_count = 0

for ticker, group in audit.groupby("Ticker"):

    clean = group[
        group["Training_Ready"]
    ].sort_values("Period_End")

    if len(clean) < 8:
        continue

    clean[columns].to_csv(
        OUTPUT / f"{ticker}.csv",
        index=False
    )

    company_count += 1
    record_count += len(clean)

# Print summary

print("\nFINAL DATA QUALITY SUMMARY")
print("=" * 60)

print("Total matched records:", len(audit))

print(
    "Complete records:",
    audit["Complete_Record"].sum()
)

print(
    "Negative revenue records:",
    audit["Negative_Revenue"].sum()
)

print(
    "Material reconciliation failures:",
    audit["Material_Reconciliation_Error"].sum()
)

print(
    "Reconciliation unavailable:",
    audit["Reconciliation_Unavailable"].sum()
)

print(
    "Training-ready records:",
    audit["Training_Ready"].sum()
)

print("Companies exported:", company_count)
print("Quarterly records exported:", record_count)

print("\nOutput folder:", OUTPUT)
print("Original datasets remain unchanged.")