import numpy as np
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "Data/raw/simfin"
OUTPUT = ROOT / "Data/raw/companies_corrected"
PROCESSED = ROOT / "Data/processed"

OUTPUT.mkdir(parents=True, exist_ok=True)
PROCESSED.mkdir(parents=True, exist_ok=True)

KEYS = ["Ticker", "Report Date"]

# 1. Load original financial statements

income = pd.read_csv(
    SOURCE / "us-income-quarterly.csv",
    sep=";"
)

cashflow = pd.read_csv(
    SOURCE / "us-cashflow-quarterly.csv",
    sep=";"
)

# 2. Verify source data

for name, frame in [
    ("Income", income),
    ("Cash flow", cashflow)
]:
    if frame[KEYS].isna().any().any():
        raise ValueError(f"{name}: Missing merge keys")

    if frame.duplicated(KEYS).any():
        raise ValueError(f"{name}: Duplicate records")

    if not frame["Currency"].eq("USD").all():
        raise ValueError(f"{name}: Non-USD currency")

print("Source data verification passed")

# 3. Select explicit financial columns

income = income[
    KEYS + [
        "Fiscal Year",
        "Fiscal Period",
        "Revenue",
        "Operating Income (Loss)",
        "Depreciation & Amortization"
    ]
].rename(columns={
    "Depreciation & Amortization": "DA_Income"
})

cashflow = cashflow[
    KEYS + [
        "Fiscal Year",
        "Fiscal Period",
        "Depreciation & Amortization",
        "Change in Fixed Assets & Intangibles",
        "Change in Working Capital",
        "Net Income/Starting Line",
        "Non-Cash Items",
        "Net Cash from Operating Activities"
    ]
].rename(columns={
    "Fiscal Year": "CF_Fiscal_Year",
    "Fiscal Period": "CF_Fiscal_Period",
    "Depreciation & Amortization": "DA_Cashflow"
})

# 4. Merge financial statements

df = income.merge(
    cashflow,
    on=KEYS,
    how="inner",
    validate="one_to_one"
)

# 5. Convert financial fields to numeric

numeric_columns = [
    "Revenue",
    "Operating Income (Loss)",
    "DA_Income",
    "DA_Cashflow",
    "Change in Fixed Assets & Intangibles",
    "Change in Working Capital",
    "Net Income/Starting Line",
    "Non-Cash Items",
    "Net Cash from Operating Activities"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df[numeric_columns] = df[numeric_columns].replace(
    [np.inf, -np.inf],
    np.nan
)

# 6. Correct D&A extraction

da = df["DA_Cashflow"].abs().combine_first(
    df["DA_Income"].abs()
)

da_source = np.select(
    [
        df["DA_Cashflow"].notna(),
        df["DA_Income"].notna()
    ],
    [
        "Cashflow",
        "Income"
    ],
    default="Missing"
)

# 7. Build corrected financial data
# All monetary values in USD millions

out = pd.DataFrame()

out["Ticker"] = df["Ticker"]

out["Period_End"] = pd.to_datetime(
    df["Report Date"],
    errors="coerce"
)

out["Fiscal_Year"] = df["Fiscal Year"]
out["Fiscal_Period"] = df["Fiscal Period"]

out["Revenue"] = df["Revenue"] / 1e6

out["DA"] = da / 1e6

out["EBITDA"] = (
    df["Operating Income (Loss)"] + da
) / 1e6

# Non-negative net capital expenditure proxy

out["CapEx"] = (
    -df["Change in Fixed Assets & Intangibles"]
).clip(lower=0) / 1e6

# Reverse cash flow working capital sign

out["Delta_NWC"] = (
    -df["Change in Working Capital"]
) / 1e6

# 8. Data quality audit

out["DA_Source"] = da_source

out["Net_Asset_Disposal"] = (
    df["Change in Fixed Assets & Intangibles"] > 0
)

out["Fiscal_Period_Match"] = (
    df["Fiscal Period"].eq(df["CF_Fiscal_Period"])
    & df["Fiscal Year"].eq(df["CF_Fiscal_Year"])
).fillna(False)

reconciliation_columns = [
    "Net Income/Starting Line",
    "DA_Cashflow",
    "Non-Cash Items",
    "Change in Working Capital"
]

out["Cashflow_Reconciliation_Error"] = (
    df[reconciliation_columns].sum(
        axis=1,
        min_count=4
    )
    - df["Net Cash from Operating Activities"]
).abs() / 1e6

out["Cashflow_Reconciliation_Failed"] = (
    out["Cashflow_Reconciliation_Error"] > 0.01
)

required = [
    "Revenue",
    "EBITDA",
    "DA",
    "CapEx",
    "Delta_NWC"
]

out["Complete_Record"] = (
    out[required].notna().all(axis=1)
    & out["Period_End"].notna()
    & out["Fiscal_Period_Match"]
    & out["Fiscal_Period"].isin(
        ["Q1", "Q2", "Q3", "Q4"]
    )
)

out = out.sort_values(
    ["Ticker", "Period_End"]
)

# 9. Save full audit report

out.to_csv(
    PROCESSED / "financial_data_audit.csv",
    index=False
)

# 10. Export corrected company files

final_columns = [
    "Period_End",
    "Revenue",
    "EBITDA",
    "DA",
    "CapEx",
    "Delta_NWC"
]

saved = 0

for ticker, group in out.groupby("Ticker"):

    valid = group[group["Complete_Record"]]

    if len(valid) < 8:
        continue

    valid[final_columns].to_csv(
        OUTPUT / f"{ticker}.csv",
        index=False
    )

    saved += 1

# 11. Print conversion summary

print("\nCORRECTED FINANCIAL DATA SUMMARY")
print("=" * 60)

print("Matched records:", len(out))

print(
    "Complete records:",
    out["Complete_Record"].sum()
)

print(
    "Incomplete records:",
    (~out["Complete_Record"]).sum()
)

print(
    "Companies exported:",
    saved
)

print("\nD&A SOURCES")
print(out["DA_Source"].value_counts())

print("\nDATA QUALITY FLAGS")

print(
    "Net asset disposal records:",
    out["Net_Asset_Disposal"].sum()
)

print(
    "Fiscal period mismatches:",
    (~out["Fiscal_Period_Match"]).sum()
)

print(
    "Cashflow reconciliation failures:",
    out["Cashflow_Reconciliation_Failed"].sum()
)

print("\nMISSING FINANCIAL VALUES")
print(out[required].isna().sum())

print("\nOutput folder:", OUTPUT)
print("Original company files remain unchanged.")