import numpy as np
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

COMPANIES = ROOT / "Data/raw/companies_clean"
OUTPUT = ROOT / "Data/processed/experiment"

OUTPUT.mkdir(parents=True, exist_ok=True)

# Original screening thresholds

MIN_QUARTERS = 20
MIN_EBITDA = 20.0
MAX_EBITDA = 1500.0
MIN_CASH_CONVERSION = 0.60

# Original scoring weights

WEIGHT_CASH = 35.0
WEIGHT_STABILITY = 30.0
WEIGHT_GROWTH = 20.0
WEIGHT_MARGIN = 15.0

# 1. Load eligible forecasting universe

eligible = pd.read_csv(
    OUTPUT / "eligible_companies.csv",
    dtype={"Ticker": str}
)

original = pd.read_csv(
    ROOT / "Data/processed/screened_lbo_candidates.csv",
    dtype={"Ticker": str}
)

original_tickers = set(original["Ticker"])

screened = []
audit = []

print("\nEXPERIMENTAL LBO SCREENING")
print("=" * 70)

print("Forecasting-eligible companies:", len(eligible))

# 2. Apply screening requirements

for _, company in eligible.iterrows():

    ticker = company["Ticker"]

    record = {
        "Ticker": ticker,
        "Passed": False,
        "Reason": ""
    }

    try:

        df = pd.read_csv(
            COMPANIES / f"{ticker}.csv"
        )

        df["Period_End"] = pd.to_datetime(
            df["Period_End"],
            errors="raise"
        ) + pd.offsets.QuarterEnd(0)

        df = df.sort_values("Period_End")

        # Use the same historical endpoint
        # as the forecasting data loader.

        latest_quarter = pd.Timestamp(
            company["Latest_Quarter"]
        )

        df = df.loc[
            df["Period_End"] <= latest_quarter
        ].tail(MIN_QUARTERS).copy()

        if len(df) < MIN_QUARTERS:

            raise ValueError(
                "Fewer than 20 historical quarters"
            )

        quarters = pd.PeriodIndex(
            df["Period_End"],
            freq="Q"
        ).asi8

        if not np.all(np.diff(quarters) == 1):

            raise ValueError(
                "Non-consecutive historical quarters"
            )

        required = [
            "Revenue",
            "EBITDA",
            "DA",
            "CapEx",
            "Delta_NWC"
        ]

        if not np.isfinite(
            df[required].to_numpy(dtype=float)
        ).all():

            raise ValueError(
                "Invalid financial values"
            )

        if (df["Revenue"] <= 0).any():

            raise ValueError(
                "Non-positive quarterly revenue"
            )

        # 3. Calculate LTM financial metrics

        ltm = df.tail(4)

        ltm_rev = float(
            ltm["Revenue"].sum()
        )

        ltm_ebitda = float(
            ltm["EBITDA"].sum()
        )

        ltm_capex = float(
            ltm["CapEx"].sum()
        )

        ltm_nwc = float(
            ltm["Delta_NWC"].sum()
        )

        if not np.isclose(
            ltm_ebitda,
            company["LTM_EBITDA"],
            rtol=1e-5,
            atol=0.01
        ):

            raise ValueError(
                "EBITDA differs from forecasting inputs"
            )

        if not np.isclose(
            ltm_rev,
            company["LTM_Revenue"],
            rtol=1e-5,
            atol=0.01
        ):

            raise ValueError(
                "Revenue differs from forecasting inputs"
            )

        if not MIN_EBITDA <= ltm_ebitda <= MAX_EBITDA:

            raise ValueError(
                "Outside EBITDA size requirement"
            )

        # 4. Original cash conversion proxy

        cash_conversion = (
            ltm_ebitda - ltm_capex
        ) / ltm_ebitda

        if cash_conversion < MIN_CASH_CONVERSION:

            raise ValueError(
                "Cash conversion below 60%"
            )

        # 5. Historical profitability and stability

        margins = (
            df["EBITDA"] / df["Revenue"]
        )

        avg_margin = margins.mean()

        margin_volatility = margins.std(ddof=1)

        ltm_margin = ltm_ebitda / ltm_rev

        # 6. Historical revenue growth

        start_rev = float(
            df.head(4)["Revenue"].sum()
        )

        start_period = quarters[3]
        end_period = quarters[-1]

        elapsed_years = (
            end_period - start_period
        ) / 4.0

        rev_cagr = (
            (ltm_rev / start_rev)
            ** (1.0 / elapsed_years)
            - 1.0
        )

        # Additional diagnostic, not used
        # in the original screening score.

        cash_conversion_after_nwc = (
            ltm_ebitda - ltm_capex - ltm_nwc
        ) / ltm_ebitda

        screened.append({
            "Ticker": ticker,
            "Quarters": len(df),
            "Latest_Quarter": latest_quarter.date(),
            "LTM_Revenue_M": ltm_rev,
            "LTM_EBITDA_M": ltm_ebitda,
            "EBITDA_Margin_Pct": avg_margin * 100,
            "LTM_EBITDA_Margin_Pct": ltm_margin * 100,
            "Cash_Conversion_Pct": cash_conversion * 100,
            "Cash_Conversion_After_NWC_Pct":
                cash_conversion_after_nwc * 100,
            "Margin_Volatility_Pct":
                margin_volatility * 100,
            "Rev_CAGR_Pct": rev_cagr * 100,
            "Previously_Screened":
                ticker in original_tickers
        })

        record["Passed"] = True
        record["Reason"] = "Passed screening"

    except ValueError as error:

        record["Reason"] = str(error)

    audit.append(record)

# 7. Calculate original weighted percentile score

ranked = pd.DataFrame(screened)

if ranked.empty:

    raise ValueError(
        "No companies passed screening."
    )

ranked["Cash_Score"] = (
    ranked["Cash_Conversion_Pct"].rank(pct=True)
    * WEIGHT_CASH
)

ranked["Stability_Score"] = (
    1.0
    - ranked["Margin_Volatility_Pct"].rank(pct=True)
) * WEIGHT_STABILITY

ranked["Growth_Score"] = (
    ranked["Rev_CAGR_Pct"].rank(pct=True)
    * WEIGHT_GROWTH
)

ranked["Margin_Score"] = (
    ranked["EBITDA_Margin_Pct"].rank(pct=True)
    * WEIGHT_MARGIN
)

ranked["LBO_Fit_Score"] = (
    ranked["Cash_Score"]
    + ranked["Stability_Score"]
    + ranked["Growth_Score"]
    + ranked["Margin_Score"]
)

ranked = ranked.sort_values(
    ["LBO_Fit_Score", "Ticker"],
    ascending=[False, True]
).reset_index(drop=True)

# 8. Categorize all eligible companies

screened_tickers = set(ranked["Ticker"])

universe = eligible.copy()

universe["Screened_LBO_Candidate"] = (
    universe["Ticker"].isin(screened_tickers)
)

universe["Category"] = np.where(
    universe["Screened_LBO_Candidate"],
    "Screened LBO Candidate",
    "Additional Eligible"
)

audit_df = pd.DataFrame(audit)

assert len(universe) == len(eligible)
assert screened_tickers <= set(eligible["Ticker"])

assert ranked["LBO_Fit_Score"].between(
    0, 100
).all()

# 9. Save experimental screening results

ranked.round(4).to_csv(
    OUTPUT / "screened_lbo_candidates.csv",
    index=False
)

universe.to_csv(
    OUTPUT / "categorized_universe.csv",
    index=False
)

audit_df.to_csv(
    OUTPUT / "screening_audit.csv",
    index=False
)

# 10. Print results

print("\nSCREENING RESULTS")
print("=" * 70)

print("Eligible companies:", len(eligible))
print("Screened LBO candidates:", len(ranked))

print(
    "Additional eligible companies:",
    len(eligible) - len(ranked)
)

print("\nCOMPARISON WITH ORIGINAL SCREENING")
print("=" * 70)

print("Original candidates:", len(original_tickers))
print("New candidates:", len(screened_tickers))

print(
    "Common candidates:",
    len(original_tickers & screened_tickers)
)

print(
    "Newly screened:",
    len(screened_tickers - original_tickers)
)

print(
    "Original candidates no longer screened:",
    len(original_tickers - screened_tickers)
)

print("\nSCREENING OUTCOMES")
print("=" * 70)

print(
    audit_df["Reason"]
    .value_counts()
    .to_string()
)

print("\nTOP 15 SCREENED CANDIDATES")
print("=" * 100)

display_columns = [
    "Ticker",
    "Latest_Quarter",
    "LTM_Revenue_M",
    "LTM_EBITDA_M",
    "EBITDA_Margin_Pct",
    "Cash_Conversion_Pct",
    "Margin_Volatility_Pct",
    "Rev_CAGR_Pct",
    "LBO_Fit_Score"
]

print(
    ranked[display_columns]
    .head(15)
    .round(2)
    .to_string(index=False)
)

print("\nSCREENING STATISTICS")
print("=" * 70)

print(
    ranked[display_columns]
    .select_dtypes(include="number")
    .describe()
    .round(2)
    .to_string()
)

print("\nDATASET EXPORT COMPLETED")

print("Output folder:", OUTPUT)
print("Original screening files remain unchanged.")
print("No models retrained or modified.")