import numpy as np
import pandas as pd

from pathlib import Path
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[1]

REFERENCE_FILE = (
    ROOT
    / "Data/processed/experiment"
    / "screened_lbo_candidates.csv"
)

MIN_QUARTERS = 8
FULL_QUARTERS = 20

MIN_EBITDA = 20.0
MAX_EBITDA = 1500.0
MIN_CASH_CONVERSION = 0.60

WEIGHTS = {
    "Cash_Conversion_Pct": 35.0,
    "Margin_Volatility_Pct": 30.0,
    "Rev_CAGR_Pct": 20.0,
    "EBITDA_Margin_Pct": 15.0
}


# 1. Load fixed reference population

@lru_cache(maxsize=1)
def load_reference():

    reference = pd.read_csv(
        REFERENCE_FILE,
        dtype={"Ticker": str}
    )

    if reference.empty:
        raise ValueError(
            "Screening reference dataset is empty."
        )

    if not reference["Ticker"].is_unique:
        raise ValueError(
            "Duplicate reference companies."
        )

    for column in WEIGHTS:

        reference[column] = pd.to_numeric(
            reference[column],
            errors="raise"
        )

    if not np.isfinite(
        reference[list(WEIGHTS)].to_numpy()
    ).all():

        raise ValueError(
            "Invalid screening reference metrics."
        )

    return reference


# 2. Calculate fixed-reference percentile

def reference_percentile(value, reference_values):

    values = np.asarray(
        reference_values,
        dtype=float
    )

    lower = np.sum(values < value)
    equal = np.sum(values == value)

    return float(
        (lower + 0.5 * equal) / len(values)
    )


# 3. Calculate financial screening metrics

def calculate_fit_score(history):

    df = history.copy().sort_index()

    required = [
        "Revenue",
        "EBITDA",
        "DA",
        "CapEx",
        "Delta_NWC"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing financial columns: "
            + ", ".join(missing)
        )

    df = df.tail(FULL_QUARTERS).copy()

    if not isinstance(
        df.index, pd.DatetimeIndex
    ):
        df.index = pd.to_datetime(
            df.index,
            errors="raise"
        )

    df = df.sort_index()

    quarters = df.index.to_period("Q").asi8

    if len(np.unique(quarters)) != len(quarters):
        raise ValueError(
            "Duplicate historical quarters."
        )

    # Use the latest consecutive history

    gaps = np.where(
        np.diff(quarters) != 1
    )[0]

    if len(gaps):

        df = df.iloc[gaps[-1] + 1:].copy()

    n_quarters = len(df)

    if n_quarters < MIN_QUARTERS:

        raise ValueError(
            "At least 8 consecutive quarters "
            "are required for scoring."
        )

    for col in required:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    if not np.isfinite(
        df[required].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Invalid historical financial values."
        )

    if (df["Revenue"] <= 0).any():

        raise ValueError(
            "Scoring requires positive "
            "quarterly revenue."
        )

    if (df["CapEx"] < 0).any():

        raise ValueError(
            "Historical CapEx must be non-negative."
        )

    if (df["DA"] < 0).any():

        raise ValueError(
            "Historical D&A must be non-negative."
        )

    # 4. LTM financial metrics

    ltm = df.tail(4)

    ltm_revenue = float(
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

    if ltm_revenue <= 0 or ltm_ebitda <= 0:

        raise ValueError(
            "Positive LTM revenue and EBITDA "
            "are required."
        )

    cash_conversion = (
        ltm_ebitda - ltm_capex
    ) / ltm_ebitda

    # 5. Original profitability definitions

    margins = (
        df["EBITDA"] / df["Revenue"]
    )

    average_margin = float(
        margins.mean()
    )

    margin_volatility = float(
        margins.std(ddof=1)
    )

    ltm_margin = (
        ltm_ebitda / ltm_revenue
    )

    # 6. Original revenue CAGR definition

    start_revenue = float(
        df.head(4)["Revenue"].sum()
    )

    quarters = df.index.to_period("Q").asi8

    elapsed_years = (
        quarters[-1] - quarters[3]
    ) / 4.0

    revenue_cagr = (
        (ltm_revenue / start_revenue)
        ** (1.0 / elapsed_years)
        - 1.0
    )

    metrics = {
        "Cash_Conversion_Pct":
            cash_conversion * 100,

        "Margin_Volatility_Pct":
            margin_volatility * 100,

        "Rev_CAGR_Pct":
            revenue_cagr * 100,

        "EBITDA_Margin_Pct":
            average_margin * 100
    }

    if not np.isfinite(
        list(metrics.values())
    ).all():

        raise ValueError(
            "Invalid calculated screening metrics."
        )

    # 7. Score against fixed reference companies

    reference = load_reference()

    components = {}

    for metric, weight in WEIGHTS.items():

        percentile = reference_percentile(
            metrics[metric],
            reference[metric]
        )

        # Lower margin volatility is better

        if metric == "Margin_Volatility_Pct":

            percentile = 1.0 - percentile

        components[metric] = (
            percentile * weight
        )

    score = float(
        sum(components.values())
    )

    # 8. Separate screening eligibility

    reasons = []

    if n_quarters < FULL_QUARTERS:

        reasons.append(
            "Fewer than 20 consecutive quarters"
        )

    if not MIN_EBITDA <= ltm_ebitda <= MAX_EBITDA:

        reasons.append(
            "Outside EBITDA size requirement"
        )

    if cash_conversion < MIN_CASH_CONVERSION:

        reasons.append(
            "Cash conversion below 60%"
        )

    score_type = (
        "Benchmark Fit Score"
        if n_quarters >= FULL_QUARTERS
        else "Preliminary Fit Score"
    )

    # 9. Return results

    return {
        "LBO_Fit_Score": score,
        "Score_Type": score_type,
        "Historical_Quarters": n_quarters,
        "Reference_Companies": len(reference),

        "LTM_Revenue_M": ltm_revenue,
        "LTM_EBITDA_M": ltm_ebitda,

        "LTM_EBITDA_Margin_Pct":
            ltm_margin * 100,

        "Cash_Conversion_After_NWC_Pct":
            (
                ltm_ebitda
                - ltm_capex
                - ltm_nwc
            ) / ltm_ebitda * 100,

        "Metrics": metrics,
        "Score_Components": components,

        "Meets_Screening_Requirements":
            not reasons,

        "Screening_Reasons": reasons
    }