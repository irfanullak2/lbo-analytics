import pandas as pd
import numpy as np
import torch

from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[1]

MACRO_FOLDER = ROOT / "Data/raw/macro"
COMPANIES_FOLDER = ROOT / "Data/raw/companies"


def read_fred(filename):

    df = pd.read_csv(MACRO_FOLDER / filename)

    date_col = df.columns[0]
    value_col = df.columns[1]

    df[date_col] = pd.to_datetime(
        df[date_col],
        errors="coerce"
    )

    df[value_col] = pd.to_numeric(
        df[value_col],
        errors="coerce"
    )

    df = df.dropna(subset=[date_col, value_col])

    return (
        df.set_index(date_col)[value_col]
        .sort_index()
        .resample("QE")
        .mean()
        .ffill()
    )


def load_macro_data():

    macro_df = pd.DataFrame({
        "Interest_Rate": read_fred("FEDFUNDS.csv"),
        "Credit_Spread": read_fred("BAA10Y.csv"),
        "CPI": read_fred("CPIAUCSL.csv"),
        "Ind_Prod": read_fred("INDPRO.csv")
    }).dropna()

    return macro_df

def load_company_data(ticker):

    req_cols = [
        "Revenue",
        "EBITDA",
        "DA",
        "CapEx",
        "Delta_NWC"
    ]

    macro_df = load_macro_data()

    df_comp = pd.read_csv(
        COMPANIES_FOLDER / f"{ticker}.csv"
    )

    df_comp["Period_End"] = pd.to_datetime(
        df_comp["Period_End"],
        errors="coerce"
    )

    df_comp = df_comp.dropna(
        subset=["Period_End"]
    )

    df_comp["Period_End"] = (
        df_comp["Period_End"]
        + pd.offsets.QuarterEnd(0)
    )

    df_comp = (
        df_comp
        .set_index("Period_End")
        .sort_index()
    )

    df_comp = df_comp[
        ~df_comp.index.duplicated(keep="last")
    ]

    merged = (
        df_comp[req_cols]
        .join(macro_df, how="inner")
        .sort_index()
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .tail(20)
    )

    if len(merged) < 20:
        raise ValueError(
            f"{ticker} has fewer than 20 valid aligned quarters."
        )

    return merged

def prepare_model_inputs(ticker):

    merged = load_company_data(ticker)

    data = torch.tensor(
        merged.to_numpy(),
        dtype=torch.float32
    )

    # Latest 8 quarters for forecasting
    x_hist = data[-8:].unsqueeze(0)

    # Last 12 months of EBITDA
    entry_ebitda = data[-4:, 1].sum().reshape(1)

    if (
        not torch.isfinite(entry_ebitda).all()
        or entry_ebitda.item() <= 0
    ):
        raise ValueError(
            f"{ticker} has invalid entry EBITDA."
        )

    # Original interest rate calculation
    interest_rate = (
        (data[-1, 5] + data[-1, 6]) / 100.0 + 0.02
    ).clamp(min=0.04, max=0.15).reshape(1)

    # Ridge Regression input
    x_linear = np.column_stack([
        x_hist.numpy().reshape(1, -1),
        entry_ebitda.numpy()
    ])

    return {
        "ticker": ticker,
        "history": merged,
        "x_hist": x_hist,
        "x_linear": x_linear,
        "entry_ebitda": entry_ebitda,
        "interest_rate": interest_rate
    }

