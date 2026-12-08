import pandas as pd
import numpy as np
import torch

from src.data_loader_experiment import load_macro_data


REQUIRED_COLUMNS = [
    "Period_End",
    "Revenue",
    "EBITDA",
    "DA",
    "CapEx",
    "Delta_NWC"
]

FINANCIAL_COLUMNS = REQUIRED_COLUMNS[1:]


# 1. Generate downloadable financial template

def create_upload_template():

    return pd.DataFrame({
        "Period_End": [
            "2023-12-31",
            "2024-03-31",
            "2024-06-30",
            "2024-09-30",
            "2024-12-31",
            "2025-03-31",
            "2025-06-30",
            "2025-09-30"
        ],
        "Revenue": [
            120, 125, 130, 135,
            140, 145, 150, 155
        ],
        "EBITDA": [
            24, 25, 27, 28,
            30, 31, 33, 35
        ],
        "DA": [
            3, 3, 4, 4,
            4, 4, 5, 5
        ],
        "CapEx": [
            5, 6, 5, 6,
            7, 6, 7, 8
        ],
        "Delta_NWC": [
            2, -1, 2, 3,
            1, -2, 2, 3
        ]
    })


# 2. Read uploaded CSV or Excel file

def read_uploaded_file(uploaded_file):

    filename = uploaded_file.name.lower()

    uploaded_file.seek(0)

    if filename.endswith(".csv"):

        df = pd.read_csv(uploaded_file)

    elif filename.endswith(".xlsx"):

        df = pd.read_excel(
            uploaded_file,
            engine="openpyxl"
        )

    else:

        raise ValueError(
            "Only CSV and XLSX files are supported."
        )

    return df


# 3. Validate uploaded financial data

def validate_uploaded_data(df):

    df = df.copy()

    df.columns = df.columns.str.strip()

    if df.columns.duplicated().any():

        raise ValueError(
            "Duplicate column names detected."
        )

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing)
        )

    df = df[REQUIRED_COLUMNS].copy()

    if len(df) < 8:

        raise ValueError(
            "At least 8 quarterly observations "
            "are required."
        )

    df["Period_End"] = pd.to_datetime(
        df["Period_End"],
        errors="coerce"
    )

    if df["Period_End"].isna().any():

        raise ValueError(
            "Invalid or missing reporting dates."
        )

    if (
        df["Period_End"] > pd.Timestamp.today()
    ).any():

        raise ValueError(
            "Historical reporting dates cannot "
            "be in the future."
        )

    # Match the existing calendar-quarter alignment

    df["Period_End"] = (
        df["Period_End"]
        + pd.offsets.QuarterEnd(0)
    )

    if df["Period_End"].duplicated().any():

        raise ValueError(
            "Duplicate calendar quarters detected."
        )

    for col in FINANCIAL_COLUMNS:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    if not np.isfinite(
        df[FINANCIAL_COLUMNS].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Financial data contains missing "
            "or invalid numerical values."
        )

    if (df["Revenue"] < 0).any():

        raise ValueError(
            "Negative historical revenue detected."
        )

    if (df["DA"] < 0).any():

        raise ValueError(
            "D&A must be non-negative."
        )

    if (df["CapEx"] < 0).any():

        raise ValueError(
            "CapEx must be non-negative."
        )

    df = (
        df.set_index("Period_End")
        .sort_index()
    )

    # Verify latest eight consecutive quarters

    quarters = (
        df.index[-8:]
        .to_period("Q")
        .asi8
    )

    if not np.all(np.diff(quarters) == 1):

        raise ValueError(
            "The latest 8 quarters must "
            "be consecutive."
        )

    return df


# 4. Prepare uploaded company model inputs

def prepare_uploaded_inputs(
    df,
    company_name="Custom Company"
):

    company_name = (
        str(company_name).strip()
        or "Custom Company"
    )

    financials = validate_uploaded_data(df)

    macro = load_macro_data()

    latest_eight = financials.tail(8)

    # Do not silently drop recent quarters

    aligned_macro = macro.reindex(
        latest_eight.index
    )

    if not np.isfinite(
        aligned_macro.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Macroeconomic data is unavailable "
            "for one or more required quarters."
        )

    merged = (
        financials
        .join(macro, how="inner")
        .sort_index()
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .tail(20)
    )

    if not merged.tail(8).index.equals(
        latest_eight.index
    ):

        raise ValueError(
            "Financial and macroeconomic "
            "alignment failed."
        )

    data = torch.tensor(
        merged.to_numpy(),
        dtype=torch.float32
    )

    x_hist = data[-8:].unsqueeze(0)

    if x_hist.shape != (1, 8, 9):

        raise ValueError(
            "Incorrect model input dimensions."
        )

    if not torch.isfinite(x_hist).all():

        raise ValueError(
            "Invalid model input values."
        )

    # Last twelve months

    entry_revenue = (
        data[-4:, 0].sum().reshape(1)
    )

    entry_ebitda = (
        data[-4:, 1].sum().reshape(1)
    )

    if (
        not torch.isfinite(entry_revenue).all()
        or entry_revenue.item() <= 0
    ):

        raise ValueError(
            "LTM Revenue must be positive."
        )

    if (
        not torch.isfinite(entry_ebitda).all()
        or entry_ebitda.item() <= 0
    ):

        raise ValueError(
            "LTM EBITDA must be positive."
        )

    # Existing financing rate methodology

    interest_rate = (
        (data[-1, 5] + data[-1, 6])
        / 100.0 + 0.02
    ).clamp(
        min=0.04,
        max=0.15
    ).reshape(1)

    x_linear = np.column_stack([
        x_hist.numpy().reshape(1, -1),
        entry_ebitda.numpy()
    ])

    return {
        "ticker": company_name,
        "history": merged,
        "x_hist": x_hist,
        "x_linear": x_linear,
        "entry_revenue": entry_revenue,
        "entry_ebitda": entry_ebitda,
        "interest_rate": interest_rate,
        "data_source": "Uploaded Company"
    }