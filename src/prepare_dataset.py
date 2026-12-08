import json
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from src.data_loader import load_macro_data

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "Data/raw/companies_clean"
OUTPUT = ROOT / "Data/processed/experiment"

OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42

HIST_QUARTERS = 8
FORECAST_QUARTERS = 8
TOTAL_QUARTERS = 16

FEATURES = [
    "Revenue",
    "EBITDA",
    "DA",
    "CapEx",
    "Delta_NWC",
    "Interest_Rate",
    "Credit_Spread",
    "CPI",
    "Ind_Prod"
]

FINANCIAL_FEATURES = FEATURES[:5]

macro = load_macro_data()

company_windows = {}
audit = []

# 1. Process companies in deterministic order

files = sorted(SOURCE.glob("*.csv"))

for path in files:

    ticker = path.stem

    df = pd.read_csv(path)

    df["Period_End"] = pd.to_datetime(
        df["Period_End"],
        errors="coerce"
    )

    df = df.dropna(subset=["Period_End"])

    df["Period_End"] = (
        df["Period_End"]
        + pd.offsets.QuarterEnd(0)
    )

    df = df.set_index("Period_End").sort_index()

    if df.index.duplicated().any():

        audit.append({
            "Ticker": ticker,
            "Valid_Windows": 0,
            "Reason": "Duplicate calendar quarters"
        })

        continue

    for col in FINANCIAL_FEATURES:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    merged = (
        df[FINANCIAL_FEATURES]
        .join(macro, how="inner")
        .sort_index()
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    if len(merged) < TOTAL_QUARTERS:

        audit.append({
            "Ticker": ticker,
            "Valid_Windows": 0,
            "Reason": "Insufficient aligned observations"
        })

        continue

    values = merged[FEATURES].to_numpy(
        dtype=np.float32
    )

    quarters = merged.index.to_period("Q").asi8

    windows = []

    # 2. Construct consecutive sliding windows

    for start in range(
        len(merged) - TOTAL_QUARTERS + 1
    ):

        end = start + TOTAL_QUARTERS

        window_quarters = quarters[start:end]

        if not np.all(
            np.diff(window_quarters) == 1
        ):
            continue

        window = values[start:end]

        history = window[:HIST_QUARTERS]

        future = window[HIST_QUARTERS:]

        if not np.isfinite(window).all():
            continue

        # Entry EBITDA and revenue:
        # latest four historical quarters

        entry_ebitda = float(
            history[-4:, 1].sum()
        )

        entry_revenue = float(
            history[-4:, 0].sum()
        )

        if entry_ebitda <= 0:
            continue

        if entry_revenue <= 0:
            continue

        # Aggregate future quarters into two years

        annual = future[:, :5].reshape(
            2, 4, 5
        ).sum(axis=1)

        # Target order:
        # Revenue, EBITDA, CapEx, Delta_NWC, D&A

        targets = annual[:, [0, 1, 3, 4, 2]]

        if not np.isfinite(targets).all():
            continue

        interest_rate = float(
            np.clip(
                (history[-1, 5] + history[-1, 6])
                / 100.0 + 0.02,
                0.04,
                0.15
            )
        )

        windows.append({
            "x_hist": history.copy(),
            "entry_ebitda": entry_ebitda,
            "entry_revenue": entry_revenue,
            "interest_rate": interest_rate,
            "targets": targets.copy(),
            "ticker": ticker,
            "history_start": str(
                merged.index[start].date()
            ),
            "history_end": str(
                merged.index[start + 7].date()
            ),
            "forecast_end": str(
                merged.index[end - 1].date()
            )
        })

    if windows:

        company_windows[ticker] = windows

    audit.append({
        "Ticker": ticker,
        "Valid_Windows": len(windows),
        "Reason": (
            "Eligible"
            if windows
            else "No valid consecutive LBO windows"
        )
    })

# 3. Create reproducible company-level splits

tickers = np.array(sorted(company_windows))

rng = np.random.default_rng(SEED)

tickers = rng.permutation(tickers)

n = len(tickers)

if n < 7:
    raise ValueError(
        "Insufficient companies for three-way split"
    )

train_end = int(n * 0.70)

val_end = train_end + int(n * 0.15)

splits = {
    "train": tickers[:train_end].tolist(),
    "val": tickers[train_end:val_end].tolist(),
    "test": tickers[val_end:].tolist()
}

# Verify zero company overlap

assert not set(splits["train"]) & set(splits["val"])

assert not set(splits["train"]) & set(splits["test"])

assert not set(splits["val"]) & set(splits["test"])

# 4. Convert windows into tensors

def create_tensor_dataset(selected_tickers):

    rows = [
        window
        for ticker in selected_tickers
        for window in company_windows[ticker]
    ]

    return {
        "x_hist": torch.tensor(
            np.stack([r["x_hist"] for r in rows]),
            dtype=torch.float32
        ),
        "entry_ebitda": torch.tensor(
            [r["entry_ebitda"] for r in rows],
            dtype=torch.float32
        ),
        "entry_revenue": torch.tensor(
            [r["entry_revenue"] for r in rows],
            dtype=torch.float32
        ),
        "interest_rate": torch.tensor(
            [r["interest_rate"] for r in rows],
            dtype=torch.float32
        ),
        "targets": torch.tensor(
            np.stack([r["targets"] for r in rows]),
            dtype=torch.float32
        ),
        "tickers": [r["ticker"] for r in rows],
        "history_start": [
            r["history_start"] for r in rows
        ],
        "history_end": [
            r["history_end"] for r in rows
        ],
        "forecast_end": [
            r["forecast_end"] for r in rows
        ]
    }

# 5. Save datasets and split assignments

print("\nEXPERIMENTAL DATASET SUMMARY")
print("=" * 60)

print("Cleaned companies:", len(files))
print("Training-eligible companies:", n)

total_samples = 0

for name, selected_tickers in splits.items():

    dataset = create_tensor_dataset(
        selected_tickers
    )

    torch.save(
        dataset,
        OUTPUT / f"lbo_{name}.pt"
    )

    samples = len(dataset["x_hist"])

    total_samples += samples

    print(f"\n{name.upper()}")
    print("Companies:", len(selected_tickers))
    print("Samples:", samples)
    print("Input shape:", dataset["x_hist"].shape)
    print("Target shape:", dataset["targets"].shape)

# Save company assignments

split_rows = [
    {"Ticker": ticker, "Split": name}
    for name, members in splits.items()
    for ticker in members
]

pd.DataFrame(split_rows).to_csv(
    OUTPUT / "company_splits.csv",
    index=False
)

pd.DataFrame(audit).to_csv(
    OUTPUT / "dataset_audit.csv",
    index=False
)

metadata = {
    "seed": SEED,
    "historical_quarters": HIST_QUARTERS,
    "forecast_quarters": FORECAST_QUARTERS,
    "input_features": FEATURES,
    "target_features": [
        "Revenue",
        "EBITDA",
        "CapEx",
        "Delta_NWC",
        "DA"
    ],
    "split_ratios": [0.70, 0.15, 0.15],
    "monetary_units": "USD millions"
}

(OUTPUT / "dataset_metadata.json").write_text(
    json.dumps(metadata, indent=4),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print("=" * 60)
print("Total samples:", total_samples)
print("Company overlap: 0")
print("Output folder:", OUTPUT)
print("Original datasets remain unchanged.")