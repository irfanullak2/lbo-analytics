import hashlib
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import joblib

from pathlib import Path

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "Data/processed/experiment"
MODELS = ROOT / "models/experiment/final"

# 1. Verify frozen datasets and models

def verify_hashes(manifest, folder):

    records = pd.read_csv(manifest)

    for _, row in records.iterrows():

        path = folder / Path(row["Path"]).name

        actual_hash = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        if actual_hash.lower() != row["Hash"].lower():
            raise ValueError(
                f"File has changed: {path.name}"
            )

        print(f"Verified: {path.name}")


verify_hashes(
    DATA / "dataset_hashes.csv",
    DATA
)

verify_hashes(
    MODELS / "model_hashes.csv",
    MODELS
)

# 2. Load independent test dataset

test = torch.load(
    DATA / "lbo_test.pt",
    map_location="cpu",
    weights_only=True
)

splits = pd.read_csv(DATA / "company_splits.csv")

train_companies = set(
    splits.loc[splits["Split"] == "train", "Ticker"]
)

val_companies = set(
    splits.loc[splits["Split"] == "val", "Ticker"]
)

test_companies = set(test["tickers"])

assert not train_companies & test_companies
assert not val_companies & test_companies

assert test_companies == set(
    splits.loc[splits["Split"] == "test", "Ticker"]
)

assert len(test["x_hist"]) == 272
assert len(test_companies) == 65

# 3. Reproduce residual preprocessing

history = test["x_hist"].clone()

annual = history[:, -4:, :5].sum(dim=1)

baseline = annual[:, [0, 1, 3, 4, 2]]

baseline = baseline.unsqueeze(1).repeat(1, 2, 1)

scale = annual[:, 0].abs().clamp(min=10.0)

history[:, :, :5] /= scale[:, None, None]

entry_ratio = test["entry_ebitda"] / scale

actual = test["targets"].numpy()

# 4. Persistence predictions

persistence_predictions = baseline.numpy()

# 5. Load frozen Residual Ridge

ridge = joblib.load(
    MODELS / "ridge_residual_stable.joblib"
)

X_test = np.column_stack([
    history.numpy().reshape(len(history), -1),
    entry_ratio.numpy()
]).astype(np.float64)

ridge_residual = (
    ridge["model"].predict(X_test)
    * ridge["y_std"]
).reshape(-1, 2, 5)

ridge_predictions = (
    baseline.numpy()
    + ridge_residual * scale.numpy()[:, None, None]
)

# 6. Reconstruct frozen LSTM V2 architecture

class ResidualLSTM(nn.Module):

    def __init__(self):

        super().__init__()

        self.register_buffer(
            "x_mean", torch.zeros(9)
        )

        self.register_buffer(
            "x_std", torch.ones(9)
        )

        self.register_buffer(
            "y_std", torch.ones(2, 5)
        )

        self.register_buffer(
            "entry_mean", torch.tensor(0.0)
        )

        self.register_buffer(
            "entry_std", torch.tensor(1.0)
        )

        self.lstm = nn.LSTM(
            input_size=9,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )

        self.head = nn.Sequential(
            nn.Linear(65, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, history, entry):

        history = (
            history - self.x_mean
        ) / self.x_std

        entry = (
            entry - self.entry_mean
        ) / self.entry_std

        output, _ = self.lstm(history)

        context = torch.cat([
            output[:, -1, :],
            entry.reshape(-1, 1)
        ], dim=1)

        return self.head(context).reshape(-1, 2, 5)


lstm = ResidualLSTM()

lstm.load_state_dict(
    torch.load(
        MODELS / "lstm_residual_v2.pt",
        map_location="cpu",
        weights_only=True
    ),
    strict=True
)

lstm.eval()

# 7. Generate frozen LSTM predictions

with torch.no_grad():

    lstm_residual = (
        lstm(history, entry_ratio)
        * lstm.y_std
    )

    lstm_predictions = (
        baseline
        + lstm_residual * scale[:, None, None]
    ).numpy()

# 8. Collect predictions

predictions = {
    "Persistence": persistence_predictions,
    "Residual Ridge": ridge_predictions,
    "Residual LSTM V2": lstm_predictions
}

variables = [
    "Revenue",
    "EBITDA",
    "CapEx",
    "Delta_NWC",
    "DA"
]

assert np.isfinite(actual).all()

for name, pred in predictions.items():

    assert pred.shape == actual.shape

    if not np.isfinite(pred).all():
        raise ValueError(
            f"Non-finite predictions: {name}"
        )

# 9. Evaluate all three models

results = []

for i, variable in enumerate(variables):

    for model_name, pred in predictions.items():

        y_true = actual[:, :, i].flatten()

        y_pred = pred[:, :, i].flatten()

        results.append({
            "Variable": variable,
            "Model": model_name,
            "MAE": mean_absolute_error(
                y_true, y_pred
            ),
            "RMSE": np.sqrt(
                mean_squared_error(
                    y_true, y_pred
                )
            ),
            "R2": r2_score(y_true, y_pred),
            "Test_Samples": len(actual)
        })

results_df = pd.DataFrame(results)

results_df.to_csv(
    DATA / "final_test_metrics.csv",
    index=False
)

# 10. Evaluate common selection objective

relative_actual = (
    actual - baseline.numpy()
) / scale.numpy()[:, None, None]

target_std = lstm.y_std.numpy()

np.testing.assert_allclose(
    ridge["y_std"].reshape(2, 5),
    target_std,
    rtol=1e-5,
    atol=1e-7
)

loss_results = []

for model_name, pred in predictions.items():

    relative_pred = (
        pred - baseline.numpy()
    ) / scale.numpy()[:, None, None]

    normalized_error = (
        relative_pred - relative_actual
    ) / target_std

    loss_results.append({
        "Model": model_name,
        "Test_Loss": np.mean(
            normalized_error ** 2
        )
    })

loss_df = pd.DataFrame(loss_results)

loss_df.to_csv(
    DATA / "final_test_loss.csv",
    index=False
)

# 11. Save individual predictions for later LBO evaluation

prediction_rows = []

for model_name, pred in predictions.items():

    for i, ticker in enumerate(test["tickers"]):

        for year in range(2):

            row = {
                "Ticker": ticker,
                "Sample": i,
                "History_End": test["history_end"][i],
                "Forecast_Year": year + 1,
                "Model": model_name
            }

            for j, variable in enumerate(variables):

                row[f"Actual_{variable}"] = (
                    actual[i, year, j]
                )

                row[f"Predicted_{variable}"] = (
                    pred[i, year, j]
                )

            prediction_rows.append(row)

pd.DataFrame(prediction_rows).to_csv(
    DATA / "final_test_predictions.csv",
    index=False
)

# 12. Print final results

print("\nINDEPENDENT FINAL TEST RESULTS")
print("=" * 80)

print("Test companies:", len(test_companies))
print("Test samples:", len(actual))
print("Company overlap: 0")

print("\nFORECASTING PERFORMANCE")
print("=" * 80)

print(
    results_df.round(4).to_string(index=False)
)

print("\nSTANDARDIZED TEST LOSS")
print("=" * 80)

print(
    loss_df.round(6).to_string(index=False)
)

# 13. Compare LSTM against Ridge

ridge_metrics = results_df[
    results_df["Model"] == "Residual Ridge"
].set_index("Variable")

lstm_metrics = results_df[
    results_df["Model"] == "Residual LSTM V2"
].set_index("Variable")

comparison = pd.DataFrame({
    "Ridge_MAE": ridge_metrics["MAE"],
    "LSTM_MAE": lstm_metrics["MAE"],
    "LSTM_Improvement_Pct": (
        1 - lstm_metrics["MAE"]
        / ridge_metrics["MAE"]
    ) * 100
})

print("\nLSTM VS RIDGE")
print("=" * 80)

print(comparison.round(4).to_string())

comparison.to_csv(
    DATA / "final_test_comparison.csv"
)

print("\nFinal evaluation completed.")
print("No models retrained or modified.")