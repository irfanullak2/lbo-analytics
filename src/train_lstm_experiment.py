import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "Data/processed/experiment"
MODELS = ROOT / "models/experiment"

MODELS.mkdir(parents=True, exist_ok=True)

# 1. Reproducibility

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.use_deterministic_algorithms(True)

device = torch.device("cpu")

BATCH_SIZE = 64
EPOCHS = 100
LEARNING_RATE = 0.001

# 2. Load datasets

train = torch.load(
    DATA / "lbo_train.pt",
    map_location="cpu",
    weights_only=True
)

val = torch.load(
    DATA / "lbo_val.pt",
    map_location="cpu",
    weights_only=True
)

assert not set(train["tickers"]) & set(val["tickers"])

# 3. Training-only normalization statistics

x_mean = train["x_hist"].mean(dim=(0, 1))

x_std = train["x_hist"].std(
    dim=(0, 1),
    unbiased=False
).clamp(min=1e-6)

y_mean = train["targets"].mean(dim=0)

y_std = train["targets"].std(
    dim=0,
    unbiased=False
).clamp(min=1e-6)

entry_mean = train["entry_ebitda"].mean()

entry_std = train["entry_ebitda"].std(
    unbiased=False
).clamp(min=1e-6)

# 4. Experimental LSTM architecture

class ExperimentalLSTM(nn.Module):

    def __init__(self):

        super().__init__()

        self.register_buffer("x_mean", x_mean)
        self.register_buffer("x_std", x_std)

        self.register_buffer("y_mean", y_mean)
        self.register_buffer("y_std", y_std)

        self.register_buffer(
            "entry_mean", entry_mean
        )

        self.register_buffer(
            "entry_std", entry_std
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

    def forward(self, history, entry_ebitda):

        history = (
            history - self.x_mean
        ) / self.x_std

        entry = (
            entry_ebitda - self.entry_mean
        ) / self.entry_std

        output, _ = self.lstm(history)

        context = output[:, -1, :]

        context = torch.cat([
            context,
            entry.reshape(-1, 1)
        ], dim=1)

        prediction = self.head(context)

        return prediction.reshape(-1, 2, 5)

    def predict_financials(
        self, history, entry_ebitda
    ):

        prediction = self.forward(
            history, entry_ebitda
        )

        return (
            prediction * self.y_std
            + self.y_mean
        )


model = ExperimentalLSTM().to(device)

# 5. Prepare training and validation loaders

def create_loader(data, shuffle):

    dataset = TensorDataset(
        data["x_hist"],
        data["entry_ebitda"],
        data["targets"]
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=generator
    )


train_loader = create_loader(train, True)
val_loader = create_loader(val, False)

# 6. Loss and optimizer

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

best_val_loss = float("inf")
best_epoch = 0

history = []

model_path = (
    MODELS / "lstm_experiment_baseline.pt"
)

# 7. Train LSTM

for epoch in range(1, EPOCHS + 1):

    model.train()

    train_loss = 0.0
    train_count = 0

    for x, entry, targets in train_loader:

        optimizer.zero_grad()

        predictions = model(x, entry)

        normalized_targets = (
            targets - model.y_mean
        ) / model.y_std

        loss = criterion(
            predictions,
            normalized_targets
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        train_loss += loss.item() * len(x)
        train_count += len(x)

    train_loss /= train_count

    # Validation

    model.eval()

    val_loss = 0.0
    val_count = 0

    with torch.no_grad():

        for x, entry, targets in val_loader:

            predictions = model(x, entry)

            normalized_targets = (
                targets - model.y_mean
            ) / model.y_std

            loss = criterion(
                predictions,
                normalized_targets
            )

            val_loss += loss.item() * len(x)
            val_count += len(x)

    val_loss /= val_count

    history.append({
        "Epoch": epoch,
        "Train_Loss": train_loss,
        "Validation_Loss": val_loss
    })

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_epoch = epoch

        torch.save(
            model.state_dict(),
            model_path
        )

    if epoch == 1 or epoch % 10 == 0:

        print(
            f"Epoch {epoch:3d}/{EPOCHS} | "
            f"Train: {train_loss:.6f} | "
            f"Validation: {val_loss:.6f}"
        )

# 8. Restore best checkpoint

model.load_state_dict(
    torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

# 9. Generate validation predictions

with torch.no_grad():

    predictions = model.predict_financials(
        val["x_hist"],
        val["entry_ebitda"]
    ).numpy()

actual = val["targets"].numpy()

# 10. Evaluate forecasting performance

variables = [
    "Revenue",
    "EBITDA",
    "CapEx",
    "Delta_NWC",
    "DA"
]

results = []

for i, variable in enumerate(variables):

    y_true = actual[:, :, i].flatten()

    y_pred = predictions[:, :, i].flatten()

    results.append({
        "Variable": variable,
        "Model": "LSTM",
        "MAE": mean_absolute_error(
            y_true, y_pred
        ),
        "RMSE": np.sqrt(
            mean_squared_error(
                y_true, y_pred
            )
        ),
        "R2": r2_score(y_true, y_pred),
        "Validation_Samples": len(actual)
    })

results_df = pd.DataFrame(results)

results_df.to_csv(
    DATA / "lstm_baseline_validation_metrics.csv",
    index=False
)

pd.DataFrame(history).to_csv(
    DATA / "lstm_baseline_training_history.csv",
    index=False
)

# 11. Print results

print("\nLSTM EXPERIMENT TRAINING COMPLETE")
print("=" * 70)

print("Training samples:", len(train["x_hist"]))
print("Validation samples:", len(val["x_hist"]))

print(
    "Trainable parameters:",
    sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
)

print("Best epoch:", best_epoch)
print("Best validation loss:", best_val_loss)

print("\nVALIDATION PERFORMANCE")
print("=" * 70)

print(
    results_df.round(4).to_string(index=False)
)

print("\nModel saved:", model_path)
print("Independent test dataset not accessed.")
print("Original models remain unchanged.")