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

EPOCHS = 100
BATCH_SIZE = 64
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

# 3. Company-relative financial representation

def prepare(data):

    history = data["x_hist"].clone()

    annual = history[:, -4:, :5].sum(dim=1)

    # Target order:
    # Revenue, EBITDA, CapEx, Delta_NWC, DA

    baseline = annual[:, [0, 1, 3, 4, 2]]

    baseline = baseline.unsqueeze(1).repeat(1, 2, 1)

    # Stable company-size denominator

    scale = annual[:, 0].abs().clamp(min=10.0)

    history[:, :, :5] = (
        history[:, :, :5]
        / scale[:, None, None]
    )

    entry_ratio = (
        data["entry_ebitda"] / scale
    )

    residual = (
        data["targets"] - baseline
    ) / scale[:, None, None]

    return (
        history,
        entry_ratio,
        baseline,
        scale,
        residual
    )


x_train, e_train, b_train, s_train, y_train = prepare(train)

x_val, e_val, b_val, s_val, y_val = prepare(val)

# 4. Training-only normalization

x_mean = x_train.mean(dim=(0, 1))

x_std = x_train.std(
    dim=(0, 1),
    unbiased=False
).clamp(min=1e-6)

y_std = y_train.std(
    dim=0,
    unbiased=False
).clamp(min=1e-6)

entry_mean = e_train.mean()

entry_std = e_train.std(
    unbiased=False
).clamp(min=1e-6)

# 5. Residual LSTM architecture

class ResidualLSTM(nn.Module):

    def __init__(self):

        super().__init__()

        self.register_buffer("x_mean", x_mean)
        self.register_buffer("x_std", x_std)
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

        # Start from the persistence forecast

        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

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


model = ResidualLSTM()

# 6. Training loaders

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    TensorDataset(
        x_train,
        e_train,
        y_train
    ),
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=generator
)

val_loader = DataLoader(
    TensorDataset(
        x_val,
        e_val,
        y_val
    ),
    batch_size=BATCH_SIZE,
    shuffle=False
)

# 7. Loss and optimizer

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

model_path = MODELS / "lstm_residual_v2.pt"

history_log = []

def evaluate_loss():

    model.eval()

    total = 0.0
    count = 0

    with torch.no_grad():

        for x, entry, targets in val_loader:

            pred = model(x, entry)

            loss = criterion(
                pred,
                targets / model.y_std
            )

            total += loss.item() * len(x)
            count += len(x)

    return total / count


# Save epoch zero: exact persistence baseline

best_loss = evaluate_loss()
best_epoch = 0

torch.save(model.state_dict(), model_path)

print(
    f"Epoch 0 | Persistence validation loss: "
    f"{best_loss:.6f}"
)

# 8. Train

for epoch in range(1, EPOCHS + 1):

    model.train()

    total = 0.0
    count = 0

    for x, entry, targets in train_loader:

        optimizer.zero_grad()

        pred = model(x, entry)

        loss = criterion(
            pred,
            targets / model.y_std
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total += loss.item() * len(x)
        count += len(x)

    train_loss = total / count

    val_loss = evaluate_loss()

    history_log.append({
        "Epoch": epoch,
        "Train_Loss": train_loss,
        "Validation_Loss": val_loss
    })

    if val_loss < best_loss:

        best_loss = val_loss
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

# 9. Restore best checkpoint

model.load_state_dict(
    torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

# 10. Convert residual predictions into USD millions

with torch.no_grad():

    residual = (
        model(x_val, e_val)
        * model.y_std
    )

    predictions = (
        b_val
        + residual * s_val[:, None, None]
    ).numpy()

actual = val["targets"].numpy()

# 11. Evaluation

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
        "Model": "LSTM Residual V2",
        "MAE": mean_absolute_error(
            y_true, y_pred
        ),
        "RMSE": np.sqrt(
            mean_squared_error(y_true, y_pred)
        ),
        "R2": r2_score(y_true, y_pred),
        "Validation_Samples": len(actual)
    })

results_df = pd.DataFrame(results)

results_df.to_csv(
    DATA / "lstm_residual_v2_metrics.csv",
    index=False
)

pd.DataFrame(history_log).to_csv(
    DATA / "lstm_residual_v2_history.csv",
    index=False
)

print("\nRESIDUAL LSTM V2 COMPLETE")
print("=" * 75)

print("Best epoch:", best_epoch)
print("Best validation loss:", best_loss)

print(
    "Trainable parameters:",
    sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
)

print("\nVALIDATION PERFORMANCE")
print("=" * 75)

print(results_df.round(4).to_string(index=False))

print("\nModel saved:", model_path)
print("Independent test dataset not accessed.")
print("Previous models remain unchanged.")