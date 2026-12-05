import torch
import numpy as np
import joblib

from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]

train_dict = torch.load(
    ROOT / "Data/processed/lbo_train.pt",
    map_location="cpu",
    weights_only=True
)

# Use only the five financial features
X_train = train_dict["x_hist"][:, :, :5].numpy().reshape(
    len(train_dict["x_hist"]), -1
)

X_train = np.column_stack([
    X_train,
    train_dict["entry_ebitda"].numpy()
])

# Preserve original forecasting targets
y_train = np.column_stack([
    train_dict["true_revenue"].numpy(),
    train_dict["true_ebitda"].numpy(),
    train_dict["true_capex"].numpy(),
    train_dict["true_nwc"].numpy(),
    train_dict["true_da"].numpy(),
    train_dict["true_exit_mult"].numpy()
])

model = make_pipeline(
    StandardScaler(),
    Ridge(alpha=100.0)
)

model.fit(X_train, y_train)

model_path = ROOT / "models/ridge_financial_model.joblib"

joblib.dump(model, model_path)

print("Financial-only Ridge model trained successfully!")
print("Input shape:", X_train.shape)
print("Target shape:", y_train.shape)
print("Model saved to:", model_path)