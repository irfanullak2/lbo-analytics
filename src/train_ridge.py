import torch
import numpy as np
import joblib

from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

# Project paths
ROOT = Path(__file__).resolve().parents[1]

# Load existing training data
train_dict = torch.load(
    ROOT / "Data/processed/lbo_train.pt",
    map_location="cpu",
    weights_only=True
)

# Prepare input features
X_train = train_dict["x_hist"].numpy().reshape(
    len(train_dict["x_hist"]), -1
)

X_train = np.column_stack([
    X_train,
    train_dict["entry_ebitda"].numpy()
])

# Prepare target variables
y_train = np.column_stack([
    train_dict["true_revenue"].numpy(),
    train_dict["true_ebitda"].numpy(),
    train_dict["true_capex"].numpy(),
    train_dict["true_nwc"].numpy(),
    train_dict["true_da"].numpy(),
    train_dict["true_exit_mult"].numpy()
])

# Reproduce original Ridge model
linear_lbo_model = make_pipeline(
    StandardScaler(),
    Ridge(alpha=100.0)
)

linear_lbo_model.fit(X_train, y_train)

# Save trained model
model_path = ROOT / "models/ridge_lbo_model.joblib"
joblib.dump(linear_lbo_model, model_path)

print("Ridge model trained successfully!")
print("Input shape:", X_train.shape)
print("Target shape:", y_train.shape)
print("Model saved to:", model_path)