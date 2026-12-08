import torch
import torch.nn as nn


class ResidualLSTM(nn.Module):

    def __init__(self):

        super().__init__()

        # Normalization statistics restored
        # from the frozen model checkpoint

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

        # Original Residual LSTM V2 architecture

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