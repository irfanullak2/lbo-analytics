import torch
import torch.nn as nn

EXIT_MULTIPLE = 10.0


class LBOForecasterNet(nn.Module):

    def __init__(
        self,
        input_dim=9,
        hidden_dim=64,
        num_layers=2,
        forecast_years=2,
        macro_mean=None,
        macro_std=None
    ):
        super().__init__()

        self.forecast_years = forecast_years

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0
        )

        self.ops_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, forecast_years * 5)
        )

        if macro_mean is None:
            macro_mean = torch.zeros(4)

        if macro_std is None:
            macro_std = torch.ones(4)

        self.register_buffer(
            "macro_mean",
            torch.as_tensor(macro_mean, dtype=torch.float32)
        )

        self.register_buffer(
            "macro_std",
            torch.as_tensor(macro_std, dtype=torch.float32)
        )

    def forward(self, x_hist, entry_ebitda):

        financial = (
            x_hist[:, :, :5]
            / (entry_ebitda.view(-1, 1, 1) + 1e-5)
        )

        macro = (
            x_hist[:, :, 5:] - self.macro_mean
        ) / (self.macro_std + 1e-6)

        x_norm = torch.cat([financial, macro], dim=2)

        lstm_out, _ = self.lstm(x_norm)

        context_vec = lstm_out[:, -1, :]

        ops_ratios = self.ops_head(context_vec).view(
            -1, self.forecast_years, 5
        )

        revenue_fc = (
            torch.clamp(ops_ratios[:, :, 0], min=0.1)
            * entry_ebitda.unsqueeze(1)
        )

        ebitda_fc = (
            torch.clamp(ops_ratios[:, :, 1] + 1.0, min=0.1)
            * entry_ebitda.unsqueeze(1)
        )

        capex_fc = (
            torch.clamp(ops_ratios[:, :, 2], min=0.0)
            * entry_ebitda.unsqueeze(1)
        )

        nwc_ratio_fc = ops_ratios[:, :, 3]

        nwc_fc = nwc_ratio_fc * revenue_fc

        da_fc = (
            torch.clamp(ops_ratios[:, :, 4], min=0.0)
            * entry_ebitda.unsqueeze(1)
        )

        exit_mult = torch.full(
            (x_hist.shape[0],),
            EXIT_MULTIPLE,
            dtype=x_hist.dtype,
            device=x_hist.device
        )

        return (
            revenue_fc,
            ebitda_fc,
            capex_fc,
            nwc_ratio_fc,
            nwc_fc,
            da_fc,
            exit_mult
        )