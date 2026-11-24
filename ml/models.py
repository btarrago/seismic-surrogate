"""Network definitions (PyTorch).

Both networks end in the same Heads module, so any difference in results comes from
how they see the ground motion, not from different output setups.

Outputs (all for ln drift, in standardized units; see train.py):
  mu       (B, 12)  mean of ln peak drift per story slot
  ls       (B, 12)  raw log-dispersion per story (sigma = softplus(ls) + floor)
  mu_max   (B,)     mean of ln max drift over stories
  ls_max   (B,)     raw log-dispersion of ln max drift
  logit    (B,)     collapse logit
"""
import torch
import torch.nn as nn

N_SLOTS = 12


class Heads(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.lin = nn.Linear(d_in, 2 * N_SLOTS + 3)

    def forward(self, h):
        o = self.lin(h)
        return dict(mu=o[:, :N_SLOTS], ls=o[:, N_SLOTS:2 * N_SLOTS],
                    mu_max=o[:, -3], ls_max=o[:, -2], logit=o[:, -1])


class SpectrumMLP(nn.Module):
    """Input: 55 standardized features = 50 ln Sa + ln D5-95 + 4 building parameters."""

    def __init__(self, d_in=55, width=256, dropout=0.1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(d_in, width), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(width, 128), nn.ReLU(),
        )
        self.heads = Heads(128)

    def forward(self, x_tab, rec=None):
        return self.heads(self.body(x_tab))


class RecordCNN(nn.Module):
    """Input: raw record (B, 1, 3000) and 4 standardized building parameters.

    Five conv blocks halve the length each time (3000 -> 93) while channels grow, so the
    last layers see several seconds of shaking. Global average + max pooling summarize the
    record into a 256-number vector, which is joined with the building parameters."""

    def __init__(self, channels=(16, 32, 64, 128, 128), k=7, dropout=0.1, d_bldg=4):
        super().__init__()
        layers, c_in = [], 1
        for c in channels:
            layers += [nn.Conv1d(c_in, c, k, padding=k // 2), nn.BatchNorm1d(c), nn.ReLU(), nn.MaxPool1d(2)]
            c_in = c
        self.conv = nn.Sequential(*layers)
        self.mlp = nn.Sequential(nn.Linear(2 * c_in + d_bldg, 128), nn.ReLU(), nn.Dropout(dropout))
        self.heads = Heads(128)

    def forward(self, x_bldg, rec):
        h = self.conv(rec)
        h = torch.cat([h.mean(-1), h.amax(-1), x_bldg], dim=1)
        return self.heads(self.mlp(h))


def build(model_type, **kw):
    return {"mlp": SpectrumMLP, "cnn": RecordCNN}[model_type](**kw)
