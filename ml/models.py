"""Network definitions (PyTorch).

All networks end in the same Heads module, so any difference in results comes from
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


def mlp_body(d_in, width=256, dropout=0.1):
    """Fully connected trunk of the spectrum MLP: d_in -> width -> width -> 128."""
    return nn.Sequential(
        nn.Linear(d_in, width), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(width, 128), nn.ReLU(),
    )


def conv_trunk(channels=(16, 32, 64, 128, 128), k=7):
    """Conv trunk of the record CNN: each block halves the record length (3000 -> 93)."""
    layers, c_in = [], 1
    for c in channels:
        layers += [nn.Conv1d(c_in, c, k, padding=k // 2), nn.BatchNorm1d(c), nn.ReLU(), nn.MaxPool1d(2)]
        c_in = c
    return nn.Sequential(*layers)


def pool(h):
    """Global average + max pooling over time: (B, C, L) -> (B, 2C)."""
    return torch.cat([h.mean(-1), h.amax(-1)], dim=1)


class SpectrumMLP(nn.Module):
    """Input: 55 standardized features = 50 ln Sa + ln D5-95 + 4 building parameters."""

    def __init__(self, d_in=55, width=256, dropout=0.1):
        super().__init__()
        self.body = mlp_body(d_in, width, dropout)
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
        self.conv = conv_trunk(channels, k)
        self.mlp = nn.Sequential(nn.Linear(2 * channels[-1] + d_bldg, 128), nn.ReLU(), nn.Dropout(dropout))
        self.heads = Heads(128)

    def forward(self, x_bldg, rec):
        h = torch.cat([pool(self.conv(rec)), x_bldg], dim=1)
        return self.heads(self.mlp(h))


class HybridNet(nn.Module):
    """Inputs: the 55 spectrum-MLP features AND the raw record (B, 1, 3000).

    Two branches joined before the heads:
      record   -> same conv trunk as RecordCNN -> avg+max pool -> 256
      features -> same layers as SpectrumMLP (55 -> 256 -> 256 -> 128) -> 128
      [256 + 128] -> Linear 128 -> ReLU -> Dropout -> Heads
    The feature branch alone can reproduce the spectrum MLP, so any gain over it has to come
    from information in the waveform that the spectrum and duration do not carry."""

    def __init__(self, d_in=55, channels=(16, 32, 64, 128, 128), k=7, width=256, dropout=0.1):
        super().__init__()
        self.conv = conv_trunk(channels, k)
        self.spec = mlp_body(d_in, width, dropout)
        self.fuse = nn.Sequential(nn.Linear(2 * channels[-1] + 128, 128), nn.ReLU(), nn.Dropout(dropout))
        self.heads = Heads(128)

    def forward(self, x_tab, rec):
        h = torch.cat([pool(self.conv(rec)), self.spec(x_tab)], dim=1)
        return self.heads(self.fuse(h))


def build(model_type, **kw):
    return {"mlp": SpectrumMLP, "cnn": RecordCNN, "hybrid": HybridNet}[model_type](**kw)
