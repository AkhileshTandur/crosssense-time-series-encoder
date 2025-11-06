import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        L = x.size(1)
        return x + self.pe[:, :L]

class TimeSeriesEncoder(nn.Module):
    def __init__(self, in_channels, d_model=128, nhead=4, num_layers=4, dim_feedforward=256, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(in_channels, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pos = PositionalEncoding(d_model)

    def forward(self, x):
        h = self.input_proj(x)
        h = self.pos(h)
        z = self.encoder(h)
        return z

class MaskedReconstructionHead(nn.Module):
    def __init__(self, d_model, out_channels):
        super().__init__()
        self.proj = nn.Linear(d_model, out_channels)
    def forward(self, z): return self.proj(z)

class ForecastHead(nn.Module):
    def __init__(self, d_model, out_channels):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(d_model, out_channels)
    def forward(self, z):
        zT = z.transpose(1,2)
        pooled = self.pool(zT).squeeze(-1)
        return self.proj(pooled)

class AnomalyHead(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.cls = nn.Sequential(
            nn.Linear(d_model, d_model//2),
            nn.ReLU(),
            nn.Linear(d_model//2, 1)
        )
    def forward(self, z):
        zT = z.transpose(1,2)
        pooled = self.pool(zT).squeeze(-1)
        return self.cls(pooled)
