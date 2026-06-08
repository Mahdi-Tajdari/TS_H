"""
models.py — معماری‌های EEG classification

مدل‌ها:
  - HarmonicEEG:       مدل اصلی با Harmonic SSM
  - LSTMBaseline:      baseline برای مقایسه
  - TransformerBaseline: baseline برای مقایسه

همه مدل‌ها ورودی [B, T, C] می‌گیرند و logits [B, n_classes] برمی‌گردانند.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ssm_core import HarmonicLevel
from config import (
    N_CHANNELS, N_CLASSES, HIDDEN, TAUS, A_RANGES, DROPOUT,
    SEQ_LEN_DS, USE_SPATIAL_DEPTHWISE,
)


# ---------------------------------------------------------------------------
# Spatial Filter — پروجکشن کانال‌های EEG به فضای hidden
# ---------------------------------------------------------------------------

class SpatialFilter(nn.Module):
    """
    EEG spatial filter: [B, T, C] → [B, T, d]

    دو حالت:
      standard:    یک Linear کامل (C*d پارامتر)
      depthwise:   Depthwise + Pointwise (سبک‌تر، generalize بهتر)

    Depthwise برای dataset کوچک مناسب‌تر است چون پارامتر کمتری دارد.
    """

    def __init__(self, n_channels: int, d: int, depthwise: bool = True,
                 dropout: float = 0.1):
        super().__init__()
        if depthwise:
            # Depthwise: هر کانال جداگانه → Pointwise: ترکیب
            self.proj = nn.Sequential(
                nn.Conv1d(n_channels, n_channels, kernel_size=1, groups=n_channels),
                nn.Conv1d(n_channels, d, kernel_size=1),
            )
            self._depthwise = True
        else:
            self.proj = nn.Linear(n_channels, d)
            self._depthwise = False

        self.norm = nn.LayerNorm(d)
        self.act  = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, C] → [B, T, d]"""
        if self._depthwise:
            # Conv1d انتظار [B, C, T] دارد
            out = self.proj(x.transpose(1, 2)).transpose(1, 2)
        else:
            out = self.proj(x)
        return self.drop(self.act(self.norm(out)))


# ---------------------------------------------------------------------------
# Temporal Pooling
# ---------------------------------------------------------------------------

class TemporalPooling(nn.Module):
    """
    ترکیب mean pooling + last timestep → [B, d]

    mean:  اطلاعات کلی trial را می‌گیرد
    last:  وضعیت نهایی SSM را حفظ می‌کند

    نسبت به فقط mean یا فقط last، ترکیب بهتر عمل می‌کند.
    """

    def __init__(self, d: int, dropout: float = 0.3):
        super().__init__()
        self.agg = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, d] → [B, d]"""
        mean_pool = x.mean(dim=1)
        last_pool = x[:, -1, :]
        return self.agg(torch.cat([mean_pool, last_pool], dim=-1))


# ---------------------------------------------------------------------------
# HarmonicEEG — مدل اصلی
# ---------------------------------------------------------------------------

class HarmonicEEG(nn.Module):
    def __init__(self, n_channels: int = N_CHANNELS, n_classes: int = N_CLASSES,
                 d: int = HIDDEN, dropout: float = DROPOUT):
        super().__init__()
        self.d = d

        # Spatial filter
        self.spatial = SpatialFilter(
            n_channels, d,
            depthwise=USE_SPATIAL_DEPTHWISE,
            dropout=0.15,
        )

        # Harmonic Levels
        ar = A_RANGES
        self.l1 = HarmonicLevel(d, d, d, TAUS[0], ar[0][0], ar[0][1], dropout=0.1)
        self.l2 = HarmonicLevel(d, d, d, TAUS[1], ar[1][0], ar[1][1], dropout=0.1)
        self.l3 = HarmonicLevel(d, 0, d, TAUS[2], ar[2][0], ar[2][1], dropout=0.1)

        # Predictive coding
        self.pred12 = nn.Linear(d, d, bias=False)
        self.pred23 = nn.Linear(d, d, bias=False)

        # Pooling + Head
        self.pool = TemporalPooling(d, dropout=dropout)

        self.head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.LayerNorm(d // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d // 2, n_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        X = self.spatial(x)                    # [B, T, d]
        h0 = torch.zeros(B, self.d, device=x.device, dtype=X.dtype)

        h1 = self.l1(X, X, h0)
        h1_err = X - self.pred12(h1)
        h2 = self.l2(X, h1_err, h0)
        h2_err = h1 - self.pred23(h2)
        h3 = self.l3(X, h2_err, h0)

        # Hierarchical fusion with residual
        out = X + 0.7 * h1 + 0.5 * h2 + 0.3 * h3
        return self.pool(out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x))

# ---------------------------------------------------------------------------
# LSTM Baseline
# ---------------------------------------------------------------------------

class LSTMBaseline(nn.Module):
    """
    Bidirectional LSTM baseline.
    پارامترها intentionally مشابه HarmonicEEG نگه داشته می‌شوند.
    """

    def __init__(self, n_channels: int = N_CHANNELS, n_classes: int = N_CLASSES,
                 d: int = HIDDEN, dropout: float = DROPOUT):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Linear(n_channels, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        # Bidirectional: اطلاعات از هر دو جهت (برای classification کل trial مناسب)
        self.lstm = nn.LSTM(
            d, d // 2, num_layers=2, batch_first=True,
            dropout=dropout * 0.5, bidirectional=True,
        )
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.lstm(self.spatial(x))
        # mean pool برای استفاده از کل sequence
        return self.head(self.norm(x.mean(dim=1)))


# ---------------------------------------------------------------------------
# Transformer Baseline
# ---------------------------------------------------------------------------

class TransformerBaseline(nn.Module):
    """
    Transformer با causal masking برای EEG classification.
    """

    def __init__(self, n_channels: int = N_CHANNELS, n_classes: int = N_CLASSES,
                 d: int = HIDDEN, n_heads: int = 4, n_layers: int = 2,
                 dropout: float = DROPOUT, seq_len: int = SEQ_LEN_DS):
        super().__init__()
        self.spatial = nn.Linear(n_channels, d)
        self.pos_emb = nn.Embedding(seq_len + 10, d)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=n_heads, dim_feedforward=d * 4,
            dropout=dropout * 0.3, batch_first=True,
            norm_first=True,    # Pre-LN: پایدارتر از Post-LN
        )
        self.tf   = nn.TransformerEncoder(encoder_layer, num_layers=n_layers,
                                           enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h   = self.spatial(x) + self.pos_emb(pos)
        h   = self.tf(h)
        return self.head(self.norm(h.mean(dim=1)))


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

MODEL_REGISTRY = {
    "harmonic":    HarmonicEEG,
    "lstm":        LSTMBaseline,
    "transformer": TransformerBaseline,
}


def build_model(name: str, **kwargs) -> nn.Module:
    """
    ساخت مدل با نام.
    مثال: build_model("harmonic", d=64, dropout=0.5)
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(f"مدل '{name}' ناشناخته. گزینه‌ها: {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](**kwargs)