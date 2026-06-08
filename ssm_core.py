"""
ssm_core.py — هسته Harmonic SSM

شامل:
  - parallel_scan: الگوریتم Hillis-Steele برای SSM recurrence
  - HarmonicLevel: یک سطح از سلسله‌مراتب Harmonic
"""

import math
import torch
import torch.nn as nn


def parallel_scan(A: torch.Tensor, b: torch.Tensor, h_init: torch.Tensor) -> torch.Tensor:
    """
    Hillis-Steele parallel scan: h[t] = A[t] * h[t-1] + b[t]

    Args:
        A:      [B, T, D]  decay gates (0 < A < 1)
        b:      [B, T, D]  input projections
        h_init: [B, D]     initial hidden state

    Returns:
        h: [B, T, D]  hidden states برای همه timestep‌ها
    """
    orig = b.dtype
    A = A.float()
    b = b.float()
    h = h_init.float()

    p, q = A.clone(), b.clone()
    stride = 1
    while stride < p.shape[1]:
        i  = torch.arange(stride, p.shape[1], device=A.device)
        j  = i - stride
        pi, pj = p[:, i], p[:, j]
        qi, qj = q[:, i], q[:, j]
        p, q   = p.clone(), q.clone()
        p[:, i] = pj * pi
        q[:, i] = pi * qj + qi
        stride *= 2

    return (p * h.unsqueeze(1) + q).to(orig)


class HarmonicLevel(nn.Module):
    """
    یک سطح از سلسله‌مراتب Harmonic SSM.

    هر سطح یک timescale τ دارد که تعیین می‌کند با چه سرعتی اطلاعات
    فراموش می‌شود. سطح‌های پایین‌تر (τ کوچک) به تغییرات سریع حساسند،
    سطح‌های بالاتر (τ بزرگ) ساختارهای بلندمدت را نگه می‌دارند.

    Args:
        d:         بُعد hidden state
        inp_dim:   بُعد ورودی مستقیم (0 = فقط cross از سطح قبل)
        cross_dim: بُعد ورودی از سطح قبل
        tau:       timescale هدف (در واحد timestep)
        a_min:     کمترین مقدار مجاز decay gate
        a_max:     بیشترین مقدار مجاز decay gate
        dropout:   نرخ dropout بعد از LayerNorm
    """

    def __init__(self, d: int, inp_dim: int, cross_dim: int,
                 tau: float, a_min: float, a_max: float, dropout: float = 0.0):
        super().__init__()
        self.inp_dim = inp_dim
        self.a_min   = a_min
        self.a_range = a_max - a_min
        total        = inp_dim + cross_dim

        # شبکه برای تخمین decay gate A
        self.net_A = nn.Sequential(
            nn.Linear(total, d * 2),
            nn.SiLU(),
            nn.Linear(d * 2, d),
        )
        # شبکه برای تخمین input projection b
        self.net_B = nn.Sequential(
            nn.Linear(total, d * 2),
            nn.SiLU(),
            nn.Linear(d * 2, d),
        )

        self.norm    = nn.LayerNorm(d)
        self.drop    = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # مقداردهی اولیه bias برای نزدیک شدن به tau هدف
        target = 1.0 - 1.0 / tau
        x_init = max(0.01, min(0.99, (target - a_min) / self.a_range))
        with torch.no_grad():
            self.net_A[-1].bias.fill_(math.log(x_init / (1.0 - x_init)))

    def forward(self, x_in: torch.Tensor, cross: torch.Tensor,
                h0: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_in:  [B, T, inp_dim]  ورودی مستقیم (یا dummy اگر inp_dim=0)
            cross: [B, T, cross_dim]  ورودی از سطح قبل
            h0:    [B, D]  initial hidden state

        Returns:
            [B, T, D]  normalized hidden states
        """
        inp = cross if self.inp_dim == 0 else torch.cat([x_in, cross], dim=-1)
        A   = self.a_min + self.a_range * torch.sigmoid(self.net_A(inp))
        b   = (1.0 - A) * torch.tanh(self.net_B(inp))
        out = self.norm(parallel_scan(A, b, h0))
        return self.drop(out)