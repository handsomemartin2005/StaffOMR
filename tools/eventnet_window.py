"""Window attention on the 32x64 glyph grid, before Phase-FiLM."""
import torch
from torch import nn
from torch.nn import functional as F


class WindowBlock(nn.Module):
    """Non-overlapping 8x8 windows with optional half-window shift, no wrap."""

    def __init__(self, shift=0):
        super().__init__()
        self.shift = shift
        self.norm = nn.LayerNorm(40)
        self.qkv = nn.Linear(40, 120)
        self.proj = nn.Linear(40, 40)
        self.scale = nn.Parameter(torch.full((40,), 0.01))

    def forward(self, x):
        b, c, h, w = x.shape
        s = self.shift
        # Pad instead of cyclically rolling: symbols at opposite edges cannot mix.
        bottom, right = (-(h+s)) % 8, (-(w+s)) % 8
        pad = (s, right, s, bottom)
        rows, cols = (h+s+bottom)//8, (w+s+right)//8

        def windows(t):
            t = F.pad(t, pad).reshape(t.shape[0], t.shape[1], rows, 8, cols, 8)
            return t.permute(0, 2, 4, 3, 5, 1).reshape(t.shape[0], rows*cols, 64, -1)

        mask = None
        if any(pad):
            valid = x.new_ones(1, 1, h, w, dtype=torch.bool)
            mask = windows(valid).reshape(1, rows*cols, 1, 1, 64)
        qkv = self.qkv(self.norm(windows(x))).reshape(b, rows*cols, 64, 3, 4, 10)
        q, k, v = qkv.permute(3, 0, 1, 4, 2, 5).unbind(0)
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        z = self.proj(z.transpose(2, 3).reshape(b, rows*cols, 64, c)) * self.scale
        z = z.reshape(b, rows, cols, 8, 8, c).permute(0, 5, 1, 3, 2, 4)
        return x + z.reshape(b, c, rows*8, cols*8)[:, :, s:s+h, s:s+w]
