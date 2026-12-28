"""Modern lightweight EventNet visual stem for matched OMR ablations.

The module keeps EventNet's public feature shape (B, 40, 32, 64). It only
changes the visual stem. MAHS, SEI, pitch grammar, losses and decoding remain
owned by staff_query_model.EventNet.
"""

import torch
from torch import nn
from torch.nn import functional as F


class LayerNorm2d(nn.Module):
    """LayerNorm over channels while preserving NCHW tensors."""

    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvNeXtBlock(nn.Module):
    """Small ConvNeXt-style residual block without stochastic depth."""

    def __init__(self, channels, expansion=3, layer_scale=1e-6):
        super().__init__()
        hidden = channels * expansion
        self.depthwise = nn.Conv2d(
            channels, channels, kernel_size=7, padding=3, groups=channels, bias=True
        )
        self.norm = LayerNorm2d(channels)
        self.expand = nn.Conv2d(channels, hidden, kernel_size=1)
        self.project = nn.Conv2d(hidden, channels, kernel_size=1)
        self.gamma = nn.Parameter(layer_scale * torch.ones(channels))

    def forward(self, x):
        y = self.depthwise(x)
        y = self.norm(y)
        y = self.project(F.gelu(self.expand(y)))
        y = self.gamma[None, :, None, None] * y
        return x + y


class ModernVisualStem(nn.Module):
    """ConvNeXt-lite stem with the same output contract as EventNet.visual."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2, bias=False),
            LayerNorm2d(16),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            ConvNeXtBlock(16),
            ConvNeXtBlock(16),
        )
        self.stage2_in = nn.Sequential(
            nn.Conv2d(16, 24, kernel_size=1, bias=False),
            LayerNorm2d(24),
        )
        self.stage2 = nn.Sequential(
            ConvNeXtBlock(24),
            ConvNeXtBlock(24),
        )
        self.downsample = nn.Sequential(
            nn.Conv2d(24, 40, kernel_size=3, stride=2, padding=1, bias=False),
            LayerNorm2d(40),
            nn.GELU(),
        )
        self.stage3 = nn.Sequential(
            ConvNeXtBlock(40),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2_in(x)
        x = self.stage2(x)
        x = self.downsample(x)
        return self.stage3(x)


def replace_visual_stem(model):
    """Replace only the EventNet visual stem and return the same model."""
    model.visual = ModernVisualStem()
    return model
