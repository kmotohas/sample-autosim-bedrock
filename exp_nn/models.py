"""Four-frame, 18-channel predictors; widths refer to the initial feature map."""

import torch
from torch import nn
from torch.nn import functional as F

WIDTH = {"unet": 32, "convnext": 42, "fno": 64, "unet_multistep": 32}


class ModernBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.depthwise = nn.Conv2d(width, width, 7, padding=3, groups=width)
        self.mix = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(),
                                 nn.Linear(4 * width, width))
        self.scale = nn.Parameter(torch.full((width,), 1e-6))

    def forward(self, field):
        mixed = self.mix(self.depthwise(field).movedim(1, -1)) * self.scale
        return field + mixed.movedim(-1, 1)


def stage(inputs, width, modern, count=2):
    if modern:
        return nn.Sequential(nn.Conv2d(inputs, width, 1), *(ModernBlock(width) for _ in range(count)))
    layers = []
    for index in range(count):
        layers.extend([nn.Conv2d(inputs if index == 0 else width, width, 3, padding=1), nn.GELU()])
    return nn.Sequential(*layers)


class UNet(nn.Module):
    def __init__(self, width, modern):
        super().__init__()
        widths = [width * 2**index for index in range(4)]
        self.down = nn.ModuleList(stage(inputs, outputs, modern) for inputs, outputs in
                                  zip([18] + widths[:-1], widths))
        self.middle = stage(widths[-1], 2 * widths[-1], modern, 1)
        self.up = nn.ModuleList(nn.ConvTranspose2d(2 * size, size, 2, stride=2) for size in reversed(widths))
        self.merge = nn.ModuleList(stage(2 * size, size, modern) for size in reversed(widths))
        self.out = nn.Conv2d(width, 3, 1)

    def forward(self, field):
        height, width = field.shape[-2:]
        field = F.pad(field, (0, -width % 16, 0, -height % 16))
        skips = []
        for layer in self.down:
            field = layer(field)
            skips.append(field)
            field = F.avg_pool2d(field, 2)
        field = self.middle(field)
        for up, merge, skip in zip(self.up, self.merge, reversed(skips)):
            field = merge(torch.cat((up(field), skip), 1))
        return self.out(field)[..., :height, :width]


class Spectral(nn.Module):
    """Keep disjoint positive/negative y bands and nonnegative real-FFT x modes."""

    def __init__(self, width, modes=16):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(2, width, width, modes, modes, dtype=torch.cfloat) / width)
        self.pointwise = nn.Conv2d(width, width, 1)

    def forward(self, field):
        spectrum = torch.fft.rfft2(field)
        result = torch.zeros_like(spectrum)
        rows = min(self.weights.shape[-2], spectrum.shape[-2] // 2)
        cols = min(self.weights.shape[-1], spectrum.shape[-1])
        for index, band in enumerate((slice(0, rows), slice(-rows, None))):
            result[:, :, band, :cols] = torch.einsum('biyx,ioyx->boyx', spectrum[:, :, band, :cols],
                                                      self.weights[index, :, :, :rows, :cols])
        return self.pointwise(field) + torch.fft.irfft2(result, s=field.shape[-2:])


class FNO(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.lift = nn.Conv2d(18, width, 1)
        self.layers = nn.ModuleList(Spectral(width) for _ in range(4))
        self.out = nn.Sequential(nn.Conv2d(width, 2 * width, 1), nn.GELU(), nn.Conv2d(2 * width, 3, 1))

    def forward(self, field):
        field = F.pad(self.lift(field), (8, 8, 8, 8))
        for layer in self.layers:
            field = F.gelu(layer(field))
        return self.out(field[..., 8:-8, 8:-8])


def build(model, width):
    if model not in WIDTH or width < 1:
        raise ValueError('unknown model or invalid width')
    return FNO(width) if model == 'fno' else UNet(width, model == 'convnext')
