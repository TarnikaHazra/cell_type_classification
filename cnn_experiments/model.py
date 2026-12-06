"""Configurable CNN: depth N conv layers with k x k kernels."""
import torch
import torch.nn as nn


def conv_layer(c_in, c_out, kernel, pool):
    layers = [nn.Conv2d(c_in, c_out, kernel, padding=kernel // 2, bias=False),
              nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
    return layers + [nn.MaxPool2d(2)] if pool else layers


class CNN(nn.Module):
    """N x [k x k conv -> BN -> ReLU]; max-pool after layers 1-2 (28 -> 14 -> 7); global average
    pooling; head FC(256) -> BN -> ReLU -> Dropout -> FC(8). Channels: w, 2w, 4w, 4w, 4w."""

    def __init__(self, depth=3, kernel=3, width=32, dropout=0.5, num_classes=8):
        super().__init__()
        ch = [width * 2 ** min(i, 2) for i in range(depth)]
        self.stem = nn.Sequential(*conv_layer(1, ch[0], kernel, pool=True))
        self.features = nn.Sequential(*[m for i in range(1, depth)
                                        for m in conv_layer(ch[i - 1], ch[i], kernel, pool=i < 2)])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(ch[-1], 256),
                                  nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Dropout(dropout),
                                  nn.Linear(256, num_classes))

    def forward(self, x):
        # Layer 1 always runs in fp32: the half-precision backward pass of a 1-input-channel
        # 3x3 conv crashes on Apple MPS ("Internal kernel parameter selection error").
        with torch.autocast(x.device.type, enabled=False):
            x = self.stem(x.float())
        return self.head(self.features(x))


def build(cfg):
    return CNN(cfg["depth"], cfg["kernel"], cfg["width"], cfg["dropout"])
