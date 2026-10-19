"""Optional RGB residual refiner; the mandatory renderer stays frozen."""

import torch
from torch import nn
from torch.nn import functional as F


class ResidualRefiner(nn.Module):
    """Six overlapping convolutions, with known period-four output coordinates.

    Zero initialization of the final convolution makes the initial output exactly
    equal to the supplied float32 base prediction, including under autocast.
    There is no resampling, normalization, dropout or data augmentation.
    """

    def __init__(self, width=32, image_size=128):
        super().__init__()
        if not isinstance(width, int) or width < 1 or image_size < 8 or image_size % 4:
            raise ValueError("Positive width and an image size divisible by four required")
        self.width, self.image_size = width, image_size
        sine = torch.tensor([0., 1., 0., -1.]).repeat(image_size // 4)
        cosine = torch.tensor([1., 0., -1., 0.]).repeat(image_size // 4)
        phase = torch.stack((sine[None, :].expand(image_size, -1),
                             cosine[None, :].expand(image_size, -1),
                             sine[:, None].expand(-1, image_size),
                             cosine[:, None].expand(-1, image_size))).unsqueeze(0)
        self.register_buffer("phase", phase)
        self.convs = nn.ModuleList([nn.Conv2d(7, width, 3, padding=1)] +
                                   [nn.Conv2d(width, width, 3, padding=1) for _ in range(4)])
        self.head = nn.Conv2d(width, 3, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, base):
        if base.ndim != 4 or base.shape[1:] != (3, self.image_size, self.image_size):
            raise ValueError("Expected BCHW RGB at the configured resolution")
        if base.dtype != torch.float32:
            raise ValueError("Keep the cached base prediction in float32")
        features = torch.cat((base, self.phase.expand(base.shape[0], -1, -1, -1)), dim=1)
        for conv in self.convs:
            features = F.silu(conv(features))
        return (base + self.head(features).float()).clamp(0, 1)

    def architecture(self):
        return {"name": "residual_refiner_v1", "image_size": self.image_size,
                "input": "float32 RGB from frozen query-token EMA",
                "phase_channels": "sin(x*pi/2), cos(x*pi/2), sin(y*pi/2), cos(y*pi/2)",
                "width": self.width, "convolutions": 6, "kernel": 3,
                "receptive_field": 13, "padding": "zero, one pixel per convolution",
                "activation": "SiLU after first five convolutions",
                "output": "clamp(base + float32 residual, 0, 1)",
                "initialization": "zero final weight and bias; exact identity",
                "resampling": False, "dropout": 0.0}


def residual_gradient_loss(prediction, target):
    """Match first differences on ALL edges, equally across the two axes.

    This penalizes loss of genuine detail as well as introduced grid edges;
    it is not a total-variation penalty that rewards making an image constant.
    """
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("Matching BCHW pairs required")
    residual = prediction.float() - target.float()
    return 0.5 * ((residual[..., 1:] - residual[..., :-1]).abs().mean() +
                  (residual[..., 1:, :] - residual[..., :-1, :]).abs().mean())
