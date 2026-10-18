"""Model 2: a light-set encoder and FiLM-conditioned convolutional decoder.

The shared, masked light sum is mathematically permutation invariant. Four
feature-map replication stages plus 3x3 residual convolutions replace attention
and independent output patches. No dataset resizing is performed by this model.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def upsample_features(features):
    """Replicate each spatial feature 2x2; autograd reduces the replicated cells.

    This is internal feature-map upsampling, not the native-image low-pass cache
    preprocessing. The latter remains the verified area-average implementation.
    """
    return features.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)


class SetConditionEncoder(nn.Module):
    def __init__(self, condition_dim):
        super().__init__()
        self.global_mlp = nn.Sequential(nn.Linear(10, condition_dim), nn.SiLU(),
                                        nn.Linear(condition_dim, condition_dim), nn.SiLU())
        self.light_mlp = nn.Sequential(nn.Linear(13, condition_dim), nn.SiLU(),
                                       nn.Linear(condition_dim, condition_dim), nn.SiLU())
        self.fuse = nn.Sequential(nn.Linear(2 * condition_dim + 1, 2 * condition_dim), nn.SiLU(),
                                  nn.Linear(2 * condition_dim, condition_dim), nn.SiLU())

    def pool_lights(self, lights):
        active = lights[:, :, :1]
        pooled = (self.light_mlp(lights) * active).sum(dim=1)
        count = active.sum(dim=1)
        return pooled, count

    def forward(self, scene):
        lights = scene[:, 10:].reshape(scene.shape[0], 4, 13)
        pooled, count = self.pool_lights(lights)
        return self.fuse(torch.cat((self.global_mlp(scene[:, :10]), pooled, count / 4), dim=1))


class FiLMNorm(nn.Module):
    """Per-sample group statistics; context supplies channel scale and offset."""

    def __init__(self, channels, condition_dim):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels, eps=1e-5, affine=False)
        self.affine = nn.Linear(condition_dim, 2 * channels)

    def forward(self, features, condition):
        scale, offset = self.affine(condition).chunk(2, dim=1)
        return self.norm(features) * (1 + scale[:, :, None, None]) + offset[:, :, None, None]


class ConditionalResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, condition_dim):
        super().__init__()
        self.norm1 = FiLMNorm(in_channels, condition_dim)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = FiLMNorm(out_channels, condition_dim)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (nn.Identity() if in_channels == out_channels
                     else nn.Conv2d(in_channels, out_channels, 1))

    def forward(self, features, condition):
        residual = self.conv1(F.silu(self.norm1(features, condition)))
        residual = self.conv2(F.silu(self.norm2(residual, condition)))
        return (self.skip(features) + residual) / math.sqrt(2)


class FiLMConvRenderer(nn.Module):
    def __init__(self, *, condition_dim=256, channels=(512, 256, 128, 64, 32), image_size=128):
        super().__init__()
        if (isinstance(condition_dim, bool) or not isinstance(condition_dim, int) or condition_dim <= 0
                or isinstance(image_size, bool) or not isinstance(image_size, int) or image_size not in (64, 128)):
            raise ValueError("Positive integer condition_dim and image_size 64 or 128 required")
        if (not isinstance(channels, (tuple, list)) or len(channels) != 5
                or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 or value % 8
                       for value in channels)):
            raise ValueError("Five positive channel counts divisible by eight are required")
        self.condition_dim, self.channels = condition_dim, tuple(channels)
        self.image_size, self.seed_size = image_size, image_size // 16
        self.condition = SetConditionEncoder(condition_dim)
        self.seed = nn.Linear(condition_dim, channels[0] * self.seed_size**2)
        previous = (channels[0],) + self.channels[:-1]
        self.blocks = nn.ModuleList(ConditionalResidualBlock(a, b, condition_dim)
                                    for a, b in zip(previous, self.channels))
        self.output_norm = nn.GroupNorm(8, channels[-1], eps=1e-5)
        self.rgb_head = nn.Conv2d(channels[-1], 3, 3, padding=1)

    def architecture(self):
        return {"name": "film_conv_v1", "input_dim": 62, "global_dim": 10, "light_dim": 13,
                "condition_dim": self.condition_dim, "shared_light_mlp": True,
                "light_pooling": "active-masked sum; normalized count appended",
                "light_order": "mathematically permutation invariant; float rounding may differ",
                "seed_size": self.seed_size, "channels": list(self.channels), "residual_blocks": 5,
                "upsampling": "four 2x spatial feature replications, each followed by residual convolutions",
                "convolution": "3x3; 1x1 skip projections when channels change",
                "normalization": "GroupNorm, 8 groups; FiLM channel scale/offset in every block",
                "activation": "SiLU", "image_size": self.image_size,
                "output": "3x3 convolution then sigmoid RGB in [0,1], BCHW",
                "attention": False, "independent_output_patches": False, "dropout": 0.0}

    def forward(self, scene):
        if scene.ndim != 2 or scene.shape[1] != 62 or scene.shape[0] == 0:
            raise ValueError("Expected a nonempty (B,62) scene matrix")
        if not scene.is_floating_point():
            raise TypeError("Scene inputs must be floating point")
        condition = self.condition(scene)
        features = self.seed(condition).reshape(scene.shape[0], self.channels[0], self.seed_size, self.seed_size)
        for index, block in enumerate(self.blocks):
            if index:
                features = upsample_features(features)
            features = block(features, condition)
        return self.rgb_head(F.silu(self.output_norm(features))).sigmoid()
