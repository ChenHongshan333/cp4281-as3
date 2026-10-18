"""Required query-token renderer; defaults follow assignment3.md section 2.3.

Unspecified choices: GELU MLPs, expansion 4, per-head learned Q/K RMSNorm,
separate cross-attention context LayerNorm, final LayerNorm and sigmoid RGB.
Smaller width/depth and image_size=64 are explicit debugging configurations.
"""

import torch
from torch import nn
from torch.nn import functional as F


def sine_cosine_grid(grid_size, width):
    """Row-major [1, grid_size**2, width], with x then y sine/cosine features."""
    if grid_size < 1 or width < 4 or width % 4:
        raise ValueError("Positive grid size and width divisible by four are required")
    quarter = width // 4
    frequency = 10000.0 ** (-torch.arange(quarter, dtype=torch.float32) / quarter)
    y, x = torch.meshgrid(torch.arange(grid_size, dtype=torch.float32),
                          torch.arange(grid_size, dtype=torch.float32), indexing="ij")
    x = x.reshape(-1, 1) * frequency
    y = y.reshape(-1, 1) * frequency
    return torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), dim=-1).unsqueeze(0)


def patches_to_image(patches, grid_size, patch_size=4):
    """Flattened tokens are (grid_y, grid_x); patch values are (y, x, RGB)."""
    if (patches.ndim != 3 or patches.shape[1:] != (grid_size**2, patch_size**2 * 3)):
        raise ValueError("Patch tensor shape does not match the output grid")
    batch = patches.shape[0]
    image = patches.reshape(batch, grid_size, grid_size, patch_size, patch_size, 3)
    return image.permute(0, 5, 1, 3, 2, 4).contiguous().reshape(
        batch, 3, grid_size * patch_size, grid_size * patch_size)


class HeadRMSNorm(nn.Module):
    """Normalize the last (head) dimension, accumulating low-precision inputs in fp32."""

    def __init__(self, head_dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(head_dim))
        self.eps = eps

    def forward(self, value):
        work = value if value.dtype == torch.float64 else value.float()
        normalized = work * torch.rsqrt(work.square().mean(dim=-1, keepdim=True) + self.eps)
        return normalized.to(value.dtype) * self.weight.to(value.dtype)


class ConditionTokenizer(nn.Module):
    """Seven tokens; one shared light MLP and seven learned slot embeddings."""

    def __init__(self, width):
        super().__init__()

        def mlp(input_dim):
            return nn.Sequential(nn.Linear(input_dim, width), nn.GELU(), nn.Linear(width, width))

        self.camera = mlp(8)
        self.ambient = mlp(1)
        self.roughness = mlp(1)
        self.light = mlp(13)
        self.slot_embedding = nn.Parameter(torch.empty(1, 7, width))
        nn.init.normal_(self.slot_embedding, std=0.02)

    def forward(self, scene):
        # The active flag remains an input feature, including in the all-zero empty slots.
        lights = scene[:, 10:].reshape(scene.shape[0], 4, 13)
        tokens = torch.cat((self.camera(scene[:, :8]).unsqueeze(1),
                            self.ambient(scene[:, 8:9]).unsqueeze(1),
                            self.roughness(scene[:, 9:10]).unsqueeze(1),
                            self.light(lights)), dim=1)
        return tokens + self.slot_embedding


class CrossAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads, self.head_dim = heads, width // heads
        self.query = nn.Linear(width, width)
        self.key_value = nn.Linear(width, 2 * width)
        self.output = nn.Linear(width, width)
        self.query_norm = HeadRMSNorm(self.head_dim)
        self.key_norm = HeadRMSNorm(self.head_dim)

    def forward(self, queries, condition):
        batch, length, width = queries.shape
        query = self.query(queries).reshape(batch, length, self.heads, self.head_dim).transpose(1, 2)
        kv = self.key_value(condition).reshape(batch, condition.shape[1], 2, self.heads, self.head_dim)
        key, value = kv.permute(2, 0, 3, 1, 4).unbind(0)
        result = F.scaled_dot_product_attention(self.query_norm(query), self.key_norm(key), value,
                                               dropout_p=0.0, is_causal=False)
        return self.output(result.transpose(1, 2).reshape(batch, length, width))


class SelfAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads, self.head_dim = heads, width // heads
        self.query_key_value = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        self.query_norm = HeadRMSNorm(self.head_dim)
        self.key_norm = HeadRMSNorm(self.head_dim)

    def forward(self, queries):
        batch, length, width = queries.shape
        qkv = self.query_key_value(queries).reshape(batch, length, 3, self.heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        result = F.scaled_dot_product_attention(self.query_norm(query), self.key_norm(key), value,
                                               dropout_p=0.0, is_causal=False)
        return self.output(result.transpose(1, 2).reshape(batch, length, width))


class QueryBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.cross_query_norm = nn.LayerNorm(width)
        self.cross_condition_norm = nn.LayerNorm(width)
        self.cross_attention = CrossAttention(width, heads)
        self.self_norm = nn.LayerNorm(width)
        self.self_attention = SelfAttention(width, heads)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, queries, condition):
        queries = queries + self.cross_attention(self.cross_query_norm(queries),
                                                 self.cross_condition_norm(condition))
        queries = queries + self.self_attention(self.self_norm(queries))
        return queries + self.mlp(self.mlp_norm(queries))


class QueryTokenRenderer(nn.Module):
    def __init__(self, *, width=384, depth=10, heads=6, image_size=128):
        super().__init__()
        values = (width, depth, heads, image_size)
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in values):
            raise ValueError("Model dimensions must be positive integers")
        if width % 4 or width % heads or image_size not in (64, 128):
            raise ValueError("Require width divisible by four and heads, image_size 64 or 128")
        self.width, self.depth, self.heads = width, depth, heads
        self.image_size, self.patch_size = image_size, 4
        self.grid_size = image_size // self.patch_size
        self.condition = ConditionTokenizer(width)
        self.queries = nn.Parameter(torch.empty(1, self.grid_size**2, width))
        nn.init.normal_(self.queries, std=0.02)
        self.register_buffer("position", sine_cosine_grid(self.grid_size, width), persistent=True)
        self.blocks = nn.ModuleList(QueryBlock(width, heads) for _ in range(depth))
        self.final_norm = nn.LayerNorm(width)
        self.patch_head = nn.Linear(width, self.patch_size**2 * 3)

    def architecture(self):
        return {"name": "query_token_v1", "input_dim": 62, "condition_tokens": 7,
                "camera_dim": 8, "light_dim": 13, "shared_light_mlp": True,
                "light_order": "preserved; learned slot embeddings",
                "width": self.width, "depth": self.depth, "heads": self.heads,
                "image_size": self.image_size, "patch_size": self.patch_size,
                "query_tokens": self.grid_size**2, "position": "fixed 2-D sine-cosine, row-major",
                "block_order": ["cross-attention", "self-attention", "MLP"],
                "normalization": "pre-LayerNorm; per-head learned Q/K RMSNorm, eps=1e-6",
                "mlp_expansion": 4, "activation": "GELU", "output": "sigmoid RGB in [0,1], BCHW",
                "dropout": 0.0}

    def forward(self, scene):
        if scene.ndim != 2 or scene.shape[1] != 62 or scene.shape[0] == 0:
            raise ValueError("Expected a nonempty (B,62) scene matrix")
        if not scene.is_floating_point():
            raise TypeError("Scene inputs must be floating point")
        condition = self.condition(scene)
        queries = (self.queries + self.position).expand(scene.shape[0], -1, -1)
        for block in self.blocks:
            queries = block(queries, condition)
        patches = self.patch_head(self.final_norm(queries)).sigmoid()
        return patches_to_image(patches, self.grid_size, self.patch_size)
