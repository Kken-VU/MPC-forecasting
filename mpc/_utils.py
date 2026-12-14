from __future__ import annotations
import math
import torch
from torch import nn
import torch.nn.functional as F
import einops
from typing import Literal
from jaxtyping import Float, Bool, Int

def zero_init(layer):
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class ResidualWrapper(nn.Module):
    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.module(x) + x


class RMSNorm(nn.Module):

    def __init__(self, shape, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.shape = (shape,) if isinstance(shape, int) else shape
        self.scale = nn.Parameter(torch.ones(self.shape))

    def extra_repr(self):
        return f"shape={tuple(self.scale.shape)}, eps={self.eps}"

    def forward(self, x):
        dtype = torch.promote_types(x.dtype, torch.float32)
        mean_sq = torch.mean(x.to(dtype) ** 2, dim=-1, keepdim=True)
        scale = self.scale.to(dtype) * torch.rsqrt(mean_sq + self.eps)
        return x * scale.to(x.dtype)


def mask_pad(
    mask: Bool[torch.Tensor, "..."],
    raw: Float[torch.Tensor, "..."],
    replace: Float[torch.Tensor, "..."],
    rearrange_mask: str,
    rearrange_raw: str,
    rearrange_replace: str,
) -> Float[torch.Tensor, "..."]:
    return torch.where(
        einops.rearrange(mask, rearrange_mask),
        einops.rearrange(replace, rearrange_replace),
        einops.rearrange(raw, rearrange_raw),
    )
