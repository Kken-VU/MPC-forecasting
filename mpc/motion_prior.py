from __future__ import annotations
import math
import torch
from torch import nn
import torch.nn.functional as F
import einops
from typing import Literal
from jaxtyping import Float, Bool, Int

class DenseTaylorConfidenceHead(nn.Module):


    def __init__(
        self,
        aux_feat_dim: int,
        flow_dim: int = 2,
        hidden_dim: int = 256,
        depth: int = 2,
        init_conf: float = 0.25,
        splat_sigma: float = 0.06,
        estimator_input: Literal["visual_sparse_motion", "visual", "sparse_motion"] = "visual_sparse_motion",
        prior_source: Literal["learned", "raw_motion"] = "learned",
    ) -> None:
        super().__init__()
        if flow_dim != 2:
            raise ValueError(f"DenseTaylorConfidenceHead currently expects 2-D flow, got {flow_dim}.")
        if aux_feat_dim <= 0:
            raise ValueError(f"aux_feat_dim must be positive, got {aux_feat_dim}.")
        valid_estimator_inputs = {"visual_sparse_motion", "visual", "sparse_motion"}
        if estimator_input not in valid_estimator_inputs:
            raise ValueError(
                f"Invalid estimator_input={estimator_input!r}; "
                f"expected one of {sorted(valid_estimator_inputs)}."
            )
        valid_prior_sources = {"learned", "raw_motion"}
        if prior_source not in valid_prior_sources:
            raise ValueError(
                f"Invalid prior_source={prior_source!r}; "
                f"expected one of {sorted(valid_prior_sources)}."
            )
        self.estimator_input = estimator_input
        self.prior_source = prior_source

        self.feat_proj = nn.Sequential(
            nn.Conv2d(aux_feat_dim, hidden_dim, kernel_size=1),
            nn.GELU(approximate="tanh"),
        )
        self.splat_sigma = float(splat_sigma)

        self.cond_proj = nn.Sequential(
            nn.Conv2d(6, hidden_dim, kernel_size=1),
            nn.GELU(approximate="tanh"),
        )

        layers = []
        for _ in range(max(0, depth)):
            layers.extend(
                [
                    nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                    nn.GELU(approximate="tanh"),
                ]
            )
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Conv2d(hidden_dim, 1, kernel_size=1)

        init_conf = min(max(float(init_conf), 1e-4), 1.0 - 1e-4)
        nn.init.normal_(self.out.weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.out.bias, math.log(init_conf / (1.0 - init_conf)))

    @staticmethod
    def _condition_maps(
        pos: Float[torch.Tensor, "b t n 2"],
        flow: Float[torch.Tensor, "b t n 2"],
        height: int,
        width: int,
        splat_sigma: float,
    ) -> Float[torch.Tensor, "b t 6 h w"]:
        b, t, n, _ = pos.shape
        ys = torch.linspace(0.0, 1.0, height, device=pos.device, dtype=pos.dtype)
        xs = torch.linspace(0.0, 1.0, width, device=pos.device, dtype=pos.dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack([xx, yy], dim=0).view(1, 1, 1, 2, height, width)

        pos_ = pos.clamp(0.0, 1.0).view(b, t, n, 2, 1, 1)
        flow_ = flow.view(b, t, n, 2, 1, 1)
        rel = grid - pos_
        dist2 = rel.square().sum(dim=3, keepdim=True)
        sigma = max(float(splat_sigma), 1e-4)
        point_weight = torch.exp(-0.5 * dist2 / (sigma * sigma))
        flow_norm = flow_.norm(p=2, dim=3, keepdim=True)
        motion_weight = (flow_norm / 0.02).clamp(0.0, 1.0)
        point_weight = point_weight * motion_weight
        weight_sum = point_weight.sum(dim=2).clamp_min(1e-6)
        occupancy = weight_sum.clamp(0.0, 1.0)
        flow_map = (point_weight * flow_).sum(dim=2) / weight_sum
        flow_norm_map = (point_weight * flow_norm).sum(dim=2) / weight_sum
        grid_maps = grid.squeeze(2).expand(b, t, -1, -1, -1)
        return torch.cat(
            [
                grid_maps,
                occupancy,
                flow_map,
                flow_norm_map,
            ],
            dim=2,
        )

    @staticmethod
    def _sample_dense(
        dense: Float[torch.Tensor, "b t 1 h w"],
        pos: Float[torch.Tensor, "b t n 2"],
    ) -> Float[torch.Tensor, "b t n 1"]:
        b, t, _, h, w = dense.shape
        n = pos.shape[2]
        grid = pos.clamp(0.0, 1.0).view(b * t, n, 1, 2).mul(2.0).sub(1.0)
        sampled = F.grid_sample(
            dense.reshape(b * t, 1, h, w),
            grid,
            align_corners=True,
            mode="bilinear",
            padding_mode="border",
        )
        return sampled.permute(0, 2, 3, 1).reshape(b, t, n, 1)

    def forward(
        self,
        d_img: dict[str, torch.Tensor],
        pos: Float[torch.Tensor, "b t n 2"] | Float[torch.Tensor, "b l 2"],
        pos_orig: Float[torch.Tensor, "b t n 2"] | Float[torch.Tensor, "b l 2"],
        flow: Float[torch.Tensor, "b t n 2"] | Float[torch.Tensor, "b l 2"],
        t: Float[torch.Tensor, "b t n"] | Float[torch.Tensor, "b l"] | None = None,
        sample_pos: Float[torch.Tensor, "b t n 2"] | Float[torch.Tensor, "b l 2"] | None = None,
    ) -> tuple[
        Float[torch.Tensor, "b t n 1"] | Float[torch.Tensor, "b l 1"],
        Float[torch.Tensor, "b t n 1"] | Float[torch.Tensor, "b l 1"],
        Float[torch.Tensor, "b t 1 h w"],
        Float[torch.Tensor, "b t 1 h w"],
    ]:
        del pos_orig, t
        flatten_points = pos.ndim == 3
        if flatten_points:
            pos = pos[:, :, None]
            flow = flow[:, :, None]
            if sample_pos is not None:
                sample_pos = sample_pos[:, :, None]
        if sample_pos is None:
            sample_pos = pos
        feat = d_img["feat"]
        b, d, h, w = feat.shape
        t_steps = pos.shape[1]
        feat = self.feat_proj(feat)
        cond = self._condition_maps(pos, flow, h, w, self.splat_sigma).to(dtype=feat.dtype)
        raw_dense = (cond[:, :, 5:6] / 0.02).clamp(0.0, 1.0)
        if self.prior_source == "raw_motion":
            conf_dense = raw_dense
            logits_dense = torch.logit(conf_dense.clamp(1e-4, 1.0 - 1e-4))
            logits_point = self._sample_dense(logits_dense, sample_pos)
            conf_point = self._sample_dense(conf_dense, sample_pos)
            if flatten_points:
                logits_point = logits_point[:, :, 0]
                conf_point = conf_point[:, :, 0]
            return conf_point, logits_point, conf_dense, logits_dense

        cond = self.cond_proj(cond.reshape(b * t_steps, cond.shape[2], h, w))
        feat = feat[:, None].expand(-1, t_steps, -1, -1, -1).reshape(b * t_steps, feat.shape[1], h, w)
        if self.estimator_input == "visual":
            x = feat
        elif self.estimator_input == "sparse_motion":
            x = cond
        else:
            x = feat + cond
        logits_dense = self.out(self.mlp(x)).view(b, t_steps, 1, h, w)
        conf_dense = torch.sigmoid(logits_dense)
        logits_point = self._sample_dense(logits_dense, sample_pos)
        conf_point = torch.sigmoid(logits_point)
        if flatten_points:
            logits_point = logits_point[:, :, 0]
            conf_point = conf_point[:, :, 0]
        return conf_point, logits_point, conf_dense, logits_dense
