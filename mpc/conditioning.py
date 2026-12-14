from __future__ import annotations
import math
import torch
from torch import nn
import torch.nn.functional as F
import einops
from typing import Literal
from jaxtyping import Float, Bool, Int
from ._utils import zero_init, ResidualWrapper, RMSNorm, mask_pad

class FlowPokeEmbedder(nn.Module):

    def __init__(
        self,
        out_features: int,
        input_scale: float = 0.5,
        aux_feature_dim: int = 0,
        depth: int = 2,
        track_id_embedding: bool = True,
        ada_norm_size: int = -1,
        max_num_track_ids: int = 256,
        taylor_integration_mode: Literal["none", "scalar_gate", "vector_film", "concat"] = "scalar_gate",
        taylor_injection_location: Literal["pre_query", "post_query", "post_embedder"] = "pre_query",
        taylor_fusion_stream: Literal["motion", "image", "both"] = "motion",
    ):
        super().__init__()

        self.in_features = 2
        self.out_features = out_features
        self.input_scale = input_scale
        self.aux_feature_dim = aux_feature_dim
        self.track_id_embedding = track_id_embedding
        self.max_num_track_ids = max_num_track_ids
        valid_taylor_modes = {"none", "scalar_gate", "vector_film", "concat"}
        if taylor_integration_mode not in valid_taylor_modes:
            raise ValueError(
                f"Invalid taylor_integration_mode={taylor_integration_mode!r}; "
                f"expected one of {sorted(valid_taylor_modes)}."
            )
        self.taylor_integration_mode = taylor_integration_mode
        valid_taylor_locations = {"pre_query", "post_query", "post_embedder"}
        if taylor_injection_location not in valid_taylor_locations:
            raise ValueError(
                f"Invalid taylor_injection_location={taylor_injection_location!r}; "
                f"expected one of {sorted(valid_taylor_locations)}."
            )
        self.taylor_injection_location = taylor_injection_location
        valid_taylor_streams = {"motion", "image", "both"}
        if taylor_fusion_stream not in valid_taylor_streams:
            raise ValueError(
                f"Invalid taylor_fusion_stream={taylor_fusion_stream!r}; "
                f"expected one of {sorted(valid_taylor_streams)}."
            )
        self.taylor_fusion_stream = taylor_fusion_stream
        self.taylor_motion_stream = taylor_fusion_stream in {"motion", "both"}
        self.taylor_image_stream = taylor_fusion_stream in {"image", "both"}
        if self.taylor_image_stream and aux_feature_dim <= 0:
            raise ValueError("taylor_fusion_stream='image' or 'both' requires aux_feature_dim > 0.")
        self.register_buffer(
            "coeffs", einops.rearrange(2 * torch.pi * (torch.arange(self.out_features // 2)+1), "f -> 1 1 f")
        )

        flow_emb_width = self.out_features * 2
        self.future_past_dropout_token = nn.Parameter(torch.randn((self.out_features*2,)), requires_grad=True)
        self.query_token = nn.Parameter(torch.randn(self.out_features*2), requires_grad=True)
        nn.init.trunc_normal_(self.query_token)

        self.taylor_vector_film = None
        self.taylor_concat_proj = None
        self.taylor_image_vector_film = None
        self.taylor_image_concat_proj = None
        taylor_fusion_width = self.out_features if taylor_injection_location == "post_embedder" else flow_emb_width
        image_fusion_width = 2 * self.aux_feature_dim
        if taylor_integration_mode == "vector_film":
            if self.taylor_motion_stream:
                self.taylor_vector_film = self._make_taylor_vector_film(taylor_fusion_width)
            if self.taylor_image_stream:
                self.taylor_image_vector_film = self._make_taylor_vector_film(image_fusion_width)
        elif taylor_integration_mode == "concat":
            if self.taylor_motion_stream:
                self.taylor_concat_proj = self._make_taylor_concat_proj(taylor_fusion_width)
            if self.taylor_image_stream:
                self.taylor_image_concat_proj = self._make_taylor_concat_proj(image_fusion_width)

        input_width = (
            self.out_features * 2 + 2 * self.aux_feature_dim + self.out_features * int(self.track_id_embedding)
        )
        width = self.out_features
        self.mlp = nn.Sequential(
            nn.Linear(input_width, width, bias=False),
            *[
                ResidualWrapper(
                    nn.Sequential(
                        RMSNorm(width),
                        nn.Linear(width, width * 4, bias=False),
                        nn.GELU(approximate="tanh"),
                        zero_init(nn.Linear(width * 4, width, bias=False)),
                    )
                )
                for _ in range(depth)
            ],
        )

        self.camera_static_emb = nn.Identity() if ada_norm_size <= 0 else nn.Embedding(2, ada_norm_size)

    def _make_taylor_vector_film(self, width: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(1, self.out_features, bias=False),
            nn.SiLU(),
            zero_init(nn.Linear(self.out_features, width * 2, bias=False)),
        )

    def _make_taylor_concat_proj(self, width: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(width + 1, self.out_features, bias=False),
            nn.SiLU(),
            zero_init(nn.Linear(self.out_features, width, bias=False)),
        )

    def _fourier_emb_flow(self, flow: Float[torch.Tensor, "b l 2"]) -> Float[torch.Tensor, "b l f"]:
        B, L, D = flow.shape
        assert D == 2, "Flow input must have last dimension of size 2"

        flow = (torch.tanh(self.input_scale * flow) + 1.0) / 2.0
        delta_x, delta_y = flow.unbind(dim=-1)
        delta_x = einops.rearrange(delta_x, "b l -> b l 1")
        delta_y = einops.rearrange(delta_y, "b l -> b l 1")

        fourier_emb = torch.cat(
            [
            torch.sin(self.coeffs * delta_x),
            torch.cos(self.coeffs * delta_x),
            torch.sin(self.coeffs * delta_y),
            torch.cos(self.coeffs * delta_y),
            ],
            dim=-1
        ).to(self.future_past_dropout_token.dtype)
        return fourier_emb

    def embed_camera_static(self, camera_static: Bool[torch.Tensor, "b"]):
        camera_static = camera_static.to(torch.long)
        emb: Float[torch.Tensor, "b f"] = self.camera_static_emb(camera_static)
        return emb

    def get_id_embedding_table(self, device: torch.device, dtype: torch.dtype, n_tracks: int=None) -> Float[torch.Tensor, "num_ids f"]:
        with torch.no_grad():
            n_tracks = self.max_num_track_ids if n_tracks is None else n_tracks
            id_emb_table = torch.randn((n_tracks, self.out_features), device=device, dtype=dtype)
            id_emb_table = F.normalize(id_emb_table, dim=-1)
        return id_emb_table

    def _apply_taylor_integration(
        self,
        token: Float[torch.Tensor, "b l d"],
        taylor_conf: Float[torch.Tensor, "b l 1"] | Float[torch.Tensor, "b l"] | None,
        is_query: Bool[torch.Tensor, "b l"],
        vector_film: nn.Module | None = None,
        concat_proj: nn.Module | None = None,
        **kwargs,
    ) -> Float[torch.Tensor, "b l d"]:
        if taylor_conf is None or self.taylor_integration_mode == "none":
            return token

        c = taylor_conf.to(device=token.device, dtype=token.dtype)
        if c.ndim == 2:
            c = c[..., None]
        if c.shape != (*token.shape[:2], 1):
            raise ValueError(
                f"taylor_conf must have shape [B,L,1], got {tuple(c.shape)} "
                f"for token shape {tuple(token.shape)}"
            )
        c = c.clamp(0.0, 1.0)
        if kwargs.get("taylor_prior_query_strategy", "constant") == "constant":
            c = torch.where(is_query[..., None], torch.ones_like(c), c)
        drop_prob = float(kwargs.get("taylor_conf_dropout", 0.0))
        if self.training and drop_prob > 0.0:
            keep = torch.rand((c.shape[0], 1, 1), device=c.device) >= drop_prob
            c = torch.where(keep, c, torch.ones_like(c))

        if self.taylor_integration_mode == "scalar_gate":
            eps = float(kwargs.get("taylor_gate_eps", 0.1))
            gate = eps + (1.0 - eps) * c
            return token * gate
        if self.taylor_integration_mode == "vector_film":
            vector_film = self.taylor_vector_film if vector_film is None else vector_film
            if vector_film is None:
                raise RuntimeError("Taylor vector_film module is not initialized for this fusion stream.")
            scale, shift = vector_film(c).chunk(2, dim=-1)
            return token * (1.0 + scale) + shift
        if self.taylor_integration_mode == "concat":
            concat_proj = self.taylor_concat_proj if concat_proj is None else concat_proj
            if concat_proj is None:
                raise RuntimeError("Taylor concat module is not initialized for this fusion stream.")
            return token + concat_proj(torch.cat([token, c], dim=-1))
        raise RuntimeError(f"Unhandled taylor_integration_mode={self.taylor_integration_mode!r}.")


    def forward(
        self,
        x: Float[torch.Tensor, "b l 2"],
        pos: Float[torch.Tensor, "b l 2"],
        pos_orig: Float[torch.Tensor, "b l 2"],
        is_query: Bool[torch.Tensor, "b l"],
        aux_feats: Float[torch.Tensor, "b d_aux h w"],
        track_id: Int[torch.Tensor, "b l"],
        id_emb_table: Float[torch.Tensor, "num_ids f"] | None = None,
        **kwargs,
    ):

        flow_embedding: Float[torch.Tensor, "b l f"] = self._fourier_emb_flow(x)
        taylor_conf = kwargs.get("taylor_conf", None)
        taylor_kwargs = dict(kwargs)
        taylor_kwargs.pop("taylor_conf", None)
        if self.taylor_motion_stream and self.taylor_injection_location == "pre_query":
            flow_embedding = self._apply_taylor_integration(flow_embedding, taylor_conf, is_query, **taylor_kwargs)

        flow_embedding = mask_pad(
            is_query,
            flow_embedding,
            self.query_token,
            "B L -> B L 1",
            "... -> ...",
            "C -> 1 1 C"
        )
        if self.taylor_motion_stream and self.taylor_injection_location == "post_query":
            flow_embedding = self._apply_taylor_integration(flow_embedding, taylor_conf, is_query, **taylor_kwargs)

        if self.aux_feature_dim > 0:

            aux_feats_ = F.grid_sample(
                aux_feats,
                torch.cat([pos, pos_orig], dim=1)[:, :, None, :].mul(2.0).sub(1.0),
                align_corners=True,
                mode="bilinear",
                padding_mode="border",
            )
            aux_feats_ = einops.rearrange(aux_feats_, "b d_aux (c l) 1 -> b l (c d_aux)", c=2)
            if self.taylor_image_stream:
                aux_feats_ = self._apply_taylor_integration(
                    aux_feats_,
                    taylor_conf,
                    is_query,
                    vector_film=self.taylor_image_vector_film,
                    concat_proj=self.taylor_image_concat_proj,
                    **taylor_kwargs,
                )
            flow_embedding = torch.cat([flow_embedding, aux_feats_], dim=-1)
        if self.track_id_embedding:
            if id_emb_table is None:
                id_emb_table = self.get_id_embedding_table(device=x.device, dtype=x.dtype)
            track_id_emb = id_emb_table[track_id]
            flow_embedding = torch.cat([flow_embedding, track_id_emb], dim=-1)
        result: Float[torch.Tensor, "b l out_features"] = self.mlp(flow_embedding)
        if self.taylor_motion_stream and self.taylor_injection_location == "post_embedder":
            result = self._apply_taylor_integration(result, taylor_conf, is_query, **taylor_kwargs)
        return result, pos
