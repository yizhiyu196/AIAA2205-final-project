"""Modular visual-to-decoder feature projection and multi-stream fusion modules."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _interpolate_pos_embed_2d(pos_embed: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
    """Interpolate a (1, H0, W0, D) 2D positional embedding grid to target_hw."""
    _, h0, w0, d = pos_embed.shape
    th, tw = target_hw
    if (h0, w0) == (th, tw):
        return pos_embed.reshape(1, th * tw, d)
    grid = pos_embed.permute(0, 3, 1, 2)  # (1, D, H0, W0)
    resized = F.interpolate(grid, size=(th, tw), mode="bicubic", align_corners=False)
    return resized.permute(0, 2, 3, 1).reshape(1, th * tw, d)


class SingleStreamSpatialFusion(nn.Module):
    """Projects spatial patch tokens + global summary tokens of a single vision encoder."""

    def __init__(
        self,
        in_dim: int,
        d_model: int,
        base_grid_hw: Tuple[int, int] = (16, 16),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.spatial_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.global_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.pos_embed_2d = nn.Parameter(torch.randn(1, base_grid_hw[0], base_grid_hw[1], d_model) * 0.02)
        self.global_type_embed = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.spatial_type_embed = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def forward(self, feat_dict: Dict[str, torch.Tensor | Tuple[int, int]]) -> torch.Tensor:
        spatial = self.spatial_proj(feat_dict["spatial"])
        grid_hw = tuple(feat_dict["grid_hw"])
        pos = _interpolate_pos_embed_2d(self.pos_embed_2d, grid_hw)
        spatial = spatial + pos + self.spatial_type_embed

        glob = self.global_proj(feat_dict["global"]) + self.global_type_embed
        return torch.cat([glob, spatial], dim=1)


class ConcatDualStreamFusion(nn.Module):
    """Ablation baseline: independently projects and concatenates two vision streams."""

    def __init__(
        self,
        in_dim_1: int,
        in_dim_2: int,
        d_model: int,
        grid_hw_1: Tuple[int, int] = (20, 20),
        grid_hw_2: Tuple[int, int] = (9, 9),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.stream1 = SingleStreamSpatialFusion(in_dim_1, d_model, base_grid_hw=grid_hw_1, dropout=dropout)
        self.stream2 = SingleStreamSpatialFusion(in_dim_2, d_model, base_grid_hw=grid_hw_2, dropout=dropout)
        self.stream_emb_1 = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.stream_emb_2 = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def forward(self, feats: Dict[str, Dict[str, torch.Tensor | Tuple[int, int]]]) -> torch.Tensor:
        t1 = self.stream1(feats["stream1"]) + self.stream_emb_1
        t2 = self.stream2(feats["stream2"]) + self.stream_emb_2
        return torch.cat([t1, t2], dim=1)


class SpatiallyAlignedGatedDualFusion(nn.Module):
    """Aligns hierarchical Stream 2 grid onto dense Stream 1 grid with gated residual fusion."""

    def __init__(
        self,
        in_dim_1: int,
        in_dim_2: int,
        d_model: int,
        base_grid_hw: Tuple[int, int] = (20, 20),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.proj_s1 = nn.Sequential(
            nn.LayerNorm(in_dim_1),
            nn.Linear(in_dim_1, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.proj_s2 = nn.Sequential(
            nn.LayerNorm(in_dim_2),
            nn.Linear(in_dim_2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.gate_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid(),
        )
        self.fuse_mlp = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.spatial_norm = nn.LayerNorm(d_model)

        self.glob_s1 = nn.Sequential(
            nn.LayerNorm(in_dim_1),
            nn.Linear(in_dim_1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.glob_s2 = nn.Sequential(
            nn.LayerNorm(in_dim_2),
            nn.Linear(in_dim_2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.fused_glob_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.global_norm = nn.LayerNorm(d_model)

        self.pos_embed_2d = nn.Parameter(torch.randn(1, base_grid_hw[0], base_grid_hw[1], d_model) * 0.02)
        self.global_type_embed = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.spatial_type_embed = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def forward(self, feats: Dict[str, Dict[str, torch.Tensor | Tuple[int, int]]]) -> torch.Tensor:
        f1 = feats["stream1"]
        f2 = feats["stream2"]

        h1, w1 = tuple(f1["grid_hw"])
        h2, w2 = tuple(f2["grid_hw"])
        bsz = f1["spatial"].shape[0]

        p1 = self.proj_s1(f1["spatial"])  # (B, H1*W1, D)
        p2_raw = self.proj_s2(f2["spatial"])  # (B, H2*W2, D)
        if (h2, w2) != (h1, w1):
            p2_map = p2_raw.transpose(1, 2).reshape(bsz, self.d_model, h2, w2)
            p2_aligned = F.interpolate(p2_map, size=(h1, w1), mode="bilinear", align_corners=False)
            p2 = p2_aligned.flatten(2).transpose(1, 2)
        else:
            p2 = p2_raw

        cat_spatial = torch.cat([p1, p2], dim=-1)
        gate = self.gate_proj(cat_spatial)
        blended = gate * p1 + (1.0 - gate) * p2
        fused_spatial = self.spatial_norm(blended + self.fuse_mlp(cat_spatial))
        pos = _interpolate_pos_embed_2d(self.pos_embed_2d, (h1, w1))
        fused_spatial = fused_spatial + pos + self.spatial_type_embed

        g1 = self.glob_s1(f1["global"])  # (B, N1, D)
        g2 = self.glob_s2(f2["global"])  # (B, N2, D)
        g_summary = self.fused_glob_proj(
            torch.cat([g1.mean(dim=1, keepdim=True), g2.mean(dim=1, keepdim=True)], dim=-1)
        )
        glob_tokens = self.global_norm(torch.cat([g1, g2, g_summary], dim=1)) + self.global_type_embed
        return torch.cat([glob_tokens, fused_spatial], dim=1)


def build_fusion(
    fusion_type: str,
    d_model: int,
    encoder_meta: dict,
    dropout: float = 0.1,
) -> nn.Module:
    if fusion_type == "single":
        return SingleStreamSpatialFusion(
            in_dim=encoder_meta["out_dim"],
            d_model=d_model,
            base_grid_hw=tuple(encoder_meta["grid_hw"]),
            dropout=dropout,
        )
    if fusion_type == "concat_dual":
        return ConcatDualStreamFusion(
            in_dim_1=encoder_meta["stream1"]["out_dim"],
            in_dim_2=encoder_meta["stream2"]["out_dim"],
            d_model=d_model,
            grid_hw_1=tuple(encoder_meta["stream1"]["grid_hw"]),
            grid_hw_2=tuple(encoder_meta["stream2"]["grid_hw"]),
            dropout=dropout,
        )
    if fusion_type == "gated_dual":
        return SpatiallyAlignedGatedDualFusion(
            in_dim_1=encoder_meta["stream1"]["out_dim"],
            in_dim_2=encoder_meta["stream2"]["out_dim"],
            d_model=d_model,
            base_grid_hw=tuple(encoder_meta["stream1"]["grid_hw"]),
            dropout=dropout,
        )
    raise ValueError(f"Unknown fusion_type: {fusion_type}")
