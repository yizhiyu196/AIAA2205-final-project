"""Pure-vision image encoders (zero text/VLM pretraining) with offline reconstruction support."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel

HF_BACKBONE_IDS = {
    "dinov2_small_reg": "facebook/dinov2-with-registers-small",
    "dinov2_base_reg": "facebook/dinov2-with-registers-base",
}
HF_SMALL_REGISTER_REVISION = "0d9846e56b43a21fa46d7f3f5070f0506a5795a9"

DEFAULT_IMAGE_SIZES = {
    "resnet50": 224,
    "convnext_tiny": 224,
    "swin_v2_t": 256,
    "dinov2_small_reg": 224,
    "dinov2_base_reg": 224,
}


class VisionBackboneWrapper(nn.Module):
    """Wraps a pure-vision backbone to emit spatial patch tokens and global summary tokens."""

    def __init__(
        self,
        backbone_name: str,
        image_size: Optional[int] = None,
        pretrained: bool = True,
        hf_config_dict: Optional[dict] = None,
    ) -> None:
        super().__init__()
        if backbone_name not in DEFAULT_IMAGE_SIZES:
            raise ValueError(f"Unsupported backbone_name: {backbone_name}")

        self.backbone_name = backbone_name
        self.image_size = int(image_size or DEFAULT_IMAGE_SIZES[backbone_name])
        self.hf_config_dict = hf_config_dict

        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )

        if backbone_name == "resnet50":
            weights = tv_models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            m = tv_models.resnet50(weights=weights)
            m.fc = nn.Identity()
            self.backbone = m
            self.out_dim = 2048
            self.patch_stride = 32
        elif backbone_name == "convnext_tiny":
            weights = tv_models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            m = tv_models.convnext_tiny(weights=weights)
            self.norm = m.classifier[0]  # LayerNorm2d(768)
            m.classifier = nn.Identity()
            self.backbone = m
            self.out_dim = 768
            self.patch_stride = 32
        elif backbone_name == "swin_v2_t":
            weights = tv_models.Swin_V2_T_Weights.IMAGENET1K_V1 if pretrained else None
            m = tv_models.swin_v2_t(weights=weights)
            m.head = nn.Identity()
            self.backbone = m
            self.out_dim = 768
            self.patch_stride = 32
        elif backbone_name in HF_BACKBONE_IDS:
            if pretrained:
                revision = HF_SMALL_REGISTER_REVISION if backbone_name == "dinov2_small_reg" else None
                m = Dinov2WithRegistersModel.from_pretrained(HF_BACKBONE_IDS[backbone_name], revision=revision)
                self.hf_config_dict = m.config.to_dict()
            else:
                if hf_config_dict is None:
                    raise ValueError(f"hf_config_dict required to build {backbone_name} offline.")
                cfg = Dinov2WithRegistersConfig.from_dict(hf_config_dict)
                m = Dinov2WithRegistersModel(cfg)
            self.backbone = m
            self.out_dim = int(m.config.hidden_size)
            self.patch_stride = int(m.config.patch_size)
            self.num_registers = int(getattr(m.config, "num_register_tokens", 0))

        self.grid_hw: Tuple[int, int] = (
            self.image_size // self.patch_stride,
            self.image_size // self.patch_stride,
        )

    def _preprocess(self, images: torch.Tensor) -> torch.Tensor:
        if images.shape[-2:] != (self.image_size, self.image_size):
            images = F.interpolate(
                images,
                size=(self.image_size, self.image_size),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            ).clamp_(0.0, 1.0)
        return (images - self.mean) / self.std

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor | Tuple[int, int]]:
        x = self._preprocess(images)
        if self.backbone_name == "resnet50":
            f = self.backbone.conv1(x)
            f = self.backbone.bn1(f)
            f = self.backbone.relu(f)
            f = self.backbone.maxpool(f)
            f = self.backbone.layer1(f)
            f = self.backbone.layer2(f)
            f = self.backbone.layer3(f)
            f = self.backbone.layer4(f)  # (B, 2048, Hg, Wg)
            hg, wg = f.shape[2], f.shape[3]
            spatial = f.flatten(2).transpose(1, 2)
            glob = f.mean(dim=(2, 3)).unsqueeze(1)
            return {"spatial": spatial, "global": glob, "grid_hw": (hg, wg)}

        if self.backbone_name == "convnext_tiny":
            f = self.backbone.features(x)  # (B, 768, Hg, Wg)
            hg, wg = f.shape[2], f.shape[3]
            spatial = f.flatten(2).transpose(1, 2)
            glob = self.norm(f.mean(dim=(2, 3), keepdim=True)).flatten(1).unsqueeze(1)
            return {"spatial": spatial, "global": glob, "grid_hw": (hg, wg)}

        if self.backbone_name == "swin_v2_t":
            f = self.backbone.features(x)  # (B, Hg, Wg, 768)
            f = self.backbone.norm(f)
            bsz, hg, wg, c = f.shape
            spatial = f.reshape(bsz, hg * wg, c)
            glob = spatial.mean(dim=1, keepdim=True)
            return {"spatial": spatial, "global": glob, "grid_hw": (hg, wg)}

        # DINOv2 with registers
        out = self.backbone(pixel_values=x).last_hidden_state
        n_prefix = 1 + self.num_registers
        glob = out[:, :n_prefix, :]
        spatial = out[:, n_prefix:, :]
        hg = x.shape[-2] // self.patch_stride
        wg = x.shape[-1] // self.patch_stride
        return {"spatial": spatial, "global": glob, "grid_hw": (hg, wg)}

    def freeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad_(False)

    def unfreeze_top_blocks(self, n_blocks: int = 2) -> None:
        self.freeze_all()
        if n_blocks <= 0:
            return
        if self.backbone_name == "resnet50":
            stages = [self.backbone.layer1, self.backbone.layer2, self.backbone.layer3, self.backbone.layer4]
            for st in stages[-n_blocks:]:
                for p in st.parameters():
                    p.requires_grad_(True)
        elif self.backbone_name == "convnext_tiny":
            # features indices: 0-1 (stage1), 2-3 (stage2), 4-5 (stage3), 6-7 (stage4)
            start_idx = max(0, 8 - 2 * n_blocks)
            for idx in range(start_idx, 8):
                for p in self.backbone.features[idx].parameters():
                    p.requires_grad_(True)
            for p in self.norm.parameters():
                p.requires_grad_(True)
        elif self.backbone_name == "swin_v2_t":
            start_idx = max(0, 8 - 2 * n_blocks)
            for idx in range(start_idx, 8):
                for p in self.backbone.features[idx].parameters():
                    p.requires_grad_(True)
            for p in self.backbone.norm.parameters():
                p.requires_grad_(True)
        else:
            layers = self.backbone.encoder.layer
            for layer in layers[-n_blocks:]:
                for p in layer.parameters():
                    p.requires_grad_(True)
            for p in self.backbone.layernorm.parameters():
                p.requires_grad_(True)

    def meta(self) -> dict:
        return {
            "backbone_name": self.backbone_name,
            "image_size": self.image_size,
            "out_dim": self.out_dim,
            "grid_hw": self.grid_hw,
            "hf_config_dict": self.hf_config_dict,
        }


class DualVisionEncoder(nn.Module):
    """Combines two complementary pure-vision backbones (e.g. DINOv2 + ConvNeXt/SwinV2)."""

    def __init__(self, stream1: VisionBackboneWrapper, stream2: VisionBackboneWrapper) -> None:
        super().__init__()
        self.stream1 = stream1
        self.stream2 = stream2

    def forward(self, images: torch.Tensor) -> Dict[str, Dict[str, torch.Tensor | Tuple[int, int]]]:
        return {"stream1": self.stream1(images), "stream2": self.stream2(images)}

    def freeze_all(self) -> None:
        self.stream1.freeze_all()
        self.stream2.freeze_all()

    def unfreeze_top_blocks(self, n_blocks_1: int = 2, n_blocks_2: int = 1) -> None:
        self.stream1.unfreeze_top_blocks(n_blocks_1)
        self.stream2.unfreeze_top_blocks(n_blocks_2)

    def meta(self) -> dict:
        return {
            "is_dual": True,
            "stream1": self.stream1.meta(),
            "stream2": self.stream2.meta(),
        }


def build_encoder(encoder_cfg: dict, pretrained: bool = True) -> nn.Module:
    if encoder_cfg.get("is_dual", False):
        s1_cfg = encoder_cfg["stream1"]
        s2_cfg = encoder_cfg["stream2"]
        s1 = VisionBackboneWrapper(
            backbone_name=s1_cfg["backbone_name"],
            image_size=s1_cfg.get("image_size"),
            pretrained=pretrained,
            hf_config_dict=s1_cfg.get("hf_config_dict"),
        )
        s2 = VisionBackboneWrapper(
            backbone_name=s2_cfg["backbone_name"],
            image_size=s2_cfg.get("image_size"),
            pretrained=pretrained,
            hf_config_dict=s2_cfg.get("hf_config_dict"),
        )
        return DualVisionEncoder(s1, s2)
    return VisionBackboneWrapper(
        backbone_name=encoder_cfg["backbone_name"],
        image_size=encoder_cfg.get("image_size"),
        pretrained=pretrained,
        hf_config_dict=encoder_cfg.get("hf_config_dict"),
    )
