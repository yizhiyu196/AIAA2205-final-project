"""Datasets and feature caching utilities."""

from __future__ import annotations

import random
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from torchvision.transforms import ColorJitter, InterpolationMode, RandomResizedCrop


class RawImageCaptionDataset(Dataset):
    """Loads raw RGB images as [0, 1] float tensors along with tokenized captions."""

    def __init__(
        self,
        image_dir: str | Path,
        labels_csv: Optional[str | Path] = None,
        tokenizer=None,
        image_size: int = 288,
        max_seq_len: int = 36,
        is_train: bool = False,
        augment_crop: bool = False,
        augment_hflip: bool = False,
        augment_color: bool = False,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.tokenizer = tokenizer
        self.image_size = int(image_size)
        self.max_seq_len = int(max_seq_len)
        self.is_train = bool(is_train)
        self.augment_crop = bool(augment_crop and is_train)
        self.augment_hflip = bool(augment_hflip and is_train)
        self.augment_color = bool(augment_color and is_train)

        self.crop_tf = (
            RandomResizedCrop(
                size=(self.image_size, self.image_size),
                scale=(0.88, 1.0),
                ratio=(0.88, 1.14),
                interpolation=InterpolationMode.BICUBIC,
            )
            if self.augment_crop
            else None
        )
        self.color_tf = ColorJitter(brightness=0.1, contrast=0.1) if self.augment_color else None

        if labels_csv is not None:
            df = pd.read_csv(labels_csv)
            self.filenames: List[str] = df["image_filename"].tolist()
            self.image_ids: List[str] = [Path(fn).stem for fn in self.filenames]
            self.descriptions: List[str] = df["description"].tolist()
            self.can_hflip: List[bool] = [
                ("left" not in d.lower() and "right" not in d.lower()) for d in self.descriptions
            ]
        else:
            files = sorted(self.image_dir.glob("*.jpg"))
            self.filenames = [p.name for p in files]
            self.image_ids = [p.stem for p in files]
            self.descriptions = [""] * len(files)
            self.can_hflip = [False] * len(files)

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int):
        path = self.image_dir / self.filenames[idx]
        with Image.open(path) as im:
            im = im.convert("RGB")
            if self.crop_tf is not None:
                im = self.crop_tf(im)
            else:
                im = im.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
            if self.augment_hflip and self.can_hflip[idx] and random.random() < 0.5:
                im = TF.hflip(im)
            if self.color_tf is not None:
                im = self.color_tf(im)
            img_tensor = TF.to_tensor(im)

        desc = self.descriptions[idx]
        if self.tokenizer is not None and desc:
            token_ids = torch.tensor(
                self.tokenizer.encode(desc, add_bos=True, add_eos=True, max_len=self.max_seq_len),
                dtype=torch.long,
            )
        else:
            token_ids = torch.empty(0, dtype=torch.long)

        return img_tensor, token_ids, self.image_ids[idx], desc


def collate_raw_batch(batch):
    imgs, seqs, img_ids, descs = zip(*batch)
    img_batch = torch.stack(imgs, dim=0)
    if seqs[0].numel() > 0:
        max_len = max(s.numel() for s in seqs)
        padded = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for i, s in enumerate(seqs):
            padded[i, : s.numel()] = s
    else:
        padded = torch.empty((len(seqs), 0), dtype=torch.long)
    return img_batch, padded, list(img_ids), list(descs)


class CachedFeatureDataset(Dataset):
    """Fast feature-cache dataset supporting single/dual streams and caption-safe HFlip."""

    def __init__(
        self,
        cache_paths: List[str | Path],
        labels_csv: str | Path,
        tokenizer,
        max_seq_len: int = 36,
        is_train: bool = False,
        hflip_prob: float = 0.5,
        hflip_cache_paths: Optional[List[str | Path]] = None,
    ) -> None:
        df = pd.read_csv(labels_csv)
        self.image_ids: List[str] = [Path(fn).stem for fn in df["image_filename"].tolist()]
        self.descriptions: List[str] = df["description"].tolist()
        self.token_seqs: List[torch.Tensor] = [
            torch.tensor(
                tokenizer.encode(desc, add_bos=True, add_eos=True, max_len=max_seq_len),
                dtype=torch.long,
            )
            for desc in self.descriptions
        ]
        self.can_hflip: List[bool] = [
            ("left" not in d.lower() and "right" not in d.lower()) for d in self.descriptions
        ]
        self.is_train = bool(is_train)
        self.hflip_prob = float(hflip_prob)

        self.caches = [torch.load(p, map_location="cpu", weights_only=False) for p in cache_paths]
        for c in self.caches:
            if c["image_ids"] != self.image_ids:
                raise ValueError("Feature cache image_ids do not match labels_csv order.")

        self.hflip_caches = None
        if hflip_cache_paths is not None and is_train:
            self.hflip_caches = [torch.load(p, map_location="cpu", weights_only=False) for p in hflip_cache_paths]
            for c in self.hflip_caches:
                if c["image_ids"] != self.image_ids:
                    raise ValueError("HFlip feature cache image_ids do not match labels_csv order.")

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int):
        use_flip = (
            self.hflip_caches is not None
            and self.is_train
            and self.can_hflip[idx]
            and random.random() < self.hflip_prob
        )
        src = self.hflip_caches if use_flip else self.caches
        feats = [
            {
                "spatial": c["spatial"][idx],
                "global": c["global"][idx],
                "grid_hw": tuple(c["grid_hw"]),
            }
            for c in src
        ]
        return feats, self.token_seqs[idx], self.image_ids[idx], self.descriptions[idx]


def collate_cached_batch(batch):
    feats_list, seqs, img_ids, descs = zip(*batch)
    n_streams = len(feats_list[0])
    collated_streams = []
    for s_idx in range(n_streams):
        collated_streams.append(
            {
                "spatial": torch.stack([item[s_idx]["spatial"] for item in feats_list], dim=0),
                "global": torch.stack([item[s_idx]["global"] for item in feats_list], dim=0),
                "grid_hw": feats_list[0][s_idx]["grid_hw"],
            }
        )
    max_len = max(s.numel() for s in seqs)
    padded = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        padded[i, : s.numel()] = s

    feat_payload = collated_streams[0] if n_streams == 1 else {"stream1": collated_streams[0], "stream2": collated_streams[1]}
    return feat_payload, padded, list(img_ids), list(descs)


class TextOnlyDataset(Dataset):
    """Caption-only dataset for Stage-1 standalone text decoder LM training."""

    def __init__(self, labels_csv: str | Path, tokenizer, max_seq_len: int = 36) -> None:
        df = pd.read_csv(labels_csv)
        self.descriptions: List[str] = df["description"].tolist()
        self.token_seqs: List[torch.Tensor] = [
            torch.tensor(
                tokenizer.encode(d, add_bos=True, add_eos=True, max_len=max_seq_len),
                dtype=torch.long,
            )
            for d in self.descriptions
        ]

    def __len__(self) -> int:
        return len(self.token_seqs)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.token_seqs[idx]


def collate_text_batch(batch: List[torch.Tensor]) -> torch.Tensor:
    max_len = max(s.numel() for s in batch)
    padded = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, s in enumerate(batch):
        padded[i, : s.numel()] = s
    return padded
