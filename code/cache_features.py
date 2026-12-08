"""Pre-extracts frozen pure-vision backbone features (orig & hflip) for fast Stage-2 ablations."""

from __future__ import annotations

import ssl_fix  # noqa: F401
import argparse
import time
from pathlib import Path
from typing import List

import torch
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader

from dataset import RawImageCaptionDataset, collate_raw_batch
from encoders import VisionBackboneWrapper


@torch.inference_mode()
def extract_split(
    encoder: VisionBackboneWrapper,
    image_dir: Path,
    labels_csv: Path,
    out_path: Path,
    hflip: bool = False,
    batch_size: int = 64,
    device: torch.device = torch.device("cuda"),
) -> None:
    if out_path.exists():
        print(f"[Cache] Exists, skipping: {out_path.name}")
        return
    ds = RawImageCaptionDataset(
        image_dir=image_dir,
        labels_csv=labels_csv,
        tokenizer=None,
        image_size=encoder.image_size,
        is_train=False,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        persistent_workers=True,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_raw_batch,
    )
    spatial_list = []
    global_list = []
    image_ids: List[str] = []
    grid_hw = None

    t0 = time.time()
    for imgs, _, ids, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        if hflip:
            imgs = torch.flip(imgs, dims=[-1])
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = encoder(imgs)
        spatial_list.append(out["spatial"].half().cpu())
        global_list.append(out["global"].half().cpu())
        image_ids.extend(ids)
        grid_hw = out["grid_hw"]

    payload = {
        "image_ids": image_ids,
        "spatial": torch.cat(spatial_list, dim=0),
        "global": torch.cat(global_list, dim=0),
        "grid_hw": tuple(grid_hw),
        "meta": encoder.meta(),
        "hflip": hflip,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    print(
        f"[Cache] Saved {out_path.name} | spatial={tuple(payload['spatial'].shape)} | "
        f"global={tuple(payload['global'].shape)} | {time.time() - t0:.1f}s"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--work-dir", type=Path, help="Directory for feature caches and experiment outputs")
    parser.add_argument(
        "--specs",
        nargs="+",
        default=[
            "resnet50:224",
            "convnext_tiny:224",
            "convnext_tiny:288",
            "swin_v2_t:256",
            "dinov2_small_reg:224",
            "dinov2_small_reg:280",
            "dinov2_base_reg:280",
        ],
    )
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    work_dir = args.work_dir or args.data_root / "experiments"
    cache_dir = work_dir / "feature_cache"

    for spec in args.specs:
        name, sz_str = spec.split(":")
        sz = int(sz_str)
        print(f"\n=== Extracting backbone {name} @ {sz} ===")
        enc = VisionBackboneWrapper(name, image_size=sz, pretrained=True).to(device).eval()
        enc.freeze_all()

        extract_split(
            enc,
            args.data_root / "Training",
            args.data_root / "Training_Labels.csv",
            cache_dir / f"{name}_{sz}_train_orig.pt",
            hflip=False,
            batch_size=args.batch_size,
            device=device,
        )
        extract_split(
            enc,
            args.data_root / "Training",
            args.data_root / "Training_Labels.csv",
            cache_dir / f"{name}_{sz}_train_hflip.pt",
            hflip=True,
            batch_size=args.batch_size,
            device=device,
        )
        extract_split(
            enc,
            args.data_root / "Validation",
            args.data_root / "Validation_Labels.csv",
            cache_dir / f"{name}_{sz}_val_orig.pt",
            hflip=False,
            batch_size=args.batch_size,
            device=device,
        )
        del enc
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
