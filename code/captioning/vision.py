from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import PIL
from PIL import Image
import torch
from torch import nn
import torchvision
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

from .common import CUDA_CONV_PRECISION, fingerprint, sha256, source_fingerprint, synchronize, write_json
from .data import inventory, inventory_rows, label_path, labels

WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
FEATURE_SHAPE = (49, 512)


def weights_file():
    return Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS.url.rsplit("/", 1)[-1]


def weights_fingerprint(backbone):
    if backbone != "ResNet18_Weights.IMAGENET1K_V1":
        raise ValueError(f"无法识别编码器配置 {backbone}")
    path = weights_file()
    if not path.is_file():
        raise FileNotFoundError(f"缺少预训练权重 {path}，请按 code/README.md 下载")
    digest = sha256(path)
    if not digest.startswith("f37072fd"):
        raise ValueError(f"ResNet18 权重 SHA-256 校验失败 {path}，实际为 {digest}")
    return digest


class FrozenResNet18(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.net = resnet18(weights=WEIGHTS if pretrained else None)
        self.net.fc = nn.Identity()
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, images):
        net = self.net
        x = net.maxpool(net.relu(net.bn1(net.conv1(images))))
        x = net.layer4(net.layer3(net.layer2(net.layer1(x))))
        return x.flatten(2).transpose(1, 2).contiguous()


def preprocessor(config):
    return transforms.Compose([
        transforms.Resize(config["resize"], interpolation=transforms.InterpolationMode(config["interpolation"]), antialias=True),
        transforms.CenterCrop(config["crop"]),
        transforms.ToTensor(),
        transforms.Normalize(config["mean"], config["std"]),
    ])


def load_image(path, transform):
    with Image.open(path) as image:
        return transform(image.convert("RGB"))


def cache_identity(root, split, images, config, weight_sha):
    return {
        "schema_version": 1, "split": split, "inventory_sha256": fingerprint(inventory_rows(images)),
        "training_labels_sha256": sha256(label_path(root, "training")),
        "backbone": config["backbone"], "weights_sha256": weight_sha, "preprocessing": config["preprocessing"],
        "shape": [len(images), *FEATURE_SHAPE], "dtype": "float32", "seed": config["seed"],
        "cuda_conv_fp32_precision": CUDA_CONV_PRECISION,
        "feature_source_sha256": sha256(Path(__file__)),
        "feature_package_versions": {"torch": str(torch.__version__), "torchvision": torchvision.__version__, "pillow": PIL.__version__},
    }


class FeatureCache:
    def __init__(self, directory, identity, images):
        self.directory = Path(directory)
        self.ids = [item.image_id for item in images]
        manifest_file = self.directory / "manifest.json"
        if not manifest_file.is_file():
            raise FileNotFoundError(f"缺少匹配的 {identity['split']} 缓存 {manifest_file}，请先运行 prepare")
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        self.fingerprint = fingerprint(identity)
        if (manifest["identity"] != identity or manifest["image_ids"] != self.ids
                or manifest["fingerprint"] != self.fingerprint):
            raise ValueError(f"缓存 manifest 不匹配 {manifest_file}")
        self.features = np.load(self.directory / "spatial.npy", mmap_mode="r", allow_pickle=False)
        if list(self.features.shape) != identity["shape"] or self.features.dtype != np.float32:
            raise ValueError(f"缓存 shape/dtype 错误 {self.directory}")

    def select(self, indices):
        return torch.from_numpy(self.features[np.asarray(indices, dtype=np.intp)])


def cache_location(root, split, images, config, weight_sha):
    identity = cache_identity(root, split, images, config, weight_sha)
    directory = Path(config["cache_dir"]).resolve() / f"{split}-{fingerprint(identity)}"
    return directory, identity


def load_cache(root, split, images, config, weight_sha):
    directory, identity = cache_location(root, split, images, config, weight_sha)
    return FeatureCache(directory, identity, images)


@torch.no_grad()
def prepare(root, config, device, batch_size):
    if batch_size < 1:
        raise ValueError("batch size 必须为正数")
    root = Path(root).resolve()
    weight_sha = weights_fingerprint(config["backbone"])
    encoder = FrozenResNet18(pretrained=True).to(device)
    transform = preprocessor(config["preprocessing"])
    for split in ("training", "validation"):
        start = perf_counter()
        images = inventory(root, split)
        labels(root, split, images)
        directory, identity = cache_location(root, split, images, config, weight_sha)
        if directory.exists():
            cache = FeatureCache(directory, identity, images)
            print(f"复用 {split} 缓存 {cache.directory}", flush=True)
            continue
        directory.parent.mkdir(parents=True, exist_ok=True)
        required = len(images) * np.prod(FEATURE_SHAPE) * np.dtype(np.float32).itemsize
        if shutil.disk_usage(directory.parent).free < required + 1024 * 1024:
            raise OSError(f"磁盘剩余空间不足，{split} FP32 缓存需要约 {required} 字节")
        print(f"提取 {split} {len(images)} 张图的特征到 {directory}，设备 {device}", flush=True)
        with TemporaryDirectory(prefix=f".{split}-", dir=directory.parent) as temp:
            staging = Path(temp) / "complete"
            staging.mkdir()
            mapped = np.lib.format.open_memmap(staging / "spatial.npy", mode="w+", dtype=np.float32, shape=tuple(identity["shape"]))
            try:
                with ThreadPoolExecutor(max_workers=4) as pool:
                    for offset in range(0, len(images), batch_size):
                        batch = images[offset:offset + batch_size]
                        pixels = torch.stack(list(pool.map(lambda record: load_image(record.path, transform), batch)))
                        features = encoder(pixels.to(device)).cpu().numpy()
                        if features.shape != (len(batch), *FEATURE_SHAPE) or not np.isfinite(features).all():
                            raise ValueError(f"{split} 第 {offset} 行的特征无效")
                        mapped[offset:offset + len(batch)] = features
                        if offset == 0 or (offset // batch_size + 1) % 25 == 0:
                            print(f"{split} {offset + len(batch)}/{len(images)}，{perf_counter() - start:.1f}s", flush=True)
                mapped.flush()
            finally:
                del mapped
            synchronize(device)
            manifest = {"identity": identity, "fingerprint": fingerprint(identity),
                        "image_ids": [item.image_id for item in images], "data_root": str(root),
                        "device": str(device), "batch_size": batch_size, "seconds": perf_counter() - start,
                        "source_sha256": source_fingerprint()}
            write_json(staging / "manifest.json", manifest)
            try:
                staging.rename(directory)
            except OSError:
                if not directory.is_dir():
                    raise
                FeatureCache(directory, identity, images)
        print(f"完成 {split} 缓存，{perf_counter() - start:.1f}s", flush=True)
