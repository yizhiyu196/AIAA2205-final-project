import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from tempfile import NamedTemporaryFile

CUDA_CONV_PRECISION = "ieee"


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        writer(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, lambda tmp: tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    ))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def source_fingerprint():
    root = Path(__file__).resolve().parents[1]
    paths = [*root.glob("*.py"), *(root / "captioning").glob("*.py"), *(root / "configs").glob("*.yaml")]
    return fingerprint({path.relative_to(root).as_posix(): sha256(path) for path in sorted(paths)})


def load_config(path):
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def runtime(device_name="auto"):
    import torch

    # 统一 CPU 线程上限，也避免图片预处理中的小算子占满所有核心。
    torch.set_num_threads(min(os.cpu_count() or 1, 4))
    if device_name == "auto":
        if torch.cuda.is_available():
            device_name = "cuda"
        elif torch.backends.mps.is_available():
            device_name = "mps"
        else:
            device_name = "cpu"
    device = torch.device(device_name)
    if device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"不支持的设备 {device}")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("当前 PyTorch 环境无法使用 CUDA")
    if device.type == "cuda":
        torch.backends.cudnn.conv.fp32_precision = CUDA_CONV_PRECISION
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("当前 PyTorch 环境无法使用 MPS")
    return device


def synchronize(device):
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def environment(device, directory):
    import torch

    packages = {}
    for name in ("torch", "torchvision", "pillow", "numpy", "pyyaml", "transformers", "safetensors", "tokenizers"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": sys.version.split()[0], "executable": sys.executable,
        "platform": platform.platform(), "packages": packages, "device": str(device),
        "cpu_threads": torch.get_num_threads(), "logical_cpus": os.cpu_count(),
        "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
        "cuda_conv_fp32_precision": torch.backends.cudnn.conv.fp32_precision if device.type == "cuda" else None,
        "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda_memory_free_total": list(torch.cuda.mem_get_info(device)) if device.type == "cuda" else None,
        "disk_free_bytes": shutil.disk_usage(Path(directory).resolve()).free,
        "source_sha256": source_fingerprint(), "argv": sys.argv,
    }
