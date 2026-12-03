from pathlib import Path

import torch

from .common import atomic_write, sha256
from .model import make_captioner
from .retrieval import bank_fingerprint

SCHEMA_VERSION = 1
MAX_BYTES = 200_000_000
INFERENCE_FIELDS = ("schema_version", "kind", "config", "vocabulary", "state_dict", "metadata")
INFERENCE_CONFIG = ("backbone", "preprocessing", "model", "decoding")


def save(path, payload):
    atomic_write(path, lambda temporary: torch.save(payload, temporary))


def load(path):
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload.get("schema_version") != SCHEMA_VERSION or payload.get("kind") not in {"training", "inference"}:
        raise ValueError(f"不支持的 checkpoint schema {path}")
    if payload["config"].get("retrieval") is not None:
        bank = payload.get("retrieval_bank")
        if bank is None or bank_fingerprint(bank) != bank["fingerprint"] or bank["fingerprint"] != payload["metadata"]["retrieval_bank_sha256"]:
            raise ValueError(f"G1 checkpoint 检索库指纹不匹配 {path}")
    return payload


def instantiate(payload, device):
    model = make_captioner(payload["config"], len(payload["vocabulary"]["id_to_word"]))
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device).eval()


def parameter_counts(model):
    return {"total_parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}


def inference_fields(payload):
    return INFERENCE_FIELDS + (("retrieval_bank",) if payload["config"].get("retrieval") is not None else ())


def export(source, output):
    if Path(source).resolve() == Path(output).resolve():
        raise ValueError("导出路径必须与训练 checkpoint 不同")
    payload = load(source)
    if payload["kind"] != "training" or payload["metadata"].get("validation_score") is None:
        raise ValueError("导出需要一个已完成完整验证的训练 checkpoint")
    result = {field: payload[field] for field in inference_fields(payload)}
    result["kind"] = "inference"
    result["config"] = {field: payload["config"][field] for field in INFERENCE_CONFIG}
    if "retrieval_bank" in result:
        result["config"]["retrieval"] = payload["config"]["retrieval"]

    def write(temp):
        torch.save(result, temp)
        if temp.stat().st_size >= MAX_BYTES:
            raise ValueError(f"导出文件达到课程上限 {MAX_BYTES} 字节")

    output = Path(output).resolve()
    atomic_write(output, write)
    return {"path": str(output), "bytes": output.stat().st_size, "sha256": sha256(output),
            **{key: result["metadata"][key] for key in ("total_parameters", "trainable_parameters")}}
