from collections import Counter
from pathlib import Path
from time import perf_counter

import torch

from . import checkpoint
from .common import synchronize
from .data import UNK, image_paths, inventory
from .model import descriptions, generate
from .retrieval import candidate_inputs, global_keys, search
from .vision import load_cache, load_image, preprocessor, weights_fingerprint


@torch.inference_mode()
def infer_batches(model, batches, vocab, decoding, device, retriever=None):
    model.eval()
    predictions, all_tokens, natural = {}, {}, {}
    for ids, spatial in batches:
        spatial = spatial.to(device)
        candidates = retriever(ids, spatial) if retriever is not None else None
        tokens, stopped = generate(model, spatial, decoding, candidates)
        predictions.update(zip(ids, descriptions(tokens, vocab)))
        all_tokens.update(zip(ids, tokens))
        natural.update(zip(ids, stopped))
    return predictions, all_tokens, natural


def cache_batches(cache, batch_size):
    for start in range(0, len(cache.ids), batch_size):
        end = min(start + batch_size, len(cache.ids))
        yield cache.ids[start:end], cache.select(range(start, end))


@torch.inference_mode()
def image_batches(model, images, preprocessing, batch_size, device):
    items = sorted(images.items())
    transform = preprocessor(preprocessing)
    for start in range(0, len(items), batch_size):
        ids, paths = zip(*items[start:start + batch_size])
        pixels = torch.stack([load_image(path, transform) for path in paths]).to(device)
        yield ids, model.backbone(pixels)


def online_retriever(payload, device, retrieval_mode="on"):
    bank = payload.get("retrieval_bank")
    if retrieval_mode == "off":
        if bank is None:
            raise ValueError("关闭检索只适用于 G1")
        return None
    if bank is None:
        return None
    keys = bank["keys"].to(device)
    k = payload["config"]["retrieval"]["k"]

    def retrieve(ids, spatial):
        return candidate_inputs(bank, search(global_keys(spatial), keys, k).indices)

    return retrieve


def infer_images(checkpoint_path, directory, batch_size, device, fixed_ids=None, retrieval_mode="on"):
    if batch_size < 1:
        raise ValueError("batch size 必须为正数")
    start = perf_counter()
    directory = Path(directory).resolve()
    paths = image_paths(directory)
    if fixed_ids is not None:
        missing = set(fixed_ids) - paths.keys()
        if missing:
            raise ValueError(f"{directory} 中缺少指定图片 {sorted(missing)}")
        paths = {key: paths[key] for key in fixed_ids}
    payload = checkpoint.load(checkpoint_path)
    model = checkpoint.instantiate(payload, device)
    config = payload["config"]
    result = infer_batches(model, image_batches(model, paths, config["preprocessing"], batch_size, device),
                           payload["vocabulary"], config["decoding"], device, online_retriever(payload, device, retrieval_mode))
    synchronize(device)
    print(f"从 {directory} 自由生成 {len(paths)} 条描述，耗时 {perf_counter() - start:.2f}s，设备 {device}", flush=True)
    return result


def infer_validation_cache(checkpoint_path, root, cache_config, batch_size, device, retrieval_mode):
    if batch_size < 1:
        raise ValueError("batch size 必须为正数")
    payload = checkpoint.load(checkpoint_path)
    config = payload["config"]
    weight_sha = weights_fingerprint(config["backbone"])
    cache = load_cache(root, "validation", inventory(root, "validation"), cache_config, weight_sha)
    if cache.fingerprint != payload["metadata"]["cache_fingerprints"]["validation"]:
        raise ValueError("当前验证缓存与 checkpoint 中的训练记录不一致")
    model = checkpoint.instantiate(payload, device)
    return infer_batches(model, cache_batches(cache, batch_size), payload["vocabulary"], config["decoding"],
                         device, online_retriever(payload, device, retrieval_mode))


def generation_stats(predictions, tokens, natural):
    lengths = [len(row) - 1 for row in tokens.values()]
    repeated = 0
    for row in tokens.values():
        grams = Counter(zip(row[:-3], row[1:-2], row[2:-1]))
        repeated += any(count > 1 for count in grams.values())
    return {"count": len(lengths), "mean_content_tokens": sum(lengths) / len(lengths),
            "unique_descriptions": len(set(predictions.values())), "natural_eos_fraction": sum(natural.values()) / len(lengths),
            "repeated_trigram_fraction": repeated / len(lengths), "unk_count": sum(row.count(UNK) for row in tokens.values())}
