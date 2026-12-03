import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import json

import torch
from torch.nn import functional as F

from . import checkpoint
from .common import sha256, write_json
from .data import BOS, EOS, PAD, image_paths, inventory, write_csv
from .decoding import infer_images
from .model import Captioner, caption_loss_sum, generate, shift_caption
from .training import make_optimizer, training_data
from .vision import FeatureCache, cache_identity, load_image, preprocessor

FIXED_IDS = [f"validation_{index:05d}" for index in (1, 2, 101, 1234, 2500)]


def check(root, config, device, output):
    start = perf_counter()
    root = Path(root).resolve()
    cache, vocab, captions, weight_sha = training_data(root, config)
    torch.manual_seed(config["seed"])
    model = Captioner(config["model"], len(vocab["id_to_word"]), pretrained=True).to(device)
    check_names = []
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = make_optimizer(model, config["training"])
    paths = image_paths(root / "Training")
    ids = [cache.ids[1], cache.ids[0]]
    pixels = torch.stack([load_image(paths[key], preprocessor(config["preprocessing"])) for key in ids]).to(device)
    model.train()
    frozen = {key: tensor.detach().cpu().clone() for key, tensor in model.backbone.state_dict().items()}
    assert not any(module.training for module in model.backbone.modules())
    spatial = model.backbone(pixels)
    cached_spatial = cache.select([1, 0]).to(device)
    # cuDNN 对不同 batch shape 可采用不同的 FP32 归约顺序。
    torch.testing.assert_close(spatial, cached_spatial, atol=1.5e-4, rtol=1e-4)
    torch.testing.assert_close(F.normalize(spatial.mean(1)), F.normalize(cached_spatial.mean(1)), atol=1e-5, rtol=1e-4)
    natural_order = cache.select([0, 1])
    assert torch.equal(natural_order.flip(0), cached_spatial.cpu())
    assert all(captions[i][0] == BOS and captions[i][-1] == EOS for i in (1, 0))
    check_names.append("缓存空间特征及归一化全局向量与在线编码一致，打乱索引仍对应图片 ID")

    tokens = torch.tensor([[BOS, 4, EOS, PAD], [BOS, 5, 6, EOS]], device=device)
    inputs, targets = shift_caption(tokens)
    assert inputs.tolist() == [[BOS, 4, EOS], [BOS, 5, 6]]
    assert targets.tolist() == [[4, EOS, PAD], [5, 6, EOS]]
    logits = model(spatial, inputs)
    assert logits.shape == (2, 3, len(vocab["id_to_word"])) and bool(logits.isfinite().all())
    manual_loss = F.cross_entropy(logits[targets.ne(PAD)], targets[targets.ne(PAD)], reduction="sum")
    loss = caption_loss_sum(logits, targets)
    torch.testing.assert_close(loss, manual_loss, rtol=1e-6, atol=1e-6)
    output_grads, = torch.autograd.grad(loss, logits, retain_graph=True)
    assert bool(output_grads[targets.eq(PAD)].eq(0).all()) and bool(output_grads[targets.eq(EOS)].ne(0).any())
    loss.backward()
    assert all(p.grad is not None and bool(p.grad.isfinite().all()) and bool(p.grad.ne(0).any()) for p in trainable)
    assert all(p.grad is None and not p.requires_grad for p in model.backbone.parameters())
    optimizer.step()
    for key, value in model.backbone.state_dict().items():
        assert torch.equal(value.cpu(), frozen[key]), key
    check_names += ["冻结 ResNet18 的参数、BatchNorm 缓冲区与运行模式经过一次实际优化更新保持相同",
                    "G0 forward/backward 有限，标签右移，PAD 无梯度，EOS 计入 loss"]

    model.eval()
    with torch.inference_mode():
        alternate = inputs.clone()
        alternate[:, 2] = 7
        expected_logits = model(spatial, inputs)
        torch.testing.assert_close(expected_logits[:, :2], model(spatial, alternate)[:, :2], atol=0, rtol=0)
        single = model(spatial[:1], inputs[:1, :1])
        assert single.shape[:2] == (1, 1) and bool(single.isfinite().all())
        expected = generate(model, spatial, config["decoding"])
        single_generated, _ = generate(model, spatial[:1], config["decoding"])
        assert len(single_generated) == 1 and all(row[-1] == EOS and len(row) >= 2 for row in expected[0] + single_generated)
    check_names.append("变长目标的因果性、batch size 1、独立 greedy 生成通过")

    # 用实际 manifest 验证缓存拒绝来自另一套编码器权重的请求。
    images = inventory(root, "training")
    expected_identity = cache_identity(root, "training", images, config, weight_sha)
    try:
        FeatureCache(cache.directory, {**expected_identity, "weights_sha256": "0" * 64}, images)
    except ValueError as error:
        assert "manifest" in str(error)
    else:
        raise AssertionError("缓存接受了不匹配的 ResNet18 权重指纹")
    check_names.append("缓存拒绝错误的编码器 SHA-256")

    with TemporaryDirectory() as temporary:
        scratch = Path(temporary)
        source = scratch / "roundtrip.pt"
        checkpoint.save(source, {"schema_version": checkpoint.SCHEMA_VERSION, "kind": "training",
                                 "config": config, "vocabulary": vocab, "state_dict": model.state_dict()})
        restored = checkpoint.instantiate(checkpoint.load(source), device)
        with torch.inference_mode():
            torch.testing.assert_close(expected_logits, restored(spatial, inputs), atol=1e-6, rtol=1e-5)
            assert generate(restored, spatial, config["decoding"]) == expected
        check_names.append("保存重载后的 logits 在容差内且 greedy token 完全一致")

        validation_paths = image_paths(root / "Validation")
        sample = scratch / "Validation"
        sample.mkdir()
        keys = FIXED_IDS[:2]
        for key in keys:
            path = validation_paths[key]
            shutil.copyfile(path, sample / path.name)
        csv = scratch / "Validation_Labels.csv"
        # 只改临时验证 CSV，再调用实际的图片推理入口。
        write_csv(csv, ["image_filename", "description"], [(validation_paths[key].name, "a first reference") for key in keys])
        first = infer_images(source, sample, 2, device)
        write_csv(csv, ["image_filename", "description"], [(validation_paths[key].name, "an unrelated sentence") for key in keys])
        assert infer_images(source, sample, 2, device) == first
        check_names.append("修改临时验证目标 CSV 后，实际图片推理的输出完全一致")
    result = {"passed": True, "checks": check_names, "device": str(device), "data_root": str(root),
              "online_cache_max_abs_diff": float((spatial - cached_spatial).abs().max().cpu()),
              "online_cache_key_max_abs_diff": float((F.normalize(spatial.mean(1)) - F.normalize(cached_spatial.mean(1))).abs().max().cpu()),
              "seconds": perf_counter() - start}
    write_json(output, result)
    return result


def verify_export(source, exported, root, output):
    start = perf_counter()
    exported = Path(exported).resolve()
    payload = checkpoint.load(exported)
    if payload["kind"] != "inference" or set(payload) != set(checkpoint.inference_fields(payload)):
        raise ValueError(f"{exported} 不是独立推理导出")
    del payload
    cpu = torch.device("cpu")
    validation = Path(root).resolve() / "Validation"
    predictions, tokens, eos = infer_images(source, validation, len(FIXED_IDS), cpu, fixed_ids=FIXED_IDS)
    known_images = image_paths(validation)
    cli = Path(__file__).resolve().parents[1] / "train_and_predict.py"
    with TemporaryDirectory() as temporary:
        scratch = Path(temporary)
        (scratch / "images").mkdir()
        for key in FIXED_IDS:
            path = known_images[key]
            shutil.copyfile(path, scratch / "images" / path.name)
        shutil.copyfile(exported, scratch / "portable.pt")
        # 在新解释器封锁网络。不同 cwd 下只有导出文件和固定图片，TORCH_HOME 指向空目录。
        offline = """
import os
import runpy
import sys

def deny_network(event, args):
    if event in {'socket.connect', 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.gethostbyaddr'}:
        raise RuntimeError('offline verification: ' + event)

sys.addaudithook(deny_network)
script = sys.argv.pop(1)
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name='__main__')
"""
        child = subprocess.run([sys.executable, "-c", offline, str(cli), "predict", "--checkpoint", "portable.pt",
                                "--images", "images", "--device", "cpu", "--batch-size", str(len(FIXED_IDS)),
                                "--output", "predictions.csv", "--tokens-output", "tokens.json"],
                               cwd=scratch, env={**os.environ, "TORCH_HOME": str(scratch / "empty_torch_home"),
                                                  "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUTF8": "1"},
                               text=True, encoding="utf-8", capture_output=True)
        if child.returncode:
            raise RuntimeError(f"独立 CPU 进程失败，退出码 {child.returncode}\n{child.stdout}{child.stderr}")
        actual = json.loads((scratch / "tokens.json").read_text(encoding="utf-8"))
        if (actual["device"], actual["tokens"], actual["predictions"], actual["natural_eos"]) != ("cpu", tokens, predictions, eos):
            raise AssertionError("导出前后固定图片的 CPU 生成结果不一致")
        report = {"passed": True, "device": "cpu", "network_blocked": True, "empty_torch_home": True,
                  "child_pid": actual["pid"], "parent_pid": os.getpid(), "child_stdout": child.stdout.strip(),
                  "image_ids": FIXED_IDS, "tokens": tokens, "predictions": predictions, "natural_eos": eos,
                  "source": str(Path(source).resolve()), "source_sha256": sha256(source),
                  "exported": str(exported), "export_sha256": sha256(exported), "export_bytes": exported.stat().st_size,
                  "seconds": perf_counter() - start}
    write_json(output, report)
    return report
