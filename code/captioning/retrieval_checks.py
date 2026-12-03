from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from . import checkpoint
from .common import write_json
from .data import BOS, EOS, PAD, ImageRecord, inventory
from .model import caption_loss_sum, generate, make_captioner, shift_caption
from .retrieval import Candidates, build_bank, candidate_inputs, search, training_exclusions
from .training import training_data


def check_retrieval(root, config, device, output):
    start = perf_counter()
    synthetic = [ImageRecord(f"train_{n}", Path(f"{n}.jpg"), digest)
                 for n, digest in enumerate(("same", "same", "legal1", "legal2"))]
    keys = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [0., 1.]], device=device)
    exclusions = training_exclusions(synthetic)
    result = search(keys[:1], keys, 5, exclusions[:1])
    assert result.indices.tolist() == [[2, 3, -1, -1, -1]]
    assert result.scores[0, :2].eq(0).all() and result.scores[0, 2:].isneginf().all()
    assert search(keys[:1], keys, 1).indices.tolist() == [[0]]
    checks = ["异 ID 同 SHA-256 排除、并列按 ID、候选不足返回空位"]

    images = inventory(root, "training")
    cache, vocab, tokens, _ = training_data(root, config, images)
    bank = build_bank(cache, tokens, vocab)
    assert bank["image_ids"] == [image.image_id for image in images]
    assert len(bank["image_ids"]) == 12000
    same_bytes = training_exclusions(images)
    rows = [i for i, group in enumerate(same_bytes) if len(group) > 1]
    assert rows
    keys = bank["keys"].to(device)
    actual = search(keys[rows], keys, 5, [same_bytes[i] for i in rows])
    assert all(set(neighbors).isdisjoint(same_bytes[index]) for index, neighbors in zip(rows, actual.indices.tolist()))
    fixed = candidate_inputs(bank, actual.indices[:2])
    assert fixed.tokens.shape == (2, 5, 32) and fixed.lengths.ge(2).all()
    checks.append("实际训练检索库仅包含训练 ID，所有训练同图组均排除")

    torch.manual_seed(config["seed"])
    model = make_captioner(config, len(vocab["id_to_word"]), pretrained=True).to(device)
    spatial = cache.select(rows[:2]).to(device)
    first_words = torch.tensor([BOS, 4, EOS, PAD])
    second_words = torch.tensor([BOS, 5, 6, EOS])
    inputs, targets = shift_caption(torch.stack((first_words, second_words)).to(device))
    model.train()
    dropout = model.retrieval_dropout
    model.retrieval_dropout = 0.0
    logits, gates = model(spatial, inputs, fixed, return_gates=True)
    loss = caption_loss_sum(logits, targets) / targets.ne(PAD).sum()
    assert bool(logits.isfinite().all()) and bool(gates.gt(0).all()) and bool(loss.isfinite())
    loss.backward()
    norms = {}
    for name in ("text_encoder", "text_memory_attention", "text_hidden_attention", "text_attention_score", "gate"):
        grads = [parameter.grad for parameter in getattr(model, name).parameters()]
        assert all(grad is not None and bool(grad.isfinite().all()) for grad in grads), name
        norms[name] = float(sum(grad.square().sum() for grad in grads).sqrt())
        assert norms[name] > 0, name
    assert all(parameter.grad is None and not parameter.requires_grad for parameter in model.backbone.parameters())
    checks.append("B=2、k=5、L=32 的前向与反向有限，BiGRU、文本 attention 和门控梯度非零")

    model.retrieval_dropout = 1.0
    with torch.no_grad():
        assert not bool(model.encode_candidates(fixed, device)[2].any())
    model.retrieval_dropout = dropout
    model.eval()
    padded_tokens = torch.full((2, 5, 32), PAD, dtype=torch.long)
    padded_tokens[0, 0, :3] = torch.tensor([BOS, 4, EOS])
    padded_tokens[0, 1, :4] = torch.tensor([BOS, 5, 6, EOS])
    lengths = torch.zeros((2, 5), dtype=torch.long)
    lengths[0, :2] = torch.tensor([3, 4])
    padded = Candidates(padded_tokens, lengths)
    perturbed = Candidates(padded_tokens.masked_fill(torch.arange(32) >= lengths.unsqueeze(-1), 7), lengths)
    with torch.inference_mode():
        encoded = model.encode_candidates(padded, device)
        revised = model.encode_candidates(perturbed, device)
        torch.testing.assert_close(encoded[0][encoded[2]], revised[0][revised[2]], rtol=0, atol=0)
        assert encoded[2][0].sum() == (3 if model.attention_level == "token" else 2)
        assert not bool(encoded[2][1].any())
        _, _, hidden, _ = model.condition(spatial, padded)
        mixed_context, mixed_gate = model.fuse_text(hidden, torch.zeros((2, config["model"]["memory"]), device=device), encoded)
        assert mixed_context.isfinite().all() and bool(mixed_context[1].eq(0).all()) and mixed_gate[1].item() == 0.0
        with_mask, gates = model(spatial, inputs, padded, return_gates=True)
        no_candidates = model(spatial[1:], inputs[1:])
        assert bool(gates[1].eq(0).all())
        torch.testing.assert_close(with_mask[1:], no_candidates, atol=2e-6, rtol=1e-5)
        generated = generate(model, spatial, config["decoding"], fixed)
        off_tokens, _ = generate(model, spatial[1:], config["decoding"])
        masked_tokens, _ = generate(model, spatial[1:], config["decoding"], Candidates(padded.tokens[1:], padded.lengths[1:]))
        assert masked_tokens == off_tokens and all(row[-1] == EOS and len(row) >= 2 for row in generated[0])
        checks += ["PAD/BOS/EOS 与长度外位置不进入文本 attention，变长候选独立打包",
                   "全部屏蔽时文本 context 与门控严格为零，单图生成与关闭检索一致"]

    with TemporaryDirectory() as temp:
        path = Path(temp) / "g1_roundtrip.pt"
        checkpoint.save(path, {"schema_version": checkpoint.SCHEMA_VERSION, "kind": "training", "config": config,
                               "vocabulary": vocab, "state_dict": model.state_dict(), "retrieval_bank": bank,
                               "metadata": {"retrieval_bank_sha256": bank["fingerprint"]}})
        restored = checkpoint.instantiate(checkpoint.load(path), device)
        with torch.inference_mode():
            torch.testing.assert_close(restored(spatial, inputs, fixed), model(spatial, inputs, fixed), rtol=1e-5, atol=1e-6)
            assert generate(restored, spatial, config["decoding"], fixed) == generated
    checks.append("G1 保存重载校验检索库指纹，logits 一致且 greedy token 完全一致")
    report = {"passed": True, "checks": checks, "device": str(device), "data_root": str(Path(root).resolve()),
              "training_duplicate_query_ids": [cache.ids[i] for i in rows], "gradient_norms": norms,
              "retrieval_bank_sha256": bank["fingerprint"], "seconds": perf_counter() - start}
    write_json(output, report)
    return report
