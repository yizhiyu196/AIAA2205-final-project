"""Unified multi-stage training script (Stage 2 cached features, Stage 3 E2E fine-tuning, Stage 4 SCST)."""

from __future__ import annotations

import ssl_fix  # noqa: F401
import argparse
import copy
import csv
import json
import math
import platform
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import transformers
from torch.utils.data import DataLoader

from dataset import (
    CachedFeatureDataset,
    RawImageCaptionDataset,
    collate_cached_batch,
    collate_raw_batch,
)
from decoders import build_decoder
from encoders import build_encoder
from fusion import build_fusion
from metrics import CorpusTextMetrics, MiniLMSimilarityEvaluator
from model import ImageCaptioningSystem, generate_captions, load_final_checkpoint
from tokenizer import build_tokenizer


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _collect_env_metadata(device: torch.device) -> dict:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "cuda_available": torch.cuda.is_available(),
        "precision": "cuda_bfloat16_autocast" if device.type == "cuda" else "cpu_float32",
    }


def _strip_hf_cfg(arch_cfg: dict) -> dict:
    cfg = json.loads(json.dumps(arch_cfg))
    enc = cfg.get("encoder_cfg", {})
    if isinstance(enc, dict):
        enc.pop("hf_config_dict", None)
        for s_key in ("stream1", "stream2"):
            if isinstance(enc.get(s_key), dict):
                enc[s_key].pop("hf_config_dict", None)
    return cfg


def _save_run_metadata(run_dir: Path, history: list, config_payload: dict) -> None:
    with open(run_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2, default=str)


class ModelEMA:
    """Tracks exponential moving average of trainable parameters only (skips frozen encoder)."""

    def __init__(self, model: nn.Module, decay: float = 0.998) -> None:
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {}
        self.backup: Dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.detach().clone().float()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(param.detach().float(), alpha=1.0 - d)

    def apply(self, model: nn.Module) -> None:
        self.backup.clear()
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.backup[name] = param.detach().clone()
                param.data.copy_(self.shadow[name].to(dtype=param.dtype, device=param.device))

    def restore(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup.clear()


def _move_feats_to_device(feats, device: torch.device):
    if isinstance(feats, torch.Tensor):
        return feats.to(device, non_blocking=True)
    if "stream1" in feats:
        return {
            "stream1": _move_feats_to_device(feats["stream1"], device),
            "stream2": _move_feats_to_device(feats["stream2"], device),
        }
    return {
        "spatial": feats["spatial"].to(device, non_blocking=True).float(),
        "global": feats["global"].to(device, non_blocking=True).float(),
        "grid_hw": feats["grid_hw"],
    }


@torch.inference_mode()
def evaluate_validation(
    system: ImageCaptioningSystem,
    val_loader: DataLoader,
    minilm_eval: MiniLMSimilarityEvaluator,
    corpus_eval: CorpusTextMetrics,
    device: torch.device,
    beam_size: int = 1,
    length_penalty: float = 0.7,
    tta_hflip: bool = False,
) -> tuple[float, dict, list[str], list[str]]:
    system.eval()
    all_ids: List[str] = []
    all_preds: List[str] = []
    all_refs: List[str] = []
    for batch_in, _, img_ids, refs in val_loader:
        batch_in = _move_feats_to_device(batch_in, device)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            preds = generate_captions(
                system,
                batch_in,
                beam_size=beam_size,
                max_len=30,
                min_len=4,
                length_penalty=length_penalty,
                no_repeat_ngram_size=3,
                tta_hflip=tta_hflip,
            )
        all_ids.extend(img_ids)
        all_preds.extend(preds)
        all_refs.extend(refs)

    val_cos = minilm_eval.evaluate_predictions(all_ids, all_preds)
    corp = corpus_eval.evaluate_corpus(all_preds, all_refs)
    return float(val_cos), corp, all_ids, all_preds


def _build_encoder_cfg(backbone_specs: List[str], cache_dir: Path) -> dict:
    if len(backbone_specs) == 1:
        name, sz_str = backbone_specs[0].split(":")
        sz = int(sz_str)
        meta_ckpt = torch.load(cache_dir / f"{name}_{sz}_val_orig.pt", map_location="cpu", weights_only=False)["meta"]
        return meta_ckpt
    if len(backbone_specs) == 2:
        n1, s1 = backbone_specs[0].split(":")
        n2, s2 = backbone_specs[1].split(":")
        m1 = torch.load(cache_dir / f"{n1}_{int(s1)}_val_orig.pt", map_location="cpu", weights_only=False)["meta"]
        m2 = torch.load(cache_dir / f"{n2}_{int(s2)}_val_orig.pt", map_location="cpu", weights_only=False)["meta"]
        return {"is_dual": True, "stream1": m1, "stream2": m2}
    raise ValueError("Supports 1 or 2 backbones.")


def _append_summary_row(summary_csv: Path, row: dict) -> None:
    fields = [
        "exp_name",
        "stage",
        "backbones",
        "fusion",
        "decoder",
        "tokenizer",
        "vocab_size",
        "lm_init",
        "decode_mode",
        "val_minilm_cos",
        "bleu1",
        "bleu4",
        "rouge_l",
        "cider_d",
        "tfidf_cos",
        "trainable_params_M",
        "total_params_M",
        "elapsed_s",
    ]
    write_header = not summary_csv.exists()
    with open(summary_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fields})


def _save_run_checkpoint(
    system: ImageCaptioningSystem,
    run_dir: Path,
    decode_kwargs: dict,
    idf_state: dict,
    val_ids: List[str],
    val_preds: List[str],
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_sd = {
        k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
        for k, v in system.state_dict().items()
    }
    torch.save(
        {
            "arch_config": system.get_arch_config(),
            "tokenizer": system.tokenizer.to_dict(),
            "decode_kwargs": dict(decode_kwargs),
            "idf_state": idf_state,
            "state_dict": raw_sd,
        },
        run_dir / "best.pt",
    )
    pd.DataFrame({"image_id": val_ids, "description": val_preds}).to_csv(
        run_dir / "val_predictions.csv", index=False
    )


class FastCachedFeatureLoader:
    """Vectorized batch slicer over pre-extracted feature caches (avoids Python stack overhead)."""

    def __init__(
        self,
        cache_paths: List[Path],
        labels_csv: Path,
        tokenizer,
        batch_size: int = 128,
        shuffle: bool = True,
        hflip_prob: float = 0.0,
        hflip_cache_paths: Optional[List[Path]] = None,
        max_seq_len: int = 36,
    ) -> None:
        df = pd.read_csv(labels_csv)
        self.image_ids: List[str] = [Path(fn).stem for fn in df["image_filename"].tolist()]
        self.descriptions: List[str] = df["description"].tolist()
        self.n = len(self.image_ids)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.hflip_prob = float(hflip_prob)

        seqs = [
            torch.tensor(tokenizer.encode(d, add_bos=True, add_eos=True, max_len=max_seq_len), dtype=torch.long)
            for d in self.descriptions
        ]
        max_len = max(s.numel() for s in seqs)
        self.seqs_padded = torch.zeros((self.n, max_len), dtype=torch.long)
        self.seq_lens = torch.zeros(self.n, dtype=torch.long)
        for i, s in enumerate(seqs):
            self.seqs_padded[i, : s.numel()] = s
            self.seq_lens[i] = s.numel()

        self.can_hflip = torch.tensor(
            [("left" not in d.lower() and "right" not in d.lower()) for d in self.descriptions],
            dtype=torch.bool,
        )
        self.caches = [torch.load(p, map_location="cpu", weights_only=False) for p in cache_paths]
        for c in self.caches:
            if c["image_ids"] != self.image_ids:
                raise ValueError("Feature cache image_ids mismatch.")
        self.hflip_caches = None
        if hflip_cache_paths is not None and hflip_prob > 0.0:
            self.hflip_caches = [torch.load(p, map_location="cpu", weights_only=False) for p in hflip_cache_paths]

    def __len__(self) -> int:
        return math.ceil(self.n / self.batch_size)

    def __iter__(self):
        perm = torch.randperm(self.n) if self.shuffle else torch.arange(self.n)
        for start in range(0, self.n, self.batch_size):
            idx = perm[start : start + self.batch_size]
            use_flip = None
            if self.hflip_caches is not None and self.hflip_prob > 0.0:
                use_flip = (torch.rand(idx.numel()) < self.hflip_prob) & self.can_hflip[idx]

            streams = []
            for s_i, c in enumerate(self.caches):
                sp = c["spatial"][idx]
                gl = c["global"][idx]
                if use_flip is not None and use_flip.any():
                    fc = self.hflip_caches[s_i]
                    m_sp = use_flip.view(-1, 1, 1)
                    m_gl = use_flip.view(-1, 1, 1)
                    sp = torch.where(m_sp, fc["spatial"][idx], sp)
                    gl = torch.where(m_gl, fc["global"][idx], gl)
                streams.append({"spatial": sp, "global": gl, "grid_hw": tuple(c["grid_hw"])})

            batch_max_len = int(self.seq_lens[idx].max().item())
            seq_batch = self.seqs_padded[idx, :batch_max_len]
            b_ids = [self.image_ids[i] for i in idx.tolist()]
            b_refs = [self.descriptions[i] for i in idx.tolist()]
            payload = streams[0] if len(streams) == 1 else {"stream1": streams[0], "stream2": streams[1]}
            yield payload, seq_batch, b_ids, b_refs


def run_stage2(args, data_root: Path, minilm_eval: MiniLMSimilarityEvaluator, corpus_eval: CorpusTextMetrics) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir = args.work_dir / "feature_cache"
    tr_df = pd.read_csv(data_root / "Training_Labels.csv")
    tokenizer = build_tokenizer(args.tok_kind, tr_df["description"], min_freq=args.min_freq, bpe_vocab_size=2048)

    tr_paths = [cache_dir / f"{s.replace(':', '_')}_train_orig.pt" for s in args.backbones]
    tr_hflip_paths = [cache_dir / f"{s.replace(':', '_')}_train_hflip.pt" for s in args.backbones] if args.use_hflip else None
    va_paths = [cache_dir / f"{s.replace(':', '_')}_val_orig.pt" for s in args.backbones]

    tr_loader = FastCachedFeatureLoader(
        tr_paths,
        data_root / "Training_Labels.csv",
        tokenizer,
        batch_size=args.batch_size,
        shuffle=True,
        hflip_prob=0.5 if args.use_hflip else 0.0,
        hflip_cache_paths=tr_hflip_paths,
        max_seq_len=36,
    )
    va_loader = FastCachedFeatureLoader(
        va_paths,
        data_root / "Validation_Labels.csv",
        tokenizer,
        batch_size=128,
        shuffle=False,
        hflip_prob=0.0,
        max_seq_len=36,
    )

    enc_cfg = _build_encoder_cfg(args.backbones, cache_dir)
    # Build encoder weights cleanly (pretrained=True loads cached HF/TV weights into module for complete self-contained ckpt)
    encoder = build_encoder(enc_cfg, pretrained=True)
    encoder.freeze_all()
    fusion = build_fusion(args.fusion, args.d_model, encoder.meta(), dropout=args.dropout)

    if args.decoder_kind == "lstm":
        dec_cfg = {
            "arch_kind": "lstm",
            "vocab_size": tokenizer.vocab_size,
            "d_model": args.d_model,
            "embed_dim": 256,
            "hidden_dim": 512,
            "attn_dim": 256,
            "dropout": 0.25,
            "pad_id": tokenizer.pad_id,
            "bos_id": tokenizer.bos_id,
            "eos_id": tokenizer.eos_id,
            "unk_id": tokenizer.unk_id,
        }
    else:
        dec_cfg = {
            "arch_kind": "transformer",
            "vocab_size": tokenizer.vocab_size,
            "d_model": args.d_model,
            "n_layers": args.n_layers,
            "n_heads": args.n_heads,
            "dropout": args.dropout,
            "drop_path": args.drop_path,
            "pos_type": args.pos_type,
            "ffn_type": args.ffn_type,
            "gated_cross_attn": args.gated_cross_attn,
            "max_seq_len": 64,
            "pad_id": tokenizer.pad_id,
            "bos_id": tokenizer.bos_id,
            "eos_id": tokenizer.eos_id,
            "unk_id": tokenizer.unk_id,
        }
    decoder = build_decoder(dec_cfg)
    if args.lm_init:
        lm_payload = torch.load(args.lm_init, map_location="cpu", weights_only=False)
        missing, unexpected = decoder.load_lm_weights(lm_payload["state_dict"])
        print(f"[LM Init] Loaded {args.lm_init} | missing(cross_attn/gates)={len(missing)} | unexpected={len(unexpected)}")

    system = ImageCaptioningSystem(encoder, fusion, decoder, tokenizer, enc_cfg, args.fusion, dec_cfg).to(device)
    trainable_params = [p for p in system.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))

    total_steps = args.epochs * len(tr_loader)
    warmup_steps = min(total_steps // 10, 2 * len(tr_loader))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = ModelEMA(system, decay=args.ema_decay) if args.ema_decay > 0 else None

    run_dir = args.work_dir / "runs" / args.exp_name
    run_dir.mkdir(parents=True, exist_ok=True)
    best_cos = -1.0
    best_corp = {}
    best_ids: List[str] = []
    best_preds: List[str] = []
    history = []
    t0 = time.time()

    config_payload = {
        **vars(args),
        "effective_arch_config": _strip_hf_cfg(system.get_arch_config()),
        "effective_weight_decay": args.weight_decay,
        "precision": "cuda_bfloat16_autocast" if device.type == "cuda" else "cpu_float32",
        "env_info": _collect_env_metadata(device),
    }
    _save_run_metadata(run_dir, history, config_payload)

    for ep in range(1, args.epochs + 1):
        system.train()
        ep_loss = 0.0
        ep_tok = 0
        for feats, seqs, _, _ in tr_loader:
            feats = _move_feats_to_device(feats, device)
            seqs = seqs.to(device, non_blocking=True)
            inp = seqs[:, :-1]
            tgt = seqs[:, 1:]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = system(feats, inp)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    tgt.reshape(-1),
                    ignore_index=tokenizer.pad_id,
                    label_smoothing=args.label_smoothing,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()
            if ema is not None:
                ema.update(system)

            n_t = int(tgt.ne(tokenizer.pad_id).sum().item())
            ep_loss += float(loss.item()) * n_t
            ep_tok += n_t

        tr_loss = ep_loss / max(1, ep_tok)
        if ep % args.eval_every == 0 or ep == args.epochs:
            if ema is not None:
                ema.apply(system)
            val_cos, corp, v_ids, v_preds = evaluate_validation(
                system, va_loader, minilm_eval, corpus_eval, device, beam_size=1
            )
            improved = val_cos > best_cos
            if improved:
                best_cos = val_cos
                best_corp = corp
                best_ids = v_ids
                best_preds = v_preds
                _save_run_checkpoint(
                    system,
                    run_dir,
                    {"beam_size": 1, "max_len": 30, "min_len": 4, "length_penalty": 0.7, "no_repeat_ngram_size": 3, "tta_hflip": False},
                    corpus_eval.state_dict(),
                    v_ids,
                    v_preds,
                )
            if ema is not None:
                ema.restore(system)
            history.append({"epoch": ep, "train_loss": tr_loss, "val_minilm_cos": val_cos, **corp})
            mark = "*" if improved else ""
            print(
                f"[{args.exp_name} Ep {ep:02d}/{args.epochs}] loss={tr_loss:.4f} | "
                f"val_cos={val_cos:.5f}{mark} | CIDEr={corp['cider_d']:.3f} | BLEU4={corp['bleu4']:.4f}"
            )
        else:
            history.append({"epoch": ep, "train_loss": tr_loss})
        _save_run_metadata(run_dir, history, config_payload)

    # Re-evaluate best checkpoint with beam=5 to log beam gain
    best_sys, _, _ = load_final_checkpoint(run_dir / "best.pt", device=device)
    fp16_greedy_cos, _, _, _ = evaluate_validation(
        best_sys, va_loader, minilm_eval, corpus_eval, device, beam_size=1
    )
    beam_cos, beam_corp, b_ids, b_preds = evaluate_validation(
        best_sys, va_loader, minilm_eval, corpus_eval, device, beam_size=5, length_penalty=0.7
    )
    elapsed = time.time() - t0
    print(
        f"[{args.exp_name}] DONE in {elapsed:.1f}s | Best Greedy Cos={best_cos:.5f} | "
        f"Beam(5) Cos={beam_cos:.5f} | CIDEr={beam_corp['cider_d']:.3f}"
    )

    config_payload["best_fp32_ema_greedy_cos"] = float(best_cos)
    config_payload["fp16_reload_greedy_cos"] = float(fp16_greedy_cos)
    config_payload["fp16_reload_beam5_cos"] = float(beam_cos)
    _save_run_metadata(run_dir, history, config_payload)

    n_train_p = sum(p.numel() for p in trainable_params) / 1e6
    n_tot_p = sum(p.numel() for p in system.parameters()) / 1e6
    _append_summary_row(
        args.work_dir / "experiment_summary.csv",
        {
            "exp_name": args.exp_name,
            "stage": "stage2_frozen",
            "backbones": "+".join(args.backbones),
            "fusion": args.fusion,
            "decoder": f"{args.decoder_kind}(d={args.d_model},L={args.n_layers},{args.ffn_type},{args.pos_type})",
            "tokenizer": f"{args.tok_kind}(mf={args.min_freq})",
            "vocab_size": tokenizer.vocab_size,
            "lm_init": bool(args.lm_init),
            "decode_mode": "greedy",
            "val_minilm_cos": f"{best_cos:.6f}",
            "bleu1": f"{best_corp['bleu1']:.4f}",
            "bleu4": f"{best_corp['bleu4']:.4f}",
            "rouge_l": f"{best_corp['rouge_l']:.4f}",
            "cider_d": f"{best_corp['cider_d']:.4f}",
            "tfidf_cos": f"{best_corp['tfidf_cos']:.4f}",
            "trainable_params_M": f"{n_train_p:.2f}",
            "total_params_M": f"{n_tot_p:.2f}",
            "elapsed_s": f"{elapsed:.1f}",
        },
    )
    _append_summary_row(
        args.work_dir / "experiment_summary.csv",
        {
            "exp_name": args.exp_name + "_beam5",
            "stage": "stage2_frozen",
            "backbones": "+".join(args.backbones),
            "fusion": args.fusion,
            "decoder": f"{args.decoder_kind}(d={args.d_model},L={args.n_layers},{args.ffn_type},{args.pos_type})",
            "tokenizer": f"{args.tok_kind}(mf={args.min_freq})",
            "vocab_size": tokenizer.vocab_size,
            "lm_init": bool(args.lm_init),
            "decode_mode": "beam5(lp=0.7)",
            "val_minilm_cos": f"{beam_cos:.6f}",
            "bleu1": f"{beam_corp['bleu1']:.4f}",
            "bleu4": f"{beam_corp['bleu4']:.4f}",
            "rouge_l": f"{beam_corp['rouge_l']:.4f}",
            "cider_d": f"{beam_corp['cider_d']:.4f}",
            "tfidf_cos": f"{beam_corp['tfidf_cos']:.4f}",
            "trainable_params_M": f"{n_train_p:.2f}",
            "total_params_M": f"{n_tot_p:.2f}",
            "elapsed_s": f"{elapsed:.1f}",
        },
    )


def run_stage3_or_4(args, data_root: Path, minilm_eval: MiniLMSimilarityEvaluator, corpus_eval: CorpusTextMetrics) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    system, _, _ = load_final_checkpoint(args.resume, device=device)
    system = system.float()
    tok = system.tokenizer

    if getattr(args, "override_backbone_size", 0) > 0 and not hasattr(system.encoder, "stream1"):
        sz = int(args.override_backbone_size)
        system.encoder.image_size = sz
        system.encoder.grid_hw = (sz // system.encoder.patch_stride, sz // system.encoder.patch_stride)
        system.encoder_cfg = system.encoder.meta()

    # Unfreeze encoder top blocks + all fusion/decoder weights
    for p in system.parameters():
        p.requires_grad_(True)
    if hasattr(system.encoder, "stream1"):
        system.encoder.unfreeze_top_blocks(args.unfreeze_1, args.unfreeze_2)
    else:
        system.encoder.unfreeze_top_blocks(args.unfreeze_1)

    img_sz = args.raw_image_size
    tr_ds = RawImageCaptionDataset(
        data_root / "Training",
        data_root / "Training_Labels.csv",
        tokenizer=tok,
        image_size=img_sz,
        max_seq_len=36,
        is_train=True,
        augment_crop=(args.stage == 3),
        augment_hflip=True,
        augment_color=(args.stage == 3),
    )
    va_ds = RawImageCaptionDataset(
        data_root / "Validation",
        data_root / "Validation_Labels.csv",
        tokenizer=tok,
        image_size=img_sz,
        max_seq_len=36,
        is_train=False,
    )
    tr_loader = DataLoader(
        tr_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        persistent_workers=True,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_raw_batch,
    )
    va_loader = DataLoader(
        va_ds,
        batch_size=64,
        shuffle=False,
        num_workers=4,
        persistent_workers=True,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_raw_batch,
    )

    backbone_params = [p for p in system.encoder.parameters() if p.requires_grad]
    head_params = [p for p in list(system.fusion.parameters()) + list(system.decoder.parameters()) if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr_backbone, "weight_decay": 0.02},
            {"params": head_params, "lr": args.lr, "weight_decay": 0.02},
        ],
        betas=(0.9, 0.98),
    )

    steps_per_epoch = math.ceil(len(tr_loader) / args.grad_accum)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = ModelEMA(system, decay=args.ema_decay) if args.ema_decay > 0 else None

    run_dir = args.work_dir / "runs" / args.exp_name
    run_dir.mkdir(parents=True, exist_ok=True)
    best_cos = -1.0
    best_corp = {}
    history = []
    t0 = time.time()

    # Initial check before tuning
    init_cos, init_corp, _, _ = evaluate_validation(
        system, va_loader, minilm_eval, corpus_eval, device, beam_size=3, length_penalty=0.7
    )
    print(f"[{args.exp_name}] Start checkpoint Beam(3) Val Cos={init_cos:.5f} | CIDEr={init_corp['cider_d']:.3f}")

    config_payload = {
        **vars(args),
        "effective_arch_config": _strip_hf_cfg(system.get_arch_config()),
        "effective_weight_decay": 0.02,
        "precision": "cuda_bfloat16_autocast" if device.type == "cuda" else "cpu_float32",
        "env_info": _collect_env_metadata(device),
        "init_val_beam3": {"val_minilm_cos": float(init_cos), **init_corp},
    }
    _save_run_metadata(run_dir, history, config_payload)

    for ep in range(1, args.epochs + 1):
        system.train()
        ep_loss = 0.0
        ep_steps = 0
        optimizer.zero_grad(set_to_none=True)

        for b_idx, (imgs, seqs, _, refs) in enumerate(tr_loader):
            imgs = imgs.to(device, non_blocking=True)
            seqs = seqs.to(device, non_blocking=True)
            inp = seqs[:, :-1]
            tgt = seqs[:, 1:]

            if args.stage == 3:
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = system(imgs, inp)
                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]),
                        tgt.reshape(-1),
                        ignore_index=tok.pad_id,
                        label_smoothing=args.label_smoothing,
                    )
            else:
                # Stage 4: Pure Training-IDF CIDEr/TFIDF SCST + 0.15 XE stabilizer
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    vis_mem = system.encode_images(imgs)
                    logits_xe = system.decoder(inp, visual_memory=vis_mem)
                    xe_loss = F.cross_entropy(
                        logits_xe.reshape(-1, logits_xe.shape[-1]),
                        tgt.reshape(-1),
                        ignore_index=tok.pad_id,
                        label_smoothing=0.05,
                    )

                with torch.no_grad():
                    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        bsz = imgs.shape[0]
                        g_seqs = torch.full((bsz, 1), tok.bos_id, dtype=torch.long, device=device)
                        g_fin = torch.zeros(bsz, dtype=torch.bool, device=device)
                        for st in range(26):
                            g_log = system.decoder(g_seqs, visual_memory=vis_mem)[:, -1, :].float()
                            g_log[:, tok.pad_id] = -1e9
                            g_log[:, tok.bos_id] = -1e9
                            g_log[:, tok.unk_id] = -1e9
                            if st < 4:
                                g_log[:, tok.eos_id] = -1e9
                            nxt_g = g_log.argmax(dim=-1)
                            nxt_g = torch.where(g_fin, torch.full_like(nxt_g, tok.pad_id), nxt_g)
                            g_seqs = torch.cat([g_seqs, nxt_g.unsqueeze(1)], dim=1)
                            g_fin = g_fin | nxt_g.eq(tok.eos_id)
                            if g_fin.all():
                                break
                        greedy_caps = [tok.decode(r) for r in g_seqs.tolist()]
                        # Sample trajectory from decoder directly using precomputed vis_mem
                        samp_seqs = torch.full((bsz, 1), tok.bos_id, dtype=torch.long, device=device)
                        finished = torch.zeros(bsz, dtype=torch.bool, device=device)
                        for st in range(26):
                            step_logits = system.decoder(samp_seqs, visual_memory=vis_mem)[:, -1, :].float() / 0.85
                            step_logits[:, tok.pad_id] = -1e9
                            step_logits[:, tok.bos_id] = -1e9
                            step_logits[:, tok.unk_id] = -1e9
                            if st < 4:
                                step_logits[:, tok.eos_id] = -1e9
                            probs = F.softmax(step_logits, dim=-1)
                            nxt = torch.multinomial(probs, num_samples=1).squeeze(-1)
                            nxt = torch.where(finished, torch.full_like(nxt, tok.pad_id), nxt)
                            samp_seqs = torch.cat([samp_seqs, nxt.unsqueeze(1)], dim=1)
                            finished = finished | nxt.eq(tok.eos_id)
                            if finished.all():
                                break
                        samp_caps = [tok.decode(r) for r in samp_seqs.tolist()]
                        r_samp = torch.tensor(corpus_eval.batch_reward(samp_caps, refs), device=device)
                        r_base = torch.tensor(corpus_eval.batch_reward(greedy_caps, refs), device=device)
                        adv = (r_samp - r_base).clamp(-0.5, 0.5)

                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    s_inp = samp_seqs[:, :-1]
                    s_tgt = samp_seqs[:, 1:]
                    s_logits = system.decoder(s_inp, visual_memory=vis_mem)
                    log_probs = F.log_softmax(s_logits.float(), dim=-1)
                    tok_lp = log_probs.gather(2, s_tgt.unsqueeze(-1)).squeeze(-1)
                    mask = s_tgt.ne(tok.pad_id).float()
                    seq_lp = (tok_lp * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
                    scst_loss = -(adv * seq_lp).mean()
                    loss = 0.85 * scst_loss + 0.15 * xe_loss

            (loss / args.grad_accum).backward()
            if (b_idx + 1) % args.grad_accum == 0 or (b_idx + 1) == len(tr_loader):
                torch.nn.utils.clip_grad_norm_(backbone_params + head_params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                if ema is not None:
                    ema.update(system)

            ep_loss += float(loss.item())
            ep_steps += 1

        if ema is not None:
            ema.apply(system)
        val_cos, corp, v_ids, v_preds = evaluate_validation(
            system, va_loader, minilm_eval, corpus_eval, device, beam_size=3, length_penalty=0.7
        )
        improved = val_cos > best_cos
        if improved:
            best_cos = val_cos
            best_corp = corp
            _save_run_checkpoint(
                system,
                run_dir,
                {"beam_size": 3, "max_len": 30, "min_len": 4, "length_penalty": 0.7, "no_repeat_ngram_size": 3, "tta_hflip": False},
                corpus_eval.state_dict(),
                v_ids,
                v_preds,
            )
        if ema is not None:
            ema.restore(system)

        tr_loss = ep_loss / max(1, ep_steps)
        history.append({"epoch": ep, "train_loss": tr_loss, "val_minilm_cos_beam3": val_cos, **corp})
        mark = "*" if improved else ""
        print(
            f"[{args.exp_name} Ep {ep:02d}/{args.epochs}] loss={tr_loss:.4f} | "
            f"val_cos(b3)={val_cos:.5f}{mark} | CIDEr={corp['cider_d']:.3f} | BLEU4={corp['bleu4']:.4f}"
        )
        _save_run_metadata(run_dir, history, config_payload)

    elapsed = time.time() - t0
    best_sys, _, _ = load_final_checkpoint(run_dir / "best.pt", device=device)
    fp16_b3_cos, fp16_b3_corp, _, _ = evaluate_validation(
        best_sys, va_loader, minilm_eval, corpus_eval, device, beam_size=3, length_penalty=0.7, tta_hflip=False
    )
    b5_cos, b5_corp, b5_ids, b5_preds = evaluate_validation(
        best_sys, va_loader, minilm_eval, corpus_eval, device, beam_size=5, length_penalty=0.7, tta_hflip=True
    )
    print(
        f"[{args.exp_name}] DONE in {elapsed:.1f}s | Best Beam(3) Cos={best_cos:.5f} | "
        f"FP16 Reload Beam(3) Cos={fp16_b3_cos:.5f} | Beam(5)+TTA Cos={b5_cos:.5f} | CIDEr={b5_corp['cider_d']:.3f}"
    )

    config_payload["best_fp32_ema_beam3_cos"] = float(best_cos)
    config_payload["fp16_reload_beam3_cos"] = float(fp16_b3_cos)
    config_payload["fp16_reload_beam3_metrics"] = fp16_b3_corp
    config_payload["fp16_reload_beam5_tta_cos"] = float(b5_cos)
    config_payload["fp16_reload_beam5_tta_metrics"] = b5_corp
    _save_run_metadata(run_dir, history, config_payload)

    n_train_p = sum(p.numel() for p in backbone_params + head_params) / 1e6
    n_tot_p = sum(p.numel() for p in system.parameters()) / 1e6
    stage_label = "stage3_e2e" if args.stage == 3 else "stage4_scst"
    _append_summary_row(
        args.work_dir / "experiment_summary.csv",
        {
            "exp_name": args.exp_name,
            "stage": stage_label,
            "backbones": str(system.encoder_cfg.get("backbone_name", "dual")),
            "fusion": system.fusion_type,
            "decoder": f"{system.decoder_cfg['arch_kind']}(d={system.decoder.d_model})",
            "tokenizer": tok.kind,
            "vocab_size": tok.vocab_size,
            "lm_init": "resumed",
            "decode_mode": "beam3(lp=0.7)",
            "val_minilm_cos": f"{best_cos:.6f}",
            "bleu1": f"{best_corp['bleu1']:.4f}",
            "bleu4": f"{best_corp['bleu4']:.4f}",
            "rouge_l": f"{best_corp['rouge_l']:.4f}",
            "cider_d": f"{best_corp['cider_d']:.4f}",
            "tfidf_cos": f"{best_corp['tfidf_cos']:.4f}",
            "trainable_params_M": f"{n_train_p:.2f}",
            "total_params_M": f"{n_tot_p:.2f}",
            "elapsed_s": f"{elapsed:.1f}",
        },
    )
    _append_summary_row(
        args.work_dir / "experiment_summary.csv",
        {
            "exp_name": args.exp_name + "_beam5_tta",
            "stage": stage_label,
            "backbones": str(system.encoder_cfg.get("backbone_name", "dual")),
            "fusion": system.fusion_type,
            "decoder": f"{system.decoder_cfg['arch_kind']}(d={system.decoder.d_model})",
            "tokenizer": tok.kind,
            "vocab_size": tok.vocab_size,
            "lm_init": "resumed",
            "decode_mode": "beam5+tta_hflip",
            "val_minilm_cos": f"{b5_cos:.6f}",
            "bleu1": f"{b5_corp['bleu1']:.4f}",
            "bleu4": f"{b5_corp['bleu4']:.4f}",
            "rouge_l": f"{b5_corp['rouge_l']:.4f}",
            "cider_d": f"{b5_corp['cider_d']:.4f}",
            "tfidf_cos": f"{b5_corp['tfidf_cos']:.4f}",
            "trainable_params_M": f"{n_train_p:.2f}",
            "total_params_M": f"{n_tot_p:.2f}",
            "elapsed_s": f"{elapsed:.1f}",
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--work-dir", type=Path, help="Directory for feature caches and experiment outputs")
    parser.add_argument("--exp-name", type=str, required=True)
    parser.add_argument("--stage", type=int, choices=[2, 3, 4], default=2)
    parser.add_argument("--backbones", nargs="+", default=["convnext_tiny:224"])
    parser.add_argument("--fusion", type=str, default="single", choices=["single", "concat_dual", "gated_dual"])
    parser.add_argument("--decoder-kind", type=str, default="transformer", choices=["transformer", "lstm"])
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--n-heads", type=int, default=6)
    parser.add_argument("--pos-type", type=str, default="rope", choices=["rope", "learned"])
    parser.add_argument("--ffn-type", type=str, default="swiglu", choices=["swiglu", "gelu"])
    parser.add_argument("--gated-cross-attn", action="store_true")
    parser.add_argument("--no-gated-cross-attn", dest="gated_cross_attn", action="store_false")
    parser.set_defaults(gated_cross_attn=True)

    parser.add_argument("--tok-kind", type=str, default="word", choices=["word", "bpe"])
    parser.add_argument("--min-freq", type=int, default=1)
    parser.add_argument("--lm-init", type=str, default="")
    parser.add_argument("--use-hflip", action="store_true")
    parser.add_argument("--no-hflip", dest="use_hflip", action="store_false")
    parser.set_defaults(use_hflip=True)

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--lr-backbone", type=float, default=1.5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--drop-path", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--ema-decay", type=float, default=0.998)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)

    # Stage 3 / 4 options
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--unfreeze-1", type=int, default=2)
    parser.add_argument("--unfreeze-2", type=int, default=1)
    parser.add_argument("--raw-image-size", type=int, default=288)
    parser.add_argument("--override-backbone-size", type=int, default=0)
    args = parser.parse_args()
    args.work_dir = args.work_dir or args.data_root / "experiments"

    set_seed(args.seed)
    minilm_eval = MiniLMSimilarityEvaluator(args.data_root / "Text_Embedding_Model", args.data_root / "Validation_Labels.csv")
    tr_df = pd.read_csv(args.data_root / "Training_Labels.csv")
    corpus_eval = CorpusTextMetrics(tr_df["description"])

    if args.stage == 2:
        run_stage2(args, args.data_root, minilm_eval, corpus_eval)
    else:
        run_stage3_or_4(args, args.data_root, minilm_eval, corpus_eval)


if __name__ == "__main__":
    main()
