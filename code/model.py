"""Unified captioning system, ensemble wrapper, vectorized decoding, and offline checkpoint I/O."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from decoders import build_decoder
from encoders import build_encoder
from fusion import build_fusion
from metrics import CorpusTextMetrics
from tokenizer import tokenizer_from_dict


class ImageCaptioningSystem(nn.Module):
    """Complete end-to-end Image Captioning model (Encoder + Fusion + From-Scratch Decoder)."""

    def __init__(
        self,
        encoder: nn.Module,
        fusion: nn.Module,
        decoder: nn.Module,
        tokenizer,
        encoder_cfg: dict,
        fusion_type: str,
        decoder_cfg: dict,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.fusion = fusion
        self.decoder = decoder
        self.tokenizer = tokenizer
        self.encoder_cfg = encoder_cfg
        self.fusion_type = fusion_type
        self.decoder_cfg = decoder_cfg

    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(images)
        return self.fusion(feats)

    def encode_features(self, cached_feats: dict) -> torch.Tensor:
        return self.fusion(cached_feats)

    def forward(self, inputs: torch.Tensor | dict, input_ids: torch.Tensor) -> torch.Tensor:
        if isinstance(inputs, dict):
            vis_mem = self.encode_features(inputs)
        else:
            vis_mem = self.encode_images(inputs)
        return self.decoder(input_ids=input_ids, visual_memory=vis_mem)

    def get_arch_config(self) -> dict:
        return {
            "arch_type": "single_system",
            "encoder_cfg": self.encoder.meta(),
            "fusion_type": self.fusion_type,
            "decoder_cfg": self.decoder.get_config(),
            "d_model": self.decoder.d_model,
        }


class EnsembleCaptioningSystem(nn.Module):
    """Probability-space ensemble of multiple trained ImageCaptioningSystem branches."""

    def __init__(self, branches: List[ImageCaptioningSystem], weights: Optional[List[float]] = None) -> None:
        super().__init__()
        self.branches = nn.ModuleList(branches)
        self.tokenizer = branches[0].tokenizer
        if weights is None:
            weights = [1.0 / len(branches)] * len(branches)
        total = sum(weights)
        self.weights = [float(w / total) for w in weights]

    def encode_all(self, images: torch.Tensor, tta_hflip: bool = False) -> List[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        mems = []
        flipped = torch.flip(images, dims=[-1]) if tta_hflip else None
        for branch in self.branches:
            m_orig = branch.encode_images(images)
            m_flip = branch.encode_images(flipped) if flipped is not None else None
            mems.append((m_orig, m_flip))
        return mems

    def get_arch_config(self) -> dict:
        return {
            "arch_type": "ensemble_system",
            "weights": self.weights,
            "branches": [b.get_arch_config() for b in self.branches],
        }


def _step_log_probs(
    system: ImageCaptioningSystem | EnsembleCaptioningSystem,
    mems: List[Tuple[torch.Tensor, Optional[torch.Tensor]]],
    seqs: torch.Tensor,
    beam_repeat: int = 1,
) -> torch.Tensor:
    """Compute ensemble + TTA averaged next-token log-probabilities for (B * beam_repeat, T)."""
    branches = system.branches if isinstance(system, EnsembleCaptioningSystem) else [system]
    weights = system.weights if isinstance(system, EnsembleCaptioningSystem) else [1.0]

    probs_accum = None
    for branch, w, (m_orig, m_flip) in zip(branches, weights, mems):
        if beam_repeat > 1:
            mo = m_orig.repeat_interleave(beam_repeat, dim=0)
        else:
            mo = m_orig
        logits_o = branch.decoder(seqs, visual_memory=mo)[:, -1, :].float()
        probs = F.softmax(logits_o, dim=-1)

        if m_flip is not None:
            mf = m_flip.repeat_interleave(beam_repeat, dim=0) if beam_repeat > 1 else m_flip
            logits_f = branch.decoder(seqs, visual_memory=mf)[:, -1, :].float()
            probs = 0.5 * (probs + F.softmax(logits_f, dim=-1))

        probs_accum = probs * w if probs_accum is None else probs_accum + probs * w

    return torch.log(probs_accum.clamp_min(1e-12))


def _prepare_mems(
    system: ImageCaptioningSystem | EnsembleCaptioningSystem,
    inputs: torch.Tensor | dict,
    tta_hflip: bool = False,
) -> List[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    if isinstance(system, EnsembleCaptioningSystem):
        if not isinstance(inputs, torch.Tensor):
            raise ValueError("EnsembleCaptioningSystem requires raw image tensors.")
        return system.encode_all(inputs, tta_hflip=tta_hflip)
    if isinstance(inputs, dict):
        return [(system.encode_features(inputs), None)]
    m_orig = system.encode_images(inputs)
    m_flip = system.encode_images(torch.flip(inputs, dims=[-1])) if tta_hflip else None
    return [(m_orig, m_flip)]


@torch.inference_mode()
def generate_captions(
    system: ImageCaptioningSystem | EnsembleCaptioningSystem,
    inputs: torch.Tensor | dict,
    beam_size: int = 1,
    max_len: int = 30,
    min_len: int = 4,
    length_penalty: float = 0.7,
    no_repeat_ngram_size: int = 3,
    tta_hflip: bool = False,
    mbr_metrics: Optional[CorpusTextMetrics] = None,
    mbr_temp: float = 0.3,
) -> List[str]:
    """Unified vectorized Greedy, Beam Search, TTA-HFlip, and MBR caption decoder."""
    tok = system.tokenizer
    pad_id, bos_id, eos_id, unk_id = tok.pad_id, tok.bos_id, tok.eos_id, tok.unk_id
    mems = _prepare_mems(system, inputs, tta_hflip=tta_hflip)
    bsz = mems[0][0].shape[0]
    device = mems[0][0].device
    vocab_size = tok.vocab_size

    if beam_size <= 1:
        seqs = torch.full((bsz, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)
        for step in range(max_len):
            log_p = _step_log_probs(system, mems, seqs, beam_repeat=1)
            log_p[:, pad_id] = -1e9
            log_p[:, bos_id] = -1e9
            log_p[:, unk_id] = -1e9
            if step < min_len:
                log_p[:, eos_id] = -1e9
            if no_repeat_ngram_size > 1 and seqs.shape[1] >= no_repeat_ngram_size:
                n_m1 = no_repeat_ngram_size - 1
                seq_list = seqs.tolist()
                for b in range(bsz):
                    if finished[b]:
                        continue
                    row = seq_list[b]
                    prefix = tuple(row[-n_m1:])
                    for j in range(len(row) - n_m1):
                        if tuple(row[j : j + n_m1]) == prefix:
                            log_p[b, row[j + n_m1]] = -1e9

            next_tok = log_p.argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, pad_id), next_tok)
            seqs = torch.cat([seqs, next_tok.unsqueeze(1)], dim=1)
            finished = finished | next_tok.eq(eos_id)
            if finished.all():
                break
        return [tok.decode(row) for row in seqs.tolist()]

    # Vectorized Beam Search
    k = int(beam_size)
    init_seq = torch.full((bsz, 1), bos_id, dtype=torch.long, device=device)
    log_p0 = _step_log_probs(system, mems, init_seq, beam_repeat=1)
    log_p0[:, pad_id] = -1e9
    log_p0[:, bos_id] = -1e9
    log_p0[:, unk_id] = -1e9
    if min_len > 0:
        log_p0[:, eos_id] = -1e9

    top_scores, top_idx = log_p0.topk(k, dim=-1)  # (B, K)
    seqs = torch.cat([init_seq.repeat_interleave(k, dim=0), top_idx.reshape(-1, 1)], dim=1)  # (B*K, 2)
    beam_scores = top_scores  # (B, K)
    finished = top_idx.eq(eos_id)  # (B, K)
    lengths = torch.ones((bsz, k), dtype=torch.long, device=device)

    for step in range(1, max_len):
        if finished.all():
            break
        log_p = _step_log_probs(system, mems, seqs, beam_repeat=k).view(bsz, k, vocab_size)

        # Mask invalid tokens for unfinished beams
        log_p[:, :, pad_id] = -1e9
        log_p[:, :, bos_id] = -1e9
        log_p[:, :, unk_id] = -1e9
        if step < min_len:
            log_p[:, :, eos_id] = -1e9

        if no_repeat_ngram_size > 1 and seqs.shape[1] >= no_repeat_ngram_size:
            n_m1 = no_repeat_ngram_size - 1
            seq_list = seqs.view(bsz, k, -1).tolist()
            for b in range(bsz):
                for j_beam in range(k):
                    if finished[b, j_beam]:
                        continue
                    row = seq_list[b][j_beam]
                    prefix = tuple(row[-n_m1:])
                    for pos in range(len(row) - n_m1):
                        if tuple(row[pos : pos + n_m1]) == prefix:
                            log_p[b, j_beam, row[pos + n_m1]] = -1e9

        # Finished beams can only emit <pad> with 0 delta score
        if finished.any():
            fin_scores = torch.full((vocab_size,), -1e9, device=device, dtype=log_p.dtype)
            fin_scores[pad_id] = 0.0
            log_p = torch.where(finished.unsqueeze(-1), fin_scores.view(1, 1, vocab_size), log_p)

        cand_scores = beam_scores.unsqueeze(-1) + log_p  # (B, K, V)
        cand_flat = cand_scores.view(bsz, k * vocab_size)
        best_scores, best_flat_idx = cand_flat.topk(k, dim=-1)

        beam_idx = best_flat_idx // vocab_size
        tok_idx = best_flat_idx % vocab_size

        seqs_bk = seqs.view(bsz, k, -1)
        gather_idx = beam_idx.unsqueeze(-1).expand(-1, -1, seqs_bk.shape[-1])
        selected_seqs = seqs_bk.gather(1, gather_idx)
        seqs = torch.cat([selected_seqs, tok_idx.unsqueeze(-1)], dim=-1).view(bsz * k, -1)

        prev_fin = finished.gather(1, beam_idx)
        prev_len = lengths.gather(1, beam_idx)
        lengths = torch.where(prev_fin, prev_len, prev_len + 1)
        finished = prev_fin | tok_idx.eq(eos_id)
        beam_scores = best_scores

    # Length penalty ranking
    lp = ((5.0 + lengths.float()) / 6.0) ** float(length_penalty)
    norm_scores = beam_scores / lp  # (B, K)
    seqs_bk = seqs.view(bsz, k, -1).tolist()

    if mbr_metrics is None:
        best_beam = norm_scores.argmax(dim=-1).tolist()
        return [tok.decode(seqs_bk[b][best_beam[b]]) for b in range(bsz)]

    # Minimum Bayes Risk consensus reranking among top-K beams
    weights = F.softmax(norm_scores / max(1e-4, float(mbr_temp)), dim=-1).cpu().tolist()
    results: List[str] = []
    for b in range(bsz):
        cands = [tok.decode(seqs_bk[b][i]) for i in range(k)]
        best_idx = 0
        best_util = -1e9
        for i in range(k):
            util = 0.0
            for j in range(k):
                cd, tf = mbr_metrics.pair_cider_and_tfidf(cands[i], cands[j])
                util += weights[b][j] * (0.5 * (cd / 10.0) + 0.5 * tf)
            if util > best_util:
                best_util = util
                best_idx = i
        results.append(cands[best_idx])
    return results


def export_final_checkpoint(
    system: ImageCaptioningSystem | EnsembleCaptioningSystem,
    save_path: str | Path,
    decode_kwargs: dict,
    use_fp16_weights: bool = True,
    idf_state: Optional[dict] = None,
) -> int:
    """Save self-contained checkpoint (< 200,000,000 bytes) with embedded config and tokenizer."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    raw_sd = system.state_dict()
    packed_sd = {}
    for k, v in raw_sd.items():
        if use_fp16_weights and v.is_floating_point():
            packed_sd[k] = v.detach().cpu().half()
        else:
            packed_sd[k] = v.detach().cpu()

    payload = {
        "arch_config": system.get_arch_config(),
        "tokenizer": system.tokenizer.to_dict(),
        "decode_kwargs": dict(decode_kwargs),
        "idf_state": idf_state,
        "state_dict": packed_sd,
    }
    torch.save(payload, save_path)
    size_bytes = os.path.getsize(save_path)
    if size_bytes >= 200_000_000:
        raise RuntimeError(
            f"Checkpoint {save_path} is {size_bytes:,} bytes (>= 200,000,000 byte limit)!"
        )
    return size_bytes


def _build_single_from_cfg(
    cfg: dict,
    tokenizer,
    pretrained: bool = False,
    state_dict_hint: Optional[dict] = None,
) -> ImageCaptioningSystem:
    encoder = build_encoder(cfg["encoder_cfg"], pretrained=pretrained)
    enc_meta = encoder.meta()
    if state_dict_hint is not None and "fusion.pos_embed_2d" in state_dict_hint and not enc_meta.get("is_dual", False):
        h_p, w_p = state_dict_hint["fusion.pos_embed_2d"].shape[1:3]
        enc_meta["grid_hw"] = (int(h_p), int(w_p))
    fusion = build_fusion(
        fusion_type=cfg["fusion_type"],
        d_model=cfg["d_model"],
        encoder_meta=enc_meta,
        dropout=cfg["decoder_cfg"].get("dropout", 0.1),
    )
    decoder = build_decoder(cfg["decoder_cfg"])
    return ImageCaptioningSystem(
        encoder=encoder,
        fusion=fusion,
        decoder=decoder,
        tokenizer=tokenizer,
        encoder_cfg=cfg["encoder_cfg"],
        fusion_type=cfg["fusion_type"],
        decoder_cfg=cfg["decoder_cfg"],
    )


def load_final_checkpoint(
    ckpt_path: str | Path,
    device: Optional[torch.device] = None,
) -> Tuple[ImageCaptioningSystem | EnsembleCaptioningSystem, dict, Optional[CorpusTextMetrics]]:
    """Reconstruct complete captioning system 100% offline from a saved checkpoint."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    tokenizer = tokenizer_from_dict(payload["tokenizer"])
    arch_cfg = payload["arch_config"]
    sd = payload["state_dict"]

    if arch_cfg["arch_type"] == "ensemble_system":
        branches = []
        for idx, b_cfg in enumerate(arch_cfg["branches"]):
            prefix = f"branches.{idx}."
            b_sd = {k[len(prefix) :]: v for k, v in sd.items() if k.startswith(prefix)}
            branches.append(_build_single_from_cfg(b_cfg, tokenizer, pretrained=False, state_dict_hint=b_sd))
        system: ImageCaptioningSystem | EnsembleCaptioningSystem = EnsembleCaptioningSystem(
            branches=branches, weights=arch_cfg["weights"]
        )
    else:
        system = _build_single_from_cfg(arch_cfg, tokenizer, pretrained=False, state_dict_hint=sd)

    system.load_state_dict(sd, strict=True)
    system.to(device)
    system.eval()
    mbr_metrics = CorpusTextMetrics.from_state_dict(payload["idf_state"]) if payload.get("idf_state") else None
    return system, payload.get("decode_kwargs", {}), mbr_metrics
