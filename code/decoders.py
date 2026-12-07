"""From-scratch text decoders (Bahdanau LSTM and Custom SwiGLU-RoPE Transformer)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep)
        return x * rand.div(keep)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 128, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos_cached.shape[0]:
            t = torch.arange(seq_len, device=device, dtype=torch.float32)
            freqs = torch.outer(t, self.inv_freq.to(device))
            emb = torch.cat([freqs, freqs], dim=-1)
            return emb.cos().to(dtype), emb.sin().to(dtype)
        return (
            self.cos_cached[:seq_len].to(device=device, dtype=dtype),
            self.sin_cached[:seq_len].to(device=device, dtype=dtype),
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # q, k: (B, H, T, D_h); cos, sin: (T, D_h)
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1, use_rope: bool = True, max_seq_len: int = 128) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = float(dropout)
        self.resid_drop = nn.Dropout(dropout)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len) if use_rope else None

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, T, D_h)
        if self.rope is not None:
            cos, sin = self.rope(seq_len, x.device, q.dtype)
            q, k = _apply_rope(q, k, cos, sin)

        attn_mask = None
        if key_padding_mask is not None:
            # Causal mask + padding mask -> additive float mask for SDPA (avoid 0 * -inf = NaN)
            causal_bool = torch.triu(
                torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool), diagonal=1
            )
            combined_mask = causal_bool.unsqueeze(0).unsqueeze(0) | key_padding_mask[:, None, None, :]
            # Always keep position 0 (<bos>) unmasked if key_padding_mask[b, 0] somehow were True
            attn_mask = torch.zeros((bsz, 1, seq_len, seq_len), device=x.device, dtype=q.dtype)
            attn_mask = attn_mask.masked_fill(combined_mask, float("-inf"))
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=self.attn_drop if self.training else 0.0, is_causal=False
            )
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=self.attn_drop if self.training else 0.0, is_causal=True
            )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.resid_drop(self.out_proj(out))


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = float(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        mem_len = memory.shape[1]
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(memory).view(bsz, mem_len, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=self.attn_drop if self.training else 0.0, is_causal=False
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.resid_drop(self.out_proj(out))


class FeedForward(nn.Module):
    def __init__(self, d_model: int, ffn_type: str = "swiglu", dropout: float = 0.1) -> None:
        super().__init__()
        self.ffn_type = ffn_type
        if ffn_type == "swiglu":
            hidden = int(math.ceil((8 * d_model / 3) / 64) * 64)
            self.w_gate_up = nn.Linear(d_model, 2 * hidden, bias=False)
            self.w_down = nn.Linear(hidden, d_model, bias=False)
        else:
            hidden = 4 * d_model
            self.w_up = nn.Linear(d_model, hidden)
            self.w_down = nn.Linear(hidden, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ffn_type == "swiglu":
            gate, up = self.w_gate_up(x).chunk(2, dim=-1)
            return self.drop(self.w_down(F.silu(gate) * up))
        return self.drop(self.w_down(F.gelu(self.w_up(x))))


class TransformerDecoderBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        drop_path: float = 0.0,
        use_rope: bool = True,
        ffn_type: str = "swiglu",
        gated_cross_attn: bool = True,
        max_seq_len: int = 128,
    ) -> None:
        super().__init__()
        norm_cls = RMSNorm if (use_rope or ffn_type == "swiglu") else nn.LayerNorm
        self.norm1 = norm_cls(d_model)
        self.self_attn = MultiHeadSelfAttention(
            d_model, n_heads, dropout=dropout, use_rope=use_rope, max_seq_len=max_seq_len
        )
        self.drop_path1 = DropPath(drop_path)

        self.norm_cross_q = norm_cls(d_model)
        self.norm_cross_kv = norm_cls(d_model)
        self.cross_attn = MultiHeadCrossAttention(d_model, n_heads, dropout=dropout)
        self.drop_path_cross = DropPath(drop_path)
        self.gated_cross_attn = gated_cross_attn
        if gated_cross_attn:
            self.cross_gate = nn.Parameter(torch.full((1, 1, d_model), 0.25))

        self.norm2 = norm_cls(d_model)
        self.ffn = FeedForward(d_model, ffn_type=ffn_type, dropout=dropout)
        self.drop_path2 = DropPath(drop_path)

    def forward(
        self,
        x: torch.Tensor,
        visual_memory: Optional[torch.Tensor] = None,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.drop_path1(self.self_attn(self.norm1(x), key_padding_mask=pad_mask))
        if visual_memory is not None:
            ca = self.cross_attn(self.norm_cross_q(x), self.norm_cross_kv(visual_memory))
            if self.gated_cross_attn:
                ca = torch.tanh(self.cross_gate) * ca
            x = x + self.drop_path_cross(ca)
        x = x + self.drop_path2(self.ffn(self.norm2(x)))
        return x


class CustomTransformerDecoder(nn.Module):
    """From-scratch Transformer caption decoder supporting Stage-1 LM pretraining and visual cross-attention."""

    arch_kind = "transformer"

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 384,
        n_layers: int = 4,
        n_heads: int = 6,
        dropout: float = 0.15,
        drop_path: float = 0.05,
        pos_type: str = "rope",
        ffn_type: str = "swiglu",
        gated_cross_attn: bool = True,
        max_seq_len: int = 64,
        pad_id: int = 0,
        bos_id: int = 1,
        eos_id: int = 2,
        unk_id: int = 3,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.dropout_rate = float(dropout)
        self.drop_path_rate = float(drop_path)
        self.pos_type = pos_type
        self.ffn_type = ffn_type
        self.gated_cross_attn = bool(gated_cross_attn)
        self.max_seq_len = int(max_seq_len)
        self.pad_id = int(pad_id)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.unk_id = int(unk_id)

        use_rope = pos_type == "rope"
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = None if use_rope else nn.Embedding(max_seq_len, d_model)
        self.emb_drop = nn.Dropout(dropout)

        dpr = [x.item() for x in torch.linspace(0, drop_path, n_layers)]
        self.layers = nn.ModuleList(
            [
                TransformerDecoderBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    dropout=dropout,
                    drop_path=dpr[i],
                    use_rope=use_rope,
                    ffn_type=ffn_type,
                    gated_cross_attn=gated_cross_attn,
                    max_seq_len=max_seq_len,
                )
                for i in range(n_layers)
            ]
        )
        norm_cls = RMSNorm if (use_rope or ffn_type == "swiglu") else nn.LayerNorm
        self.final_norm = norm_cls(d_model)
        self.lm_bias = nn.Parameter(torch.zeros(vocab_size))
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def forward(
        self,
        input_ids: torch.Tensor,
        visual_memory: Optional[torch.Tensor] = None,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        x = self.tok_emb(input_ids) * math.sqrt(self.d_model)
        if self.pos_emb is not None:
            pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
            x = x + self.pos_emb(pos_ids)
        x = self.emb_drop(x)

        if pad_mask is None:
            pad_mask = input_ids.eq(self.pad_id)

        for layer in self.layers:
            x = layer(x, visual_memory=visual_memory, pad_mask=pad_mask)
        x = self.final_norm(x)
        logits = F.linear(x, self.tok_emb.weight, self.lm_bias)
        return logits

    def load_lm_weights(self, lm_state_dict: dict) -> Tuple[List[str], List[str]]:
        missing, unexpected = self.load_state_dict(lm_state_dict, strict=False)
        return missing, unexpected

    def get_config(self) -> dict:
        return {
            "arch_kind": self.arch_kind,
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "dropout": self.dropout_rate,
            "drop_path": self.drop_path_rate,
            "pos_type": self.pos_type,
            "ffn_type": self.ffn_type,
            "gated_cross_attn": self.gated_cross_attn,
            "max_seq_len": self.max_seq_len,
            "pad_id": self.pad_id,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "unk_id": self.unk_id,
        }


class BahdanauAttentionLSTMDecoder(nn.Module):
    """Classical 2-layer LSTM + additive spatial Bahdanau attention baseline decoder."""

    arch_kind = "lstm"

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 384,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        attn_dim: int = 256,
        dropout: float = 0.25,
        pad_id: int = 0,
        bos_id: int = 1,
        eos_id: int = 2,
        unk_id: int = 3,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.attn_dim = int(attn_dim)
        self.dropout_rate = float(dropout)
        self.pad_id = int(pad_id)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.unk_id = int(unk_id)

        self.tok_emb = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.emb_drop = nn.Dropout(dropout)
        self.init_h = nn.Linear(d_model, hidden_dim * 2)
        self.init_c = nn.Linear(d_model, hidden_dim * 2)

        self.attn_vis = nn.Linear(d_model, attn_dim, bias=False)
        self.attn_hid = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.attn_v = nn.Linear(attn_dim, 1, bias=False)

        self.lstm = nn.LSTM(
            input_size=embed_dim + d_model,
            hidden_size=hidden_dim,
            num_layers=2,
            dropout=dropout,
            batch_first=True,
        )
        self.out_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim + d_model + embed_dim, d_model),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(d_model, vocab_size),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        visual_memory: Optional[torch.Tensor] = None,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if visual_memory is None:
            raise ValueError("BahdanauAttentionLSTMDecoder requires visual_memory.")
        bsz, seq_len = input_ids.shape
        vis_mean = visual_memory.mean(dim=1)
        h = torch.tanh(self.init_h(vis_mean)).view(bsz, 2, self.hidden_dim).transpose(0, 1).contiguous()
        c = torch.tanh(self.init_c(vis_mean)).view(bsz, 2, self.hidden_dim).transpose(0, 1).contiguous()

        vis_proj = self.attn_vis(visual_memory)  # (B, S, A)
        embs = self.emb_drop(self.tok_emb(input_ids))  # (B, T, E)
        logits_steps = []
        for t in range(seq_len):
            h_top = h[-1]  # (B, H)
            scores = self.attn_v(torch.tanh(vis_proj + self.attn_hid(h_top).unsqueeze(1))).squeeze(-1)
            alpha = F.softmax(scores, dim=-1)
            ctx = torch.bmm(alpha.unsqueeze(1), visual_memory).squeeze(1)  # (B, D)
            emb_t = embs[:, t, :]
            lstm_in = torch.cat([emb_t, ctx], dim=-1).unsqueeze(1)
            out_t, (h, c) = self.lstm(lstm_in, (h, c))
            out_t = out_t.squeeze(1)
            step_logit = self.out_proj(torch.cat([out_t, ctx, emb_t], dim=-1))
            logits_steps.append(step_logit)
        return torch.stack(logits_steps, dim=1)

    def get_config(self) -> dict:
        return {
            "arch_kind": self.arch_kind,
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "embed_dim": self.embed_dim,
            "hidden_dim": self.hidden_dim,
            "attn_dim": self.attn_dim,
            "dropout": self.dropout_rate,
            "pad_id": self.pad_id,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "unk_id": self.unk_id,
        }


def build_decoder(decoder_cfg: dict) -> nn.Module:
    kind = decoder_cfg.get("arch_kind", "transformer")
    if kind == "lstm":
        return BahdanauAttentionLSTMDecoder(
            vocab_size=decoder_cfg["vocab_size"],
            d_model=decoder_cfg.get("d_model", 384),
            embed_dim=decoder_cfg.get("embed_dim", 256),
            hidden_dim=decoder_cfg.get("hidden_dim", 512),
            attn_dim=decoder_cfg.get("attn_dim", 256),
            dropout=decoder_cfg.get("dropout", 0.25),
            pad_id=decoder_cfg.get("pad_id", 0),
            bos_id=decoder_cfg.get("bos_id", 1),
            eos_id=decoder_cfg.get("eos_id", 2),
            unk_id=decoder_cfg.get("unk_id", 3),
        )
    return CustomTransformerDecoder(
        vocab_size=decoder_cfg["vocab_size"],
        d_model=decoder_cfg.get("d_model", 384),
        n_layers=decoder_cfg.get("n_layers", 4),
        n_heads=decoder_cfg.get("n_heads", 6),
        dropout=decoder_cfg.get("dropout", 0.15),
        drop_path=decoder_cfg.get("drop_path", 0.05),
        pos_type=decoder_cfg.get("pos_type", "rope"),
        ffn_type=decoder_cfg.get("ffn_type", "swiglu"),
        gated_cross_attn=decoder_cfg.get("gated_cross_attn", True),
        max_seq_len=decoder_cfg.get("max_seq_len", 64),
        pad_id=decoder_cfg.get("pad_id", 0),
        bos_id=decoder_cfg.get("bos_id", 1),
        eos_id=decoder_cfg.get("eos_id", 2),
        unk_id=decoder_cfg.get("unk_id", 3),
    )
