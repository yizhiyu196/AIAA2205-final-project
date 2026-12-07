"""Stage-1 standalone training of our from-scratch CustomTransformerDecoder on Training_Labels.csv."""

from __future__ import annotations

import ssl_fix  # noqa: F401
import argparse
import json
import math
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import TextOnlyDataset, collate_text_batch
from decoders import CustomTransformerDecoder
from tokenizer import build_tokenizer


def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def evaluate_lm(model: CustomTransformerDecoder, loader: DataLoader, pad_id: int, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for seqs in loader:
        seqs = seqs.to(device)
        inp = seqs[:, :-1]
        tgt = seqs[:, 1:]
        logits = model(inp, visual_memory=None, pad_mask=inp.eq(pad_id))
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            tgt.reshape(-1),
            ignore_index=pad_id,
            reduction="sum",
        )
        n_tok = int(tgt.ne(pad_id).sum().item())
        total_loss += float(loss.item())
        total_tokens += n_tok
    avg_nll = total_loss / max(1, total_tokens)
    return avg_nll, math.exp(min(20.0, avg_nll))


@torch.inference_mode()
def sample_unconditional(model: CustomTransformerDecoder, tokenizer, n_samples: int = 10, max_len: int = 24, temp: float = 0.85, device: torch.device = torch.device("cuda")) -> list[str]:
    model.eval()
    seqs = torch.full((n_samples, 1), tokenizer.bos_id, dtype=torch.long, device=device)
    finished = torch.zeros(n_samples, dtype=torch.bool, device=device)
    for step in range(max_len):
        logits = model(seqs, visual_memory=None)[:, -1, :].float() / temp
        logits[:, tokenizer.pad_id] = -1e9
        logits[:, tokenizer.bos_id] = -1e9
        logits[:, tokenizer.unk_id] = -1e9
        if step < 4:
            logits[:, tokenizer.eos_id] = -1e9
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1).squeeze(-1)
        nxt = torch.where(finished, torch.full_like(nxt, tokenizer.pad_id), nxt)
        seqs = torch.cat([seqs, nxt.unsqueeze(1)], dim=1)
        finished = finished | nxt.eq(tokenizer.eos_id)
        if finished.all():
            break
    return [tokenizer.decode(row) for row in seqs.tolist()]


def train_text_lm(
    data_root: Path,
    save_path: Path,
    tok_kind: str = "word",
    min_freq: int = 1,
    d_model: int = 384,
    n_layers: int = 4,
    n_heads: int = 6,
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 5e-4,
    seed: int = 42,
) -> dict:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_df = pd.read_csv(data_root / "Training_Labels.csv")
    tokenizer = build_tokenizer(tok_kind, tr_df["description"], min_freq=min_freq, bpe_vocab_size=2048)

    tr_ds = TextOnlyDataset(data_root / "Training_Labels.csv", tokenizer, max_seq_len=36)
    va_ds = TextOnlyDataset(data_root / "Validation_Labels.csv", tokenizer, max_seq_len=36)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_text_batch)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_text_batch)

    model = CustomTransformerDecoder(
        vocab_size=tokenizer.vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        dropout=0.15,
        drop_path=0.05,
        pos_type="rope",
        ffn_type="swiglu",
        gated_cross_attn=True,
        max_seq_len=64,
        pad_id=tokenizer.pad_id,
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
        unk_id=tokenizer.unk_id,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02, betas=(0.9, 0.98))
    total_steps = epochs * len(tr_loader)
    warmup_steps = 2 * len(tr_loader)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val_nll = 1e9
    best_state = None
    history = []
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_tok = 0
        for seqs in tr_loader:
            seqs = seqs.to(device)
            inp = seqs[:, :-1]
            tgt = seqs[:, 1:]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(inp, visual_memory=None, pad_mask=inp.eq(tokenizer.pad_id))
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    tgt.reshape(-1),
                    ignore_index=tokenizer.pad_id,
                    label_smoothing=0.05,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            n_t = int(tgt.ne(tokenizer.pad_id).sum().item())
            ep_loss += float(loss.item()) * n_t
            ep_tok += n_t

        val_nll, val_ppl = evaluate_lm(model, va_loader, tokenizer.pad_id, device)
        tr_nll = ep_loss / max(1, ep_tok)
        history.append({"epoch": ep, "train_loss": tr_nll, "val_nll": val_nll, "val_ppl": val_ppl})
        if val_nll < best_val_nll:
            best_val_nll = val_nll
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 5, 10, 15, 20, epochs):
            print(f"[LM Ep {ep:02d}/{epochs}] train_loss={tr_nll:.4f} | val_nll={val_nll:.4f} | val_ppl={val_ppl:.2f}")

    model.load_state_dict(best_state)
    samples = sample_unconditional(model, tokenizer, n_samples=10, device=device)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "decoder_cfg": model.get_config(),
            "tokenizer": tokenizer.to_dict(),
            "best_val_nll": best_val_nll,
            "best_val_ppl": math.exp(min(20.0, best_val_nll)),
            "samples": samples,
            "history": history,
            "state_dict": best_state,
        },
        save_path,
    )
    elapsed = time.time() - t0
    print(f"Saved Stage-1 Text Decoder to {save_path} in {elapsed:.1f}s | best val PPL={math.exp(best_val_nll):.2f}")
    print("Sample unconditional domain captions:")
    for s in samples[:5]:
        print("  -", s)
    return {"best_val_nll": best_val_nll, "best_val_ppl": math.exp(best_val_nll), "samples": samples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path(r"c:\Users\31132\Desktop\final project-2\AIAA2205Project"))
    parser.add_argument("--save-path", type=Path, default=None)
    parser.add_argument("--tok-kind", type=str, default="word")
    parser.add_argument("--min-freq", type=int, default=1)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--n-heads", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()
    out_path = args.save_path or (args.data_root / "model" / "text_decoder_pretrained.pt")
    train_text_lm(
        data_root=args.data_root,
        save_path=out_path,
        tok_kind=args.tok_kind,
        min_freq=args.min_freq,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        epochs=args.epochs,
    )
