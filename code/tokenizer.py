"""From-scratch tokenizers fitted strictly on the training captions."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]
PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN = SPECIAL_TOKENS
PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3

_WORD_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\s]")


def normalize_caption_text(text: str) -> str:
    """Clean whitespace and ensure consistent lowercase caption formatting."""
    text = re.sub(r"\s+", " ", text.strip().lower())
    text = text.replace(" .", ".").replace(" ,", ",")
    text = re.sub(r"\.{2,}", ".", text)
    if not text:
        return "an image."
    if not text.endswith((".", "!", "?")):
        text = text + "."
    return text


class WordTokenizer:
    """Word-level tokenizer built strictly from training caption frequencies."""

    kind = "word"

    def __init__(
        self,
        itos: List[str],
        min_freq: int = 1,
    ) -> None:
        self.itos = list(itos)
        self.stoi: Dict[str, int] = {tok: idx for idx, tok in enumerate(self.itos)}
        self.min_freq = int(min_freq)
        self.pad_id = self.stoi[PAD_TOKEN]
        self.bos_id = self.stoi[BOS_TOKEN]
        self.eos_id = self.stoi[EOS_TOKEN]
        self.unk_id = self.stoi[UNK_TOKEN]

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @staticmethod
    def tokenize(text: str) -> List[str]:
        return _WORD_PATTERN.findall(text.lower().strip())

    @classmethod
    def fit(cls, texts: Iterable[str], min_freq: int = 1) -> "WordTokenizer":
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(cls.tokenize(str(text)))
        tokens = [
            tok
            for tok, freq in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
            if freq >= min_freq and tok not in SPECIAL_TOKENS
        ]
        return cls(itos=SPECIAL_TOKENS + tokens, min_freq=min_freq)

    def encode(
        self,
        text: str,
        add_bos: bool = True,
        add_eos: bool = True,
        max_len: Optional[int] = None,
    ) -> List[int]:
        ids = [self.stoi.get(tok, self.unk_id) for tok in self.tokenize(text)]
        if max_len is not None:
            reserve = int(add_bos) + int(add_eos)
            ids = ids[: max(1, max_len - reserve)]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        tokens: List[str] = []
        for idx in ids:
            idx = int(idx)
            if idx == self.eos_id:
                break
            if idx in (self.pad_id, self.bos_id, self.unk_id):
                continue
            if 0 <= idx < len(self.itos):
                tokens.append(self.itos[idx])
        return normalize_caption_text(" ".join(tokens))

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "min_freq": self.min_freq,
            "itos": self.itos,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "WordTokenizer":
        return cls(itos=list(data["itos"]), min_freq=int(data.get("min_freq", 1)))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


class BPETokenizer:
    """From-scratch ByteLevel BPE tokenizer trained solely on training captions."""

    kind = "bpe"

    def __init__(self, tokenizer: Tokenizer, target_vocab_size: int = 2048) -> None:
        self.tokenizer = tokenizer
        self.target_vocab_size = int(target_vocab_size)
        self.pad_id = self.tokenizer.token_to_id(PAD_TOKEN)
        self.bos_id = self.tokenizer.token_to_id(BOS_TOKEN)
        self.eos_id = self.tokenizer.token_to_id(EOS_TOKEN)
        self.unk_id = self.tokenizer.token_to_id(UNK_TOKEN)

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    @classmethod
    def fit(cls, texts: Iterable[str], vocab_size: int = 2048) -> "BPETokenizer":
        tok = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        cleaned = [re.sub(r"\s+", " ", str(t).strip().lower()) for t in texts]
        tok.train_from_iterator(cleaned, trainer=trainer)
        return cls(tokenizer=tok, target_vocab_size=vocab_size)

    def encode(
        self,
        text: str,
        add_bos: bool = True,
        add_eos: bool = True,
        max_len: Optional[int] = None,
    ) -> List[int]:
        cleaned = re.sub(r"\s+", " ", text.strip().lower())
        ids = self.tokenizer.encode(cleaned).ids
        if max_len is not None:
            reserve = int(add_bos) + int(add_eos)
            ids = ids[: max(1, max_len - reserve)]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        filtered: List[int] = []
        for idx in ids:
            idx = int(idx)
            if idx == self.eos_id:
                break
            if idx in (self.pad_id, self.bos_id, self.unk_id):
                continue
            filtered.append(idx)
        decoded = self.tokenizer.decode(filtered, skip_special_tokens=True)
        return normalize_caption_text(decoded)

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "target_vocab_size": self.target_vocab_size,
            "tokenizer_json": self.tokenizer.to_str(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BPETokenizer":
        tok = Tokenizer.from_str(data["tokenizer_json"])
        return cls(tokenizer=tok, target_vocab_size=int(data.get("target_vocab_size", tok.get_vocab_size())))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def build_tokenizer(kind: str, train_texts: Iterable[str], min_freq: int = 1, bpe_vocab_size: int = 2048):
    if kind == "word":
        return WordTokenizer.fit(train_texts, min_freq=min_freq)
    if kind == "bpe":
        return BPETokenizer.fit(train_texts, vocab_size=bpe_vocab_size)
    raise ValueError(f"Unknown tokenizer kind: {kind}")


def tokenizer_from_dict(data: dict):
    kind = data.get("kind", "word")
    if kind == "word":
        return WordTokenizer.from_dict(data)
    if kind == "bpe":
        return BPETokenizer.from_dict(data)
    raise ValueError(f"Unknown tokenizer kind in checkpoint: {kind}")
