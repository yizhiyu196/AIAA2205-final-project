"""Evaluation metrics: official frozen all-MiniLM-L6-v2 similarity and corpus n-gram metrics."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


def _ngrams(tokens: Sequence[str], n: int) -> Counter[Tuple[str, ...]]:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _tokenize_eval(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


class MiniLMSimilarityEvaluator:
    """Exact implementation of the official validation cosine similarity metric."""

    def __init__(
        self,
        model_dir: str | Path,
        labels_csv: Optional[str | Path] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
        self.model = AutoModel.from_pretrained(self.model_dir, local_files_only=True)
        self.model.eval()
        self.model.to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.labels_df: Optional[pd.DataFrame] = None
        self.ref_emb_by_id: Dict[str, np.ndarray] = {}
        if labels_csv is not None:
            self.load_references(labels_csv)

    def load_references(self, labels_csv: str | Path) -> None:
        df = pd.read_csv(labels_csv)
        if list(df.columns) != ["image_filename", "description"]:
            raise ValueError(f"Unexpected label columns: {list(df.columns)}")
        df = df.assign(image_id=df["image_filename"].map(lambda v: Path(v).stem))
        if df["image_id"].duplicated().any():
            raise ValueError("Duplicate image IDs in reference labels.")
        self.labels_df = df[["image_id", "description"]].rename(columns={"description": "reference_description"})
        ref_embs = self.encode_texts(self.labels_df["reference_description"].tolist())
        self.ref_emb_by_id = {
            img_id: ref_embs[i] for i, img_id in enumerate(self.labels_df["image_id"].tolist())
        }

    @torch.inference_mode()
    def encode_texts(self, texts: List[str], batch_size: int = 128) -> np.ndarray:
        batches = []
        for start in range(0, len(texts), batch_size):
            tokens = self.tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=64,
                return_tensors="pt",
            )
            tokens = {k: v.to(self.device) for k, v in tokens.items()}
            hidden = self.model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
            batches.append(F.normalize(pooled.float(), p=2, dim=1).cpu())
        return torch.cat(batches, dim=0).numpy()

    def evaluate_predictions(
        self,
        image_ids: Sequence[str],
        descriptions: Sequence[str],
        return_per_image: bool = False,
    ) -> float | Tuple[float, np.ndarray, pd.DataFrame]:
        if self.labels_df is None:
            raise RuntimeError("Reference labels not loaded.")
        preds = pd.DataFrame({"image_id": list(image_ids), "predicted_description": list(descriptions)})
        if preds["image_id"].duplicated().any():
            raise ValueError("Duplicate image IDs in predictions.")
        if preds["predicted_description"].fillna("").str.strip().eq("").any():
            raise ValueError("Predictions contain blank descriptions.")

        merged = self.labels_df.merge(preds, on="image_id", how="inner", validate="one_to_one")
        if len(merged) != len(self.labels_df) or len(merged) != len(preds):
            raise ValueError(
                f"Prediction IDs mismatch: matched={len(merged)}, labels={len(self.labels_df)}, preds={len(preds)}"
            )

        pred_embs = self.encode_texts(merged["predicted_description"].tolist())
        ref_embs = np.stack([self.ref_emb_by_id[i] for i in merged["image_id"].tolist()], axis=0)
        if ref_embs.shape[1] != 384:
            raise ValueError(f"Expected 384-dim embeddings, got {ref_embs.shape}")
        per_image_cos = np.sum(ref_embs * pred_embs, axis=1)
        mean_cos = float(per_image_cos.mean())
        if return_per_image:
            return mean_cos, per_image_cos, merged
        return mean_cos


class CorpusTextMetrics:
    """Rule-compliant n-gram metrics (BLEU-4, ROUGE-L, CIDEr-D, TF-IDF cosine) using train IDF."""

    def __init__(self, train_texts: Iterable[str], sigma: float = 6.0) -> None:
        self.sigma = float(sigma)
        texts = list(train_texts)
        self.num_docs = max(1, len(texts))
        self.log_num_docs = math.log(float(self.num_docs))
        self.df: List[Dict[Tuple[str, ...], int]] = [defaultdict(int) for _ in range(4)]

        for s in texts:
            toks = _tokenize_eval(str(s))
            for n in range(1, 5):
                for ng in _ngrams(toks, n).keys():
                    self.df[n - 1][ng] += 1

    def state_dict(self) -> dict:
        return {
            "sigma": self.sigma,
            "num_docs": self.num_docs,
            "df": [dict(d) for d in self.df],
        }

    @classmethod
    def from_state_dict(cls, data: dict) -> "CorpusTextMetrics":
        obj = cls.__new__(cls)
        obj.sigma = float(data["sigma"])
        obj.num_docs = int(data["num_docs"])
        obj.log_num_docs = math.log(float(obj.num_docs))
        obj.df = [defaultdict(int, d) for d in data["df"]]
        return obj

    def _cider_vec(self, tokens: Sequence[str]) -> Tuple[List[Dict[Tuple[str, ...], float]], List[float]]:
        vecs: List[Dict[Tuple[str, ...], float]] = []
        norms: List[float] = []
        length = max(1, len(tokens))
        for n in range(1, 5):
            counts = _ngrams(tokens, n)
            vec: Dict[Tuple[str, ...], float] = {}
            sq = 0.0
            for ng, cnt in counts.items():
                df_val = self.df[n - 1].get(ng, 0)
                idf = max(0.0, self.log_num_docs - math.log(max(1.0, float(df_val))))
                w = (float(cnt) / length) * idf
                vec[ng] = w
                sq += w * w
            vecs.append(vec)
            norms.append(math.sqrt(sq))
        return vecs, norms

    def pair_cider_and_tfidf(self, cand_text: str, ref_text: str) -> Tuple[float, float]:
        cand_toks = _tokenize_eval(cand_text)
        ref_toks = _tokenize_eval(ref_text)
        if not cand_toks or not ref_toks:
            return 0.0, 0.0

        c_vecs, c_norms = self._cider_vec(cand_toks)
        r_vecs, r_norms = self._cider_vec(ref_toks)
        delta = float(len(cand_toks) - len(ref_toks))
        lp = math.exp(-(delta * delta) / (2.0 * self.sigma * self.sigma))

        cider_sum = 0.0
        tfidf_12_sum = 0.0
        for n_idx in range(4):
            denom = c_norms[n_idx] * r_norms[n_idx]
            if denom <= 1e-12:
                continue
            dot_clip = 0.0
            dot_full = 0.0
            c_v = c_vecs[n_idx]
            r_v = r_vecs[n_idx]
            for ng, cw in c_v.items():
                rw = r_v.get(ng)
                if rw is not None:
                    dot_clip += min(cw, rw) * rw
                    dot_full += cw * rw
            sim_clip = (dot_clip / denom) * lp
            cider_sum += sim_clip
            if n_idx < 2:
                tfidf_12_sum += dot_full / denom
        cider_score = 10.0 * (cider_sum / 4.0)
        tfidf_score = tfidf_12_sum / 2.0
        return cider_score, tfidf_score

    @staticmethod
    def _lcs_len(a: Sequence[str], b: Sequence[str]) -> int:
        if not a or not b:
            return 0
        dp = [0] * (len(b) + 1)
        for x in a:
            prev = 0
            for j, y in enumerate(b, start=1):
                cur = dp[j]
                if x == y:
                    dp[j] = prev + 1
                elif dp[j - 1] > dp[j]:
                    dp[j] = dp[j - 1]
                prev = cur
        return dp[-1]

    def evaluate_corpus(self, preds: Sequence[str], refs: Sequence[str]) -> Dict[str, float]:
        if len(preds) != len(refs):
            raise ValueError("preds and refs must have equal length.")

        # Corpus BLEU-1..4
        clipped_counts = [0, 0, 0, 0]
        total_counts = [0, 0, 0, 0]
        pred_len_total = 0
        ref_len_total = 0

        rouge_scores = []
        cider_scores = []
        tfidf_scores = []

        for p_str, r_str in zip(preds, refs):
            p_tok = _tokenize_eval(p_str)
            r_tok = _tokenize_eval(r_str)
            pred_len_total += len(p_tok)
            ref_len_total += len(r_tok)

            for n in range(1, 5):
                p_ng = _ngrams(p_tok, n)
                r_ng = _ngrams(r_tok, n)
                total_counts[n - 1] += max(0, len(p_tok) - n + 1)
                clipped_counts[n - 1] += sum(min(cnt, r_ng.get(ng, 0)) for ng, cnt in p_ng.items())

            lcs = self._lcs_len(p_tok, r_tok)
            if lcs == 0:
                rouge_scores.append(0.0)
            else:
                prec = lcs / max(1, len(p_tok))
                rec = lcs / max(1, len(r_tok))
                beta2 = 1.2 * 1.2
                rouge_scores.append((1.0 + beta2) * prec * rec / max(1e-12, rec + beta2 * prec))

            cd, tf = self.pair_cider_and_tfidf(p_str, r_str)
            cider_scores.append(cd)
            tfidf_scores.append(tf)

        bp = 1.0 if pred_len_total > ref_len_total else math.exp(1.0 - ref_len_total / max(1, pred_len_total))
        log_p_sum = 0.0
        bleu_n = []
        for n in range(4):
            p_n = (clipped_counts[n] + 1e-9) / max(1, total_counts[n])
            bleu_n.append(p_n)
            log_p_sum += 0.25 * math.log(max(1e-12, p_n))
        bleu4 = bp * math.exp(log_p_sum)
        bleu1 = bp * bleu_n[0]

        return {
            "bleu1": float(bleu1),
            "bleu4": float(bleu4),
            "rouge_l": float(np.mean(rouge_scores)),
            "cider_d": float(np.mean(cider_scores)),
            "tfidf_cos": float(np.mean(tfidf_scores)),
        }

    def batch_reward(self, preds: Sequence[str], refs: Sequence[str]) -> np.ndarray:
        rewards = np.empty(len(preds), dtype=np.float32)
        for i, (p, r) in enumerate(zip(preds, refs)):
            cd, tf = self.pair_cider_and_tfidf(p, r)
            rewards[i] = 0.5 * (cd / 10.0) + 0.5 * tf
        return rewards
