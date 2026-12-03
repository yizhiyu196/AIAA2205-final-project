from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import labels, read_csv


def csv_predictions(path):
    return {key: row[1] for key, row in read_csv(path, "image_id").items()}


class SimilarityEvaluator:
    def __init__(self, root, device, images=None):
        from transformers import AutoModel, AutoTokenizer

        model_dir = Path(root).resolve() / "Text_Embedding_Model"
        self.references = labels(root, "validation", images)
        self.ids = list(self.references)
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_dir, local_files_only=True).requires_grad_(False).eval().to(device)
        self.reference_embeddings = self.encode(list(self.references.values()))

    @torch.inference_mode()
    def encode(self, descriptions):
        batches = []
        for start in range(0, len(descriptions), 64):
            tokens = self.tokenizer(descriptions[start:start + 64], padding=True, truncation=True, max_length=64, return_tensors="pt")
            tokens = {name: value.to(self.device) for name, value in tokens.items()}
            hidden = self.model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
            batches.append(F.normalize(pooled.float(), p=2, dim=1).cpu())
        embeddings = torch.cat(batches).numpy()
        if embeddings.shape != (len(descriptions), 384) or not np.isfinite(embeddings).all():
            raise ValueError(f"MiniLM 嵌入无效 {embeddings.shape}")
        return embeddings

    def score(self, predictions):
        missing = self.references.keys() - predictions.keys()
        extra = predictions.keys() - self.references.keys()
        if missing or extra:
            raise ValueError(f"预测 ID 集合与验证标签不一致。缺少 {len(missing)} {sorted(missing)[:5]}，额外 {len(extra)} {sorted(extra)[:5]}")
        ordered = [predictions[key] for key in self.ids]
        if any(not text.strip() for text in ordered):
            raise ValueError("预测含空描述")
        predicted_embeddings = self.encode(ordered)
        return float(np.sum(self.reference_embeddings * predicted_embeddings, axis=1).mean())
