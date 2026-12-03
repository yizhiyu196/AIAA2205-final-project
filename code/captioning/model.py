import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .data import BOS, EOS, PAD
from .vision import FrozenResNet18


class Captioner(nn.Module):
    def __init__(self, config, vocab_size, pretrained=False):
        super().__init__()
        embedding, memory, hidden = (config[key] for key in ("embedding", "memory", "hidden"))
        self.backbone = FrozenResNet18(pretrained=pretrained)
        self.visual = nn.Sequential(nn.Linear(512, memory), nn.LayerNorm(memory))
        self.initial = nn.Linear(512, hidden)
        self.memory_attention = nn.Linear(memory, memory, bias=False)
        self.hidden_attention = nn.Linear(hidden, memory)
        self.attention_score = nn.Linear(memory, 1, bias=False)
        self.embedding = nn.Embedding(vocab_size, embedding, padding_idx=PAD)
        self.decoder = nn.GRUCell(embedding + 2 * memory, hidden)
        self.dropout = nn.Dropout(config["dropout"])
        self.output = nn.Linear(hidden + 2 * memory, vocab_size)

    def condition(self, spatial, candidates=None):
        memory = self.visual(spatial)
        projected = self.memory_attention(memory)
        hidden = self.initial(spatial.mean(dim=1)).tanh()
        return memory, projected, hidden, self.encode_candidates(candidates, spatial.device)

    def encode_candidates(self, candidates, device):
        if candidates is not None:
            raise ValueError("无检索模型无法接收候选描述")
        return None

    def fuse_text(self, hidden, context, text):
        return torch.zeros_like(context), torch.zeros_like(context[:, :1])

    def step(self, embedding, memory, projected, hidden, text):
        energy = self.attention_score((projected + self.hidden_attention(hidden).unsqueeze(1)).tanh())
        context = torch.bmm(energy.transpose(1, 2).softmax(dim=2), memory).squeeze(1)
        text_context, gate = self.fuse_text(hidden, context, text)
        hidden = self.decoder(torch.cat((embedding, context, text_context), dim=1), hidden)
        logits = self.output(self.dropout(torch.cat((hidden, context, text_context), dim=1)))
        return logits, hidden, gate

    def forward(self, spatial, input_tokens, candidates=None, return_gates=False):
        memory, projected, hidden, text = self.condition(spatial, candidates)
        pieces, gates = [], []
        for embedding in self.embedding(input_tokens).unbind(dim=1):
            logits, hidden, gate = self.step(embedding, memory, projected, hidden, text)
            pieces.append(logits)
            if return_gates:
                gates.append(gate.detach().squeeze(1))
        logits = torch.stack(pieces, dim=1)
        return (logits, torch.stack(gates, dim=1)) if return_gates else logits


class RetrievalCaptioner(Captioner):
    def __init__(self, config, vocab_size, pretrained=False):
        model = config["model"]
        super().__init__(model, vocab_size, pretrained)
        retrieval = config["retrieval"]
        memory, hidden = model["memory"], model["hidden"]
        direction_size = retrieval["hidden_per_direction"]
        self.attention_level = retrieval["attention"]
        self.retrieval_dropout = retrieval["dropout"]
        if (memory != 2 * direction_size or self.attention_level not in {"token", "candidate"}
                or not 0 <= self.retrieval_dropout <= 1):
            raise ValueError("G1 候选编码和 attention 配置不匹配")
        self.text_encoder = nn.GRU(model["embedding"], direction_size, batch_first=True, bidirectional=True)
        self.text_memory_attention = nn.Linear(memory, memory, bias=False)
        self.text_hidden_attention = nn.Linear(hidden, memory)
        self.text_attention_score = nn.Linear(memory, 1, bias=False)
        self.gate = nn.Linear(hidden + 2 * memory, 1)

    def encode_candidates(self, candidates, device):
        if candidates is None:
            return None
        lengths = candidates.lengths
        tokens = candidates.tokens.to(device)
        batch, k, width = tokens.shape
        embeddings = self.embedding(tokens.flatten(0, 1))
        packed = pack_padded_sequence(embeddings, lengths.flatten().clamp_min(1), batch_first=True, enforce_sorted=False)
        encoded, _ = self.text_encoder(packed)
        encoded, _ = pad_packed_sequence(encoded, batch_first=True, total_length=width)
        encoded = encoded.reshape(batch, k, width, -1)
        in_length = torch.arange(width, device=device) < lengths.to(device).unsqueeze(-1)
        mask = in_length & tokens.ne(PAD) & tokens.ne(BOS) & tokens.ne(EOS)
        if self.training and self.retrieval_dropout:
            keep = torch.rand(batch, device=device) >= self.retrieval_dropout
            mask = mask & keep[:, None, None]
        if self.attention_level == "candidate":
            encoded = (encoded * mask.unsqueeze(-1)).sum(dim=2) / mask.sum(dim=2, keepdim=True).clamp_min(1)
            mask = mask.any(dim=2)
        else:
            encoded = encoded.flatten(1, 2)
            mask = mask.flatten(1, 2)
        return encoded, self.text_memory_attention(encoded), mask, mask.any(dim=1, keepdim=True)

    def fuse_text(self, hidden, context, text):
        if text is None:
            return super().fuse_text(hidden, context, text)
        memory, projected, mask, available = text
        energy = self.text_attention_score((projected + self.text_hidden_attention(hidden).unsqueeze(1)).tanh()).squeeze(-1)
        # 全屏蔽行先用有限分数计算，再将所有权重置零。
        energy = energy.masked_fill(~mask, -torch.inf).masked_fill(~available, 0)
        weights = energy.softmax(dim=1).masked_fill(~mask, 0)
        text_context = torch.bmm(weights.unsqueeze(1), memory).squeeze(1)
        gate = self.gate(torch.cat((hidden, context, text_context), dim=1)).sigmoid().masked_fill(~available, 0)
        return gate * text_context, gate


def make_captioner(config, vocab_size, pretrained=False):
    if config.get("retrieval") is not None:
        return RetrievalCaptioner(config, vocab_size, pretrained)
    return Captioner(config["model"], vocab_size, pretrained)


def shift_caption(tokens):
    return tokens[:, :-1], tokens[:, 1:]


def caption_loss_sum(logits, targets):
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=PAD, reduction="sum")


@torch.inference_mode()
def generate(model, spatial, decoding, candidates=None):
    if decoding["method"] != "greedy":
        raise ValueError("当前模型支持 greedy 解码")
    maximum, minimum = decoding["max_content_tokens"], decoding["min_content_tokens"]
    if not 1 <= minimum <= maximum:
        raise ValueError("无效的最小或最大正文 token 数")
    memory, projected, hidden, text = model.condition(spatial, candidates)
    previous = torch.full((len(spatial),), BOS, dtype=torch.long, device=spatial.device)
    ended = torch.zeros_like(previous, dtype=torch.bool)
    pieces = []
    # 多看一步 EOS。若续写会超出正文上限，则统一补 EOS 并记录为截断。
    for position in range(maximum + 1):
        logits, hidden, _ = model.step(model.embedding(previous), memory, projected, hidden, text)
        logits[:, decoding["blocked_ids"]] = -torch.inf
        if position < minimum:
            logits[:, EOS] = -torch.inf
        candidate = logits.argmax(dim=1)
        ended |= candidate.eq(EOS)
        previous = candidate.masked_fill(ended, EOS)
        pieces.append(previous if position < maximum else torch.full_like(previous, EOS))
        if bool(ended.all()):
            break
    rows = torch.stack(pieces, dim=1).cpu().tolist()
    return [row[:row.index(EOS) + 1] for row in rows], ended.cpu().tolist()


def descriptions(tokens, vocab):
    return [" ".join(vocab["id_to_word"][word] for word in row[:-1]) for row in tokens]
