import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class AttentionOutput:
    hidden_states: Tensor
    attention_weights: Tensor


@dataclass
class TransformerBlockOutput:
    hidden_states: Tensor
    self_attn_weights: Tensor
    cross_attn_weights: Tensor | None = None


@dataclass
class EncoderOutput:
    last_hidden_state: Tensor
    padding_mask: Tensor
    all_self_attentions: list[Tensor]


@dataclass
class DecoderOutput:
    last_hidden_state: Tensor
    logits: Tensor
    all_self_attentions: list[Tensor]
    all_cross_attentions: list[Tensor]


@dataclass
class TransformerOutput:
    logits: Tensor
    encoder_outputs: EncoderOutput
    decoder_outputs: DecoderOutput


def create_padding_mask(inputs, pad_idx=0):
    mask = inputs if inputs.is_floating_point() or inputs.dtype == torch.bool else inputs.eq(pad_idx)
    return mask[:, None, None, :].float()


def create_look_ahead_mask(length, device=None):
    return torch.ones((1, 1, length, length), device=device, dtype=torch.float32).triu(1)


def create_decoder_self_mask(inputs, pad_idx=0):
    return torch.maximum(create_padding_mask(inputs, pad_idx), create_look_ahead_mask(inputs.size(1), inputs.device))


class TransformerEmbedding(nn.Module):
    def __init__(self, cfg, pad_idx, word_embeddings=None):
        super().__init__()
        dim = cfg["d_model"]
        self.max_length = cfg["max_position_embeddings"]
        self.word_embeddings = word_embeddings if word_embeddings is not None else nn.Embedding(
            cfg["vocab_size"], dim, padding_idx=pad_idx)
        positions = torch.arange(self.max_length, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
        angles = positions * frequencies
        table = torch.empty(self.max_length, dim)
        table[:, 0::2], table[:, 1::2] = angles.sin(), angles[:, :dim // 2].cos()
        self.position_embeddings = nn.Embedding.from_pretrained(table, freeze=True)
        self.scale = math.sqrt(dim) if cfg["scale_embedding"] else 1.0
        self.dropout = nn.Dropout(cfg["dropout"])

    def forward(self, inputs):
        length = inputs.size(1)
        assert length <= self.max_length, f"Sequence length {length} exceeds max positional length {self.max_length}"
        positions = torch.arange(length, device=inputs.device)
        return self.dropout(self.word_embeddings(inputs) * self.scale + self.position_embeddings(positions))


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dim, self.heads = cfg["d_model"], cfg["num_heads"]
        if dim % self.heads:
            raise ValueError("d_model must be divisible by num_heads")
        self.head_dim = dim // self.heads
        self.q_proj, self.k_proj, self.v_proj = [nn.Linear(dim, dim, bias=cfg["qkv_bias"]) for _ in range(3)]
        self.out_proj = nn.Linear(dim, dim, bias=cfg["qkv_bias"])
        self.dropout = nn.Dropout(cfg["attn_dropout"])

    def _split(self, x):
        return x.view(x.size(0), x.size(1), self.heads, self.head_dim).transpose(1, 2)

    def forward(self, query, key, value, attn_mask=None):
        assert query.size(-1) == self.q_proj.in_features, f"Expected dim {self.q_proj.in_features}, got {query.size(-1)}"
        q, k, v = self._split(self.q_proj(query)), self._split(self.k_proj(key)), self._split(self.v_proj(value))
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask.bool(), torch.finfo(scores.dtype).min)
        weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(scores.dtype)
        if attn_mask is not None:
            weights = weights.masked_fill(attn_mask.bool(), 0.0)
        context = torch.matmul(self.dropout(weights), v).transpose(1, 2).contiguous().view_as(query)
        return AttentionOutput(self.out_proj(context), weights)


class PositionwiseFFN(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dim, inner = cfg["d_model"], cfg["dim_feedforward"]
        activation = {"relu": nn.ReLU, "gelu": nn.GELU}[cfg["ffn_activation"]]
        self.net = nn.Sequential(nn.Linear(dim, inner), activation(), nn.Dropout(cfg["ffn_inner_dropout"]),
                                 nn.Linear(inner, dim))

    def forward(self, x):
        return self.net(x)
