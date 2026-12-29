from dataclasses import dataclass

import torch
from torch import nn

from .mla import MLA
from .moe import DeepSeekMoE, MLP
from .rope_norm import RMSNorm, precompute_freqs_cis


@dataclass
class ModelArgs:
    vocab_size: int = 256
    dim: int = 128
    inter_dim: int = 256
    moe_inter_dim: int = 64
    n_layers: int = 2
    n_dense_layers: int = 1
    n_heads: int = 8
    n_routed_experts: int = 4
    n_shared_experts: int = 1
    n_activated_experts: int = 2
    n_expert_groups: int = 2
    n_limited_groups: int = 1
    score_func: str = 'sigmoid'
    route_scale: float = 1.0
    use_aux_free_bias: bool = True
    q_lora_rank: int = 32
    kv_lora_rank: int = 32
    qk_nope_head_dim: int = 16
    qk_rope_head_dim: int = 16
    v_head_dim: int = 16
    max_batch_size: int = 4
    max_seq_len: int = 64
    original_seq_len: int = 64
    rope_theta: float = 10000.0
    rope_factor: float = 4.0
    beta_fast: int = 32
    beta_slow: int = 1
    mscale: float = 1.0
    attn_impl: str = 'absorb'


class DeepSeekV3Block(nn.Module):
    def __init__(self, layer_id, args):
        super().__init__()
        self.attn_norm = RMSNorm(args.dim)
        self.attn = MLA(args)
        self.ffn_norm = RMSNorm(args.dim)
        self.ffn = (MLP(args.dim, args.inter_dim) if layer_id < args.n_dense_layers
                    else DeepSeekMoE(args))

    def forward(self, x, start_pos, freqs_cis, mask, use_cache):
        x = x + self.attn(self.attn_norm(x), start_pos=start_pos, freqs_cis=freqs_cis,
                          mask=mask, use_cache=use_cache)
        return x + self.ffn(self.ffn_norm(x))


class DeepSeekV3Transformer(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.embed = nn.Embedding(args.vocab_size, args.dim)
        self.layers = nn.ModuleList(DeepSeekV3Block(i, args) for i in range(args.n_layers))
        self.norm = RMSNorm(args.dim)
        self.head = nn.Linear(args.dim, args.vocab_size, bias=False)
        self.register_buffer('freqs_cis', precompute_freqs_cis(args), persistent=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def forward(self, tokens, start_pos=0, use_cache=False):
        t = tokens.size(1)
        if start_pos < 0 or start_pos + t > self.args.max_seq_len:
            raise ValueError('Sequence exceeds the configured position range')
        x = self.embed(tokens)
        freqs = self.freqs_cis[start_pos:start_pos + t]
        mask = None
        if t > 1:
            past = start_pos if use_cache else 0
            mask = x.new_full((t, past + t), float('-inf')).triu_(past + 1)
        for layer in self.layers:
            x = layer(x, start_pos, freqs, mask, use_cache)
        return self.head(self.norm(x))

    def set_attn_impl(self, mode):
        if mode not in ('naive', 'absorb'):
            raise ValueError(f'Unsupported attention implementation: {mode}')
        self.args.attn_impl = mode
        for layer in self.layers:
            layer.attn.attn_impl = mode
        self.reset_kv_cache()

    def reset_kv_cache(self):
        for layer in self.layers:
            layer.attn.reset_cache()

    def _moes(self):
        return ((i, layer.ffn) for i, layer in enumerate(self.layers)
                if isinstance(layer.ffn, DeepSeekMoE))

    @torch.no_grad()
    def update_moe_biases(self, gamma):
        for _, moe in self._moes():
            if moe.last_expert_counts is not None:
                moe.gate.update_load_balance_bias(moe.last_expert_counts, gamma)

    def get_moe_load_stats(self):
        def summarize(counts):
            x = counts.float()
            return dict(cv=(x.std(unbiased=False) / x.mean().clamp_min(1e-9)).item(),
                        min_count=int(counts.min()), max_count=int(counts.max()),
                        active_experts=int(counts.count_nonzero()))

        loads = {i: m.last_expert_counts for i, m in self._moes()
                 if m.last_expert_counts is not None}
        combined = torch.cat(list(loads.values())) if loads else torch.zeros(1)
        return {'layers': {i: summarize(c) for i, c in loads.items()},
                'global': summarize(combined)}

    def count_active_and_total_params(self):
        """Return (active_params_per_token, total_params)."""
        total = sum(p.numel() for p in self.parameters())
        inactive = sum((len(m.experts) - m.gate.topk) *
                       sum(p.numel() for p in m.experts[0].parameters()) for _, m in self._moes())
        return total - inactive, total
