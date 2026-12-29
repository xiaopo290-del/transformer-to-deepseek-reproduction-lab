import torch
from torch import nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, dim, inter_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, inter_dim, bias=False)
        self.w2 = nn.Linear(inter_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, inter_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Expert(MLP):
    """Routed SwiGLU expert network."""


class Gate(nn.Module):
    def __init__(self, args):
        super().__init__()
        n = args.n_routed_experts
        self.topk = args.n_activated_experts
        self.n_groups = args.n_expert_groups
        self.group_topk = args.n_limited_groups
        self.score_func = args.score_func
        self.route_scale = args.route_scale
        if self.score_func not in ('sigmoid', 'softmax'):
            raise ValueError(f'Unsupported score_func: {self.score_func}')
        if not 1 <= self.group_topk <= self.n_groups or n % self.n_groups:
            raise ValueError('Invalid expert grouping')
        if not 1 <= self.topk <= n // self.n_groups * self.group_topk:
            raise ValueError('Invalid number of activated experts')
        self.weight = nn.Parameter(torch.empty(n, args.dim))
        nn.init.normal_(self.weight, std=0.02)
        if getattr(args, 'use_aux_free_bias', True):
            self.register_buffer('bias', torch.zeros(args.n_routed_experts))
        else:
            self.bias = None

    def forward(self, x):
        logits = F.linear(x, self.weight).float()
        original_scores = logits.sigmoid() if self.score_func == 'sigmoid' else logits.softmax(-1)
        scores = original_scores if self.bias is None else original_scores + self.bias
        if self.group_topk < self.n_groups:
            scores = scores.reshape(x.size(0), self.n_groups, -1)
            if self.bias is None:
                group_scores = scores.amax(-1)
            else:
                group_scores = scores.topk(min(2, scores.size(-1)), dim=-1).values.sum(-1)
            groups = group_scores.topk(self.group_topk, dim=-1).indices
            group_mask = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(1, groups, True)
            scores = scores.masked_fill(~group_mask.unsqueeze(-1), float('-inf')).flatten(1)
        indices = scores.topk(self.topk, dim=-1).indices
        weights = original_scores.gather(1, indices)
        if self.score_func == 'sigmoid':
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-9)
        return (weights * self.route_scale).to(x.dtype), indices

    @torch.no_grad()
    def update_load_balance_bias(self, counts, gamma):
        if self.bias is not None:
            counts = counts.float().to(self.bias.device)
            self.bias.add_(gamma * torch.sign(counts.mean() - counts))


class DeepSeekMoE(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.gate = Gate(args)
        self.experts = nn.ModuleList(Expert(args.dim, args.moe_inter_dim)
                                     for _ in range(args.n_routed_experts))
        self.shared_experts = MLP(args.dim, args.n_shared_experts * args.moe_inter_dim)
        self.last_expert_counts = None

    def forward(self, x):
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        weights, indices = self.gate(x)
        counts = torch.bincount(indices.flatten(), minlength=len(self.experts))
        self.last_expert_counts = counts.detach()
        y = torch.zeros_like(x)
        for i, count in enumerate(counts.tolist()):
            if count:
                idx, slot = torch.where(indices == i)
                out = self.experts[i](x[idx]).to(y.dtype)
                y.index_add_(0, idx, out * weights[idx, slot, None])
        return (y + self.shared_experts(x)).reshape(shape)
