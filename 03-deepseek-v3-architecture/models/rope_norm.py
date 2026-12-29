import math

import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def yarn_mscale(args) -> float:
    if args.max_seq_len > args.original_seq_len:
        return 0.1 * args.mscale * math.log(args.rope_factor) + 1.0
    return 1.0


def precompute_freqs_cis(args):
    dim = args.qk_rope_head_dim
    base = getattr(args, 'rope_theta', 10000.0)
    if dim % 2:
        raise ValueError('qk_rope_head_dim must be even')

    def find_correction_dim(rotations):
        ratio = args.original_seq_len / (rotations * 2 * math.pi)
        return dim * math.log(ratio) / (2 * math.log(base))

    def find_correction_range(low_rot, high_rot):
        low = math.floor(find_correction_dim(low_rot))
        high = math.ceil(find_correction_dim(high_rot))
        return max(low, 0), min(high, dim - 1)

    def linear_ramp_factor(low, high):
        if low == high:
            high += 0.001
        indices = torch.arange(dim // 2, dtype=torch.float32)
        return ((indices - low) / (high - low)).clamp(0, 1)

    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if args.max_seq_len > args.original_seq_len:
        low, high = find_correction_range(getattr(args, 'beta_fast', 32),
                                          getattr(args, 'beta_slow', 1))
        smooth = 1 - linear_ramp_factor(low, high)
        freqs = freqs / args.rope_factor * (1 - smooth) + freqs * smooth
    angles = torch.outer(torch.arange(args.max_seq_len, dtype=torch.float32), freqs)
    return torch.polar(torch.ones_like(angles), angles)


def apply_rotary_emb(x, freqs_cis):
    y = x.float()
    z = torch.complex(y[..., 0::2], y[..., 1::2])
    rotated = z * freqs_cis[None, :, None, :]
    return torch.view_as_real(rotated).flatten(-2).to(x.dtype)
