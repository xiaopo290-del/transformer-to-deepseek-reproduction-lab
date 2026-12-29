import torch
from torch import nn
from torch.nn import functional as F

from .rope_norm import RMSNorm, apply_rotary_emb, precompute_freqs_cis, yarn_mscale


class MLA(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.attn_impl = args.attn_impl
        self.n_heads = h = args.n_heads
        self.q_lora_rank = args.q_lora_rank
        self.kv_lora_rank = r = args.kv_lora_rank
        self.qk_nope_head_dim = d = args.qk_nope_head_dim
        self.qk_rope_head_dim = p = args.qk_rope_head_dim
        self.v_head_dim = v = args.v_head_dim
        self.qk_head_dim = d + p
        self.softmax_scale = self.qk_head_dim ** -0.5 * yarn_mscale(args) ** 2
        self._freqs_cis = precompute_freqs_cis(args)

        if self.q_lora_rank == 0:
            self.wq = nn.Linear(args.dim, h * (d + p), bias=False)
        else:
            self.wq_a = nn.Linear(args.dim, self.q_lora_rank, bias=False)
            self.q_norm = RMSNorm(self.q_lora_rank)
            self.wq_b = nn.Linear(self.q_lora_rank, h * (d + p), bias=False)
        self.wkv_a = nn.Linear(args.dim, r + p, bias=False)
        self.kv_norm = RMSNorm(r)
        self.wkv_b = nn.Linear(r, h * (d + v), bias=False)
        self.wo = nn.Linear(h * v, args.dim, bias=False)

        shape = (args.max_batch_size, args.max_seq_len)
        self.register_buffer('k_cache', torch.zeros(*shape, h, d + p), persistent=False)
        self.register_buffer('v_cache', torch.zeros(*shape, h, v), persistent=False)
        self.register_buffer('kv_cache', torch.zeros(*shape, r), persistent=False)
        self.register_buffer('pe_cache', torch.zeros(*shape, p), persistent=False)

    @torch.no_grad()
    def reset_cache(self):
        for cache in (self.k_cache, self.v_cache, self.kv_cache, self.pe_cache):
            cache.zero_()

    def kv_cache_floats_per_token(self) -> dict:
        naive = self.n_heads * (self.qk_head_dim + self.v_head_dim)
        absorb = self.kv_lora_rank + self.qk_rope_head_dim
        return {'naive': naive, 'absorb': absorb, 'compression_ratio': naive / absorb}

    def forward(self, x, start_pos=0, freqs_cis=None, mask=None, use_cache=False):
        b, t, _ = x.shape
        end_pos = start_pos + t
        h, r = self.n_heads, self.kv_lora_rank
        d, p, v = self.qk_nope_head_dim, self.qk_rope_head_dim, self.v_head_dim
        if start_pos < 0 or (use_cache and (b > self.k_cache.size(0)
                                           or end_pos > self.k_cache.size(1))):
            raise ValueError('Invalid start position or cache capacity exceeded')
        if freqs_cis is None:
            freqs_cis = self._freqs_cis
        if freqs_cis.size(0) != t:
            freqs_cis = freqs_cis[start_pos:end_pos]
        if freqs_cis.size(0) != t:
            raise ValueError('Insufficient rotary frequencies')
        freqs_cis = freqs_cis.to(x.device)

        def cached(buffer, value):
            if not use_cache:
                return value
            buffer[:b, start_pos:end_pos].copy_(value.detach())
            return buffer[:b, :end_pos]

        if self.q_lora_rank == 0:
            q = self.wq(x)
        else:
            q = self.wq_b(self.q_norm(self.wq_a(x)))
        q_nope, q_pe = q.view(b, t, h, d + p).split([d, p], dim=-1)
        q_pe = apply_rotary_emb(q_pe, freqs_cis)
        kv, k_pe = self.wkv_a(x).split([r, p], dim=-1)
        kv = self.kv_norm(kv)
        k_pe = apply_rotary_emb(k_pe.unsqueeze(2), freqs_cis)

        if self.attn_impl == 'naive':
            q = torch.cat((q_nope, q_pe), dim=-1)
            k_nope, values = self.wkv_b(kv).view(b, t, h, d + v).split([d, v], dim=-1)
            k = torch.cat((k_nope, k_pe.expand(-1, -1, h, -1)), dim=-1)
            k = cached(self.k_cache, k)
            values = cached(self.v_cache, values)
            scores = torch.einsum('bshd,bthd->bsht', q, k)
        elif self.attn_impl == 'absorb':
            weight = self.wkv_b.weight.view(h, d + v, r)
            w_uk, w_uv = weight.split([d, v], dim=1)
            q_latent = torch.einsum('bshd,hdr->bshr', q_nope, w_uk)
            kv = cached(self.kv_cache, kv)
            pe = cached(self.pe_cache, k_pe.squeeze(2))
            scores = torch.einsum('bshr,btr->bsht', q_latent, kv)
            scores = scores + torch.einsum('bshd,btd->bsht', q_pe, pe)
        else:
            raise ValueError(f'Unknown attention implementation: {self.attn_impl}')

        scores = scores * self.softmax_scale
        if mask is not None:
            width = scores.size(-1)
            if mask.size(-1) < width:
                mask = F.pad(mask, (width - mask.size(-1), 0), value=0.0)
            scores = scores + mask[None, :, None, -width:].to(scores.device)
        probs = scores.softmax(dim=-1, dtype=torch.float32).to(q_pe.dtype)
        if self.attn_impl == 'naive':
            out = torch.einsum('bsht,bthd->bshd', probs, values)
        else:
            context = torch.einsum('bsht,btr->bshr', probs, kv)
            out = torch.einsum('bshr,hvr->bshv', context, w_uv)
        return self.wo(out.flatten(2))
