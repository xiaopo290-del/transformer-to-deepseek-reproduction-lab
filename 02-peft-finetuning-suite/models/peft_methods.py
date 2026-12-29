from contextvars import ContextVar
from functools import partial
import math

import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel


class FrozenBert(nn.Module):
    def __init__(self, backbone, **_):
        super().__init__()
        self.backbone = backbone.requires_grad_(False)
        self.hidden = backbone.config.hidden_size
        self.classifier = nn.Linear(self.hidden, 1)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                            token_type_ids=token_type_ids, return_dict=True)
        pooled = out.pooler_output if out.pooler_output is not None else out.last_hidden_state[:, 0]
        return self.classifier(pooled).squeeze(-1)


class FullFinetuneBert(FrozenBert):
    def __init__(self, backbone, **_):
        super().__init__(backbone)
        self.backbone.requires_grad_(True)


class BitFitBert(FrozenBert):
    def __init__(self, backbone, **_):
        super().__init__(backbone)
        for name, param in backbone.named_parameters():
            param.requires_grad_('bias' in name)


class PTuningBert(FrozenBert):
    def __init__(self, backbone, num_virtual_tokens=20, **_):
        super().__init__(backbone)
        h = self.hidden
        self.prompt = nn.Embedding(num_virtual_tokens, h)
        self.prompt_mlp = nn.Sequential(nn.Linear(h, h), nn.Tanh(), nn.Linear(h, h))

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        words = self.backbone.get_input_embeddings()(input_ids)
        prompt = self.prompt_mlp(self.prompt.weight).unsqueeze(0).expand(words.size(0), -1, -1)
        p = prompt.size(1)
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        out = self.backbone(inputs_embeds=torch.cat((prompt.to(words), words), dim=1),
                            attention_mask=F.pad(attention_mask, (p, 0), value=1),
                            token_type_ids=F.pad(token_type_ids, (p, 0)), return_dict=True)
        return self.classifier(out.last_hidden_state[:, p]).squeeze(-1)


class PrefixBertSelfAttention(nn.Module):
    def __init__(self, orig_self_attn, prefix_k_provider, prefix_v_provider, *, return_pair=False):
        super().__init__()
        self.orig_self_attn = orig_self_attn
        self.prefix_k_provider = prefix_k_provider
        self.prefix_v_provider = prefix_v_provider
        self.return_pair = return_pair
        self.num_heads = (getattr(orig_self_attn, 'num_attention_heads', None)
                          or getattr(orig_self_attn, 'num_heads', None)
                          or orig_self_attn.config.num_attention_heads)

    def forward(self, hidden_states, attention_mask=None, *args, output_attentions=False, **kwargs):
        attn = self.orig_self_attn
        b, length, _ = hidden_states.shape

        def project(layer):
            return layer(hidden_states).reshape(b, length, self.num_heads, -1).transpose(1, 2)

        q, k, v = map(project, (attn.query, attn.key, attn.value))
        pk, pv = self.prefix_k_provider(b).to(k), self.prefix_v_provider(b).to(v)
        k, v = torch.cat((pk, k), dim=2), torch.cat((pv, v), dim=2)
        mask = attention_mask
        if mask is not None:
            if mask.ndim == 2:
                mask = mask[:, None, None, :].bool()
            elif mask.ndim == 3:
                mask = mask[:, None]
            # SDPA boolean masks use True for visible tokens; additive float masks use 0.0.
            if mask.dtype == torch.bool:
                mask = F.pad(mask, (pk.size(2), 0), value=True)
            else:
                mask = F.pad(mask.to(q.dtype), (pk.size(2), 0), value=0.0)
        dropout = getattr(attn, 'dropout', None)
        if dropout is None:
            dropout = getattr(getattr(attn, 'config', None), 'attention_probs_dropout_prob', 0.0)
        rate = float(getattr(dropout, 'p', dropout)) if self.training else 0.0
        weights = None
        if output_attentions:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
            if mask is not None:
                scores = scores.masked_fill(~mask, -torch.inf) if mask.dtype == torch.bool else scores + mask
            weights = F.dropout(scores.float().softmax(-1).to(q.dtype), p=rate, training=self.training)
            context = weights @ v
        else:
            context = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=rate)
        context = context.transpose(1, 2).reshape(b, length, -1).contiguous()
        return (context, weights) if output_attentions or self.return_pair else (context,)


# Store per-forward prefix tensors in a ContextVar to avoid retaining graphs across batches.
_prefix_bank = ContextVar('bert_prefix_bank')


def _prefix_slice(layer, slot, batch):
    return _prefix_bank.get()[layer, slot].unsqueeze(0).expand(batch, -1, -1, -1)


class _DeepPrefixBert(FrozenBert):
    def __init__(self, backbone, num_virtual_tokens):
        super().__init__(backbone)
        self.p = num_virtual_tokens
        self.heads = backbone.config.num_attention_heads
        self.depth = len(backbone.encoder.layer)
        for i, layer in enumerate(backbone.encoder.layer):
            # Support both 2-tuple unpacking (transformers 5.x) and self_outputs[0] indexing.
            layer.attention.self = PrefixBertSelfAttention(
                layer.attention.self, partial(_prefix_slice, i, 0), partial(_prefix_slice, i, 1),
                return_pair=True)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kv = self._prefix_values().reshape(self.p, self.depth, 2, self.heads, -1)
        token = _prefix_bank.set(kv.permute(1, 2, 3, 0, 4))
        try:
            return super().forward(input_ids, attention_mask, token_type_ids)
        finally:
            _prefix_bank.reset(token)


class PrefixTuningBert(_DeepPrefixBert):
    def __init__(self, backbone, num_virtual_tokens=20, prefix_projection=True, **_):
        super().__init__(backbone, num_virtual_tokens)
        h, width = self.hidden, 2 * self.depth * self.hidden
        self.prefix_tokens = nn.Embedding(self.p, h if prefix_projection else width)
        self.prefix_mlp = (nn.Sequential(nn.Linear(h, h), nn.Tanh(), nn.Linear(h, width))
                           if prefix_projection else nn.Identity())

    def _prefix_values(self):
        return self.prefix_mlp(self.prefix_tokens.weight)


class PTuningV2Bert(_DeepPrefixBert):
    def __init__(self, backbone, num_virtual_tokens=20, **_):
        super().__init__(backbone, num_virtual_tokens)
        self.prefix_embeddings = nn.ModuleList(nn.Embedding(self.p, 2 * self.hidden)
                                               for _ in range(self.depth))

    def _prefix_values(self):
        return torch.stack([embedding.weight for embedding in self.prefix_embeddings], dim=1)


class LoRALayer(nn.Module):
    def __init__(self, base_layer, rank=8, alpha=32, dropout=0.05):
        super().__init__()
        if rank <= 0:
            raise ValueError('LoRA rank must be positive')
        self.base_layer = base_layer.requires_grad_(False)
        self.scaling, self.merged = alpha / rank, False
        self.dropout = nn.Dropout(dropout)
        options = dict(bias=False, device=base_layer.weight.device, dtype=base_layer.weight.dtype)
        self.A = nn.Linear(base_layer.in_features, rank, **options)
        self.B = nn.Linear(rank, base_layer.out_features, **options)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        base = self.base_layer(x)
        if self.merged:
            return base
        return base + self.B(self.A(self.dropout(x))) * self.scaling

    def merge_weights(self):
        if not self.merged:
            delta = self.B.weight.detach() @ self.A.weight.detach()
            self.base_layer.weight.add_(delta, alpha=self.scaling)
            self.merged = True
        return self.base_layer


class LoRABert(FrozenBert):
    def __init__(self, backbone, lora_rank=8, lora_alpha=32, lora_dropout=0.05,
                 lora_targets=('query', 'value'), **_):
        super().__init__(backbone)
        for layer in backbone.encoder.layer:
            attn = layer.attention.self
            for name in lora_targets:
                setattr(attn, name, LoRALayer(getattr(attn, name), lora_rank, lora_alpha, lora_dropout))


class AdapterLayer(nn.Module):
    def __init__(self, hidden_size, adapter_size):
        super().__init__()
        self.down_proj = nn.Linear(hidden_size, adapter_size)
        self.act = nn.GELU()
        self.up_proj = nn.Linear(adapter_size, hidden_size)
        nn.init.normal_(self.up_proj.weight, std=1e-3)
        nn.init.zeros_(self.up_proj.bias)

    def forward(self, x):
        return x + self.up_proj(self.act(self.down_proj(x)))


class _AdapterOutput(nn.Module):
    def __init__(self, original, hidden, size):
        super().__init__()
        self.dense, self.dropout = original.dense, original.dropout
        self.LayerNorm = original.LayerNorm if hasattr(original, 'LayerNorm') else original.layer_norm
        self.adapter = AdapterLayer(hidden, size)

    def forward(self, hidden_states, input_tensor):
        h = self.dropout(self.dense(hidden_states))
        return self.LayerNorm(self.adapter(h) + input_tensor)


class AdapterBert(FrozenBert):
    def __init__(self, backbone, adapter_size=64, **_):
        super().__init__(backbone)
        for layer in backbone.encoder.layer:
            for block in (layer.attention, layer):
                block.output = _AdapterOutput(block.output, self.hidden, adapter_size)
        for module in backbone.modules():
            if isinstance(module, nn.LayerNorm):
                module.requires_grad_(True)


_METHODS = dict(frozen=FrozenBert, full_ft=FullFinetuneBert, bitfit=BitFitBert,
                p_tuning=PTuningBert, prefix_tuning=PrefixTuningBert,
                p_tuning_v2=PTuningV2Bert, lora=LoRABert, adapter=AdapterBert)
ALL_METHODS = list(_METHODS)


def build_peft_model(method, config, backbone=None):
    if method not in _METHODS:
        raise ValueError(f'Unknown PEFT method {method!r}; choices are {ALL_METHODS}')
    if backbone is None:
        backbone = AutoModel.from_pretrained(config['model_name'])
    model = _METHODS[method](backbone, **config.get('peft', {}))
    reference = next(backbone.parameters())
    return model.to(device=reference.device, dtype=reference.dtype)
