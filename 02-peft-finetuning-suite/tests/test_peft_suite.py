import sys
from pathlib import Path

import pytest
import torch
from torch import nn
from transformers import BertConfig, BertModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.peft_methods import (ALL_METHODS, AdapterLayer, LoRALayer,
                                 PrefixBertSelfAttention, build_peft_model)
from utils.common import count_parameters, load_config, set_seed

CONFIG = load_config(ROOT / 'configs/base.yaml')
DEVICE = 'cuda' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'cpu'


def tiny_bert():
    set_seed(42)
    return BertModel(BertConfig(vocab_size=256, hidden_size=64, num_hidden_layers=2,
                                num_attention_heads=4, intermediate_size=128))


@pytest.mark.parametrize('method', ALL_METHODS)
@pytest.mark.parametrize('amp', [False, True], ids=['fp32', 'bf16'])
def test_method(method, amp):
    backbone = tiny_bert()
    original = dict(backbone.named_parameters())
    norm_ids = {id(p) for m in backbone.modules() if isinstance(m, nn.LayerNorm) for p in m.parameters()}
    h, n = backbone.config.hidden_size, backbone.config.num_hidden_layers
    cfg = CONFIG['peft']
    p, a, r = cfg['num_virtual_tokens'], cfg['adapter_size'], cfg['lora_rank']
    extra = {'p_tuning': p*h + 2*(h+1)*h,
             'prefix_tuning': p*h + (h+1)*h + (h+1)*2*n*h,
             'p_tuning_v2': 2*n*p*h,
             'lora': n*len(cfg['lora_targets'])*2*h*r,
             'adapter': 2*n*((h+1)*a + (a+1)*h)}.get(method, 0)
    model = build_peft_model(method, CONFIG, backbone)
    expected = extra + h + 1
    for name, param in original.items():
        enabled = (method == 'full_ft' or (method == 'bitfit' and 'bias' in name)
                   or (method == 'adapter' and id(param) in norm_ids))
        assert param.requires_grad == enabled, name
        if enabled:
            expected += param.numel()
    total = sum(param.numel() for param in original.values()) + extra + h + 1
    counts = count_parameters(model)
    assert (counts['total'], counts['trainable']) == (total, expected)
    assert counts['ratio'] == pytest.approx(expected / total, abs=1e-12, rel=0)
    assert all(param.requires_grad for param in model.classifier.parameters())
    model.to(DEVICE).train()
    ids = torch.randint(1, 256, (3, 12), device=DEVICE)
    mask = torch.ones_like(ids)
    mask[0, -3:] = 0
    labels = torch.tensor([0., 1., 0.], device=DEVICE)
    raw = []
    hook = model.classifier.register_forward_hook(lambda m, args, out: raw.append(out))
    with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=amp):
        logits = model(ids, mask, torch.zeros_like(ids) if amp else None)
        loss = nn.BCEWithLogitsLoss()(logits, labels)
    hook.remove()
    assert logits.shape == (3,) and torch.equal(logits, raw[0].squeeze(-1))
    assert logits.dtype == (torch.bfloat16 if amp else torch.float32)
    assert torch.isfinite(logits).all() and torch.isfinite(loss)
    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None and torch.isfinite(param.grad).all(), name
        else:
            assert param.grad is None, name
    if method in ('prefix_tuning', 'p_tuning_v2', 'p_tuning'):
        for name, param in model.named_parameters():
            if param.requires_grad and not name.startswith('classifier.'):
                assert param.grad.abs().sum() > 0, name
    model.eval()
    assert model(ids[:1], mask[:1]).shape == (1,)


def test_lora_identity_gradient_and_merge():
    set_seed(42)
    previous = nn.Embedding(32, 16)
    layer = LoRALayer(nn.Linear(16, 12), rank=4, alpha=8).eval()
    x = previous(torch.arange(8))
    x.retain_grad()
    output = layer(x)
    assert torch.equal(output, layer.base_layer(x))
    assert torch.count_nonzero(layer.A.weight) and not torch.count_nonzero(layer.B.weight)
    output.square().mean().backward()
    assert x.grad.abs().sum() > 0 and previous.weight.grad.abs().sum() > 0
    assert layer.B.weight.grad.abs().sum() > 0
    assert all(not p.requires_grad and p.grad is None for p in layer.base_layer.parameters())
    nn.init.normal_(layer.B.weight, std=0.1)
    expected = layer(x).detach()
    assert not torch.allclose(expected, layer.base_layer(x))
    merged = layer.merge_weights()
    assert (merged(x) - expected).abs().max() < 1e-5
    layer.merge_weights()
    assert (layer(x) - expected).abs().max() < 1e-5


def test_adapter_residual_and_original_weights():
    backbone = tiny_bert()
    adapter = AdapterLayer(64, 8)
    x = torch.randn(3, 7, 64)
    y = adapter(x)
    torch.testing.assert_close(y, x + adapter.up_proj(adapter.act(adapter.down_proj(x))))
    assert 0 < (y - x).abs().max() < 0.02
    assert not torch.count_nonzero(adapter.up_proj.bias)
    assert 0.0007 < adapter.up_proj.weight.std() < 0.0013
    blocks = [block for layer in backbone.encoder.layer for block in (layer.attention, layer)]
    originals = [block.output for block in blocks]
    build_peft_model('adapter', CONFIG, backbone).eval()
    for block, old in zip(blocks, originals):
        wrapped = block.output
        assert wrapped.dense is old.dense and wrapped.dropout is old.dropout
        norm = old.LayerNorm if hasattr(old, 'LayerNorm') else old.layer_norm
        assert wrapped.LayerNorm is norm
        inputs = torch.randn(3, 7, old.dense.in_features)
        expected = norm(wrapped.adapter(old.dropout(old.dense(inputs))) + x)
        torch.testing.assert_close(wrapped(inputs, x), expected)


@pytest.mark.parametrize('query_length', [1, 7])
def test_prefix_attention_mask_and_tuple(query_length):
    original = tiny_bert().encoder.layer[0].attention.self
    pk, pv = torch.randn(2, 3, 4, 5, 16)
    attention = PrefixBertSelfAttention(original, lambda b: pk, lambda b: pv).eval()
    x = torch.randn(3, 7, 64)
    mask = torch.zeros(3, 1, query_length, 7)
    mask[..., -1] = -torch.inf
    single = attention(x, attention_mask=mask)
    context, weights = attention(x, attention_mask=mask, output_attentions=True)
    assert len(single) == 1 and context.shape == x.shape
    assert weights.shape == (3, 4, 7, 12)
    assert (weights[..., :5] > 0).all() and not torch.count_nonzero(weights[..., -1])
    torch.testing.assert_close(single[0], context, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(attention(x, mask == 0)[0], context, atol=1e-5, rtol=1e-5)
