import pytest
import torch
import torch.nn.functional as F

from models.deepseek_v3 import DeepSeekV3Transformer, ModelArgs
from models.mla import MLA
from models.moe import Gate
from models.rope_norm import RMSNorm, precompute_freqs_cis, yarn_mscale


def assert_agree(outputs):
    values = torch.stack(outputs)
    assert (values.amax(0) - values.amin(0)).max().item() < 1e-4


def test_rmsnorm_and_yarn():
    x = torch.randn(2, 5, 16)
    ref = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(RMSNorm(16)(x), ref)
    args = ModelArgs(max_seq_len=128, original_seq_len=32)
    freqs = precompute_freqs_cis(args)
    assert freqs.shape == (128, args.qk_rope_head_dim // 2)
    assert freqs.dtype == torch.complex64 and torch.isfinite(freqs).all()
    assert yarn_mscale(args) > 1.0


@torch.no_grad()
def test_mla_cache_and_compression():
    torch.manual_seed(42)
    args = ModelArgs(attn_impl='naive')
    attn = MLA(args).eval()
    x = torch.randn(2, 7, args.dim)
    freqs = precompute_freqs_cis(args)[:7]
    mask = torch.full((7, 7), float('-inf')).triu_(1)
    outputs = []
    for mode in ('naive', 'absorb'):
        attn.attn_impl = mode
        attn.reset_cache()
        outputs.append(attn(x, freqs_cis=freqs, mask=mask))
        outputs.append(torch.cat([attn(x[:, i:i+1], start_pos=i, freqs_cis=freqs[i:i+1],
                                       use_cache=True) for i in range(7)], dim=1))
    assert_agree(outputs)
    stats = attn.kv_cache_floats_per_token()
    assert stats['naive'] / stats['absorb'] == pytest.approx(8.0)
    assert stats['compression_ratio'] == pytest.approx(8.0)


@torch.no_grad()
def test_gate_negative_bias_and_balance():
    args = ModelArgs(route_scale=1.5)
    gate = Gate(args)
    x = torch.zeros(3, args.dim)
    x[:, 0] = 1
    gate.weight[:, 0] = torch.arange(4.0)
    gate.bias.copy_(torch.tensor([-1., -2., -3., -4.]))
    assert 'bias' in dict(gate.named_buffers()) and not gate.bias.requires_grad
    weights, indices = gate(x)
    assert (indices < 2).all()
    raw = F.linear(x, gate.weight).sigmoid().gather(1, indices)
    torch.testing.assert_close(weights, raw / raw.sum(-1, keepdim=True) * args.route_scale)
    before = gate.bias.clone()
    gate.update_load_balance_bias(torch.tensor([4, 2, 2, 0]), 0.1)
    torch.testing.assert_close(gate.bias, before + torch.tensor([-0.1, 0., 0., 0.1]))
    soft = Gate(ModelArgs(score_func='softmax', use_aux_free_bias=False, route_scale=2.0))
    weights, _ = soft(torch.zeros_like(x))
    torch.testing.assert_close(weights, torch.full_like(weights, 0.5))


@pytest.mark.parametrize('bf16', [False, True], ids=['fp32', 'cuda-bf16'])
def test_transformer_backward(bf16):
    if bf16 and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        pytest.skip('Requires a CUDA device with BF16 support')
    torch.manual_seed(42)
    device = 'cuda' if bf16 else 'cpu'
    args = ModelArgs(n_routed_experts=2, n_expert_groups=1)
    model = DeepSeekV3Transformer(args).to(device).train()
    tokens = torch.randint(args.vocab_size, (2, 9), device=device)
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=bf16):
        logits = model(tokens[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].reshape(-1))
    assert logits.shape == (2, 8, args.vocab_size)
    assert torch.isfinite(logits).all() and torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


@torch.no_grad()
def test_transformer_decode_and_load_stats():
    torch.manual_seed(42)
    args = ModelArgs()
    model = DeepSeekV3Transformer(args).eval()
    tokens = torch.randint(args.vocab_size, (2, 7))
    outputs = []
    for mode in ('naive', 'absorb'):
        model.set_attn_impl(mode)
        outputs.append(model(tokens))
        outputs.append(torch.cat([model(tokens[:, i:i+1], i, True) for i in range(7)], 1))
        model.reset_kv_cache()
        outputs.append(torch.cat([model(tokens[:, :3], 0, True), model(tokens[:, 3:], 3, True)], 1))
    assert_agree(outputs)
    moe = model.layers[1].ffn
    counts = moe.last_expert_counts
    assert counts.dtype == torch.long and counts.shape == (args.n_routed_experts,)
    assert counts.sum() == 2 * 4 * args.n_activated_experts
    stats = model.get_moe_load_stats()
    assert stats['global'] == stats['layers'][1]
    assert stats['global']['active_experts'] == int(counts.count_nonzero())
    assert stats['global']['min_count'] == int(counts.min())
    assert stats['global']['max_count'] == int(counts.max())
    assert stats['global']['cv'] == pytest.approx(float(counts.float().std(unbiased=False) / counts.float().mean()))
    model.update_moe_biases(0.01)
    torch.testing.assert_close(moe.gate.bias, 0.01 * torch.sign(counts.float().mean() - counts))
    active, total = model.count_active_and_total_params()
    assert total == sum(p.numel() for p in model.parameters())
    assert total - active == 2 * sum(p.numel() for p in moe.experts[0].parameters())
