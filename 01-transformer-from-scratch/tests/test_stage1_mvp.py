import sys
from copy import deepcopy
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.pipeline import build_dataloader
from models.components import create_decoder_self_mask, create_look_ahead_mask, create_padding_mask
from models.transformer import TransformerModel
from training.components import MaskedLabelSmoothingLoss, NoamDecayScheduler
from utils.common import get_device, load_config, set_seed


@pytest.fixture(scope="module")
def stage(tmp_path_factory):
    cfg = load_config(ROOT / "configs/base.yaml")
    set_seed(cfg["seed"])
    root = tmp_path_factory.mktemp("stage1")
    vocab = root / "vocab"
    vocab.write_text("".join(f"{w} 10\n" for w in "abcdef"), encoding="utf-8")
    oversized = "a " * cfg["data"]["max_length"]
    (root / "val_src.bpe").write_text(f"a b c\na\n{oversized}\n", encoding="utf-8")
    (root / "val_trg.bpe").write_text("d c b a e f\nb a f d e\na\n", encoding="utf-8")
    cfg["paths"].update(processed_dir=str(root), vocab_file=str(vocab))
    loader = build_dataloader(cfg, "val")
    cpu = next(iter(loader))
    device = get_device(cfg["device"])
    batch = {k: v.to(device) for k, v in cpu.items()}
    model = TransformerModel(cfg).to(device).eval()
    return cfg, model, batch, cpu


def run(model, batch):
    return model(batch["encoder_inputs"], batch["decoder_inputs"], batch["encoder_inputs_mask"])


@torch.no_grad()
def test_shape(stage):
    cfg, model, b, cpu = stage
    assert set(cpu) == {"encoder_inputs", "decoder_inputs", "decoder_labels", "encoder_inputs_mask",
                        "decoder_inputs_mask", "decoder_labels_mask"}
    assert all(t.device.type == "cpu" for t in cpu.values())
    cached = build_dataloader(cfg, "val")
    assert len(cached.dataset) == 2
    assert all(torch.equal(cpu[k], v) for k, v in next(iter(cached)).items())
    tok = cached.dataset.tokenizer
    assert (tok.PAD, tok.BOS, tok.UNK, tok.EOS) == (0, 1, 2, 3)
    src, tgt = b["encoder_inputs"], b["decoder_inputs"]
    assert src.shape == (2, 5) and tgt.shape == b["decoder_labels"].shape == (2, 7)
    assert torch.equal(b["decoder_labels_mask"], b["decoder_labels"].ne(tok.PAD).float())
    assert torch.equal(b["decoder_inputs_mask"], tgt.eq(tok.PAD).float())
    assert create_padding_mask(src).shape == (2, 1, 1, 5)
    assert create_look_ahead_mask(tgt.size(1)).shape == (1, 1, 7, 7)
    assert create_decoder_self_mask(tgt).shape == (2, 1, 7, 7)
    out = run(model.eval(), b)
    dim = cfg["model"]["d_model"]
    assert out.encoder_outputs.last_hidden_state.shape == (*src.shape, dim)
    assert out.decoder_outputs.last_hidden_state.shape == (*tgt.shape, dim)
    assert out.logits.shape == (*tgt.shape, len(tok))
    assert torch.allclose(out.logits, model.decode(tgt, model.encode(src)).logits)


@torch.no_grad()
def test_padding_mask(stage):
    _, model, b, _ = stage
    pad = b["encoder_inputs_mask"].bool()
    assert pad.any() and (~pad).any()
    before = run(model.eval(), b)

    def corrupt(module, inputs, features):
        return torch.where(pad.unsqueeze(-1), torch.randn_like(features) * 100, features)

    hook = model.encoder.embedding.register_forward_hook(corrupt)
    try:
        after = run(model, b)
    finally:
        hook.remove()
    diff = before.encoder_outputs.last_hidden_state - after.encoder_outputs.last_hidden_state
    assert diff[~pad].abs().max().item() < 1e-5
    assert (before.logits - after.logits).abs().max().item() < 1e-5


@torch.no_grad()
def test_look_ahead(stage):
    cfg, model, b, _ = stage
    original = run(model.eval(), b).logits
    changed = b["decoder_inputs"].clone()
    changed[:, 4:] = cfg["data"]["special_tokens"]["unk_idx"]
    assert not torch.equal(changed[:, 4:], b["decoder_inputs"][:, 4:])
    altered = run(model, {**b, "decoder_inputs": changed}).logits
    assert (original[:, :4] - altered[:, :4]).abs().max().item() < 1e-5


def test_backward_and_frozen_weights(stage):
    cfg, model, b, _ = stage
    pad = cfg["data"]["special_tokens"]["pad_idx"]
    criterion = MaskedLabelSmoothingLoss(pad, cfg["training"]["label_smoothing"])
    shared_cfg = deepcopy(cfg)
    shared_cfg["model"].update(share_embedding=True, norm_first=True)
    shared = TransformerModel(shared_cfg).to(b["encoder_inputs"].device)
    assert shared.encoder.embedding.word_embeddings.weight is shared.decoder.embedding.word_embeddings.weight
    for network in (model, shared):
        network.train()
        network.zero_grad(set_to_none=True)
        loss, count = criterion.compute_with_count(run(network, b).logits, b["decoder_labels"])
        assert torch.isfinite(loss) and count == b["decoder_labels_mask"].sum()
        loss.backward()
        for name, parameter in network.named_parameters():
            if parameter.requires_grad:
                assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        for stack in (network.encoder, network.decoder):
            pe = stack.embedding.position_embeddings.weight
            word = stack.embedding.word_embeddings.weight
            assert not pe.requires_grad and pe.grad is None
            assert torch.all(pe[0, 0::2] == 0) and torch.all(pe[0, 1::2] == 1)
            assert torch.count_nonzero(word[pad]) == 0 and torch.count_nonzero(word.grad[pad]) == 0
        network.zero_grad(set_to_none=True)
        network.eval()


def test_amp_bf16_fp16(stage):
    cfg, model, b, _ = stage
    device = b["encoder_inputs"].device.type
    criterion = MaskedLabelSmoothingLoss(model.pad_idx, cfg["training"]["label_smoothing"])
    for dtype in (torch.bfloat16, torch.float16):
        model.train()
        model.zero_grad(set_to_none=True)
        scaler = torch.amp.GradScaler(device, enabled=(device == "cuda" and dtype == torch.float16))
        with torch.autocast(device_type=device, dtype=dtype):
            out = run(model, b)
            loss = criterion(out.logits, b["decoder_labels"])
        assert out.logits.dtype == dtype
        for value in (out.encoder_outputs.last_hidden_state, out.decoder_outputs.last_hidden_state, out.logits, loss):
            assert torch.isfinite(value).all(), dtype
        scaler.scale(loss).backward()
        if scaler.is_enabled():
            for param in model.parameters():
                if param.requires_grad and param.grad is not None:
                    assert torch.isfinite(param.grad).all(), dtype
        else:
            for param in model.parameters():
                if param.requires_grad:
                    assert param.grad is not None and torch.isfinite(param.grad).all(), dtype
        model.zero_grad(set_to_none=True)
        model.eval()


def test_noam_curve():
    cfg = load_config(ROOT / "configs/base.yaml")
    warmup = cfg["training"]["scheduler"]["warmup_steps"]
    dim = cfg["model"]["d_model"]
    schedule = NoamDecayScheduler(dim, warmup)
    rates = [schedule(step) for step in range(2 * warmup)]
    peak = rates.index(max(rates))
    assert peak == warmup - 1 == 3999
    assert rates[0] == pytest.approx(dim ** -0.5 * warmup ** -1.5)
    assert rates[peak] == pytest.approx((dim * warmup) ** -0.5)
    assert all(rates[i] < rates[i + 1] for i in range(peak))
    assert all(rates[i] > rates[i + 1] for i in range(peak, len(rates) - 1))
