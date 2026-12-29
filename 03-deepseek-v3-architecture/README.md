# 03 · DeepSeek-V3 Core Architecture From Scratch (Pure PyTorch)

A clean, single-GPU, pure-PyTorch from-scratch implementation of the core **DeepSeek-V3** Transformer architecture — featuring **RMSNorm**, **YaRN RoPE**, **Multi-Head Latent Attention (MLA)** with both **`naive` and `absorb` (matrix-absorption) modes**, **SwiGLU MLP**, and **DeepSeekMoE** with **Shared + Fine-Grained Routed Experts**, **Group-Limited Routing**, and **Auxiliary-Loss-Free Dynamic Bias Load Balancing**.

Unlike inference-only reference skeletons that require Triton FP8 kernels and multi-node `torch.distributed`, this repository supports **full-sequence BF16 training (`use_cache=False`) AND incremental KV-cached autoregressive decoding (`use_cache=True`)** on a single consumer RTX 4060 GPU.

---

## Verified Architecture & Pretraining Results (RTX 4060 8 GB, `bf16`)

Trained from scratch for 15 epochs (`3m 31s`, peak VRAM **`1,175.9 MB`**) on packed real **WMT16 English** text (`vocab=4,096`, `seq_len=128`, 1 Dense layer + 5 DeepSeekMoE layers). Full epoch logs are in [`results/train_summary.json`](./results/train_summary.json).

| Metric | Verified Value | Notes |
| :--- | :--- | :--- |
| **Total / Active Parameters** | **`12.69M` total / `6.79M` active** (`53.5%`) | 1 Shared + 8 Routed Experts (4 groups, Top-2 groups, Top-2 active) |
| **MLA KV Cache Compression** | **`8.0×` (`640 → 80` floats/token)** | `87.5%` KV cache memory reduction (`kv_lora_rank=64, d_rope=16`) |
| **MLA `naive` vs. `absorb` Equivalence** | **`max_logit_diff = 1.91e-06`** | `tokens_equal = True` over 32 consecutive cached autoregressive steps |
| **Best Validation / Test Perplexity** | **Val PPL `17.35` (@Ep 6) · Test PPL `17.32`** | Dropped from Ep 1 `train_ppl = 279.97` / `val_ppl = 39.89` |
| **Aux-Loss-Free MoE Load CV (`γ=0.001`)** | **`0.2428` (Ep 1) → `0.0089` (Ep 6) → `0.0013` (Ep 15)** | All `8/8` experts active & uniform with **zero auxiliary loss** |
| **Offline Unit Tests** | **`6/6 PASSED` (`3.62s`)** | RMSNorm, YaRN `mscale`, MLA `naive`/`absorb`, Gate `-inf` mask, CUDA BF16 |

<p align="center">
  <img src="./results/deepseek_v3_training.png" alt="DeepSeek-V3 Perplexity Convergence and Auxiliary-Loss-Free Expert Load" width="800">
</p>

### Verified Autoregressive Generation Samples (`generate.py --verify_equivalence`)

```text
Prompt: A young man
max_logit_diff=1.9073486e-06  tokens_equal=True
Output: A young man in a white shirt and blue jeans is playing a guitar.

Prompt: Two dogs are
max_logit_diff=1.9073486e-06  tokens_equal=True
Output: Two dogs are playing in a pool.
```

---

## Core Architectural Highlights

1. **MLA Matrix Absorption (`models/mla.py`)**:
   - Compresses all heads' Keys & Values into a shared latent vector $c_t^{KV} \in \mathbb{R}^{d_c}$ plus a decoupled RoPE key $k_t^{R} \in \mathbb{R}^{d_{\text{rope}}}$.
   - In `absorb` mode, absorbs $W^{UK}$ into $q_{\text{nope}}$ (`einsum('bshd,hdr->bshr')`) and applies $W^{UV}$ after value aggregation, caching only `[c_KV, k_pe]` (`80` floats/token vs. `640` naive).
2. **Safe Negative-Bias Group Masking (`models/moe.py`)**:
   - Replaces multiplicative zero masking (`scores * mask`) with `scores.masked_fill(~group_mask.unsqueeze(-1), float('-inf'))`, preventing unchosen groups from outranking chosen groups when auxiliary-loss-free biases become negative.
3. **Auxiliary-Loss-Free Load Balancing (`models/moe.py` & `training/trainer.py`)**:
   - Stores expert biases in a non-gradient `register_buffer('bias', zeros)` (enabled for any `dim`) updated after every optimizer step via $b_i \leftarrow b_i + \gamma \cdot \text{sign}(\bar{c} - c_i)$; routing weights always gather from un-biased `original_scores`.

---

## Reproduction Guide

```bash
pip install -r requirements.txt

# 1. Run all 6 offline unit tests (FP32 + CUDA BF16)
pytest -v tests/test_deepseek_v3.py

# 2. Place English text splits at ./datasets/wmt16_en/{train,val,test}.en and train 15 epochs
python train.py --config configs/base.yaml

# 3. Generate text and verify exact naive vs. absorb equivalence
python generate.py --config configs/base.yaml --verify_equivalence \
  --prompts "A young man" "Two dogs are" "A woman in a red"
```
