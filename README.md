# Transformer to DeepSeek Reproduction Lab

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x%20CUDA%20BF16-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hardware](https://img.shields.io/badge/Verified%20GPU-RTX%204060%208GB-76B900?logo=nvidia&logoColor=white)](#hardware--reproducibility)
[![Tests](https://img.shields.io/badge/Unit%20Tests-38%2F38%20Passing-2ea44f)](#quick-verification-unit-tests)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **A clean, from-scratch PyTorch engineering portfolio tracing modern LLM evolution from the original Transformer to PEFT, DeepSeek-V3 (MLA + Auxiliary-Loss-Free MoE), and 4-bit NF4 QLoRA reasoning fine-tuning — fully implemented, ablated, and verified on a single consumer RTX 4060 (8 GB VRAM).**

---

## Technical Progression

```
  01. Foundation (Seq2Seq)         02. Efficient Adaptation         03. Frontier LLM Core            04. Domain Reasoning SFT
  ────────────────────────         ────────────────────────         ────────────────────────         ────────────────────────
  Transformer From Scratch   ──▶   8-Method PEFT Suite        ──▶   DeepSeek-V3 Architecture   ──▶   DeepSeek-R1 Medical CoT
  • Joint BPE 20k + 6L Enc-Dec     • Hand-written LoRA, Adapter,    • RMSNorm + YaRN RoPE            • 4-bit NF4 Double-Quant QLoRA
  • Pre-LN vs Post-LN ablation       BitFit, Prefix, P-Tuning v1/v2 • MLA Matrix Absorption (8× KV)  • PagedAdamW8bit + Grad Ckpt
  • Beam Search + Attn Heatmap     • LoRA weight merge (0-overhead) • Aux-Loss-Free MoE Balancing    • <think> CoT + jieba BLEU/ROUGE
```

---

## Portfolio Overview

All experiments below were executed end-to-end on real public datasets using a single **NVIDIA RTX 4060 Laptop GPU (8 GB VRAM, native `bfloat16`)**.

| Module | Core Architecture & Methods | Real Dataset | Peak VRAM | Verified Headline Metrics | Key Ablation / Engineering Finding |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **[01-transformer-from-scratch](./01-transformer-from-scratch)** | 6L Encoder-Decoder (`71.9M` params), Joint BPE (`18,105`), Noam Warmup, Beam Search (`k=4, α=0.6`) | WMT16 / Multi30k (`de→en`, `29k / 1,014 / 1,000`) | ~3.2 GB | `Val Loss 2.8951` · **sacrebleu BLEU-4 `38.41`** · Tokenized BLEU-1 `0.6689` | Diagnosed 6-layer **Post-LN encoder rank collapse** (`BLEU-1 0.3838`) via 3-way ablation; switching to **Pre-LN** cured collapse (`0.6689`). |
| **[02-peft-finetuning-suite](./02-peft-finetuning-suite)** | From-scratch PyTorch implementation of **8 paradigms**: Frozen, Full FT, BitFit, P-Tuning, Prefix, P-Tuning v2, LoRA, Adapter | GLUE SST-2 (`67,349` train / `872` val) | `0.53–3.10 GB` | Full FT `92.66%` · **Adapter `92.32%`** · **LoRA `91.86%`** (`0.27%` params, `1.14 MB` ckpt) · BitFit `88.76%` | Fixed frozen-base `no_grad()` gradient severing in LoRA (`+2.96%`), Houlsby residual init in Adapter (`+11.02%`), and bit-exact LoRA weight merge (`22–30%` faster). |
| **[03-deepseek-v3-architecture](./03-deepseek-v3-architecture)** | Pure-PyTorch **DeepSeek-V3** (`12.69M` total / `6.79M` active): RMSNorm, YaRN RoPE, **MLA (`naive` & `absorb`)**, **DeepSeekMoE** | WMT16 English (`29k / 1,014 / 1,000`, packed `seq=128`) | `1.18 GB` | **Test PPL `17.32`** · **MLA `8.0×` KV compression** (`max_diff = 1.91e-6`) · **MoE CV `0.2428 → 0.0013`** | Fixed negative-bias group-mask leakage (`-inf` masking); proved **Auxiliary-Loss-Free bias balancing** achieves near-perfect 8/8 expert uniformity with zero aux loss. |
| **[04-deepseek-r1-medical-cot](./04-deepseek-r1-medical-cot)** | **4-bit NF4 QLoRA** (`r=16, α=16`, 7 linear targets, `1.03%` trainable) on `DeepSeek-R1-Distill-Qwen-1.5B` + `PagedAdamW8bit` | `medical-o1-reasoning-SFT` (`zh`, `16,137` train / `50` held-out test) | `6.97 GB` | Adapter **`70.49 MB`** · **Think Format `94.0%`** · **BLEU-1 `+55.6%`** · **BLEU-4 `+97.3%`** · **ROUGE-1 `+36.8%`** · **ROUGE-L `+31.4%`** | Exposed whitespace-split Chinese BLEU bug (`0.005` vs `jieba 0.253`); eliminated greedy `<think>` repetition loops via official R1 sampling (`64% → 94%` compliance). |

---

## Verified Experimental Visualizations

### 1. Transformer Cross-Attention Alignment (WMT16 `de→en`, Pre-LN Beam Search)
<p align="center">
  <img src="./results/01_transformer_attn_heatmap.png" alt="Transformer Cross-Attention Alignment Heatmap" width="760">
</p>

### 2. PEFT 8-Method Parameter-Efficiency Pareto Frontier & Accuracy (GLUE SST-2)
<p align="center">
  <img src="./results/02_peft_pareto_comparison.png" alt="PEFT Pareto Frontier and Accuracy Comparison" width="860">
</p>

### 3. DeepSeek-V3 Pretraining Perplexity & Auxiliary-Loss-Free MoE Load Balance (`CV = 0.0013`)
<p align="center">
  <img src="./results/03_deepseek_v3_training.png" alt="DeepSeek-V3 Perplexity and MoE Expert Load Balance" width="820">
</p>

### 4. DeepSeek-R1 4-bit NF4 QLoRA Loss Curve & 50-Sample Chinese Medical QA Evaluation
<p align="center">
  <img src="./results/04_r1_qlora_train_loss.png" alt="DeepSeek-R1 QLoRA Training Loss" width="48%">
  <img src="./results/04_r1_medical_eval.png" alt="DeepSeek-R1 Base vs QLoRA SFT Chinese Medical QA Evaluation" width="48%">
</p>

---

## Key Engineering Findings & Ablations

1. **6-Layer Post-LN Encoder Rank Collapse vs. Pre-LN (`01-transformer-from-scratch`)**:
   - Standard 6-layer Post-LN (`norm_first=False`) with Noam warmup suffered severe encoder representation collapse (`val_loss=3.9476`, `BLEU-1=0.3838`, encoder output pairwise diff `4.7e-5`). A controlled 3-way 5-epoch ablation proved **Pre-LN (`norm_first=True`)** completely eliminates collapse, converging to `best_val_loss=2.8951` and **`sacrebleu BLEU-4 = 38.41`**.
2. **PEFT Gradient Penetration, Residual Init & Zero-Overhead Merging (`02-peft-finetuning-suite`)**:
   - Wrapping a frozen LoRA base linear layer in `torch.no_grad()` severs $\partial \mathcal{L} / \partial x = W_0^T g$ to earlier layers; freezing via `requires_grad_(False)` alone raises SST-2 accuracy from `88.9%` to **`91.86%`** (`1.14 MB` trainable-only checkpoint vs. `417.71 MB` Full FT — **365× smaller**), and `merge_weights()` delivers **0.000000 logit delta** with **22–30% lower inference latency**.
   - Restoring Houlsby residual connections (`x + up(GELU(down(x)))`) with near-zero `up_proj` init lifts Adapter accuracy from `81.3%` to **`92.32%`**, forming a clean 5-point Pareto frontier (`Frozen → BitFit → LoRA → Adapter → Full FT`).
   - Replaced deprecated tuple `past_key_values` with a `transformers 5.x`-compatible `PrefixBertSelfAttention` wrapper backed by a `ContextVar` prefix bank to prevent cross-batch graph retention.
3. **MLA Weight Absorption & Auxiliary-Loss-Free MoE (`03-deepseek-v3-architecture`)**:
   - Absorbing $W^{UK}$ into $q_{\text{nope}}$ and $W^{UV}$ into the output projection shrinks per-token KV cache from `640` to `80` floats (**exact 8.0× compression / 87.5% reduction**) while matching naive multi-head attention within **`max_logit_diff = 1.91e-06`** (`tokens_equal=True` over 32 autoregressive steps).
   - Updating non-gradient expert biases via $b_i \leftarrow b_i + \gamma \cdot \text{sign}(\bar{c} - c_i)$ (`γ = 0.001`) drove global 8-expert routing CV down from **`0.2428` (Ep 1) → `0.0089` (Ep 6) → `0.0013` (Ep 15)** with zero auxiliary loss gradient interference, while replacing `* mask` with `masked_fill(..., -inf)` prevented negative-bias group leakage.
4. **8 GB VRAM QLoRA Engineering & DeepSeek-R1 Decoding Protocol (`04-deepseek-r1-medical-cot`)**:
   - Combining 4-bit NF4 double quantization (`bnb_4bit_compute_dtype=bf16`), gradient checkpointing, `PagedAdamW8bit`, and EOS-safe prompt masking fits 1.78B QLoRA (`r=16`, 7 targets) inside **`6.97 GB` peak VRAM** (surviving transient long-sequence spikes without OOM).
   - Exposing two real evaluation pitfalls: (a) whitespace `str.split()` collapses Chinese BLEU to `~0.005–0.011`, fixed via `</think>` answer extraction + `jieba` word-level BLEU/ROUGE; (b) greedy decoding (`do_sample=False`) traps Distill-R1 inside `<think>` repetition loops (`64%` compliance), resolved by switching to official R1 sampling (`T=0.6, top_p=0.95, repetition_penalty=1.1`), jumping compliance to **`94.0%`** and lifting BLEU-1 by **`+55.6%`** and BLEU-4 by **`+97.3%`**.

---

## Repository Structure

```text
transformer-to-deepseek-reproduction-lab/
├── 01-transformer-from-scratch/   # WMT16 de->en Transformer, BPE, Beam Search, Pre-LN ablation
├── 02-peft-finetuning-suite/      # 8 hand-written PEFT paradigms on SST-2 + Pareto benchmark
├── 03-deepseek-v3-architecture/   # Pure-PyTorch DeepSeek-V3 (RMSNorm, YaRN, MLA 8x, Aux-Free MoE)
├── 04-deepseek-r1-medical-cot/    # 4-bit NF4 QLoRA DeepSeek-R1 medical CoT + jieba BLEU/ROUGE
├── results/                       # Verified high-resolution figures embedded above
├── .gitignore                     # Excludes checkpoints, raw datasets, caches, secrets
├── LICENSE                        # MIT License
└── README.md                      # This portfolio overview
```

---

## Hardware & Reproducibility

- **Verified Hardware**: Single NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, native `bfloat16`), Windows 11, Python 3.12, PyTorch 2.x + CUDA 12.x.
- **No Weights or Raw Datasets Committed**: Per best practices, model checkpoints (`.pt`, `.safetensors`) and raw datasets are git-ignored. Each subproject `README.md` provides exact instructions to fetch its public dataset / base weights and reproduce every number from scratch.

### Quick Verification (Unit Tests)

All 4 subprojects include fast, self-contained offline `pytest` suites (38 tests total, running in seconds without downloading datasets or large weights):

```bash
# 1. Transformer architecture, causal/padding masks & gradient checks
cd 01-transformer-from-scratch && pytest -v tests/test_stage1_mvp.py

# 2. All 8 PEFT paradigms (FP32 & BF16, LoRA gradient flow & merge, Adapter residual, Prefix mask)
cd ../02-peft-finetuning-suite && pytest -v tests/test_peft_suite.py

# 3. DeepSeek-V3 (RMSNorm, YaRN, MLA naive vs absorb <1e-4 & 8x cache, Gate negative bias, BF16)
cd ../03-deepseek-v3-architecture && pytest -v tests/test_deepseek_v3.py

# 4. DeepSeek-R1 medical SFT (EOS-safe prompt masking, CoT truncation, <think> parser, jieba metrics)
cd ../04-deepseek-r1-medical-cot && pytest -v tests/test_r1_medical.py
```

---

## License

This repository is released under the [MIT License](LICENSE).
