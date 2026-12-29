# 02 · PEFT Parameter-Efficient Fine-Tuning Suite (8-Method Benchmark)

A zero-black-box, from-scratch PyTorch implementation and strictly controlled benchmark comparing **8 fine-tuning paradigms** on `bert-base-uncased` (`109.48M` parameters) over the full **GLUE SST-2** dataset (`67,349` train / `872` validation). Every PEFT module — **BitFit, P-Tuning, Prefix Tuning, P-Tuning v2, LoRA (with idempotent weight merging), and Houlsby Adapter** — is written directly in PyTorch without calling external PEFT wrappers, using isolated sampler seeds for identical mini-batch order across all methods and saving **trainable-only checkpoints**.

---

## Verified 8-Method SST-2 Benchmark (RTX 4060 8 GB, `bf16`, 3 Epochs, Seed 42)

Full structured metrics are stored in [`results/benchmark_summary.json`](./results/benchmark_summary.json) and [`results/comparison_table.md`](./results/comparison_table.md).

| Method | Trainable / Total Params | Trainable % | Best Ep | Val Loss | **Val Accuracy** | **Val F1** | Peak VRAM (MB) | **Ckpt Size (MB)** | Pareto Frontier |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | ---: | ---: | :---: |
| **`frozen`** | `769 / 109.48M` | `0.0007%` | 2 | `0.4768` | **`79.13%`** | `0.8056` | `528.2` | **`0.0048`** | Yes |
| **`bitfit`** | `103.68K / 109.48M` | `0.0947%` | 3 | `0.2683` | **`88.76%`** | `0.8918` | `1,687.6` | **`0.4270`** | Yes |
| **`lora` (`r=8, α=32`)** | `295.68K / 109.78M` | **`0.2693%`** | 3 | `0.2499` | **`91.86%`** | **`0.9210`** | `1,887.2` | **`1.1443`** | **Yes (Best Efficiency)** |
| **`p_tuning_v2`** | `369.41K / 109.85M` | `0.3363%` | 3 | `0.3100` | `86.93%` | `0.8750` | `1,721.6` | `1.4143` | — |
| **`p_tuning`** | `1.20M / 110.68M` | `1.0818%` | 3 | `0.2904` | `89.33%` | `0.8956` | `2,072.4` | `4.5705` | — |
| **`adapter` (`a=64`)** | `2.42M / 111.86M` | `2.1620%` | 2 | `0.2315` | **`92.32%`** | **`0.9261`** | `1,885.3` | `9.2734` | **Yes (Top PEFT Acc)** |
| **`prefix_tuning`** | `14.78M / 124.26M` | `11.8949%` | 3 | `0.2461` | `91.17%` | `0.9151` | `1,919.2` | `56.3880` | — |
| **`full_ft`** | `109.48M / 109.48M` | `100.0000%` | 2 | `0.2232` | **`92.66%`** | **`0.9289`** | `3,104.3` | `417.7084` | Yes (Ceiling) |

<p align="center">
  <img src="./results/peft_comparison.png" alt="PEFT 8-Method Pareto Frontier and Accuracy" width="840">
</p>

### LoRA Weight Merging Verification (`infer.py --merge_lora`)

Merging all 24 LoRA adapters ($W' = W_0 + \frac{\alpha}{r}BA$) into the frozen BERT projections produces **bit-exact identical logits** while eliminating branch overhead:

| Sample Input | Unmerged Logit / Prob | Merged Logit / Prob | Max Error | Steady-State Forward Latency |
| :--- | :--- | :--- | :---: | :---: |
| *"A boring, predictable disaster that wasted two hours of my life."* | `-5.906250` (`P=0.002715`) | `-5.906250` (`P=0.002715`) | **`0.000000`** | `16.28 ms → 12.77 ms` (**-22%**) |
| *"Not bad at all, surprisingly heartfelt and witty."* | `+6.343750` (`P=0.998245`) | `+6.343750` (`P=0.998245`) | **`0.000000`** | `15.47 ms → 10.86 ms` (**-30%**) |

---

## Key Implementation Details

- **Gradient Penetration in `LoRALayer`**: Freezes `base_layer` strictly via `requires_grad_(False)` (never wrapping `base_layer(x)` in `torch.no_grad()`), preserving $\partial\mathcal{L}/\partial x = W_0^T g$ to upstream layers (`+2.96%` gain vs. `no_grad()` baseline).
- **Houlsby Residual Adapter**: Wraps existing `BertSelfOutput` / `BertOutput` modules in-place without duplicating pretrained weights, adding residual `x + up(GELU(down(x)))` with near-zero `up_proj` init ($\sigma=10^{-3}$) and unfrozen `LayerNorm`s (`+11.02%` gain vs. residual-free baseline).
- **`transformers 5.x` Deep Prefix Compatibility**: Uses a custom `PrefixBertSelfAttention` wrapper with `ContextVar`-scoped prefix tensors (`try/finally` cleanup) supporting both additive float and boolean SDPA masks without relying on deprecated tuple `past_key_values`.
- **AMP-Safe Classification Head**: All 8 models output raw logits trained with FP32-cast `BCEWithLogitsLoss`, passing 20/20 unit tests across both FP32 and CUDA BF16.

---

## Reproduction Guide

```bash
pip install -r requirements.txt

# 1. Run 20 offline unit tests (all 8 methods x FP32/BF16, LoRA merge, Adapter residual, Prefix mask)
pytest -v tests/test_peft_suite.py

# 2. Download GLUE SST-2 parquet files to ./datasets/sst2/data/{train,validation}-00000-of-00001.parquet
#    (e.g., from Hugging Face `nyu-mll/glue`, config `sst2`)

# 3. Run full 8-method benchmark (or pass --methods lora,adapter for a subset)
python run_benchmark.py --config configs/base.yaml

# 4. Run sentiment inference with optional zero-overhead LoRA weight merging
python infer.py --method lora --merge_lora --texts "A heartfelt masterpiece." "Utterly predictable."
```
