# 01 · Transformer From Scratch (*Attention Is All You Need*)

A clean, modular, from-scratch PyTorch implementation of the 6-layer Encoder–Decoder Transformer trained end-to-end on real **WMT16 / Multi30k (`de → en`)** parallel text, complete with joint 20k BPE tokenization, token-budget dynamic batching, Noam warmup scheduling, label-smoothed cross-entropy, autoregressive Greedy & Beam Search decoding, and cross-attention alignment visualization.

---

## Verified Benchmark Results (RTX 4060 8 GB, `bf16`)

### 1. Architecture Stability Ablation: 6-Layer Post-LN Collapse vs. Pre-LN Fix

| Variant (5-Epoch Controlled Ablation) | `norm_first` | `dropout` | `lr_scale` | Val Loss (Ep 5) | Encoder Pairwise Diff | Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Post-LN Baseline (`run1`) | `False` | `0.1` | `1.0` | `3.9476` | `4.7e-5` | Severe encoder rank collapse (`BLEU-1 0.3838`) |
| Post-LN Half-LR | `False` | `0.1` | `0.5` | `3.9610` | `~5e-5` | Still collapsed |
| **Pre-LN (`configs/base.yaml`)** | **`True`** | **`0.2`** | **`1.0`** | **`3.2140`** | Healthy variance | **Collapse eliminated — full convergence** |

### 2. Full 1,000-Sentence WMT16 Test Evaluation (`best_val_loss = 2.8951 @ Ep 16`)

- **Model**: 6 Encoder + 6 Decoder layers, `d_model=512`, `num_heads=8`, `d_ff=2048`, Joint BPE vocab `18,105` (**71,910,912 parameters**).
- **Stage 1 Unit Tests**: `6/6 PASSED` (masks, positional encoding, MHA shapes, forward/backward gradients).
- **Stage 2 Overfit Sanity**: Synthetic copy task `loss=0.0011 (100% acc)`, real WMT16 mini-batch `loss=0.0030 (100% acc)`.

| Decode Strategy | Tokenized Lower BLEU-1 | Detokenized Lower BLEU-1 | **sacrebleu BLEU-4** |
| :--- | :---: | :---: | :---: |
| Greedy Decoding | `0.6633` | `0.6170` | `37.51` |
| **Beam Search (`k=4, α=0.6`)** | **`0.6689`** | **`0.6254`** | **`38.41`** |

### Cross-Attention Alignment Heatmap (Verified Real Test Translation)

<p align="center">
  <img src="./results/attn_heatmap.png" alt="Transformer Cross-Attention Alignment Heatmap" width="720">
</p>

---

## Directory Layout

```text
01-transformer-from-scratch/
├── configs/base.yaml          # Pre-LN 6L/6L Transformer + Noam + Beam Search config
├── data/
│   ├── preprocess.py          # Sacremoses tokenization + subword-nmt joint 20k BPE
│   └── pipeline.py            # Token-budget dynamic batching & vocabulary loader
├── models/
│   ├── components.py          # Sinusoidal PE, MultiHeadAttention, PositionwiseFFN
│   └── transformer.py         # Full Encoder-Decoder Transformer with attention capture
├── training/
│   ├── components.py          # LabelSmoothingLoss & NoamLR scheduler
│   └── trainer.py             # BF16 AMP training loop, TensorBoard, checkpoint resume
├── evaluation/
│   ├── decoder.py             # Autoregressive Greedy & length-penalized Beam Search + heatmap
│   └── metrics.py             # BLEU-1 & sacrebleu BLEU-4 scoring
├── tests/
│   ├── test_stage1_mvp.py     # Unit tests (masks, shapes, gradients)
│   └── test_stage2_overfit.py # Copy-task & real-subset overfit sanity tests
├── train.py / eval.py / infer.py
└── results/attn_heatmap.png
```

---

## Reproduction Guide

```bash
pip install -r requirements.txt

# 1. Offline architecture & mask unit tests
pytest -v tests/test_stage1_mvp.py

# 2. Place Multi30k / WMT16 parallel files under ./datasets/wmt16/{train,val,test}.{de,en}
#    and build joint 20k BPE codes + vocabulary
python data/preprocess.py --config configs/base.yaml

# 3. Train Pre-LN Transformer on GPU (BF16 AMP, early stopping + checkpointing)
python train.py --config configs/base.yaml

# 4. Evaluate on 1,000-sentence test split with Beam Search + export attention heatmap
python eval.py --config configs/base.yaml --decode_strategy beam --save_heatmap

# 5. Interactive single-sentence translation
python infer.py --config configs/base.yaml --text "Ein junger Mann spielt Gitarre im Park."
```
