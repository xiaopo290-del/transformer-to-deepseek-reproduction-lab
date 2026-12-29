# 04 · DeepSeek-R1 Medical CoT Reasoning Fine-Tuning (4-bit NF4 QLoRA)

End-to-end **4-bit NF4 Double-Quantized QLoRA** fine-tuning and rigorous Chinese clinical reasoning evaluation of **`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`** on **`FreedomIntelligence/medical-o1-reasoning-SFT` (`zh`)**, engineered specifically to train and evaluate comfortably inside a **single 8 GB VRAM RTX 4060 GPU** on Windows/Linux using native `transformers + peft + bitsandbytes` (zero Linux-only Unsloth/Triton dependency).

---

## Verified 4-bit QLoRA Training & 50-Sample Evaluation (RTX 4060 8 GB)

Full structured logs are saved in [`results/train_log.json`](./results/train_log.json) and [`results/eval_metrics.json`](./results/eval_metrics.json).

### 1. Training Efficiency & Memory Profile (200 Optimizer Steps = 1,600 Clinical CoT Examples)

- **Base Model**: `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` (`1,795,552,768` total params), loaded in **4-bit NF4** with **Double Quantization** and **`bfloat16` compute dtype** (`2.51 GB` static VRAM).
- **LoRA Configuration**: `r=16, alpha=16, dropout=0.05` across all **7 linear projections** (`q/k/v/o/gate/up/down_proj`) → **`18,464,768` trainable parameters (`1.0284%`)**, saved adapter size **`70.49 MB`** (**50× smaller** than 3.55 GB full BF16 weights).
- **Memory Optimization**: `gradient_checkpointing=True`, `use_cache=False`, `PagedAdamW8bit`, `micro_batch=2 × grad_accum=4` (`effective_batch=8`), peak VRAM **`6,966.1 MB / 8,188 MB`**.
- **Loss Convergence**: `2.8726` (Step 10) → `2.5313` (Step 40) → `2.4381` (Step 100) → **`2.3560` (Step 200)**.

### 2. Held-Out 50-Sample Chinese Medical QA Evaluation (`train[-50:]`)

Evaluated with identical seeds (`seed=3407`) using DeepSeek-R1's recommended sampling protocol (`do_sample=True, temperature=0.6, top_p=0.95, repetition_penalty=1.1, max_new_tokens=768`):

| Metric | 4-bit Base (Pre-SFT) | **QLoRA SFT (200 Steps)** | Absolute Delta | Relative Gain |
| :--- | ---: | ---: | ---: | ---: |
| **`<think>` Format Compliance** | `92.00%` (`0.9200`) | **`94.00%` (`0.9400`)** | `+2.00%` | *(+30% vs. greedy `64%`)* |
| **Chinese `jieba` BLEU-1** | `0.162650` | **`0.253150`** | `+0.090500` | **`+55.6%`** |
| **Chinese `jieba` BLEU-4** | `0.025735` | **`0.050771`** | `+0.025036` | **`+97.3%`** |
| **Chinese `jieba` ROUGE-1** | `0.255487` | **`0.349468`** | `+0.093981` | **`+36.8%`** |
| **Chinese `jieba` ROUGE-2** | `0.066791` | **`0.109743`** | `+0.042951` | **`+64.3%`** |
| **Chinese `jieba` ROUGE-L** | `0.175530` | **`0.230659`** | `+0.055129` | **`+31.4%`** |
| *Diagnostic: Naive `str.split()` BLEU-1* | *`0.014339`* | *`0.004970`* | *`-0.009369`* | *Exposes whitespace-split bug* |

<p align="center">
  <img src="./results/qlora_train_loss.png" alt="DeepSeek-R1 4-bit QLoRA Training Loss" width="48%">
  <img src="./results/r1_medical_eval.png" alt="DeepSeek-R1 Base vs QLoRA SFT 50-Sample Metrics" width="48%">
</p>

---

## Key Engineering Solutions

1. **EOS-Safe Prompt Masking & Smart CoT Truncation (`data/medical_sft.py`)**:
   - Masks prompt tokens prior to `### Response:\n` with `-100` while preserving the trailing `EOS` supervision signal even though Qwen2 shares `pad_token_id == eos_token_id`.
   - When an example exceeds `max_seq_length=1024`, drops static instruction text first and trims intermediate CoT while strictly preserving `Question`, `</think>`, final `Response`, and `EOS`.
2. **Chinese Word-Level CoT Evaluation (`eval/metrics.py`)**:
   - Strips `<think>...</think>` reasoning blocks before scoring final clinical conclusions against ground-truth `Response`, using `jieba` word segmentation + smoothed BLEU-1/4 + rolling-array DP ROUGE-1/2/L (fixing the `~0.01` whitespace-splitting bug).
3. **Eliminating `<think>` Repetition Loops (`infer_case.py` & `configs/base.yaml`)**:
   - Pure greedy decoding (`do_sample=False`) frequently traps Distill-R1 models in repetitive self-reflection loops (`64%` format compliance). Adopting DeepSeek-R1's recommended `temperature=0.6, top_p=0.95, repetition_penalty=1.1` raised format compliance to **`94.0%`** and improved all BLEU/ROUGE scores.
4. **Offline & `transformers 5.x` Compatibility (`training/qlora_train.py`)**:
   - Passes `use_kernels=False` (preventing remote Hub kernel resolution errors) and explicitly initializes CUDA (`torch.cuda.init()`) before `reset_peak_memory_stats(0)`.

---

## Reproduction Guide

```bash
pip install -r requirements.txt

# 1. Run 6 offline unit tests (prompt masking, shared PAD/EOS, smart truncation, jieba BLEU/ROUGE)
pytest -v tests/test_r1_medical.py

# 2. Train 4-bit NF4 QLoRA adapter (200 steps, ~25 min on RTX 4060 8 GB)
#    Set HF_HUB_OFFLINE=1 if running from pre-cached local Hugging Face weights/datasets.
python training/qlora_train.py --config configs/base.yaml --max_steps 200

# 3. Evaluate Base vs. QLoRA SFT across all 50 held-out clinical test cases
python eval/run_eval.py --config configs/base.yaml --num_samples 50 --batch_size 10

# 4. Run single-question clinical CoT inference
python infer_case.py --config configs/base.yaml --adapter_dir checkpoints/r1_medical_lora
```
