"""Single-GPU 4-bit NF4 QLoRA fine-tuning with gradient accumulation and PagedAdamW8bit."""
import argparse
import json
import os
import sys
from pathlib import Path

import torch
import yaml
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          get_linear_schedule_with_warmup, set_seed)

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.medical_sft import MedicalSFTCollator, build_sft_example, load_medical_splits


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    set_seed(cfg["seed"])
    return cfg


def load_base(cfg):
    name = cfg["model_name"]
    offline = os.environ.get("HF_HUB_OFFLINE") == "1"
    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=offline)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        name, quantization_config=quant, device_map={"": 0}, dtype=torch.bfloat16,
        use_kernels=cfg.get("use_kernels", False), local_files_only=offline,
    )
    return model, tokenizer


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def get_pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


class LazyMedicalDataset(Dataset):
    def __init__(self, rows, tokenizer, cfg):
        self.rows, self.tokenizer, self.cfg = rows, tokenizer, cfg

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return build_sft_example(
            row["Question"], row["Complex_CoT"], row["Response"], self.tokenizer,
            self.cfg["max_seq_length"], mask_prompt=self.cfg["mask_prompt"],
        )


def batches(loader):
    while True:
        yield from loader


def make_optimizer(params, cfg):
    kwargs = dict(lr=float(cfg["learning_rate"]), weight_decay=cfg["weight_decay"])
    try:
        from bitsandbytes.optim import PagedAdamW8bit
        return PagedAdamW8bit(params, **kwargs)
    except (ImportError, OSError, AttributeError, RuntimeError, TypeError) as exc:
        print(f"PagedAdamW8bit unavailable; falling back to torch.optim.AdamW. ({exc})")
        return torch.optim.AdamW(params, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--max_steps", type=int)
    args = parser.parse_args()
    cfg = load_config(args.config)
    t, q = cfg["training"], cfg["qlora"]
    steps = args.max_steps if args.max_steps is not None else t["max_steps"]
    accum, interval = t["gradient_accumulation_steps"], t["logging_steps"]
    if min(steps, accum, interval) < 1:
        parser.error("max_steps, gradient_accumulation_steps, and logging_steps must be positive")
    out, dest = Path(t["output_dir"]), Path(t["save_dir"])
    out.mkdir(parents=True, exist_ok=True)
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(0)
    model, tokenizer = load_base(cfg)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(
        r=q.get("lora_r", 16), lora_alpha=q.get("lora_alpha", 16),
        lora_dropout=q.get("lora_dropout", 0.05), bias="none", task_type="CAUSAL_LM",
        target_modules=q.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj",
                                                "gate_proj", "up_proj", "down_proj"]),
    )
    model = get_peft_model(model, lora)
    model.train()
    trainable, total = model.get_nb_trainable_parameters()
    print(f"Trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.4f}%)")
    train, _ = load_medical_splits(cfg)
    loader = DataLoader(
        LazyMedicalDataset(train, tokenizer, cfg["dataset"]), shuffle=True,
        batch_size=t["per_device_batch_size"], pin_memory=True,
        collate_fn=MedicalSFTCollator(tokenizer.pad_token_id),
    )
    stream = batches(loader)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = make_optimizer(params, t)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=min(t["warmup_steps"], steps - 1),
        num_training_steps=steps,
    )
    curve, last = [], 0
    running = torch.zeros((), device=model.device)
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(accum):
            batch = {k: v.to(model.device, non_blocking=True) for k, v in next(stream).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss / accum
            loss.backward()
            running += loss.detach()
        torch.nn.utils.clip_grad_norm_(params, t["max_grad_norm"], error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step % interval == 0 or step == steps:
            mean = running.item() / (step - last)
            curve.append({"step": step, "loss": mean})
            print(f"Step {step}/{steps}  Loss {mean:.6f}", flush=True)
            running.zero_()
            last = step
    model.save_pretrained(dest, save_embedding_layers=False)
    tokenizer.save_pretrained(dest)
    size = sum(p.stat().st_size for p in dest.glob("adapter*") if p.is_file())
    log = {"train_samples": len(train), "max_steps": steps, "trainable_params": trainable,
           "total_params": total, "trainable_percent": 100 * trainable / total,
           "adapter_size_mb": size / 2**20, "optimizer": type(optimizer).__name__,
           "peak_memory_mb": torch.cuda.max_memory_allocated(0) / 2**20, "loss_curve": curve}
    save_json(out / "train_log.json", log)
    plt = get_pyplot()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot([p["step"] for p in curve], [p["loss"] for p in curve], marker="o", markersize=3)
    ax.set(title="QLoRA Medical SFT Training Loss", xlabel="Optimizer step", ylabel="Mean loss")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "qlora_train_loss.png", dpi=160)
    plt.close(fig)
    print(f"LoRA adapter saved to {dest} ({size / 2**20:.2f} MB)")


if __name__ == "__main__":
    main()
