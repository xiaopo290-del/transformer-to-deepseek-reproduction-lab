"""Single-question clinical CoT inference CLI (uses 4-bit base model if --adapter_dir is omitted)."""
import argparse
import time

import torch
from peft import PeftModel
from transformers import set_seed

from data.medical_sft import CLINICAL_APPENDICITIS_QUESTION, INFER_PROMPT_STYLE
from eval.metrics import extract_think_and_answer
from training.qlora_train import load_base, load_config


def load_adapter(model, directory):
    return PeftModel.from_pretrained(model, str(directory), is_trainable=False).eval()


@torch.inference_mode()
def generate(model, tokenizer, questions, max_new_tokens, gen_cfg=None):
    gen_cfg = gen_cfg or {}
    do_sample = gen_cfg.get("do_sample", True)
    decoding = {"do_sample": do_sample,
                "repetition_penalty": gen_cfg.get("repetition_penalty", 1.1)}
    if do_sample:
        decoding.update(temperature=gen_cfg.get("temperature", 0.6),
                        top_p=gen_cfg.get("top_p", 0.95))
    tokenizer.padding_side = "left"
    prompts = [INFER_PROMPT_STYLE.format(q, question=q) for q in questions]
    inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(model.device)
    prompt_len = inputs["input_ids"].shape[1]
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
    start = time.perf_counter()
    outputs = model.generate(
        **inputs, max_new_tokens=max_new_tokens, use_cache=True,
        pad_token_id=tokenizer.pad_token_id, **decoding,
    )
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
    elapsed = time.perf_counter() - start
    suffixes = outputs[:, prompt_len:].cpu()
    results = []
    for ids in suffixes:
        # Restore opening <think> tag since the prompt ends with <think>.
        raw = "<think>" + tokenizer.decode(ids, skip_special_tokens=True)
        results.append({"raw": raw, **extract_think_and_answer(raw)})
    return results, suffixes.shape[1], elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--adapter_dir", help="Path to local LoRA adapter directory")
    parser.add_argument("--question", default=CLINICAL_APPENDICITIS_QUESTION)
    parser.add_argument("--max_new_tokens", type=int)
    args = parser.parse_args()
    cfg = load_config(args.config)
    gen = cfg["generation"]
    limit = args.max_new_tokens if args.max_new_tokens is not None else gen.get("max_new_tokens", 512)
    if limit < 1 or not args.question.strip():
        parser.error("Question must be non-empty and max_new_tokens must be positive")
    model, tokenizer = load_base(cfg)
    if args.adapter_dir:
        model = load_adapter(model, args.adapter_dir)
    model.eval()
    set_seed(cfg["seed"])
    results, count, elapsed = generate(model, tokenizer, [args.question], limit, gen_cfg=gen)
    result = results[0]
    print(f"Clinical Question:\n{args.question}\n")
    if result["has_valid_think"]:
        print(f"Chain-of-Thought:\n<think>\n{result['think_text']}\n</think>\n")
        print(f"Final Clinical Conclusion:\n{result['answer_text']}\n")
    else:
        print(f"Incomplete <think> tags; raw output:\n{result['raw']}\n")
    print(f"Throughput: {count / elapsed:.2f} tokens/s ({count} tokens in {elapsed:.2f}s)")


if __name__ == "__main__":
    main()
