"""Evaluate 4-bit Base and QLoRA SFT models sequentially on identical held-out medical test cases."""
import argparse
import sys
from pathlib import Path

from transformers import set_seed

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.medical_sft import CLINICAL_APPENDICITIS_QUESTION, load_medical_splits
from eval.metrics import compute_chinese_metrics
from infer_case import generate, load_adapter
from training.qlora_train import get_pyplot, load_base, load_config, save_json

LABELS = {"format_compliance_rate": "Think format", "bleu1": "BLEU-1", "bleu4": "BLEU-4",
          "rouge1": "ROUGE-1", "rouge2": "ROUGE-2", "rougeL": "ROUGE-L",
          "naive_split_bleu1": "Naive BLEU-1"}
MODELS = {"base": "Base", "qlora_sft": "QLoRA SFT"}


def evaluate(model, tokenizer, samples, key, batch_size, gen):
    model.eval()
    limit = gen["max_new_tokens"]
    case = generate(model, tokenizer, [CLINICAL_APPENDICITIS_QUESTION], limit, gen_cfg=gen)[0][0]
    for start in range(0, len(samples), batch_size):
        batch = samples[start:start + batch_size]
        questions = [row["question"] for row in batch]
        results, _, _ = generate(model, tokenizer, questions, limit, gen_cfg=gen)
        for row, result in zip(batch, results, strict=True):
            row[key] = result
        print(f"{MODELS[key]}  {start + len(batch)}/{len(samples)}", flush=True)
    scores = compute_chinese_metrics([row[key]["raw"] for row in samples],
                                     [row["reference"] for row in samples])
    return {"clinical_case": case, "metrics": {k: float(v) for k, v in scores.items()}}


def write_report(out, comparison):
    base = comparison["base"]["metrics"]
    tuned = comparison["qlora_sft"]["metrics"]
    lines = ["# Medical QA Fine-Tuning Evaluation Report", "", f"Test samples: {comparison['num_samples']}, "
             f"max_new_tokens: {comparison['max_new_tokens']}.", "",
             "| Metric | Base | QLoRA SFT | Delta |", "|---|---:|---:|---:|"]
    for key, label in LABELS.items():
        a, b = base[key], tuned[key]
        lines.append(f"| {label} | {a:.6f} | {b:.6f} | {b-a:+.6f} |")
    lines.extend(["", "## Clinical Case Comparison", "", comparison["clinical_question"]])
    for key, name in MODELS.items():
        case = comparison[key]["clinical_case"]
        lines.extend(["", f"### {name}", ""])
        if case["has_valid_think"]:
            lines.extend(["#### Chain-of-Thought (<think>)", "", case["think_text"], "",
                          "#### Final Clinical Conclusion", "", case["answer_text"]])
        else:
            lines.extend(["Incomplete <think> tags; raw output preserved below.", "",
                          "```text", case["raw"], "```"])
    (out / "eval_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plt = get_pyplot()
    fig, ax = plt.subplots(figsize=(11, 5))
    positions = list(range(len(LABELS)))
    for offset, key in zip((-0.19, 0.19), MODELS):
        scores = comparison[key]["metrics"]
        ax.bar([x + offset for x in positions], [scores[k] for k in LABELS],
               width=0.38, label=MODELS[key])
    ax.set_xticks(positions, list(LABELS.values()), rotation=20, ha="right")
    ax.set(title="Chinese Medical QA: Base vs QLoRA SFT", ylabel="Score")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "r1_medical_eval.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--adapter_dir")
    parser.add_argument("--num_samples", type=int, default=50)
    parser.add_argument("--batch_size", type=int)
    args = parser.parse_args()
    cfg = load_config(args.config)
    gen, train = cfg["generation"], cfg["training"]
    batch_size = args.batch_size if args.batch_size is not None else gen["eval_batch_size"]
    limit = gen["max_new_tokens"]
    adapter = args.adapter_dir or train["save_dir"]
    out = Path(train["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    _, test = load_medical_splits(cfg)
    if not 1 <= args.num_samples <= len(test) or batch_size < 1:
        parser.error(f"num_samples must be in [1, {len(test)}] and batch_size must be positive")
    samples = []
    for i in range(args.num_samples):
        row = test[i]
        samples.append({"question": row["Question"], "reference": row["Response"]})
    comparison = {"num_samples": len(samples), "batch_size": batch_size,
                  "max_new_tokens": limit, "adapter_dir": adapter,
                  "clinical_question": CLINICAL_APPENDICITIS_QUESTION}
    model, tokenizer = load_base(cfg)
    set_seed(cfg["seed"])
    comparison["base"] = evaluate(model, tokenizer, samples, "base", batch_size, gen)
    model = load_adapter(model, adapter)
    set_seed(cfg["seed"])
    comparison["qlora_sft"] = evaluate(model, tokenizer, samples, "qlora_sft", batch_size, gen)
    save_json(out / "eval_comparison.json", comparison)
    save_json(out / "eval_samples.json", samples)
    write_report(out, comparison)
    print(f"Evaluation artifacts saved to {out}")


if __name__ == "__main__":
    main()
