"""Prompt formatting, prompt-masked SFT encoding, and dynamic right-padding collator."""

INFER_PROMPT_STYLE = """Below is an instruction that describes a task, paired with an input that provides further context.
Write a response that appropriately completes the request.
Before answering, think carefully about the question and create a step-by-step chain of thoughts to ensure a logical and accurate response.

### Instruction:
You are a medical expert with advanced knowledge in clinical reasoning, diagnostics, and treatment planning.
Please answer the following medical question.

### Question:
{}

### Response:
<think>"""

TRAIN_PROMPT_STYLE = """Below is an instruction that describes a task, paired with an input that provides further context.
Write a response that appropriately completes the request.
Before answering, think carefully about the question and create a step-by-step chain of thoughts to ensure a logical and accurate response.

### Instruction:
You are a medical expert with advanced knowledge in clinical reasoning, diagnostics, and treatment planning.
Please answer the following medical question.

### Question:
{}

### Response:
<think>
{}
</think>
{}"""

CLINICAL_APPENDICITIS_QUESTION = "一个患有急性阑尾炎的病人已经发病5天，腹痛稍有减轻但仍然发热，在体检时发现右下腹有压痛的包块，此时应如何处理？"


def format_train_example(question, cot, response, eos_token):
    return TRAIN_PROMPT_STYLE.format(question, cot, response) + eos_token


def build_sft_example(question, cot, response, tokenizer, max_seq_length, mask_prompt=True):
    """Encode prompt/target separately to preserve exact supervision boundaries and trailing EOS."""
    if max_seq_length < 1 or tokenizer.eos_token_id is None:
        raise ValueError("Requires positive max_seq_length and valid eos_token_id")

    def encode(text):
        if hasattr(tokenizer, "encode"):
            return list(tokenizer.encode(text, add_special_tokens=False))
        return list(tokenizer(text, add_special_tokens=False)["input_ids"])

    prefix, marker, reply = TRAIN_PROMPT_STYLE.partition("### Response:\n")
    prompt = encode(prefix.format(question))
    target = encode(marker + reply.format(cot, response))
    budget = max_seq_length - 1
    # When truncating long sequences, drop static instruction first, then trim CoT while preserving question, </think>, answer, and EOS.
    if len(prompt) + len(target) > budget:
        prompt = encode(prefix[prefix.index("### Question:"):].format(question))
    if len(prompt) + len(target) > budget:
        opening, ending = reply.split("{}", 1)
        start = encode(marker + opening)
        end = encode(ending.format(response))
        room = max(0, budget - len(start) - len(end))
        prompt = prompt[max(0, len(prompt) - room):]
        target = (start + encode(cot)[:room - len(prompt)] + end)[:budget]

    input_ids = prompt + target + [tokenizer.eos_token_id]
    labels = input_ids.copy()
    if mask_prompt:
        labels[:len(prompt)] = [-100] * len(prompt)
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}


def load_medical_splits(config):
    """Load train and held-out test splits from Hugging Face datasets (supports offline cache)."""
    import os
    from datasets import DownloadConfig, load_dataset

    ds = config.get("dataset", config)
    offline = os.environ.get("HF_HUB_OFFLINE") == "1"
    train, test = load_dataset(
        ds["name"], ds["config_name"],
        split=[ds["train_split"], ds["test_split"]],
        download_config=DownloadConfig(local_files_only=offline),
    )
    return train, test


class MedicalSFTCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        import torch
        from torch.nn.utils.rnn import pad_sequence

        # Mask only newly padded label slots with -100 so real trailing EOS is preserved even when pad_token_id == eos_token_id.
        pads = {"input_ids": self.pad_token_id, "attention_mask": 0, "labels": -100}
        return {
            key: pad_sequence(
                [torch.as_tensor(row[key], dtype=torch.long) for row in features],
                batch_first=True, padding_value=value,
            )
            for key, value in pads.items()
        }
