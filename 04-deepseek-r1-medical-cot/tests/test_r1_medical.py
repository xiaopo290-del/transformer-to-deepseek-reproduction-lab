"""Offline unit tests for medical SFT encoding, EOS-safe padding, and Chinese BLEU/ROUGE metrics."""
import sys
from types import SimpleNamespace

import pytest

from data.medical_sft import (
    CLINICAL_APPENDICITIS_QUESTION, INFER_PROMPT_STYLE, MedicalSFTCollator,
    build_sft_example, format_train_example, load_medical_splits,
)
from eval.metrics import compute_chinese_metrics, extract_think_and_answer


class MockTokenizer:
    eos_token = "∎"
    eos_token_id = pad_token_id = ord(eos_token)

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return list(map(ord, text))


TOK = MockTokenizer()
QUESTION = CLINICAL_APPENDICITIS_QUESTION
ANSWER = "患者出现右下腹疼痛，建议尽快前往医院进行腹部超声检查。"


def test_format_train_example():
    text = format_train_example(QUESTION, "分析病情", ANSWER, TOK.eos_token)
    assert text == INFER_PROMPT_STYLE.format(QUESTION) + "\n分析病情\n</think>\n" + ANSWER + TOK.eos_token


def test_prompt_mask_and_shared_eos_padding():
    short = build_sft_example(QUESTION, "分析", "检查", TOK, 1024)
    long = build_sft_example(QUESTION, "分析病情", ANSWER, TOK, 1024)
    text = format_train_example(QUESTION, "分析", "检查", TOK.eos_token)
    boundary = text.index("### Response:\n")
    assert short["input_ids"] == TOK.encode(text)
    assert short["labels"][:boundary] == [-100] * boundary
    assert short["labels"][boundary:] == TOK.encode(text[boundary:])
    assert short["labels"][-1] == TOK.eos_token_id
    batch = MedicalSFTCollator(TOK.pad_token_id)([short, long])
    size = len(short["input_ids"])
    padding = len(long["input_ids"]) - size
    assert padding > 0
    for key, value in (("input_ids", TOK.pad_token_id), ("attention_mask", 0), ("labels", -100)):
        assert batch[key][0].tolist() == short[key] + [value] * padding
        assert batch[key][1].tolist() == long[key]


def test_unmasked_and_truncated_eos():
    row = build_sft_example("问题", "推理" * 200, "回答", TOK, 80, mask_prompt=False)
    assert len(row["input_ids"]) == 80
    assert row["labels"] == row["input_ids"]
    assert "".join(map(chr, row["labels"])).endswith("</think>\n回答" + TOK.eos_token)


def test_local_splits(monkeypatch):
    def load(name, config, split, download_config):
        assert (name, config) == ("FreedomIntelligence/medical-o1-reasoning-SFT", "zh")
        assert download_config["local_files_only"] is True
        return split

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    fake = SimpleNamespace(DownloadConfig=dict, load_dataset=load)
    monkeypatch.setitem(sys.modules, "datasets", fake)
    ds = {"name": "FreedomIntelligence/medical-o1-reasoning-SFT", "config_name": "zh",
          "train_split": "train[:80%]", "test_split": "train[-50:]"}
    assert load_medical_splits({"dataset": ds}) == ("train[:80%]", "train[-50:]")


def test_extract_think_and_answer():
    raw = "提示内容\n### Response:\n<think>\n分析病情\n</think>\n建议检查。"
    assert extract_think_and_answer(raw) == {
        "has_valid_think": True, "think_text": "分析病情", "answer_text": "建议检查。"}
    for body in ("直接回答", "<think>尚未结束"):
        parsed = extract_think_and_answer("提示### Response:\n" + body)
        assert parsed == {"has_valid_think": False, "think_text": "", "answer_text": body}
    assert extract_think_and_answer("分析</think>回答")["answer_text"] == "回答"


def test_chinese_word_metrics():
    raw = "<think>这里的推理不参与答案评分。</think>\n" + ANSWER
    exact = compute_chinese_metrics([raw], [ANSWER])
    assert all(value == pytest.approx(1.0) for value in exact.values())
    scores = compute_chinese_metrics([raw[:-1] + "！"], [ANSWER])
    assert scores["naive_split_bleu1"] == 0.0
    assert scores["bleu1"] > 0.8 and scores["rougeL"] > 0.8
    mixed = compute_chinese_metrics([raw, ANSWER, "<think>分析</think>"], [ANSWER] * 3)
    assert mixed["format_compliance_rate"] == pytest.approx(1 / 3)
    assert all(value == 0.0 for value in compute_chinese_metrics([], []).values())
    with pytest.raises(ValueError):
        compute_chinese_metrics([raw], [])
