"""Chinese medical QA evaluation with <think> extraction and jieba word-level BLEU/ROUGE."""
from collections import Counter

import jieba
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

_SMOOTH = SmoothingFunction().method1


def extract_think_and_answer(raw_text):
    body = raw_text.rsplit("### Response:", 1)[-1].strip()
    head, close, answer = body.partition("</think>")
    _, opening, thought = head.partition("<think>")
    return {
        "has_valid_think": bool(opening and close),
        "think_text": thought.strip() if close else "",
        "answer_text": answer.strip() if close else body,
    }


def _tokens(text):
    return [word for word in jieba.lcut(text) if word.strip()]


def _bleu(pred, ref, n):
    if not pred or not ref:
        return 0.0
    return sentence_bleu([ref], pred, weights=(1.0 / n,) * n, smoothing_function=_SMOOTH)


def _f1(matches, total):
    return 2.0 * matches / total if total else 0.0


def _rouge_n(pred, ref, n):
    def grams(words):
        return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))

    left, right = grams(pred), grams(ref)
    return _f1(sum((left & right).values()), sum(left.values()) + sum(right.values()))


def _rouge_l(pred, ref):
    # Rolling-array LCS DP with O(min(m, n)) space complexity.
    if len(ref) > len(pred):
        pred, ref = ref, pred
    previous = [0] * (len(ref) + 1)
    for word in pred:
        current = [0]
        for j, other in enumerate(ref, 1):
            current.append(previous[j - 1] + 1 if word == other
                           else max(previous[j], current[-1]))
        previous = current
    return _f1(previous[-1], len(pred) + len(ref))


def compute_chinese_metrics(predictions, references):
    """Extract final answers after </think> and compute macro-averaged BLEU/ROUGE metrics."""
    keys = ("format_compliance_rate", "bleu1", "bleu4", "rouge1", "rouge2",
            "rougeL", "naive_split_bleu1")
    scores = dict.fromkeys(keys, 0.0)
    count = 0
    for count, (raw, reference) in enumerate(zip(predictions, references, strict=True), 1):
        parsed = extract_think_and_answer(raw)
        answer = parsed["answer_text"]
        pred, ref = _tokens(answer), _tokens(reference)
        scores["format_compliance_rate"] += parsed["has_valid_think"] and bool(answer)
        scores["bleu1"] += _bleu(pred, ref, 1)
        scores["bleu4"] += _bleu(pred, ref, 4)
        scores["rouge1"] += _rouge_n(pred, ref, 1)
        scores["rouge2"] += _rouge_n(pred, ref, 2)
        scores["rougeL"] += _rouge_l(pred, ref)
        scores["naive_split_bleu1"] += _bleu(answer.split(), reference.split(), 1)
    return {key: value / (count or 1) for key, value in scores.items()}
