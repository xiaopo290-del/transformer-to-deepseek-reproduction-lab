import warnings

import sacrebleu
from nltk.translate.bleu_score import corpus_bleu, sentence_bleu


def compute_bleu_metrics(hypotheses: list[str], references: list[str],
                         is_tokenized: bool = False) -> dict:
    if len(hypotheses) != len(references):
        raise ValueError('Hypotheses and references must have equal lengths')
    count = len(hypotheses)
    if not count:
        raise ValueError('BLEU requires at least one aligned sentence pair')
    hyps = [text.split() for text in hypotheses]
    refs = [[text.split()] for text in references]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=UserWarning,
                                module=r'nltk\.translate\.bleu_score')
        bleu1 = sum(sentence_bleu(r, h, weights=(1, 0, 0, 0)) if h else 0.0
                    for h, r in zip(hyps, refs)) / count
        bleu4 = corpus_bleu(refs, hyps)
    # Score Moses-tokenized text with whitespace tokenization; use sacrebleu default for detokenized text.
    if is_tokenized:
        sacre_score = sacrebleu.corpus_bleu(hypotheses, [references], tokenize='none')
    else:
        sacre_score = sacrebleu.corpus_bleu(hypotheses, [references])
    return {
        'sentence_bleu1_mean': float(bleu1),
        'sacrebleu_corpus_bleu4': float(sacre_score.score),
        'nltk_corpus_bleu4': float(bleu4),
        'num_samples': count,
    }
