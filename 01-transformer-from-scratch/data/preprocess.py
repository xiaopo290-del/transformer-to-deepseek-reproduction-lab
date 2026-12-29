import argparse
from collections import Counter
import shutil
import sys
from pathlib import Path

from sacremoses import MosesPunctNormalizer, MosesTokenizer
from subword_nmt import learn_bpe
from subword_nmt.apply_bpe import BPE

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.common import load_config


def tokenize_pair(inputs, outputs, processors):
    with inputs[0].open(encoding="utf-8-sig") as src, inputs[1].open(encoding="utf-8-sig") as trg, \
            outputs[0].open("w", encoding="utf-8", newline="\n") as left, \
            outputs[1].open("w", encoding="utf-8", newline="\n") as right:
        count = 0
        for pair in zip(src, trg, strict=True):
            if not all(line.strip() for line in pair):
                continue
            texts = [tok.tokenize(norm.normalize(line.strip()), return_str=True).lower().strip()
                     for line, (norm, tok) in zip(pair, processors)]
            if all(texts):
                left.write(texts[0] + "\n")
                right.write(texts[1] + "\n")
                count += 1
    return count


def preprocess(config):
    paths, data = config["paths"], config["data"]
    raw, out = Path(paths["raw_data_dir"]), Path(paths["processed_dir"])
    codes, vocab = Path(paths["bpe_codes_file"]), Path(paths["vocab_file"])
    langs = (data["src_lang"], data["tgt_lang"])
    splits = ("train", "val", "test")
    sources = {s: [raw / f"{s}.{lang}" for lang in langs] for s in splits}
    for pair in sources.values():
        for path in pair:
            if not path.is_file():
                raise FileNotFoundError(str(path.resolve()))
    for directory in (out, codes.parent, vocab.parent):
        directory.mkdir(parents=True, exist_ok=True)
    processors = [(MosesPunctNormalizer(lang=lang), MosesTokenizer(lang=lang)) for lang in langs]
    cuts = {s: [out / f"{s}_{side}.cut.txt" for side in ("src", "trg")] for s in splits}
    for split in splits:
        count = tokenize_pair(sources[split], cuts[split], processors)
        print(f"{split}: {count} pairs", flush=True)
        if split == "train" and not count:
            raise ValueError("Training split contains no valid sentence pairs")
    train_all = out / "train_all.cut.txt"
    with train_all.open("wb") as dest:
        for path in cuts["train"]:
            with path.open("rb") as source:
                shutil.copyfileobj(source, dest)
    with train_all.open(encoding="utf-8") as src, codes.open("w", encoding="utf-8", newline="\n") as out_codes:
        learn_bpe.learn_bpe(src, out_codes, num_symbols=int(data["bpe_merge_ops"]))
    vocab_counts: Counter[str] = Counter()
    with codes.open(encoding="utf-8") as code_file:
        bpe = BPE(code_file)
        for split in splits:
            for side, cut in zip(("src", "trg"), cuts[split]):
                target = out / f"{split}_{side}.bpe"
                with cut.open(encoding="utf-8") as source, target.open("w", encoding="utf-8", newline="\n") as dest:
                    for line in source:
                        segmented = bpe.process_line(line.strip())
                        dest.write(segmented + "\n")
                        if split == "train":
                            vocab_counts.update(segmented.split())
    with vocab.open("w", encoding="utf-8", newline="\n") as vocab_out:
        for token, freq in vocab_counts.most_common():
            vocab_out.write(f"{token} {freq}\n")
    print(f"BPE completed: {out.resolve()} (vocab={len(vocab_counts)})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    preprocess(load_config(parser.parse_args().config))
