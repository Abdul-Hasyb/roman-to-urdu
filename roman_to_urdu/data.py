"""Reading the Dakshina word lists and sentences."""
import gzip
import json
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
PAD, BOS, EOS = 0, 1, 2
ROMAN = "abcdefghijklmnopqrstuvwxyz"
URDU_WORD = re.compile(r"[\u0600-\u06FF\u200c]+")
MARKS = re.compile(r"[\u064b-\u0652\u0670\u200c]")  # vowel marks: people almost never type them
SAME = str.maketrans("يىكهةۀ", "ییکہۃۂ")  # Arabic-keyboard codes for letters that Urdu keyboards type differently
PUNCT = "۔،؟؛٪٫٬"
LETTERS_ONLY = re.compile(r"[\u0621-\u06d3]+")


def clean(word):
    """One spelling for each word: Urdu letter codes, no vowel marks, no edge punctuation."""
    return MARKS.sub("", unicodedata.normalize("NFC", word)).translate(SAME).strip(PUNCT)


def pairs(split):
    """(roman, urdu) for every human-written spelling in the split."""
    with open(DATA / f"{split}.tsv", encoding="utf8") as f:
        rows = [line.rstrip("\n").split("\t") for line in f]
    return [(r, clean(u)) for r, u in rows if clean(u)]


def training_pairs():
    """Training spellings, minus every word that also turns up in the dev or test lists once cleaned."""
    held_out = {u for split in ("dev", "test") for _, u in pairs(split)}
    return [(r, u) for r, u in pairs("train") if u not in held_out]


def references(split):
    """roman -> every Urdu word that a person wrote that way."""
    refs = defaultdict(set)
    for r, u in pairs(split):
        refs[r].add(u)
    return dict(refs)


def sentence_pairs(split):
    """Sentences people romanised by hand, kept where both sides have the same number of words."""
    split = {"dev": "validation"}.get(split, split)
    out = []
    with gzip.open(DATA / "sentences.jsonl.gz", "rt", encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            if row["split"] != split:
                continue
            urdu, roman = row["text"].split(), row["paired_text"].lower().split()
            if len(urdu) == len(roman):
                out.append((roman, urdu, row["text"]))
    return out


def native_sentences(skip=()):
    """Plain Urdu sentences for the language model, without any that appear in `skip`."""
    skip = set(skip)
    for path in sorted(DATA.glob("native_sentence-*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf8") as f:
            for line in f:
                text = json.loads(line)["text"]
                if text not in skip:
                    yield text


class Vocab:
    def __init__(self, urdu_chars):
        self.roman = {c: i + 3 for i, c in enumerate(ROMAN)}
        self.urdu_chars = list(urdu_chars)
        self.urdu = {c: i + 3 for i, c in enumerate(self.urdu_chars)}

    @classmethod
    def from_train(cls):
        return cls(sorted({c for _, u in training_pairs() for c in u}))

    def encode_roman(self, word):
        return [self.roman[c] for c in word if c in self.roman] + [EOS]

    def encode_urdu(self, word):
        return [BOS] + [self.urdu[c] for c in word if c in self.urdu] + [EOS]

    def decode(self, ids):
        return "".join(self.urdu_chars[i - 3] for i in ids if i > 2)


def batches(rows, vocab, size, seed):
    """Batches of similar length, in a new random order for each seed."""
    import torch
    rng = random.Random(seed)
    rows = rows[:]
    rng.shuffle(rows)
    chunks = [sorted(rows[i:i + size * 40], key=lambda p: len(p[0])) for i in range(0, len(rows), size * 40)]
    groups = [c[i:i + size] for c in chunks for i in range(0, len(c), size)]
    rng.shuffle(groups)
    for g in groups:
        src = [vocab.encode_roman(r) for r, _ in g]
        tgt = [vocab.encode_urdu(u) for _, u in g]
        pad = lambda seqs: torch.tensor([s + [PAD] * (max(map(len, seqs)) - len(s)) for s in seqs])
        yield pad(src), pad(tgt)
