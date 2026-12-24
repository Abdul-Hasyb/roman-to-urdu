"""Letters first, then words: the letter model proposes spellings, the word model picks between them."""
import math
import re
from pathlib import Path

import torch

from .data import PAD, Vocab
from .lm import WordLM
from .model import RomanToUrdu

LETTERS = re.compile(r"[a-z]+")
TRUST = 0.9  # how much of the guess goes to the everyday list when a spelling is on it


def everyday():
    """{roman spelling: urdu word} from the hand-written list."""
    lines = (Path(__file__).parent / "everyday.txt").read_text(encoding="utf8").splitlines()
    return {r: row[0] for row in (l.split() for l in lines if l and l[0] != "#") for r in row[1:]}


class Writer:
    def __init__(self, model="model.pt", lm="words.pkl", letter_weight=1.0, word_weight=0.8, width=8, common_list=True):
        saved = torch.load(model, weights_only=True)
        self.vocab = Vocab(saved["urdu"])
        self.model = RomanToUrdu(**saved["config"])
        self.model.load_state_dict(saved["weights"])
        self.model.eval()
        self.lm = WordLM.load(lm) if lm else None
        self.a, self.b, self.width = letter_weight, word_weight, width
        self.known = everyday() if common_list else {}
        self.memo = {}

    def candidates(self, words):
        """{roman: [(log probability, urdu word)]}, computed once per spelling."""
        new = sorted({w for w in words if w and w not in self.memo}, key=len)
        for i in range(0, len(new), 128):
            chunk = new[i:i + 128]
            rows = [self.vocab.encode_roman(w) for w in chunk]
            width = max(map(len, rows))
            for w, beam in zip(chunk, self.model.beam(torch.tensor([r + [PAD] * (width - len(r)) for r in rows]), self.width)):
                found = {self.vocab.decode(ids): p for p, ids in reversed(beam) if ids}
                if w in self.known:
                    u = self.known[w]
                    found = {x: p + math.log(1 - TRUST) for x, p in found.items()}
                    found[u] = math.log(TRUST + math.exp(found.get(u, -99)))
                self.memo[w] = [(p, x) for x, p in found.items()]
        return {w: self.memo[w] for w in words if w}

    def word(self, roman, common=True):
        """Best guesses for one word on its own."""
        c = self.candidates([roman])[roman]
        return sorted(((self.a * p + (self.b * self.lm.logp(u) if common and self.lm else 0), u) for p, u in c), reverse=True)

    def sentence(self, romans, context=True):
        """Best guess for every word, reading the whole sentence (Viterbi search)."""
        cands = self.candidates(romans)
        paths = [(0.0, "<s>", [])]
        for r in romans:
            step = []
            for p, u in cands[r]:
                options = [(s + self.b * self.lm.logp(u, prev if context else None), trail) for s, prev, trail in paths]
                s, trail = max(options, key=lambda o: o[0])
                step.append((s + self.a * p, u, trail + [u]))
            paths = step or paths
        return max(paths, key=lambda o: o[0])[2]

    def __call__(self, text):
        """Urdu for a line of Roman Urdu. Numbers and punctuation stay where they are."""
        text = text.lower()
        spots = list(LETTERS.finditer(text))
        done = self.sentence([m.group() for m in spots]) if spots else []
        out, at = [], 0
        for m, u in zip(spots, done):
            out += [text[at:m.start()], u]
            at = m.end()
        return ("".join(out) + text[at:]).replace(",", "،").replace("?", "؟").replace(".", "۔")
