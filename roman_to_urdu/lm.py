"""Which Urdu words are common, and which tend to follow which."""
import math
import pickle
from collections import Counter

from .data import URDU_WORD, clean


def words_of(text):
    return [w for w in (clean(m) for m in URDU_WORD.findall(text)) if w]


class WordLM:
    """Two-word language model with absolute discounting: P(word | word before it)."""

    def __init__(self, one, two, discount=0.75):
        self.one, self.two, self.d = one, two, discount
        self.total = sum(one.values())
        self.before, self.kinds = Counter(), Counter()
        for (a, _), n in two.items():
            self.before[a] += n
            self.kinds[a] += 1

    @classmethod
    def count(cls, sentences, min_word=2, min_pair=3):
        one, two = Counter(), Counter()
        for text in sentences:
            ws = ["<s>"] + words_of(text)
            one.update(ws[1:])
            two.update(zip(ws, ws[1:]))
        one = Counter({w: n for w, n in one.items() if n >= min_word})
        two = Counter({p: n for p, n in two.items() if n >= min_pair and p[1] in one})
        return cls(one, two)

    def p_word(self, w):
        return self.one.get(w, 0.3) / self.total

    def logp(self, w, prev=None):
        p = self.p_word(w)
        n = self.before.get(prev, 0) if prev else 0
        if n:
            p = max(self.two.get((prev, w), 0) - self.d, 0) / n + self.d * self.kinds[prev] / n * p
        return math.log(p)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump((dict(self.one), dict(self.two), self.d), f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            one, two, d = pickle.load(f)
        return cls(Counter(one), Counter(two), d)
