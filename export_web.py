"""Pack the model and the word counts into two small files the web page can load."""
import base64
import json

import numpy as np
import torch

from roman_to_urdu.data import MARKS
from roman_to_urdu.lm import WordLM
from roman_to_urdu.writer import TRUST, Writer, everyday

b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def small(t):
    """One byte per weight, with its own scale for every row."""
    a = t.numpy().reshape(len(t), -1) if t.dim() > 1 else t.numpy()[None]
    scale = np.abs(a).max(1, keepdims=True) / 127 + 1e-12
    return dict(shape=list(t.shape), data=b64(np.round(a / scale).astype(np.int8)), scale=b64(scale[:, 0].astype(np.float32)))


def varint(n, out):
    while n > 127:
        out.append(n & 127 | 128)
        n >>= 7
    out.append(n)


if __name__ == "__main__":
    saved = torch.load("model.pt", weights_only=True)
    w = Writer()
    json.dump(dict(config=saved["config"], urdu="".join(saved["urdu"]), known=everyday(), trust=TRUST, a=w.a, b=w.b, width=w.width,
                   weights={k: small(v) for k, v in saved["weights"].items()}), open("web/model.json", "w"), ensure_ascii=False)
    lm = WordLM.load("words.pkl")
    words = [u for u, _ in lm.one.most_common()]
    index = {u: i for i, u in enumerate(words)}
    follow = {}
    for (a, b), n in lm.two.items():
        if a == "<s>" or a in index:
            follow.setdefault(0 if a == "<s>" else index[a] + 1, []).append((index[b], n))
    raw = bytearray()
    for i in range(len(words) + 1):
        row = sorted(follow.get(i, []))
        varint(len(row), raw)
        last = 0
        for j, n in row:
            varint(j - last, raw)
            varint(n, raw)
            last = j
    json.dump(dict(words=" ".join(words), counts=b64(np.array([lm.one[u] for u in words], np.uint32)), total=lm.total, discount=lm.d,
                   pairs=base64.b64encode(raw).decode()), open("web/words.json", "w"), ensure_ascii=False)
    print(f"{len(words):,} words, {len(lm.two):,} pairs")
