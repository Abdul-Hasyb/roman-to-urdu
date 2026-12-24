"""Score RomanToUrdu on words and sentences it has never seen, and against simpler methods."""
import json
import sys

from roman_to_urdu.data import LETTERS_ONLY, clean, pairs, references, sentence_pairs
from roman_to_urdu.writer import Writer


def distance(a, b):
    """Edits (add, drop, swap) needed to turn a into b."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


RULES = [("chh", "چھ"), ("kh", "خ"), ("gh", "غ"), ("sh", "ش"), ("ch", "چ"), ("th", "تھ"), ("ph", "پھ"), ("dh", "دھ"), ("bh", "بھ"), ("jh", "جھ"),
         ("aa", "ا"), ("ee", "ی"), ("oo", "و"), ("ai", "ے"), ("au", "و"), ("a", ""), ("b", "ب"), ("c", "ک"), ("d", "د"), ("e", "ی"), ("f", "ف"), ("g", "گ"),
         ("h", "ہ"), ("i", "ی"), ("j", "ج"), ("k", "ک"), ("l", "ل"), ("m", "م"), ("n", "ن"), ("o", "و"), ("p", "پ"), ("q", "ق"), ("r", "ر"), ("s", "س"),
         ("t", "ت"), ("u", ""), ("v", "و"), ("w", "و"), ("x", "کس"), ("y", "ی"), ("z", "ز")]


def by_rules(roman):
    """The simple way: swap each sound for its usual letter."""
    out, i = "", 0
    while i < len(roman):
        for r, u in RULES:
            if roman.startswith(r, i):
                last = i + len(r) == len(roman)
                out += "ا" if r == "a" and (i == 0 or last) else "ا" if r in "iu" and i == 0 else u
                i += len(r)
                break
        else:
            i += 1
    return out


def on_words(guess, refs):
    """guess(roman) -> list of guesses, best first."""
    hit1 = hit5 = edits = length = 0
    for roman, want in refs.items():
        g = guess(roman) or [""]
        hit1 += g[0] in want
        hit5 += any(x in want for x in g[:5])
        d, n = min((distance(g[0], w), len(w)) for w in want)
        edits += d
        length += n
    n = len(refs)
    return dict(exact=round(hit1 / n, 4), in_top5=round(hit5 / n, 4), letter_errors=round(edits / length, 4), n=n)


def scored(split):
    """Sentences as (roman words, urdu words, which positions to score)."""
    out = []
    for roman, urdu, _ in sentence_pairs(split):
        r = ["".join(c for c in w if "a" <= c <= "z") for w in roman]
        u = [clean(w) for w in urdu]
        ok = [bool(a) and bool(LETTERS_ONLY.fullmatch(b)) for a, b in zip(r, u)]
        out.append((r, u, ok))
    return out


def on_sentences(guess, rows):
    hit = n = 0
    for r, u, ok in rows:
        g = guess(r)
        for a, b, k in zip(g, u, ok):
            hit += k and a == b
            n += k
    return dict(exact=round(hit / n, 4), n=n)


def with_gaps(fn):
    """Run fn on the words that have letters and leave the rest empty."""
    def run(r):
        done = iter(fn([w for w in r if w]) if any(r) else [])
        return [next(done) if w else "" for w in r]
    return run


if __name__ == "__main__":
    w, plus = Writer(common_list=False), Writer()
    dev_words, dev_rows = references("dev"), scored("dev")
    grid = [0.5, 0.7, 0.8, 0.9]
    if "--tune" in sys.argv:
        some = dev_rows[:900]
        best = {}
        for b in grid:
            w.b = b
            plus.b = b
            score = on_sentences(with_gaps(w.sentence), some)["exact"]
            print("sentence", b, score, "with everyday list", on_sentences(with_gaps(plus.sentence), some)["exact"], flush=True)
            best["sentence"] = max(best.get("sentence", (0, 0)), (score, b))
        some = dict(list(dev_words.items())[:3000])
        for b in [0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3, 1.6]:
            w.b = b
            score = on_words(lambda r: [u for _, u in w.word(r)], some)
            print("word", b, score, flush=True)
            best["word"] = max(best.get("word", (0, 0)), (score["exact"], b))
        json.dump({k: v[1] for k, v in best.items()}, open("results/chosen_on_dev.json", "w"))
        sys.exit()
    knobs = json.load(open("results/chosen_on_dev.json"))
    test_words, test_rows = references("test"), scored("test")
    raw = {}
    with open("data/test.tsv", encoding="utf8") as f:
        for line in f:
            r, u = line.rstrip("\n").split("\t")
            raw.setdefault(r, set()).add(u)
    w.b = knobs["word"]
    out = dict(
        words=dict(rules=on_words(lambda r: [by_rules(r)], test_words),
                   letters_only=on_words(lambda r: [u for _, u in w.word(r, common=False)], test_words),
                   letters_and_word_counts=on_words(lambda r: [u for _, u in w.word(r)], test_words),
                   same_scoring_as_nuqta_nano=on_words(lambda r: [u for _, u in w.word(r, common=False)], raw)),
        sentences={})
    out["sentences"]["rules"] = on_sentences(lambda r: [by_rules(x) for x in r], test_rows)
    w.b = 0
    out["sentences"]["letters_only"] = on_sentences(with_gaps(lambda r: w.sentence(r, context=False)), test_rows)
    w.b = knobs["sentence"]
    out["sentences"]["letters_and_word_counts"] = on_sentences(with_gaps(lambda r: w.sentence(r, context=False)), test_rows)
    out["sentences"]["letters_and_sentence"] = on_sentences(with_gaps(w.sentence), test_rows)
    plus.b = knobs["sentence"]
    out["sentences"]["with_everyday_list"] = on_sentences(with_gaps(plus.sentence), test_rows)
    json.dump(out, open("results/test.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
