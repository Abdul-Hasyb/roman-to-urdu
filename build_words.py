"""Count words and word pairs in 150,000 Urdu Wikipedia sentences."""
from roman_to_urdu.data import native_sentences, sentence_pairs
from roman_to_urdu.lm import WordLM

held_out = {text for split in ("dev", "test") for _, _, text in sentence_pairs(split)}
seen = [0]


def stream():
    for text in native_sentences(skip=held_out):
        seen[0] += 1
        yield text


lm = WordLM.count(stream())
lm.save("words.pkl")
print(f"{seen[0]:,} sentences, {lm.total:,} words, {len(lm.one):,} different words, {len(lm.two):,} pairs")
