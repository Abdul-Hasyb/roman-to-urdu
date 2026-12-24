# RomanToUrdu

Type Urdu the way you text it, in English letters, and get real Urdu script. It runs in the browser, so nothing you type leaves your device.

```
aap kaise hain? kal raat ko barish hui thi   →   آپ کیسے ہیں؟ کل رات کو بارش ہوئی تھی
```

**Live demo:** https://abdul-hasyb.github.io/ai-portfolio/roman-to-urdu/

**How it was built, step by step:** [docs/HOW-IT-WAS-BUILT.md](docs/HOW-IT-WAS-BUILT.md)

## How well it works

Scored on sentences it never saw, romanised by hand by Urdu speakers (55,002 words). A word counts only if every letter is right.

| Method | Words exactly right |
|---|---|
| Swapping letters by simple rules | 30.9% |
| Letter model alone | 67.7% |
| + which words are common | 85.9% |
| + the words around it | 87.8% |
| + everyday list | **88.1%** |

On single words with no sentence around them (10,327 spellings), 50.3% are right first time and 78.5% are in the top five.

Compared with [nuqta-nano](https://github.com/habib-analyst/nuqta-nano), using the same data and its own scoring: the letter model gets 35.5% of words exactly right with a letter error rate of 0.202. nuqta-nano reports 36.1% and 0.202 with 3.4 million weights, so the two are about level, and this model has 2.7 times fewer weights.

### Keeping the test fair

- Every choice (the two weights, the everyday list) was made on the practice set. The test set was scored once with the final settings.
- Any training word that also appears in the practice or test lists was removed from training (2,000 spellings).
- The word counts leave out every practice and test sentence.

## How it works

1. **A letter model proposes spellings.** A small sequence-to-sequence network (a 2-layer bidirectional GRU reads the Latin letters, an attention GRU writes Urdu letters) with 1.25 million weights, trained from scratch on 104,261 spellings of 23,233 words. Beam search keeps the 8 best spellings.
2. **Word counts pick between them.** A two-word language model (absolute discounting) counted from 150,000 sentences of Urdu Wikipedia, 38,692 words.
3. **The sentence decides.** A Viterbi search finds the best path through every word's candidates.
4. **An everyday list covers chat spellings** such as "nhi" and "bht" (about 300, in `roman_to_urdu/everyday.txt`). Spellings that can mean two words, like "ke" (کے or کہ), are left to the words around them.

The web page (`web/`) does all of this in plain JavaScript, with one byte per weight. It gives the same answer as Python on 1,779 of 1,781 test words.

## Run it

```
pip install -r requirements.txt
python get_data.py          # the data, about 20 MB
python build_words.py       # word counts, a few minutes
python train.py             # about 40 minutes on one processor core
python evaluate.py --tune   # picks the weights on the practice set
python evaluate.py          # scores the test set
python export_web.py        # files for the web page
python -m pytest tests
python -m http.server -d web   # then open http://localhost:8000
```

The trained model (`model.pt`) and word counts (`words.pkl`) are included, so you can skip straight to:

```python
from roman_to_urdu.writer import Writer
w = Writer()
print(w("mera naam haseeb hai"))   # میرا نام حسیب ہے
```

## Limits

- Roman Urdu loses information. "ki" can be کی or کہ, and the counts sometimes pick the wrong one.
- Names from English are guesswork: "carolina" comes out کیرولینا, not کیرولائنا.
- The word counts come from an encyclopedia, so chat slang that isn't on the everyday list can come out oddly.
- No vowel marks (zabar, zer, pesh) are written.

## Data and credits

Data: the Urdu part of the [Dakshina dataset](https://github.com/google-research-datasets/dakshina) by Google Research (Roark et al., 2020, "Processing South Asian Languages Written in the Latin Script: the Dakshina Dataset"), licensed CC BY-SA 4.0. `get_data.py` copies the Urdu files from two GitHub projects that split them out: nuqta-nano and [open-urdu-datasets](https://github.com/DaniyalMusadiq1/open-urdu-datasets). The trained model and word counts in this folder are made from that data, so share them under the same license, with credit.

Built with help from Claude.
