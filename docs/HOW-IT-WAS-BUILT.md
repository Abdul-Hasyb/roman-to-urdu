# RomanToUrdu — How It Was Built

> ✍️ The full story of RomanToUrdu: what it does, the four steps from English letters to Urdu script, how it was tested, and the problems we hit. Built by Abdul Haseeb · [github.com/Abdul-Hasyb](https://github.com/Abdul-Hasyb)

**Contents**

- [What RomanToUrdu is](#what-romantourdu-is)
- [How well it works](#how-well-it-works)
- [Tech stack](#tech-stack)
- [Big picture: how the parts connect](#big-picture-how-the-parts-connect)
- [Project tree](#project-tree)
- [How it works, step by step](#how-it-works-step-by-step)
- [Training](#training)
- [Keeping the test fair](#keeping-the-test-fair)
- [Problems we hit & how we fixed them](#problems-we-hit--how-we-fixed-them)
- [What I learned](#what-i-learned)
- [Running it](#running-it)
- [Limits](#limits)
- [What's next](#whats-next)

## What RomanToUrdu is

Type Urdu the way you text it, in English letters, and get real Urdu script. It runs in the browser, so nothing you type leaves your device.

```txt
aap kaise hain? kal raat ko barish hui thi
→ آپ کیسے ہیں؟ کل رات کو بارش ہوئی تھی
```

Why it is hard: Roman Urdu has no fixed spelling. "nahi", "nhi" and "nahin" are the same word, and "ki" can be کی or کہ. A good answer needs the letters, how common each word is, and the words around it.

## How well it works

Scored on sentences it never saw, romanised by hand by Urdu speakers (55,002 words). A word counts only if every letter is right.

| Method | Words exactly right |
| --- | --- |
| Swapping letters by simple rules | 30.9% |
| Letter model alone | 67.7% |
| + which words are common | 85.9% |
| + the words around it | 87.8% |
| + everyday list | **88.1%** |

On single words with no sentence around them (10,327 spellings), 50.3% are right first time and 78.5% are in the top five.

Compared with nuqta-nano on the same data with its own scoring: this letter model gets 35.5% of words exactly right with a letter error rate of 0.202. nuqta-nano reports 36.1% and 0.202 with 3.4 million weights, so the two are about level, and this model has 2.7 times fewer weights.

## Tech stack

| Layer | What we use | Why |
| --- | --- | --- |
| Letter model | PyTorch sequence-to-sequence: 2-layer bidirectional GRU reader, attention GRU writer (1.25 million weights) | Learns how Latin letters map to Urdu letters, including spellings it never saw |
| Word counts | A two-word language model with absolute discounting, from 150,000 sentences of Urdu Wikipedia | Picks the real word among the letter model's guesses |
| Sentence search | Viterbi, a dynamic-programming search | Finds the best whole sentence through every word's candidates |
| Everyday list | 298 chat spellings of 174 words, in a text file | Covers texting short forms like "nhi" and "bht" |
| Browser | Plain JavaScript, one byte per weight | Private: nothing you type leaves the device |
| Data | Dakshina dataset by Google Research (CC BY-SA 4.0) | Real romanisations written by Urdu speakers |
| Tests | pytest (4 tests) | Letter codes, no test word trained on, everyday sentences, browser matches Python |

## Big picture: how the parts connect

```mermaid
flowchart TD
    R["Roman Urdu sentence"] --> S["Split into words"]
    S --> E{"On the everyday list?"}
    E -->|yes| F["Fixed Urdu word"]
    E -->|no| L["Letter model: beam search keeps the 8 best spellings"]
    L --> W["Word counts score every candidate"]
    F --> V["Viterbi: best path through the whole sentence"]
    W --> V
    V --> U["Urdu script"]
```

## Project tree

```txt
roman-to-urdu/
├── roman_to_urdu/          ← the Python package
│   ├── data.py             ← Dakshina, cleaning, Urdu letter codes, batches
│   ├── model.py            ← the letter model and its beam search
│   ├── lm.py               ← the two-word language model
│   ├── writer.py           ← puts it together: candidates, counts, Viterbi
│   └── everyday.txt        ← chat spellings
├── build_words.py          ← counts words from Urdu Wikipedia
├── train.py                ← trains the letter model
├── evaluate.py             ← --tune picks the weights on practice, then scores the test once
├── export_web.py           ← one-byte weights and word counts for the page
├── get_data.py             ← downloads the data
├── tests/                  ← 4 tests
├── results/                ← training, chosen weights, test scores
├── model.pt, words.pkl     ← the trained model and the word counts
└── web/                    ← index.html, roman-to-urdu.js, model.json, words.json
```

## How it works, step by step

### 1. The letter model proposes spellings

A small sequence-to-sequence network: a 2-layer bidirectional GRU reads the Latin letters, and a GRU with attention writes Urdu letters one by one, looking back at the part of the input it needs. It was trained from scratch on 104,261 spellings of 23,233 words. Beam search keeps the 8 most likely spellings of each word.

### 2. Word counts pick between them

The letter model can't know which of its guesses is a real, common word. A two-word language model counted from 150,000 sentences of Urdu Wikipedia (38,692 words) gives each candidate a probability, and absolute discounting leaves some probability for word pairs never seen.

### 3. The sentence decides

Viterbi searches every word's candidates together and finds the best path through the whole sentence, so the words around an ambiguous word decide it. The two weights (how much the word counts and the sentence matter) were picked on the practice set: 1.0 and 0.8.

### 4. The everyday list covers chat spellings

Short forms like "nhi" and "bht" are fixed by a list: 298 spellings of 174 words. Spellings that can mean two words, like "ke" (کے or کہ), are left off the list so the words around them decide.

### 5. The browser version

The web page does all four steps in plain JavaScript, with one byte per weight. It gives the same answer as Python on 1,779 of 1,781 test words.

## Training

- 14 epochs, AdamW, learning rate 2e-3, batches of 256.
- The share of words right first time on the practice set rose from 28.5% after the first epoch to 40.7% at epoch 13, which was kept.
- About 41 minutes on one processor core.

## Keeping the test fair

- Every choice (the two weights, the everyday list) was made on the practice set. The test set was scored once with the final settings.
- Any training word that also appears in the practice or test lists was removed from training (2,000 spellings), and a test checks it.
- The word counts leave out every practice and test sentence.

## Problems we hit & how we fixed them

| Problem | Cause | Fix |
| --- | --- | --- |
| The letter model alone got only 67.7% of words right in sentences | Many Urdu spellings sound alike, and letters alone can't tell which word is real | Word counts from Urdu Wikipedia, which took it to 85.9% |
| "ki" and "ke" each have two meanings | Roman Urdu throws away the difference | Viterbi over the whole sentence, so the words around them decide (87.8%) |
| Chat short forms like "nhi" and "bht" came out oddly | Wikipedia doesn't use texting spellings | The everyday list (88.1%), leaving out the spellings with two meanings |
| Test words could leak into training | The same word can sit in both lists of the dataset | Removed 2,000 such spellings from training, and a test checks no test word is trained on |
| One byte per weight in the browser could change answers | Rounding can flip a close call | Measured it: the same answer on 1,779 of 1,781 test words |

## What I learned

- Sequence-to-sequence with attention, and why beam search beats taking the single best letter each time.
- A language model is what turns plausible spellings into the right word.
- Viterbi: dynamic programming over every word's candidates at once.
- Data leakage is easy to miss. Check it with a test, not by hope.
- A small hand-made list can fix what a model trained on formal text never saw.

## Running it

```txt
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

Or straight from Python, with the trained model included:

```python
from roman_to_urdu.writer import Writer
w = Writer()
print(w("mera naam haseeb hai"))   # میرا نام حسیب ہے
```

## Limits

- Roman Urdu loses information. "ki" can be کی or کہ, and the counts sometimes pick the wrong one.
- Names from English are guesswork: "carolina" comes out کیرولینا, not کیرولائنا.
- Chat slang that isn't on the everyday list can come out oddly.
- No vowel marks (zabar, zer, pesh) are written.

## What's next

1. Count words from chat-style Urdu text too, not only an encyclopedia.
2. A three-word language model, to settle more of the two-meaning words.
3. A keyboard or browser extension that converts as you type.
