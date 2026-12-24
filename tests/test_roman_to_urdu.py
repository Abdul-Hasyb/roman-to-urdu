"""Run with: python -m pytest tests"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from roman_to_urdu.data import clean, pairs, training_pairs

ROOT = Path(__file__).resolve().parent.parent
needs_model = pytest.mark.skipif(not (ROOT / "model.pt").exists() or not (ROOT / "words.pkl").exists(), reason="train the model first")


def test_clean_uses_urdu_letter_codes():
    assert clean("كيا") == "کیا"  # Arabic-keyboard kaf and ye become the Urdu ones
    assert clean("ہَے۔") == "ہے"  # vowel marks and the full stop go


def test_no_test_word_is_trained_on():
    held_out = {u for split in ("dev", "test") for _, u in pairs(split)}
    assert not held_out & {u for _, u in training_pairs()}


@needs_model
def test_everyday_sentences():
    from roman_to_urdu.writer import Writer
    w = Writer()
    assert w("mera naam haseeb hai") == "میرا نام حسیب ہے"
    assert w("aap kaise hain?") == "آپ کیسے ہیں؟"


@needs_model
@pytest.mark.skipif(not shutil.which("node") or not (ROOT / "web/model.json").exists(), reason="needs node and python export_web.py")
def test_web_version_agrees_with_python():
    from roman_to_urdu.writer import Writer
    w = Writer()
    words = ["kitab", "zindagi", "pakistan", "khoobsurat", "mohabbat", "computer", "aaj", "dost"]
    want = {r: max(w.candidates([r])[r])[1] for r in words}
    script = "const fs=require('fs');(0,eval)(fs.readFileSync('web/roman-to-urdu.js','utf8'));" \
             "const L=new RomanToUrdu(JSON.parse(fs.readFileSync('web/model.json')),JSON.parse(fs.readFileSync('web/words.json')));" \
             f"console.log(JSON.stringify(Object.fromEntries({json.dumps(words)}.map(r=>[r,L.candidates(r).reduce((a,b)=>b.p>a.p?b:a).u]))))"
    got = json.loads(subprocess.run(["node", "-e", script], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    assert sum(got[r] == want[r] for r in words) >= len(words) - 1  # one byte per weight in the browser can flip a close call
