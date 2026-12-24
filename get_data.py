"""Download the data into data/: the Urdu part of Google's Dakshina dataset (CC BY-SA 4.0).

The original is at https://github.com/google-research-datasets/dakshina and comes as one 2 GB file for 12 languages.
The Urdu files are copied here from two GitHub projects that already split them out, so the download is about 20 MB.
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
SOURCES = {
    "https://github.com/habib-analyst/nuqta-nano": {f"data/{s}.tsv": f"{s}.tsv" for s in ("train", "dev", "test")},
    "https://github.com/DaniyalMusadiq1/open-urdu-datasets": {
        "datasets/klam/records/dakshina-urdu-sentence-pairs.jsonl.gz": "sentences.jsonl.gz",
        **{f"datasets/corpora/dakshina-urdu-bulk/data/native_sentence-train-000{i}.jsonl.gz": f"native_sentence-train-000{i}.jsonl.gz" for i in (1, 2, 3)},
    },
}

if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for repo, files in SOURCES.items():
        if all((DATA / out).exists() for out in files.values()):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["git", "clone", "-q", "--depth", "1", repo, tmp], check=True)
            for src, out in files.items():
                shutil.copy(Path(tmp) / src, DATA / out)
                print("saved", DATA / out)
