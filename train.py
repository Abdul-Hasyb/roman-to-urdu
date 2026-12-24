"""Train the letter model on Dakshina's word list. About 20 minutes on two processor cores."""
import argparse
import json
import math
import time

import torch
from torch.nn import functional as F

from roman_to_urdu.data import PAD, Vocab, batches, references, training_pairs
from roman_to_urdu.model import RomanToUrdu


def exact(model, vocab, refs, limit=None):
    """Share of spellings whose best guess is one of the words people meant."""
    items = list(refs.items())[:limit]
    hits = 0
    for i in range(0, len(items), 256):
        chunk = items[i:i + 256]
        rows = [vocab.encode_roman(r) for r, _ in chunk]
        width = max(map(len, rows))
        best = model.beam(torch.tensor([r + [PAD] * (width - len(r)) for r in rows]), width=4)
        hits += sum(vocab.decode(b[0][1]) in want for b, (_, want) in zip(best, chunk))
    return hits / len(items)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="model.pt")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    vocab, rows, dev = Vocab.from_train(), training_pairs(), references("dev")
    model = RomanToUrdu(len(vocab.roman) + 3, len(vocab.urdu) + 3)
    print(f"{len(rows):,} pairs, {sum(p.numel() for p in model.parameters()):,} weights", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.01)
    total = a.epochs * math.ceil(len(rows) / a.batch)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / 300, 0.5 * (1 + math.cos(math.pi * min(1, s / total))) + 0.01))
    best, log, t0 = 0, [], time.time()
    for epoch in range(a.epochs):
        model.train()
        seen = loss_sum = 0
        for src, tgt in batches(rows, vocab, a.batch, a.seed * 100 + epoch):
            y = model(src, tgt)
            loss = F.cross_entropy(y.flatten(0, 1), tgt[:, 1:].flatten(), ignore_index=PAD, label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            plan.step()
            loss_sum += loss.item() * len(src)
            seen += len(src)
        score = exact(model, vocab, dev, 3000)
        log.append(dict(epoch=epoch + 1, loss=round(loss_sum / seen, 4), dev_exact=round(score, 4), minutes=round((time.time() - t0) / 60, 1)))
        print(log[-1], flush=True)
        if score > best:
            best = score
            torch.save(dict(config=model.config, urdu=vocab.urdu_chars, weights=model.state_dict()), a.out)
    json.dump(log, open("results/training.json", "w"), indent=1)
