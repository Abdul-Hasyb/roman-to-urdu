"""A small attention model: reads Latin letters, writes Urdu letters one at a time."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .data import BOS, EOS, PAD


class RomanToUrdu(nn.Module):
    def __init__(self, n_roman, n_urdu, emb=64, enc=144, dec=256, drop=0.25):
        super().__init__()
        self.config = dict(n_roman=n_roman, n_urdu=n_urdu, emb=emb, enc=enc, dec=dec, drop=drop)
        self.src = nn.Embedding(n_roman, emb, padding_idx=PAD)
        self.tgt = nn.Embedding(n_urdu, emb, padding_idx=PAD)
        self.reader = nn.GRU(emb, enc, num_layers=2, bidirectional=True, batch_first=True, dropout=drop)
        self.start = nn.Linear(2 * enc, dec)
        self.writer = nn.GRUCell(emb + 2 * enc, dec)
        self.key = nn.Linear(2 * enc, dec, bias=False)
        self.mix = nn.Linear(dec + 2 * enc, emb * 2)
        self.out = nn.Linear(emb * 2, n_urdu)
        self.drop = nn.Dropout(drop)

    def read(self, src):
        lengths = (src != PAD).sum(1)
        packed = pack_padded_sequence(self.drop(self.src(src)), lengths.cpu(), batch_first=True, enforce_sorted=False)
        memory, _ = pad_packed_sequence(self.reader(packed)[0], batch_first=True, total_length=src.size(1))
        mask = src != PAD
        mean = (memory * mask[..., None]).sum(1) / lengths[:, None]
        state = torch.tanh(self.start(mean))
        return memory, self.key(memory), mask, state, mean

    def step(self, prev, state, context, memory, keys, mask):
        """One letter: returns scores for the next letter, the new state, and where it looked."""
        state = self.writer(torch.cat([self.drop(self.tgt(prev)), context], -1), state)
        score = torch.einsum("bld,bd->bl", keys, state).masked_fill(~mask, -1e9)
        look = score.softmax(-1)
        context = torch.einsum("bl,bld->bd", look, memory)
        hidden = torch.tanh(self.mix(self.drop(torch.cat([state, context], -1))))
        return self.out(self.drop(hidden)), state, context, look

    def forward(self, src, tgt):
        memory, keys, mask, state, context = self.read(src)
        logits = []
        for t in range(tgt.size(1) - 1):
            y, state, context, _ = self.step(tgt[:, t], state, context, memory, keys, mask)
            logits.append(y)
        return torch.stack(logits, 1)

    @torch.no_grad()
    def beam(self, src, width=8, max_len=26):
        """The `width` most likely words for each input, as [(log probability, ids)]."""
        self.eval()
        n, v = src.size(0), self.config["n_urdu"]
        memory, keys, mask, state, context = self.read(src)
        spread = lambda x: x.repeat_interleave(width, 0)
        memory, keys, mask, state, context = map(spread, (memory, keys, mask, state, context))
        score = torch.full((n, width), -1e9)
        score[:, 0] = 0
        prev = torch.full((n * width,), BOS)
        ids = torch.zeros((n, width, 0), dtype=torch.long)
        done = [[] for _ in range(n)]
        for _ in range(max_len):
            y, state, context, _ = self.step(prev, state, context, memory, keys, mask)
            logp = F.log_softmax(y, -1).view(n, width, v) + score[..., None]
            for i, k in (logp[..., EOS] > -1e8).nonzero().tolist():
                done[i].append((logp[i, k, EOS].item(), ids[i, k].tolist()))
            logp[..., [PAD, BOS, EOS]] = -1e9
            score, pick = logp.view(n, -1).topk(width)
            parent, letter = pick // v, pick % v
            row = (torch.arange(n)[:, None] * width + parent).view(-1)
            state, context, prev = state[row], context[row], letter.view(-1)
            ids = torch.cat([ids.gather(1, parent[..., None].expand(-1, -1, ids.size(2))), letter[..., None]], 2)
            if all(len(d) >= width and sorted(d, reverse=True)[width - 1][0] > score[i, 0].item() for i, d in enumerate(done)):
                break
        return [sorted(d, reverse=True)[:width] for d in done]
