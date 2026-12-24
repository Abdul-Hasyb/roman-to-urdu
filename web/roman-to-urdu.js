// RomanToUrdu in the browser: the same letter model and word model as the Python version, in plain JavaScript.
(function (root) {
  const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
  const PAD = 0, BOS = 1, EOS = 2;

  class RomanToUrdu {
    constructor(model, words) {
      const C = this.c = model.config, w = this.w = {};
      for (const [name, t] of Object.entries(model.weights)) { // one byte per weight -> numbers
        const q = new Int8Array(bytes(t.data).buffer), scale = new Float32Array(bytes(t.scale).buffer), out = new Float32Array(q.length), n = q.length / scale.length;
        for (let i = 0; i < q.length; i++) out[i] = q[i] * scale[i / n | 0];
        w[name] = { d: out, rows: t.shape.length > 1 ? t.shape[0] : 1, cols: t.shape.length > 1 ? t.shape[1] : t.shape[0] };
      }
      Object.assign(this, { urdu: [...model.urdu], known: model.known, trust: model.trust, a: model.a, b: model.b, width: model.width, memo: new Map });
      this.words = words.words.split(' ');
      this.counts = new Uint32Array(bytes(words.counts).buffer);
      this.total = words.total; this.discount = words.discount;
      this.index = new Map(this.words.map((u, i) => [u, i]));
      const raw = bytes(words.pairs); let p = 0;
      const next = () => { let n = 0, s = 0, b; do { b = raw[p++]; n |= (b & 127) << s; s += 7 } while (b & 128); return n };
      this.follow = Array.from({ length: this.words.length + 1 }, () => { // for each word: what came after it, and how often
        const k = next(); if (!k) return null; const seen = new Map; let j = 0, sum = 0;
        for (let i = 0; i < k; i++) { j += next(); const n = next(); seen.set(j, n); sum += n } return { seen, sum };
      });
    }
    // y = W x + b
    linear(name, x) {
      const { d, rows, cols } = this.w[name + '.weight'], b = this.w[name + '.bias']?.d, y = new Float32Array(rows);
      for (let r = 0; r < rows; r++) { let s = b ? b[r] : 0; for (let c = 0, o = r * cols; c < cols; c++) s += d[o + c] * x[c]; y[r] = s } return y;
    }
    gru(tag, end, x, h) { // one step of a gated recurrent unit
      const W = this.w[tag + 'weight_ih' + end], U = this.w[tag + 'weight_hh' + end], bi = this.w[tag + 'bias_ih' + end].d, bh = this.w[tag + 'bias_hh' + end].d, n = h.length, g = new Float32Array(3 * n), u = new Float32Array(3 * n);
      for (let r = 0; r < 3 * n; r++) { let s = bi[r], t = bh[r]; for (let c = 0, o = r * W.cols; c < W.cols; c++) s += W.d[o + c] * x[c]; for (let c = 0, o = r * n; c < n; c++) t += U.d[o + c] * h[c]; g[r] = s; u[r] = t }
      const out = new Float32Array(n), sig = v => 1 / (1 + Math.exp(-v));
      for (let i = 0; i < n; i++) { const r = sig(g[i] + u[i]), z = sig(g[n + i] + u[n + i]), m = Math.tanh(g[2 * n + i] + r * u[2 * n + i]); out[i] = (1 - z) * m + z * h[i] } return out;
    }
    row(name, i) { const { d, cols } = this.w[name + '.weight']; return d.subarray(i * cols, i * cols + cols) }
    read(roman) { // the reader: two layers, each going both ways
      let xs = [...[...roman].map(c => c.charCodeAt(0) - 97 + 3), EOS].map(i => this.row('src', i));
      for (let l = 0; l < 2; l++) {
        const go = (list, end) => { let h = new Float32Array(this.c.enc); return list.map(x => h = this.gru('reader.', end, x, h)) };
        const f = go(xs, '_l' + l), b = go([...xs].reverse(), '_l' + l + '_reverse').reverse();
        xs = f.map((v, i) => { const y = new Float32Array(2 * this.c.enc); y.set(v); y.set(b[i], this.c.enc); return y });
      }
      const mean = new Float32Array(2 * this.c.enc); for (const m of xs) for (let i = 0; i < mean.length; i++) mean[i] += m[i] / xs.length;
      return { memory: xs, keys: xs.map(m => this.linear('key', m)), state: this.linear('start', mean).map(Math.tanh), context: mean };
    }
    step(prev, s, mem) { // the writer: one Urdu letter
      const e = this.row('tgt', prev), x = new Float32Array(e.length + s.context.length); x.set(e); x.set(s.context, e.length);
      const state = this.gru('writer.', '', x, s.state), look = new Float32Array(mem.keys.length); let top = -1e9;
      mem.keys.forEach((k, i) => { let v = 0; for (let j = 0; j < k.length; j++) v += k[j] * state[j]; look[i] = v; top = Math.max(top, v) });
      let sum = 0; for (let i = 0; i < look.length; i++) sum += look[i] = Math.exp(look[i] - top); for (let i = 0; i < look.length; i++) look[i] /= sum;
      const context = new Float32Array(s.context.length); mem.memory.forEach((m, i) => { for (let j = 0; j < context.length; j++) context[j] += look[i] * m[j] });
      const both = new Float32Array(state.length + context.length); both.set(state); both.set(context, state.length);
      const y = this.linear('out', this.linear('mix', both).map(Math.tanh)); let m = -1e9, z = 0; for (const v of y) m = Math.max(m, v); for (const v of y) z += Math.exp(v - m); z = Math.log(z) + m;
      return { logp: y.map(v => v - z), state, context, look };
    }
    beam(roman) { // keep the best few spellings at every step
      const mem = this.read(roman), done = []; let live = [{ p: 0, ids: [], looks: [], prev: BOS, s: mem }];
      for (let t = 0; t < 26 && live.length; t++) {
        const grown = [];
        for (const k of live) { const r = this.step(k.prev, k.s, mem); done.push({ p: k.p + r.logp[EOS], ids: k.ids, looks: k.looks });
          for (let v = 3; v < r.logp.length; v++) grown.push({ p: k.p + r.logp[v], v, k, r }) }
        grown.sort((x, y) => y.p - x.p); live = grown.slice(0, this.width).map(g => ({ p: g.p, ids: [...g.k.ids, g.v], looks: [...g.k.looks, g.r.look], prev: g.v, s: g.r }));
        done.sort((x, y) => y.p - x.p); if (done.length >= this.width && done[this.width - 1].p > live[0].p) break;
      }
      return done.slice(0, this.width).filter(d => d.ids.length).map(d => ({ p: d.p, u: d.ids.map(i => this.urdu[i - 3]).join(''), looks: d.looks }));
    }
    candidates(roman) {
      if (!this.memo.has(roman)) {
        let found = this.beam(roman); const u = Object.hasOwn(this.known, roman) ? this.known[roman] : null;
        if (u) { const old = found.find(f => f.u == u); found = found.filter(f => f.u != u).map(f => ({ ...f, p: f.p + Math.log(1 - this.trust) }));
          found.push({ u, p: Math.log(this.trust + (old ? Math.exp(old.p) : 0) * (old ? 1 - this.trust : 0)), looks: old?.looks, known: true }) }
        this.memo.set(roman, found);
      }
      return this.memo.get(roman);
    }
    logp(u, prev) { // how likely is this word after that one?
      const i = this.index.get(u), p = (i === undefined ? .3 : this.counts[i]) / this.total;
      const f = prev === null ? null : this.follow[prev === '' ? 0 : (this.index.get(prev) ?? -2) + 1];
      if (!f) return Math.log(p); const d = this.discount; return Math.log(Math.max((i === undefined ? 0 : f.seen.get(i) || 0) - d, 0) / f.sum + d * f.seen.size / f.sum * p);
    }
    sentence(romans) { // best path through all the candidates
      let paths = [{ s: 0, prev: '', trail: [] }];
      for (const r of romans) {
        const cands = this.candidates(r), step = cands.map(c => { let best = null, s = -Infinity; for (const p of paths) { const v = p.s + this.b * this.logp(c.u, p.prev); if (v > s) { s = v; best = p } } return { s: s + this.a * c.p, prev: c.u, trail: [...best.trail, c.u] } });
        if (step.length) paths = step;
      }
      return paths.reduce((x, y) => y.s > x.s ? y : x).trail;
    }
    convert(text) { // [{roman, urdu}] for words, plain strings for everything between them
      const parts = text.toLowerCase().split(/([a-z]+)/), romans = parts.filter((_, i) => i % 2), done = this.sentence(romans); let k = 0;
      return parts.map((p, i) => i % 2 ? { roman: p, urdu: done[k++] } : p.replace(/,/g, '،').replace(/\?/g, '؟').replace(/\./g, '۔')).filter(p => p !== '');
    }
  }
  root.RomanToUrdu = RomanToUrdu;
})(typeof window == 'undefined' ? globalThis : window);
