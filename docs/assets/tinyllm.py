"""tinyllm: a complete small language model in NumPy. The library of the course LLM Mastery.

Everything is written to be read: a scalar-free automatic differentiation (class T), the layers of a GPT, Adam, byte-pair
encoding, sampling, and a generator of small stories to train on. Nothing here is fast; everything here is true.
"""
import re

import numpy as np


# ---------------------------------------------------------------- automatic differentiation
def _fit(g, shape):
    """Sum a gradient over the axes that were broadcast."""
    while g.ndim > len(shape):
        g = g.sum(0)
    for i, n in enumerate(shape):
        if n == 1 and g.shape[i] != 1:
            g = g.sum(i, keepdims=True)
    return g


class T:
    """An array that remembers how it was calculated, so that gradients can flow back."""

    def __init__(self, data, parents=(), back=None):
        self.data = np.asarray(data, dtype=np.float32) if not isinstance(data, np.ndarray) or data.dtype != np.float64 else data
        self.grad, self.parents, self.back = None, parents, back

    shape = property(lambda self: self.data.shape)

    def _add(self, g):
        self.grad = g if self.grad is None else self.grad + g

    def __add__(self, o):
        o = o if isinstance(o, T) else T(np.asarray(o, self.data.dtype))
        return T(self.data + o.data, (self, o), lambda g: (_fit(g, self.shape), _fit(g, o.shape)))

    def __mul__(self, o):
        o = o if isinstance(o, T) else T(np.asarray(o, self.data.dtype))
        return T(self.data * o.data, (self, o), lambda g: (_fit(g * o.data, self.shape), _fit(g * self.data, o.shape)))

    def __matmul__(self, o):
        def back(g):
            return (_fit(g @ np.swapaxes(o.data, -1, -2), self.shape), _fit(np.swapaxes(self.data, -1, -2) @ g, o.shape))
        return T(self.data @ o.data, (self, o), back)

    __radd__, __rmul__ = __add__, __mul__
    __neg__ = lambda self: self * -1.0
    __sub__ = lambda self, o: self + (-o if isinstance(o, T) else -np.asarray(o))
    __rsub__ = lambda self, o: -self + o
    __truediv__ = lambda self, o: self * (o ** -1.0 if isinstance(o, T) else 1.0 / o)

    def __pow__(self, p):
        return T(self.data ** p, (self,), lambda g: (g * p * self.data ** (p - 1),))

    def __getitem__(self, i):
        def back(g):
            z = np.zeros_like(self.data)
            np.add.at(z, i, g)
            return (z,)
        return T(self.data[i], (self,), back)

    def sum(self, axis=None, keepdims=False):
        def back(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            return (np.broadcast_to(g, self.shape).copy(),)
        return T(self.data.sum(axis=axis, keepdims=keepdims), (self,), back)

    def mean(self, axis=None, keepdims=False):
        s = self.sum(axis, keepdims)
        return s * (s.data.size / self.data.size)

    def reshape(self, *s):
        return T(self.data.reshape(*s), (self,), lambda g: (g.reshape(self.shape),))

    def transpose(self, *ax):
        return T(self.data.transpose(ax), (self,), lambda g: (g.transpose(np.argsort(ax)),))

    def exp(self):
        e = np.exp(self.data)
        return T(e, (self,), lambda g: (g * e,))

    def log(self):
        return T(np.log(self.data), (self,), lambda g: (g / self.data,))

    def tanh(self):
        t = np.tanh(self.data)
        return T(t, (self,), lambda g: (g * (1 - t * t),))

    def sigmoid(self):
        s = 1 / (1 + np.exp(-self.data))
        return T(s, (self,), lambda g: (g * s * (1 - s),))

    def relu(self):
        return T(np.maximum(self.data, 0), (self,), lambda g: (g * (self.data > 0),))

    def gelu(self):                                      # the tanh form, x * Phi(x) approximately
        x = self.data
        u = 0.7978845608 * (x + 0.044715 * x ** 3)
        t = np.tanh(u)
        d = 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * 0.7978845608 * (1 + 3 * 0.044715 * x * x)
        return T(0.5 * x * (1 + t), (self,), lambda g: (g * d,))

    def silu(self):
        s = 1 / (1 + np.exp(-self.data))
        return T(self.data * s, (self,), lambda g: (g * s * (1 + self.data * (1 - s)),))

    def softmax(self):
        p = softmax(self.data)
        return T(p, (self,), lambda g: (p * (g - (g * p).sum(-1, keepdims=True)),))

    def logsoftmax(self):
        lp = logsoftmax(self.data)
        return T(lp, (self,), lambda g: (g - np.exp(lp) * g.sum(-1, keepdims=True),))

    def backward(self):
        order, seen, stack = [], set(), [(self, False)]
        while stack:
            t, done = stack.pop()
            if done:
                order.append(t)
            elif id(t) not in seen:
                seen.add(id(t))
                stack.append((t, True))
                stack.extend((p, False) for p in t.parents)
        self.grad = np.ones_like(self.data)
        for t in reversed(order):
            if t.back is not None and t.grad is not None:
                for p, g in zip(t.parents, t.back(t.grad)):
                    p._add(g)
                t.grad = None if t is not self else t.grad      # free the memory of inner nodes


def softmax(x, axis=-1):
    x = x - x.max(axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis, keepdims=True)


def logsoftmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def cross_entropy(logits, targets, mask=None):
    """Mean of -log p(target). `mask` (0/1) chooses the positions that count."""
    lp = logsoftmax(logits.data)
    idx = np.indices(targets.shape)
    m = np.ones(targets.shape, lp.dtype) if mask is None else np.asarray(mask, lp.dtype)
    n = max(m.sum(), 1)
    loss = -(lp[(*idx, targets)] * m).sum() / n

    def back(g):
        d = np.exp(lp)
        d[(*idx, targets)] -= 1
        return (g * d * (m / n)[..., None],)
    return T(np.asarray(loss, lp.dtype), (logits,), back)


# ---------------------------------------------------------------- the model
def layernorm(x, gain, bias=None, eps=1e-5):
    mu = x.data.mean(-1, keepdims=True)
    sd = np.sqrt(x.data.var(-1, keepdims=True) + eps)
    y = (x.data - mu) / sd

    def back(g):
        return ((g - g.mean(-1, keepdims=True) - y * (g * y).mean(-1, keepdims=True)) / sd,)
    out = T(y, (x,), back) * gain
    return out if bias is None else out + bias


def rmsnorm(x, gain, eps=1e-6):
    r = np.sqrt((x.data ** 2).mean(-1, keepdims=True) + eps)
    y = x.data / r
    return T(y, (x,), lambda g: ((g - y * (g * y).mean(-1, keepdims=True)) / r,)) * gain


def rope(x, pos, base=10000.0):
    """Rotate pairs of components of x (..., time, dim) by angles proportional to the position."""
    d = x.shape[-1]
    ang = np.asarray(pos, np.float32)[:, None] * base ** (-np.arange(0, d, 2, dtype=np.float32) / d)
    c, s = np.cos(ang), np.sin(ang)

    def turn(a, s):
        o = np.empty_like(a)
        o[..., 0::2] = a[..., 0::2] * c - a[..., 1::2] * s
        o[..., 1::2] = a[..., 0::2] * s + a[..., 1::2] * c
        return o
    return T(turn(x.data, s), (x,), lambda g: (turn(g, -s),))


class GPT:
    """A transformer decoder. pos: 'learned' | 'rope' | 'none'; norm: 'layer' | 'rms'; act: 'gelu' | 'swiglu'."""

    def __init__(self, vocab, dim=64, heads=4, layers=2, block=64, pos="rope", norm="layer", act="gelu", seed=0):
        rng = np.random.default_rng(seed)
        self.vocab, self.dim, self.heads, self.layers, self.block = vocab, dim, heads, layers, block
        self.pos, self.norm, self.act = pos, norm, act
        sd = 0.6 / np.sqrt(dim)                                        # for GPT-2 (dim 768) this is the well-known 0.02
        w = lambda *s, sd=sd: T((rng.standard_normal(s) * sd).astype(np.float32))
        one, zero, res = np.ones(dim, np.float32), np.zeros(dim, np.float32), sd / np.sqrt(2 * layers)
        p = self.p = {"wte": w(vocab, dim)}
        if pos == "learned":
            p["wpe"] = w(block, dim)
        hid = 4 * dim if act == "gelu" else 8 * dim // 3
        for i in range(layers):
            for k in "qkv":
                p[f"{i}.{k}"] = w(dim, dim)
            p[f"{i}.o"] = w(dim, dim, sd=res)
            p[f"{i}.up"], p[f"{i}.down"] = w(dim, hid), w(hid, dim, sd=res)
            if act == "swiglu":
                p[f"{i}.gate"] = w(dim, hid)
            for n in ("n1", "n2"):
                p[f"{i}.{n}"] = T(one.copy())
                if norm == "layer":
                    p[f"{i}.{n}b"] = T(zero.copy())
        p["nf"] = T(one.copy())
        if norm == "layer":
            p["nfb"] = T(zero.copy())

    def params(self):
        return list(self.p.values())

    def n_params(self):
        return sum(t.data.size for t in self.params())

    def _norm(self, x, name):
        return layernorm(x, self.p[name], self.p[name + "b"]) if self.norm == "layer" else rmsnorm(x, self.p[name])

    def attention(self, x, i, cache=None, keep=None):
        p, (B, L, D), H = self.p, x.shape, self.heads
        split = lambda t: t.reshape(B, -1, H, D // H).transpose(0, 2, 1, 3)
        q, k, v = (split(x @ p[f"{i}.{n}"]) for n in "qkv")
        start = 0 if cache is None or i not in cache else cache[i][0].shape[2]
        if self.pos == "rope":
            where = np.arange(start, start + L)
            q, k = rope(q, where), rope(k, where)
        if cache is not None:                                          # inference only: no gradient through the cache
            if i in cache:
                k = T(np.concatenate([cache[i][0], k.data], 2))
                v = T(np.concatenate([cache[i][1], v.data], 2))
            cache[i] = (k.data, v.data)
        s = (q @ k.transpose(0, 1, 3, 2)) * (1 / np.sqrt(D // H))
        future = np.triu(np.ones((L, start + L), bool), start + 1)
        a = (s + np.where(future, -1e9, 0).astype(np.float32)).softmax()
        if keep is not None:
            keep.append(a.data)
        return (a @ v).transpose(0, 2, 1, 3).reshape(B, L, D) @ p[f"{i}.o"]

    def mlp(self, x, i):
        p = self.p
        h = x @ p[f"{i}.up"]
        h = h.gelu() if self.act == "gelu" else (x @ p[f"{i}.gate"]).silu() * h
        return h @ p[f"{i}.down"]

    def __call__(self, ids, cache=None, keep=None, hidden=None):
        """ids (batch, time) -> logits (batch, time, vocab)."""
        ids = np.atleast_2d(ids)
        start = 0 if not cache else cache[0][0].shape[2]
        x = self.p["wte"][ids]
        if self.pos == "learned":
            x = x + self.p["wpe"][np.arange(start, start + ids.shape[1])]
        for i in range(self.layers):
            if hidden is not None:
                hidden.append(x.data)
            x = x + self.attention(self._norm(x, f"{i}.n1"), i, cache, keep)
            x = x + self.mlp(self._norm(x, f"{i}.n2"), i)
        if hidden is not None:
            hidden.append(x.data)
        return self._norm(x, "nf") @ self.p["wte"].transpose(1, 0)

    def loss(self, x, y, mask=None):
        return cross_entropy(self(x), y, mask)


# ---------------------------------------------------------------- training
class Adam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.95), wd=0.0, clip=1.0, eps=1e-8):
        self.params, self.lr, self.betas, self.wd, self.clip, self.eps = list(params), lr, betas, wd, clip, eps
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]
        self.t = 0

    def step(self, lr=None):
        lr, (b1, b2) = self.lr if lr is None else lr, self.betas
        self.t += 1
        norm = np.sqrt(sum(float((p.grad ** 2).sum()) for p in self.params if p.grad is not None))
        scale = min(1.0, self.clip / (norm + 1e-9)) if self.clip else 1.0
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            g = p.grad * scale
            m += (1 - b1) * (g - m)
            v += (1 - b2) * (g * g - v)
            if self.wd and p.data.ndim > 1:
                p.data -= lr * self.wd * p.data
            p.data -= lr * (m / (1 - b1 ** self.t)) / (np.sqrt(v / (1 - b2 ** self.t)) + self.eps)
            p.grad = None
        return norm


def batch(ids, block, size, rng):
    """Random windows of a long array of tokens: inputs and the same shifted by one."""
    s = rng.integers(0, len(ids) - block - 1, size)
    x = np.stack([ids[i:i + block + 1] for i in s])
    return x[:, :-1], x[:, 1:]


def train(model, ids, steps=400, lr=3e-3, size=16, seed=0, warmup=20, every=0, wd=0.0):
    """Adam with a linear warm-up and a cosine decay. Returns the losses."""
    rng, opt, out = np.random.default_rng(seed), Adam(model.params(), wd=wd), []
    for s in range(steps):
        x, y = batch(ids, model.block, size, rng)
        loss = model.loss(x, y)
        loss.backward()
        opt.step(lr * min((s + 1) / warmup, 0.5 * (1 + np.cos(np.pi * s / steps)) + 0.05))
        out.append(float(loss.data))
        if every and (s % every == 0 or s == steps - 1):
            print(f"step {s:4d}  loss {np.mean(out[-20:]):.3f}")
    return out


# ---------------------------------------------------------------- sampling
def filter_logits(z, temperature=1.0, top_k=0, top_p=1.0):
    """Probabilities after temperature, top-k and nucleus filtering of one vector of logits."""
    if temperature == 0:
        p = np.zeros_like(z)
        p[z.argmax()] = 1
        return p
    p = softmax(z.astype(np.float64) / temperature)
    order = np.argsort(-p)
    keep = np.ones(len(p), bool)
    if top_k:
        keep[order[top_k:]] = False
    if top_p < 1:
        before = np.cumsum(p[order]) - p[order]
        keep[order[before >= top_p]] = False
    p = p * keep
    return p / p.sum()


def generate(model, ids, n, temperature=1.0, top_k=0, top_p=1.0, seed=0, stop=None):
    """Continue the list of tokens `ids` by up to n tokens, with a key-value cache while the window lasts."""
    rng, ids, cache = np.random.default_rng(seed), list(ids), {}
    for _ in range(n):
        if cache and cache[0][0].shape[2] < model.block:
            z = model([ids[-1:]], cache).data[0, -1]
        else:
            cache = {}
            z = model([ids[-model.block:]], cache).data[0, -1]
        ids.append(int(rng.choice(len(z), p=filter_logits(z, temperature, top_k, top_p))))
        if stop is not None and ids[-1] == stop:
            break
    return ids


# ---------------------------------------------------------------- tokenizers
class Chars:
    """One token per character."""

    def __init__(self, text):
        self.chars = sorted(set(text))
        self.index = {c: i for i, c in enumerate(self.chars)}
        self.size = len(self.chars)

    encode = lambda self, s: [self.index[c] for c in s]
    decode = lambda self, ids: "".join(self.chars[i] for i in ids)


class Words:
    """One token per word or punctuation mark. Enough for the small worlds of this course."""

    def __init__(self, text):
        self.words = ["<end>"] + sorted(set(self.split(text)) - {"<end>"})
        self.index = {w: i for i, w in enumerate(self.words)}
        self.size = len(self.words)

    @staticmethod
    def split(s):
        for c in ".,?!:\n":
            s = s.replace(c, f" {c} ")
        return [w for w in s.split(" ") if w]

    encode = lambda self, s: [self.index[w] for w in self.split(s)]

    def decode(self, ids):
        s = " ".join(self.words[i] for i in ids)
        for c in ".,?!:\n":
            s = s.replace(" " + c, c)
        return s.replace("\n ", "\n")


class BPE:
    """Byte-pair encoding on UTF-8 bytes. Words keep the space before them, and pairs never cross a word border."""

    def __init__(self, text, size=300):
        words = {}
        for w in self.split(text):
            words[w] = words.get(w, 0) + 1
        words = [(list(w.encode()), n) for w, n in words.items()]
        self.merges, self.vocab = {}, {i: bytes([i]) for i in range(256)}
        while len(self.vocab) < size:
            pairs = {}
            for ids, n in words:
                for q in zip(ids, ids[1:]):
                    pairs[q] = pairs.get(q, 0) + n
            if not pairs or max(pairs.values()) < 2:
                break
            best = max(pairs, key=lambda q: (pairs[q], -q[0], -q[1]))
            new = len(self.vocab)
            self.merges[best] = new
            self.vocab[new] = self.vocab[best[0]] + self.vocab[best[1]]
            words = [(self._merge(ids, best, new), n) for ids, n in words]
        self.size = len(self.vocab)

    split = staticmethod(lambda text: re.findall(r" ?[^\s]+|\s", text))

    @staticmethod
    def _merge(ids, pair, new):
        out, i = [], 0
        while i < len(ids):
            if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                out.append(new)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    def encode(self, s):
        out = []
        for w in self.split(s):
            ids = list(w.encode())
            while len(ids) > 1:
                pair = min(zip(ids, ids[1:]), key=lambda q: self.merges.get(q, 1 << 30))
                if pair not in self.merges:
                    break
                ids = self._merge(ids, pair, self.merges[pair])
            out += ids
        return out

    decode = lambda self, ids: b"".join(self.vocab[i] for i in ids).decode("utf-8", "replace")


# ---------------------------------------------------------------- a small world to learn
NAMES = ["Mia", "Tom", "Ana", "Ben", "Lea", "Sam"]
THINGS = ["ball", "book", "key", "cup", "hat", "map"]
PLACES = ["garden", "kitchen", "library", "station"]


def story(rng):
    """A short story about people, things and places in which every statement follows from the ones before."""
    a, b = rng.choice(NAMES, 2, replace=False)
    x, y = rng.choice(THINGS, 2, replace=False)
    p, q = rng.choice(PLACES, 2, replace=False)
    kind = rng.integers(4)
    if kind == 0:
        return f"{a} has the {x}. {a} gives the {x} to {b}. Now {b} has the {x}."
    if kind == 1:
        return f"{a} is in the {p}. {b} is in the {q}. {a} goes to the {q}. Now {a} is in the {q}."
    if kind == 2:
        return f"{a} has the {x}. {b} has the {y}. {a} is in the {p}. The {x} is in the {p}."
    return f"{a} is in the {p}. {a} has the {x}. {a} goes to the {q}. Now the {x} is in the {q}."


def stories(n, seed=0):
    rng = np.random.default_rng(seed)
    return [story(rng) for _ in range(n)]


def questions(n, seed=0):
    """Stories followed by a question: a list of (prompt, answer)."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        a, b = rng.choice(NAMES, 2, replace=False)
        x = rng.choice(THINGS)
        p, q = rng.choice(PLACES, 2, replace=False)
        if rng.integers(2):
            out.append((f"{a} has the {x}. {a} gives the {x} to {b}. Who has the {x}?", f"{b}."))
        else:
            out.append((f"{a} is in the {p}. {a} goes to the {q}. Where is {a}?", f"In the {q}."))
    return out
