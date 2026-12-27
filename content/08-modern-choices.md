---
title: "What Changed Since GPT-2"
part: Part II · Modern Architecture
focus: ★★ Important
time: 7 h
summary: Open a current model and you find the transformer of 2017 with better parts. RMSNorm, gated feed-forward layers, fewer keys and values than queries (MQA, GQA, latent attention), sliding windows, and mixtures of experts, which let a model be large and still cheap. For each part - the reason, the formula, the price. Project - read a model's configuration and calculate everything about it.
---

The architecture has changed less than one might expect. But each part was replaced by one that's a bit cheaper or a bit better, and together this makes a model several times more efficient. This module goes through the list that you find in nearly every technical report.

## 8.1 Simpler normalisation, gated layers

**RMSNorm** leaves out the mean and the shift:

$$\mathrm{RMSNorm}(\mathbf x) = \gamma\odot\frac{\mathbf x}{\sqrt{\frac1d\sum_ix_i^2+\epsilon}} .$$

It works equally well and is faster. Biases were dropped almost everywhere for the same reason.

**SwiGLU** (Shazeer, 2020) replaces the feed-forward network by one with a gate:

$$\mathrm{FFN}(\mathbf x) = \big(\underbrace{\mathrm{SiLU}(\mathbf xW_g)}_{\text{gate}}\odot\mathbf xW_1\big)W_2,\qquad\mathrm{SiLU}(z) = z\,\sigma(z) .$$

One matrix calculates the content, the other decides how much of it passes. Since there are now three matrices, the width is reduced from $4d$ to $\frac83d$, and the number of parameters stays the same.

:::exercise SwiGLU
Write `swiglu(x, Wg, W1, W2)` and `width(d, multiple)`: the hidden width 8d/3, rounded *up* to a multiple of `multiple` (this makes the matrices convenient for the hardware).

```python starter
import numpy as np

def swiglu(x, Wg, W1, W2):
    g = x @ Wg
    return (1 / (1 + np.exp(-g)) * (x @ W1)) @ W2

def width(d, multiple):
    return 8 * d // 3
```

```python solution
import numpy as np

def swiglu(x, Wg, W1, W2):
    g = x @ Wg
    return (g / (1 + np.exp(-g)) * (x @ W1)) @ W2

def width(d, multiple):
    h = 8 * d // 3
    return multiple * ((h + multiple - 1) // multiple)
```

```python tests
import numpy as np
I = np.eye(2)
check_close(swiglu(np.array([[0.0, 0.0]]), I, I, I), [[0, 0]], "zero stays zero")
check_close(swiglu(np.array([[2.0, -1.0]]), I, I, I), [[4 / (1 + np.exp(-2)), 1 / (1 + np.exp(1))]], "gate times content")
check(width(4096, 256) == 11008, "a well-known 7-billion model: 11008")
check(width(768, 64) == 2048, "exactly a multiple: not rounded further")
```

**Line by line.** SiLU is $z\sigma(z)$, not the sigmoid alone. For large positive $z$ it's nearly $z$, for negative values nearly 0 with a small dip. The width 11008 for $d = 4096$ is the one that you find in the configuration of many models.
:::

## 8.2 Fewer keys and values

When a model writes, the keys and values of all the earlier tokens must be kept in memory: the **KV cache** (Module 17). Its size is

$$2\times\text{layers}\times\text{KV heads}\times\text{head dimension}\times\text{tokens}\times\text{bytes}.$$

For long texts and many users this is what fills the memory, not the weights.

- **Multi-query attention (MQA)**: all query heads share one key head and one value head. The cache shrinks by the number of heads, the quality suffers somewhat.
- **Grouped-query attention (GQA)**: groups of, say, 4 query heads share one. Nearly the full quality. The standard today.
- **Multi-head latent attention (MLA)**, from DeepSeek: store only a short compressed vector per token, from which keys and values are calculated when needed.

:::quiz single
A model has 32 query heads and 8 KV heads. By how much does the KV cache shrink, compared with ordinary multi-head attention?
- [ ] By a factor of 2
- [x] By a factor of 4
- [ ] By a factor of 32
- [ ] Not at all, only the calculation gets faster
> The cache contains keys and values only: 8 instead of 32 of each.
:::

## 8.3 Not looking at everything

**Sliding window**: each token sees only the last $w$ tokens, for example 4096. Information from further away can still arrive, handed on from layer to layer. Many models mix: most layers with a window, every fourth or sixth layer with the full view.

**Attention sinks.** If one simply forgets the oldest tokens, the quality collapses. The reason: heads that find nothing interesting put their weight on the very first token, as on a parking place. Keep the first few tokens, and it works. Some models now have an explicit way for a head to say "nothing".

## 8.4 Mixture of experts

In a dense model each token uses *all* the parameters. In a **mixture of experts** (MoE) the feed-forward network exists many times, for example 64 times. A small **router** chooses the best $k$ (1 to 8) for each token:

$$\mathbf y = \sum_{e\in\text{top-}k}g_e\,\mathrm{FFN}_e(\mathbf x),\qquad\mathbf g = \mathrm{softmax}(\mathbf xW_r)\ \text{over the chosen ones}.$$

So a model can have 600 billion parameters, of which only 40 billion work for a given token. It *knows* like a large model and *costs* like a small one.

The price:

- **All** the parameters must be in memory. MoE saves work, not space.
- The router tends to send everything to a few favourites. One adds a loss for balance, or corrects the scores.
- In the machine tokens must be sent to where their experts live.

The "experts" aren't experts for law or biology. They specialise in more trivial things: punctuation, numbers, certain word forms.

:::exercise Route the tokens
Write `moe(x, router, experts, k)`: `x` (tokens, d), `router` (d, E), `experts` a list of E functions. Each token goes to its `k` best experts; their outputs are weighted with the softmax over the *chosen* scores. Return the output and the number of tokens per expert.

```python starter
import numpy as np

def moe(x, router, experts, k):
    s = x @ router
    g = np.exp(s - s.max(1, keepdims=True))
    g /= g.sum(1, keepdims=True)
    y = sum(g[:, e:e + 1] * f(x) for e, f in enumerate(experts))
    return y, np.full(len(experts), len(x))
```

```python solution
import numpy as np

def moe(x, router, experts, k):
    s = x @ router
    best = np.argsort(-s, axis=1)[:, :k]
    c = np.take_along_axis(s, best, 1)
    g = np.exp(c - c.max(1, keepdims=True))
    g /= g.sum(1, keepdims=True)
    y, load = np.zeros_like(x, dtype=float), np.zeros(len(experts), int)
    for e, f in enumerate(experts):
        t, place = np.nonzero(best == e)
        load[e] = len(t)
        if len(t):
            y[t] += g[t, place][:, None] * f(x[t])
    return y, load
```

```python tests
import numpy as np
x = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 0.1]])
R = np.array([[5.0, 0.0, 1.0], [0.0, 5.0, 1.0]])
ex = [lambda v: 10 * v, lambda v: -v, lambda v: 0 * v]
y, load = moe(x, R, ex, 1)
check_close(y, [[10, 0], [0, -1], [20, 1]], "each token goes to its best expert")
check(list(load) == [2, 1, 0], "the load of the experts")
y, load = moe(x, R, ex, 2)
w = np.exp(5) / (np.exp(5) + np.exp(1))
check_close(y[0], [10 * w, 0], "two experts: weights from the two chosen scores only")
check(load.sum() == 6, "each token is processed twice")
```

**Line by line.** `best == e` finds the tokens for expert e and in which place it was chosen. Only these tokens are calculated: that's the whole saving. The starter calculates every expert for every token and then weights them: the result is similar, but nothing is gained.
:::

:::quiz multi
A mixture-of-experts model has 400 billion parameters, 30 billion of them active per token. Which statements are correct?
- [x] In 8 bits it needs about 400 GB of memory for the weights
- [x] The work per token is about that of a dense model with 30 billion
- [ ] It's as good as a dense model with 400 billion
- [x] In a large batch, different tokens use different experts
> It lies between: clearly better than a dense model with 30 billion, but not as good as one with 400.
:::

## Challenge questions

1. **Reading a report.** "RMSNorm, SwiGLU, RoPE with base 1 000 000, GQA with 8 KV heads, sliding window in 5 of 6 layers, no biases." Say for each part in one sentence what it's good for.

:::answer Answer
RMSNorm: a cheaper normalisation without loss. SwiGLU: a feed-forward layer with a gate, somewhat better for the same number of parameters. RoPE: positions as rotations, only distances count; the large base prepares for long contexts. GQA: a smaller cache, so more users or longer texts. Sliding window: less work and cache for long texts; every sixth layer still sees everything. No biases: fewer parameters, more stable in 16 bits, no loss.
:::

2. **Is bigger still better?** The dense models of 2020 had 175 billion parameters. Some of the good open models of later years have 10 to 70. What has replaced size?

:::answer Answer
Data and training. The early models were trained with far too few tokens for their size (Module 10). Later ones see ten to a hundred times more tokens per parameter, better filtered, partly written by other models; and they're refined for months after the pretraining (Modules 13–15). A smaller model that has learned longer is cheaper every time it's used. The very largest models are still the best, but they're used to teach smaller ones (distillation, Module 18).
:::

## Plan your project: a model on the back of an envelope

Write a function that takes a configuration and calculates: parameters, memory for the weights, the KV cache per token and for a full context, and the operations per token. Apply it to a dense model with 8 billion and to a mixture of experts.

**What to build.** (1) `report(config)`. (2) Two configurations. (3) How many users with 8000 tokens each fit into 80 GB next to the weights?

**Milestones.** The dense model has about 8 billion parameters.

:::answer Full solution with line-by-line explanation
```python
def report(name, layers, d, heads, kv_heads, ffn, vocab, context, experts=1, active=1, dense_layers=0, bits=16, gpu=80):
    head = d // heads
    attention = 2 * d * d + 2 * d * kv_heads * head            # Q and output full, K and V reduced
    one = 3 * d * ffn                                          # gate, up, down
    moe_layers = layers - dense_layers if experts > 1 else 0
    total = layers * attention + (layers - moe_layers) * one + moe_layers * experts * one + 2 * vocab * d
    used = layers * attention + (layers - moe_layers) * one + moe_layers * active * one + vocab * d
    weights = total * bits / 8 / 1e9
    kv = 2 * layers * kv_heads * head * 2                      # bytes per token in 16 bits
    print(f"{name}\n  parameters {total / 1e9:.1f} billion, active per token {used / 1e9:.1f} billion")
    print(f"  weights in {bits} bits: {weights:.0f} GB;  cache: {kv / 1e3:.0f} kB per token, {kv * context / 1e9:.1f} GB for {context} tokens")
    print(f"  operations per token: about {2 * used / 1e9:.0f} billion")
    free = gpu - weights
    print(f"  users with 8000 tokens in {gpu} GB: {int(free * 1e9 // (kv * 8000)) if free > 0 else 'the weights alone do not fit'}")

report("dense, 8 billion", layers=32, d=4096, heads=32, kv_heads=8, ffn=14336, vocab=128256, context=131072)
report("the same with full key-value heads", layers=32, d=4096, heads=32, kv_heads=32, ffn=14336, vocab=128256, context=131072)
report("mixture of 8 experts, 2 active", layers=32, d=4096, heads=32, kv_heads=8, ffn=14336, vocab=32000, context=32768,
       experts=8, active=2)
report("the same in 4 bits", layers=32, d=4096, heads=32, kv_heads=8, ffn=14336, vocab=32000, context=32768,
       experts=8, active=2, bits=4)
```

**`attention`.** Q and the output matrix have $d\times d$; K and V only $d\times(\text{KV heads}\cdot\text{head size})$.

**`used`.** The embedding matrix isn't multiplied, only read; the output matrix is.

**Operations.** Each parameter causes one multiplication and one addition per token. That's the useful rule *2 × active parameters*.

**Reading the results.** With 8 instead of 32 KV heads four times as many users fit. The mixture works with 13 billion parameters per token, but its weights don't fit into one card in 16 bits; in 4 bits they do (Module 18).
:::
