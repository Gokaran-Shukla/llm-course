---
title: "The Transformer, Piece by Piece"
part: Part I · Foundations
focus: ★★★ Essential
time: 8 h
summary: From attention to a complete GPT. The residual stream and why depth needs it; layer normalisation, before or after; the feed-forward network as a memory; stacking blocks; counting parameters and memory of real models. Then the whole model in about forty lines. Project - write a GPT with your own hands, and check it number by number against the library.
---

Attention moves information between positions. That alone isn't a language model. This module adds the other parts, and explains what each is for. The result is the architecture on which GPT, Llama, Gemini, Mistral and nearly all the others are built, with small variations.

## 5.1 The residual stream

A deep network is hard to train: the signal is multiplied by one matrix after the other, and either dies out or explodes. The remedy is simple. Let each layer not *replace* its input, but *add* something to it:

$$\mathbf x\leftarrow\mathbf x+f(\mathbf x).$$

With this **residual connection** (He and others, 2015) the gradient has a direct way from the end to the beginning, since the derivative contains a 1.

One can see the model in a new way: a stream of vectors runs from bottom to top, one for each token. Each layer reads from it, calculates something, and writes its result back. Early layers write "this is a plural noun", later ones read it. This **residual stream** is the model's working memory.

## 5.2 Normalisation

Adding and adding makes the vectors longer. **Layer normalisation** brings each vector back to the mean 0 and the variance 1, and then multiplies each component by a learned number $\gamma$ and adds $\beta$:

$$\mathrm{LN}(\mathbf x) = \gamma\odot\frac{\mathbf x-\bar x}{\sqrt{\mathrm{var}(\mathbf x)+\epsilon}}+\beta .$$

It works on each token alone, so it doesn't depend on the batch or on the length.

Where should it stand? In the first transformer *after* the addition ("post-norm"), which needs a careful warm-up. Today it stands *before* each part ("pre-norm"): $\mathbf x+f(\mathrm{LN}(\mathbf x))$. Then the stream itself is never touched, and even a hundred layers can be trained.

:::exercise Layer normalisation
Write `layernorm(x, gamma, beta)` for an array of the shape (batch, time, dim), with ε = 10⁻⁵ inside the root.

```python starter
import numpy as np

def layernorm(x, gamma, beta):
    mu = x.mean()
    var = x.var()
    return gamma * (x - mu) / np.sqrt(var + 1e-5) + beta
```

```python solution
import numpy as np

def layernorm(x, gamma, beta):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return gamma * (x - mu) / np.sqrt(var + 1e-5) + beta
```

```python tests
import numpy as np
rng = np.random.default_rng(0)
x = rng.normal(3, 5, (2, 4, 16))
y = layernorm(x, np.ones(16), np.zeros(16))
check_close(y.mean(-1), np.zeros((2, 4)), "each vector has the mean 0", tol=1e-7)
check_close(y.std(-1), np.ones((2, 4)), "and the spread 1", tol=1e-3)
x2 = x.copy(); x2[1] *= 100; x2[0, 3] += 7
check_close(layernorm(x2, np.ones(16), np.zeros(16))[0, :3], y[0, :3], "other tokens and other texts have no influence", tol=1e-9)
check_close(layernorm(x, 2 * np.ones(16), np.ones(16)), 2 * y + 1, "gain and shift")
```

**Line by line.** `axis=-1`: only over the components of one vector. If one averaged over the batch or the time, as the starter does, a token could see something of the other texts, or of the future. The mask would be useless.
:::

## 5.3 The feed-forward network

After attention, each token is processed alone by a network with one hidden layer, which is usually four times as wide:

$$\mathrm{FFN}(\mathbf x) = \phi(\mathbf xW_1)W_2 .$$

The function $\phi$ is ReLU, or its smooth relative GELU. Attention mixes *between* tokens, the feed-forward network calculates *within* one.

Two thirds of all the parameters are here. One can read it as a memory: each row of $W_1$ is a pattern ("the text is about the Eiffel Tower"), and if it fits, the corresponding row of $W_2$ is added to the stream ("then Paris is relevant"). Experiments in which single facts were changed by editing these matrices support the picture.

## 5.4 The whole thing

$$\begin{aligned}
\mathbf x_0 &= E[w]+P[t]&&\text{token and position}\\
\mathbf x' &= \mathbf x_\ell+\mathrm{Attention}(\mathrm{LN}(\mathbf x_\ell))&&\text{look around}\\
\mathbf x_{\ell+1} &= \mathbf x'+\mathrm{FFN}(\mathrm{LN}(\mathbf x'))&&\text{think}\\
\mathbf z &= \mathrm{LN}(\mathbf x_N)E^T&&\text{scores for the next token}
\end{aligned}$$

The two lines in the middle are a **block**. A model consists of 12 to more than 100 of them.

**Counting parameters.** With dimension $d$, $N$ layers and vocabulary $V$: attention has $4d^2$, the feed-forward network $8d^2$. So

$$\boxed{\;\text{parameters}\approx12Nd^2+Vd\;}$$

```python
for name, N, d, V, ctx in (("GPT-2 small", 12, 768, 50257, 1024), ("GPT-2 XL", 48, 1600, 50257, 1024), ("GPT-3", 96, 12288, 50257, 2048)):
    n = 12 * N * d ** 2 + V * d + ctx * d
    print(f"{name:12s} {n / 1e9:8.3f} billion parameters, {4 * n / 1e9:8.1f} GB in 32 bits, {2 * n / 1e9:7.1f} GB in 16 bits")
```

:::exercise How big is it?
Write `count(N, d, V, context)`: the exact number of parameters of a GPT-2 with biases. For each block: Q, K, V and output with $d^2+d$ each; the feed-forward layers $d\cdot4d+4d$ and $4d\cdot d+d$; two layer norms with $2d$ each. In addition token embedding (tied with the output), position embedding, and a final layer norm.

```python starter
def count(N, d, V, context):
    block = 4 * d * d + 8 * d * d
    return N * block + V * d
```

```python solution
def count(N, d, V, context):
    attention = 4 * (d * d + d)
    ffn = (d * 4 * d + 4 * d) + (4 * d * d + d)
    norms = 2 * 2 * d
    return N * (attention + ffn + norms) + V * d + context * d + 2 * d
```

```python tests
check(count(12, 768, 50257, 1024) == 124439808, "GPT-2 small has 124 439 808 parameters")
check(count(48, 1600, 50257, 1024) == 1557611200, "GPT-2 XL has 1 557 611 200")
check(abs(count(96, 12288, 50257, 2048) / 175e9 - 1) < 0.01, "GPT-3: 175 billion")
```

**Line by line.** The rule of thumb $12Nd^2$ gives 98 % of the result for a large model. For the small one, the token embedding is nearly a third.
:::

:::quiz multi
Which statements about a transformer block are correct?
- [x] Without attention, no information would pass from one token to another
- [x] The feed-forward network treats each position in the same way and separately
- [ ] The residual connection halves the number of parameters
- [x] With pre-norm, the gradient reaches the first layers without passing through a normalisation in the stream
> Residual connections have no parameters at all.
:::

## 5.5 Encoders, decoders and what won

- **Decoder** (GPT): causal mask; predicts the next token. Can write.
- **Encoder** (BERT, 2018): looks in both directions; learns by filling in hidden words. Good for classifying and searching (Module 20), can't write.
- **Encoder–decoder** (T5, the first transformer): reads with one, writes with the other.

For large general models the decoder has won. It needs only text, uses every token for training, and turns every task into "continue this".

## Challenge questions

1. **Why four times wider?** What would happen with a hidden layer of the same width $d$?

:::answer Answer
Then the network would have a quarter of the "memory places" and fewer parameters; it would be worse, but also cheaper. If one spends the saved parameters on more layers, the result is only slightly worse. The factor 4 is a habit with a flat optimum. With gated networks (Module 8) one uses 8/3, so that the number of parameters remains the same.
:::

2. **Permute the layers.** What happens if one removes one middle layer of a trained large model, or exchanges two neighbours?

:::answer Answer
Astonishingly little: the output gets slightly worse. Since each layer only adds a correction to the stream, the others can still read what they need. Removing the first or one of the last layers does much more damage. This robustness is a consequence of the residual connections, and is used for pruning, and for skipping layers to save time.
:::

## Plan your project: your own GPT

Write a function that takes the parameters of the library's model and calculates the logits with plain NumPy, in your own words. Compare the results.

**What to build.** (1) `norm`, `gelu`, `attention`, `ffn`. (2) The loop over the blocks. (3) The comparison with `GPT` from `tinyllm` for random tokens.

**Milestones.** The difference is smaller than 10⁻⁵ everywhere.

:::answer Full solution with line-by-line explanation
```python
import numpy as np
from tinyllm import GPT, softmax

def norm(x, gain, bias):
    return gain * (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5) + bias

def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))

def my_gpt(ids, p, layers, heads):
    B, L = ids.shape
    x = p["wte"][ids] + p["wpe"][:L]
    d = x.shape[-1]
    future = np.triu(np.ones((L, L), bool), 1)
    for i in range(layers):
        h = norm(x, p[f"{i}.n1"], p[f"{i}.n1b"])
        q, k, v = ((h @ p[f"{i}.{c}"]).reshape(B, L, heads, d // heads).transpose(0, 2, 1, 3) for c in "qkv")
        s = q @ k.transpose(0, 1, 3, 2) / np.sqrt(d // heads)
        a = softmax(np.where(future, -1e9, s))
        x = x + (a @ v).transpose(0, 2, 1, 3).reshape(B, L, d) @ p[f"{i}.o"]
        h = norm(x, p[f"{i}.n2"], p[f"{i}.n2b"])
        x = x + gelu(h @ p[f"{i}.up"]) @ p[f"{i}.down"]
    return norm(x, p["nf"], p["nfb"]) @ p["wte"].T

model = GPT(vocab=100, dim=48, heads=4, layers=3, block=32, pos="learned")
rng = np.random.default_rng(0)
for t in model.params():
    t.data = t.data + 0.1 * rng.standard_normal(t.shape).astype(np.float32)      # make it interesting
ids = rng.integers(0, 100, (2, 20))
mine = my_gpt(ids, {k: t.data for k, t in model.p.items()}, 3, 4)
lib = model(ids).data
print("shape", mine.shape, " largest difference", f"{np.abs(mine - lib).max():.1e}", " typical size", f"{np.abs(lib).mean():.2f}")
print("parameters", model.n_params())
```

**The reshaping** is where most mistakes happen. (batch, time, dim) becomes (batch, time, heads, dim/heads), and then the heads move to the second place. At the end the way back, in reverse order.

**`future`** masks before the softmax.

**`x = x + …`** twice per block: that's the residual stream. Nothing else ever changes `x`.

**The last line** of the function uses the embedding matrix a second time (tied weights).

You've now written the architecture of GPT-2 in 20 lines. The difference between this and a system that serves millions is size, data, training and speed: the rest of the course.
:::
