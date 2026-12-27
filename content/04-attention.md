---
title: "Attention"
part: Part I · Foundations
focus: ★★★ Essential
time: 8 h
summary: The idea that made large language models possible. Each token asks a question, all earlier ones offer an answer, and the best-matching answers are mixed. Queries, keys and values; why one divides by the root of the dimension; the causal mask; several heads; gradients; cost. Project - attention that learns to copy, and a look at what it looks at.
---

"Mia has the ball. Tom has the book. Mia gives the ball to Ana. Now Ana has the …" To finish this, one has to look back at the right place. A fixed window of four words isn't enough, and averaging all the words would mix everything up. **Attention** lets each position decide for itself where to look.

## 4.1 Question, label, content

Every token with the vector $\mathbf x_t$ produces three vectors, by three learned matrices:

- a **query** $\mathbf q_t = \mathbf x_tW_Q$: what am I looking for?
- a **key** $\mathbf k_t = \mathbf x_tW_K$: what do I offer?
- a **value** $\mathbf v_t = \mathbf x_tW_V$: what do I say if I'm asked?

Token $t$ compares its query with the keys of all tokens $s$, turns the scores into weights, and takes the weighted average of the values:

$$a_{ts} = \mathrm{softmax}_s\!\left(\frac{\mathbf q_t\cdot\mathbf k_s}{\sqrt{d_k}}\right),\qquad\mathbf y_t = \sum_sa_{ts}\mathbf v_s .$$

It's like a library in which every book matches the question *more or less*, and one gets a mixture. Because everything is smooth, it can be learned by gradients.

:::widget attention
:::

As matrices, for all tokens at once:

$$Y = \mathrm{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V .$$

**Why divide by $\sqrt{d_k}$?** If the components of $\mathbf q$ and $\mathbf k$ are independent with the variance 1, their scalar product is a sum of $d_k$ terms and has the variance $d_k$. For $d_k = 64$ the scores would be of the size 8, and the softmax would give nearly all the weight to one token from the beginning. There its gradient is almost zero, and nothing could be learned.

```python
import numpy as np
from tinyllm import softmax

rng = np.random.default_rng(0)
for d in (4, 64, 1024):
    q, k = rng.normal(size=(2000, d)), rng.normal(size=(2000, 10, d))
    s = np.einsum("nd,nkd->nk", q, k)
    print(f"d = {d:5d}  spread of the scores {s.std():6.2f}   largest weight: "
          f"unscaled {softmax(s).max(1).mean():.2f}, scaled {softmax(s / np.sqrt(d)).max(1).mean():.2f}")
```

## 4.2 No looking into the future

A language model predicts token $t+1$ from the tokens up to $t$. In training, the whole text is there. So we must forbid position $t$ to look at $s>t$: set these scores to $-\infty$ before the softmax. This is the **causal mask**.

It also makes training efficient: *all* positions of a text are trained at the same time, each with its own past. A text with 1000 tokens gives 1000 examples in one pass.

:::exercise Causal attention
Write `attention(Q, K, V)` for arrays of the shape (T, d), with scaling and causal mask. Return the output and the weights.

```python starter
import numpy as np

def attention(Q, K, V):
    s = Q @ K.T / np.sqrt(Q.shape[1])
    e = np.exp(s - s.max(1, keepdims=True))
    a = e / e.sum(1, keepdims=True)
    a = np.tril(a)
    return a @ V, a
```

```python solution
import numpy as np

def attention(Q, K, V):
    s = Q @ K.T / np.sqrt(Q.shape[1])
    s = np.where(np.tril(np.ones_like(s)) > 0, s, -np.inf)
    e = np.exp(s - s.max(1, keepdims=True))
    a = e / e.sum(1, keepdims=True)
    return a @ V, a
```

```python tests
import numpy as np
rng = np.random.default_rng(1)
Q, K, V = rng.normal(size=(3, 6, 4))
Y, a = attention(Q, K, V)
check_close(a.sum(1), np.ones(6), "the weights of each position add up to 1")
check_close(np.triu(a, 1), np.zeros((6, 6)), "no weight on the future")
check_close(Y[0], V[0], "the first token can only see itself")
V2 = V.copy(); V2[5] += 100; K2 = K.copy(); K2[5] += 3
check_close(attention(Q, K2, V2)[0][:5], Y[:5], "changing the last token doesn't change the earlier outputs")
```

**Line by line.** The mask must come *before* the softmax. The starter sets the forbidden weights to zero afterwards: then the remaining ones no longer add up to 1, and worse, the future has already influenced them through the sum in the denominator. That's a leak that makes the training loss look wonderful and the model useless.
:::

:::quiz single
A model reaches a surprisingly small training loss within minutes, but writes nonsense. Which mistake is likely?
- [ ] The learning rate is too small
- [x] The mask is missing or wrong, so that each position can see the token it should predict
- [ ] There are too few heads
- [ ] The vocabulary is too large
> In training the answer stands one place to the right. When writing, it isn't there yet.
:::

## 4.3 Several heads

One token may have several questions: who is the subject? What was the last number? Does a bracket have to be closed? **Multi-head attention** splits the dimension $d$ into $h$ parts of the size $d/h$. Each part has its own queries, keys and values and looks where it wants. At the end the results are put side by side and mixed by a matrix $W_O$.

The number of parameters is $4d^2$, whatever the number of heads. The work is the same too. Heads are free variety.

What do they learn? In trained models one finds heads that look at the previous token, heads that connect a pronoun with its noun, and **induction heads**: they search for an earlier occurrence of the current token and predict what came after it (Module 23).

## 4.4 What it costs

For $T$ tokens, $QK^T$ has $T^2$ entries: twice the length, four times the work and memory. For 1000 tokens that's nothing, for 100 000 it's ten billion numbers per head and layer. Three answers:

- **Better code**: FlashAttention never stores the matrix, but works through it in blocks that fit into the fast memory of the graphics card. The memory grows only with $T$.
- **Look at less**: sliding windows, sparse patterns (Module 8).
- **Something else**: state space models and linear attention (Module 9).

:::exercise Count the work
Write `attention_flops(T, d, h)`: multiplications and additions for one layer of multi-head attention, counting 2 per matrix element and inner index: the projections Q, K, V (three matrices T×d times d×d), the scores (for each head T×d/h times d/h×T), the mixture of the values (T×T times T×d/h for each head), and the output projection. And `crossover(d)`: the length T at which the quadratic part is as expensive as the projections.

```python starter
def attention_flops(T, d, h):
    projections = 4 * 2 * T * d * d
    scores = h * 2 * T * T * d
    mix = h * 2 * T * T * d
    return projections + scores + mix

def crossover(d):
    return d
```

```python solution
def attention_flops(T, d, h):
    projections = 4 * 2 * T * d * d
    scores = h * 2 * T * T * (d // h)
    mix = h * 2 * T * T * (d // h)
    return projections + scores + mix

def crossover(d):
    return 2 * d
```

```python tests
check(attention_flops(10, 8, 1) == 8 * 10 * 64 + 4 * 100 * 8, "one head")
check(attention_flops(10, 8, 4) == attention_flops(10, 8, 1), "the number of heads doesn't matter")
d = 768
T = crossover(d)
check(4 * T * T * d == 8 * T * d * d, "both parts are equal at the crossover")
```

**Line by line.** Each head works with $d/h$ components, and there are $h$ of them: the factor cancels. Below $T = 2d$ the projections are more expensive. So for a model with $d = 4096$ the famous quadratic cost becomes important only beyond 8000 tokens.
:::

:::quiz multi
Which statements about attention are correct?
- [x] Without additional information it doesn't know the order of the earlier tokens
- [x] The weights are calculated anew for each text; they aren't parameters
- [ ] The number of parameters grows with the length of the text
- [x] During training, all positions are calculated in parallel
> A sum doesn't depend on the order of its terms. That's why position must be put in separately (Module 7).
:::

## Challenge questions

1. **What does softmax attention find hard?** Suppose a head should give the *exact number* of commas so far. Can one head do it?

:::answer Answer
It gives averages, not sums. With the value 1 for commas and 0 for everything else, and equal weights, the head outputs the *fraction* of commas. To get the number, the network needs the length as well, and has to multiply. That's possible, but clumsy, and it gets less exact with growing length. Counting and exact long arithmetic are among the known weaknesses of transformers. Writing down intermediate results helps (Module 15).
:::

2. **Self and cross.** In the first transformer (2017) for translation there were three kinds of attention. Which, and why do most language models need only one?

:::answer Answer
The encoder read the source sentence with attention in both directions; the decoder wrote the translation with causal self-attention; and in between there was *cross*-attention: queries from the translation, keys and values from the source. A language model puts everything into one sequence, "source, separator, translation", and causal self-attention does both. That's simpler, and one model serves all tasks. Cross-attention has survived where the second source is something else, such as an image or sound (Module 25).
:::

## Plan your project: learn to copy

The sequence is: some random tokens, a separator, and the same tokens again. Train a single layer of attention to predict the second half, and look at the weights.

**What to build.** (1) Data. (2) The model: the vector of the token and of its position, attention, output. (3) A loss that counts only the second half. (4) A picture of the weights in text form.

**Plan before you code.** Which position must the model look at to predict the next token? What must query and key contain?

**Milestones.** Accuracy above 99 %; a diagonal line in the weights.

:::answer Full solution with line-by-line explanation
```python
import numpy as np
from tinyllm import T, Adam, cross_entropy

rng = np.random.default_rng(0)
n, V, d = 8, 12, 32                                     # length of the word, tokens, dimension
L = 2 * n                                               # input: n tokens, separator, n - 1 copied tokens
def data(size):
    w = rng.integers(1, V, (size, n))
    s = np.concatenate([w, np.zeros((size, 1), int), w], 1)
    return s[:, :-1], s[:, 1:]

w = lambda *s: T((rng.standard_normal(s) * 0.1).astype(np.float32))
E, P, Wq, Wk, Wv, Wo = w(V, d), w(L, d), w(d, d), w(d, d), w(d, d), w(d, V)
mask = np.where(np.tril(np.ones((L, L))) > 0, 0, -1e9).astype(np.float32)

def model(x):
    h = E[x] + P[np.arange(L)]
    q, k, v = h @ Wq, h @ Wk, h @ Wv
    a = ((q @ k.transpose(0, 2, 1)) * (1 / np.sqrt(d)) + mask).softmax()
    return (a @ v) @ Wo, a.data

second = (np.arange(L) >= n).astype(float)              # only the copied part can be predicted
opt = Adam([E, P, Wq, Wk, Wv, Wo])
for step in range(601):
    x, y = data(64)
    z, _ = model(x)
    loss = cross_entropy(z, y, np.broadcast_to(second, y.shape))
    loss.backward()
    opt.step(0.01)
    if step % 150 == 0:
        print(f"step {step:3d}  loss {float(loss.data):.4f}")

x, y = data(500)
z, a = model(x)
print("accuracy in the second half:", (z.data.argmax(-1) == y)[:, n:].mean())
print("weights, averaged (rows: position that predicts, columns: where it looks)")
for t in range(n, L):
    print(f"{t:3d} |" + "".join(" .:-=+*#%@"[min(9, int(10 * v))] for v in a[:, t].mean(0)))
```

**`second`.** The first half is random; nobody can predict it. Counting it in the loss would only add noise.

**The trick that must be learned.** At position $n+j$ the model has to output token $j$. So the query of position $n+j$ must match the key of position $j$. Both depend on the position only. The value contains the token.

**Reading the weights.** A diagonal: the first predicting row (the separator) looks at column 0, the next one at column 1, and so on. Nobody has programmed this. The gradient has found that looking there makes the loss smaller.
:::
