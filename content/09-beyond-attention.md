---
title: "Beyond Attention: State Spaces and Linear Models"
part: Part II · Modern Architecture
focus: ★★ Important
time: 6 h
summary: Can one do without the quadratic cost? Recurrent networks and what they lacked; linear attention, which turns out to be a recurrent network in disguise; state space models from S4 to Mamba, and how a recurrence is calculated in parallel by a scan; why a fixed memory can't copy; and hybrids. Project - attention against a recurrence, on copying and on remembering.
---

Attention keeps everything and looks at everything. That's its strength and its price: the memory grows with the text, and the work with its square. A human reader doesn't do that. He keeps a summary in his head and updates it with each word. Networks that work like this are older than the transformer, and they've come back.

## 9.1 Recurrence

A **recurrent network** has a state $\mathbf s_t$ of fixed size:

$$\mathbf s_t = f(\mathbf s_{t-1},\mathbf x_t),\qquad\mathbf y_t = g(\mathbf s_t).$$

Writing one more token always costs the same, after 10 or after 10 million. But classical recurrent networks (LSTM, 1997) lost against transformers for two reasons:

1. **Training is slow.** Step $t$ has to wait for step $t-1$. A graphics card with thousands of cores is bored.
2. **They forget.** Everything must pass through the bottleneck of the state.

The newer models solve the first problem completely, and ease the second.

## 9.2 Linear attention

Leave the softmax out of attention and replace it with a product of features $\phi$:

$$\mathbf y_t = \frac{\sum_{s\leq t}\big(\phi(\mathbf q_t)\cdot\phi(\mathbf k_s)\big)\mathbf v_s}{\sum_{s\leq t}\phi(\mathbf q_t)\cdot\phi(\mathbf k_s)} = \frac{\phi(\mathbf q_t)\,S_t}{\phi(\mathbf q_t)\cdot\mathbf z_t},\qquad S_t = \sum_{s\leq t}\phi(\mathbf k_s)^T\mathbf v_s,\quad\mathbf z_t = \sum_{s\leq t}\phi(\mathbf k_s) .$$

The brackets have been moved, that's all. But now the past is summarised in $S_t$, a matrix of fixed size, and

$$S_t = S_{t-1}+\phi(\mathbf k_t)^T\mathbf v_t .$$

**Attention without softmax is a recurrent network** (Katharopoulos and others, 2020). In training one uses the parallel form, in writing the recurrent one.

:::exercise Two forms, one result
Write linear attention in the recurrent form, with φ(x) = ELU(x) + 1, that is x + 1 for x > 0 and eˣ otherwise. The parallel form is given in the tests.

```python starter
import numpy as np

def phi(x):
    return np.where(x > 0, x + 1, np.exp(x))

def linear_attention(Q, K, V):
    out = []
    for q, k, v in zip(phi(Q), phi(K), V):
        S = np.outer(k, v)
        z = k
        out.append(q @ S / (q @ z))
    return np.array(out)
```

```python solution
import numpy as np

def phi(x):
    return np.where(x > 0, x + 1, np.exp(x))

def linear_attention(Q, K, V):
    S = np.zeros((K.shape[1], V.shape[1]))
    z = np.zeros(K.shape[1])
    out = []
    for q, k, v in zip(phi(Q), phi(K), V):
        S += np.outer(k, v)
        z += k
        out.append(q @ S / (q @ z))
    return np.array(out)
```

```python tests
import numpy as np
rng = np.random.default_rng(0)
Q, K, V = rng.normal(size=(3, 7, 4))
w = np.tril(phi(Q) @ phi(K).T)
parallel = w @ V / w.sum(1, keepdims=True)
check_close(linear_attention(Q, K, V), parallel, "the recurrent form gives the same as the parallel one", tol=1e-9)
check_close(linear_attention(Q, K, V)[0], V[0], "the first token sees only itself", tol=1e-12)
```

**Line by line.** `S` and `z` live outside the loop and collect the past. The starter forgets them in every step. The size of `S` is 4 × 4, whether the text has 7 or 7 million tokens. Compare: the KV cache would grow with each token.
:::

## 9.3 State space models

Another way to the same place comes from control engineering. A linear system with the state $\mathbf s$ obeys $\dot{\mathbf s} = A\mathbf s+B x$, $y = C\mathbf s$. In discrete steps, with a diagonal $A$:

$$\mathbf s_t = \mathbf a\odot\mathbf s_{t-1}+\mathbf b\,x_t,\qquad y_t = \mathbf c\cdot\mathbf s_t .$$

Each component of the state is an average that forgets with its own speed: $a = 0.5$ after a few tokens, $a = 0.999$ after thousands.

**The parallel calculation.** A linear recurrence is *associative*: two steps can be combined into one, $(a_2,b_2)\circ(a_1,b_1) = (a_2a_1,\,a_2b_1+b_2)$. So one can combine pairs, then pairs of pairs, and so on: a **scan**, with $\log_2T$ rounds instead of $T$. (It's the prefix sum of the course on parallel computing.)

**Mamba** (Gu and Dao, 2023) added the decisive step: let $\mathbf a$ and $\mathbf b$ depend on the current input. The model then decides for each token what's kept and what's forgotten: a *selective* state space. "Um" leaves no trace; a name is kept for long.

:::exercise Scan it
Each step is a pair (a, b) and means s → a·s + b. Write `combine(first, second)`: the pair for doing `first` and then `second`. And `scan(pairs)`: all the states, beginning with s = 0, by divide and conquer.

```python starter
def combine(first, second):
    (a1, b1), (a2, b2) = first, second
    return a1 * a2, b1 + b2

def scan(pairs):
    if len(pairs) == 1:
        return [pairs[0]]
    m = len(pairs) // 2
    left, right = scan(pairs[:m]), scan(pairs[m:])
    return left + right
```

```python solution
def combine(first, second):
    (a1, b1), (a2, b2) = first, second
    return a1 * a2, a2 * b1 + b2

def scan(pairs):
    if len(pairs) == 1:
        return [pairs[0]]
    m = len(pairs) // 2
    left, right = scan(pairs[:m]), scan(pairs[m:])
    return left + [combine(left[-1], r) for r in right]
```

```python tests
import numpy as np
check_close(combine((0.5, 1.0), (0.25, 2.0)), (0.125, 2.25), "first halve and add 1, then quarter and add 2")
rng = np.random.default_rng(0)
P = [(float(a), float(b)) for a, b in rng.uniform(0, 1, (13, 2))]
s, states = 0.0, []
for a, b in P:
    s = a * s + b
    states.append(s)
check_close([b for a, b in scan(P)], states, "the same states as step by step", tol=1e-12)
check_close(scan(P)[-1][0], np.prod([a for a, b in P]), "and how much of the beginning is left", tol=1e-12)
```

**Line by line.** $a_2(a_1s+b_1)+b_2 = a_2a_1\,s+(a_2b_1+b_2)$. Both halves can be calculated at the same time; then the last result of the left half is applied to all of the right half, again at the same time. That's what makes training on a graphics card fast.
:::

:::quiz single
What's the main advantage of a state space model over attention when it *writes* a very long text?
- [ ] It has fewer parameters
- [x] Time and memory per new token don't depend on what was written before
- [ ] It knows the exact words of the beginning
- [ ] It doesn't need any training
> And the third option is exactly its weakness.
:::

## 9.4 What a fixed memory can't do

A state of 1000 numbers can't contain a book word by word. Tasks that need exact recall (copy this list, find the telephone number, repeat this function) are hard for these models. Tasks in which a summary is enough (what is it about, which style, is a bracket open?) are easy.

Therefore the most successful designs are **hybrids**: most layers are state spaces or linear attention, every fourth to eighth is full attention. This keeps the exact recall, and saves most of the cost. Several large published models are built like this.

:::quiz multi
Which tasks are difficult for a purely recurrent model with a small state?
- [x] Repeating a list of 500 random numbers
- [ ] Recognising the language of a text
- [x] Quoting a sentence from the first page exactly
- [ ] Keeping track of whether a quotation is still open
> Exact copies need memory that grows with the text. The two others need one or two numbers.
:::

## Challenge questions

1. **What can transformers not do?** Attention with a fixed number of layers also has limits. Give an example that's easy for a recurrence and hard for attention.

:::answer Answer
Following a long chain of steps, each of which needs the result of the one before: "The ball is under cup 1. Swap 1 and 3. Swap 3 and 2 …" A recurrence simply updates its state. A transformer with $N$ layers can do only a limited number of dependent steps in one pass (with clever halving, about $2^N$, but that's hard to learn). It helps when the model writes down the intermediate state after each swap: then the text itself becomes the state (Module 15).
:::

2. **Diffusion for text.** Some models don't write from left to right but fill in all the words in several rounds, from rough to fine. What could be gained, and what's difficult?

:::answer Answer
Gained: many tokens per step, so more speed; and the model can correct earlier words in the light of later ones. Difficult: text is discrete, so "a little noise" must be defined, mostly as masked words. The number of rounds needed for good quality eats up a part of the gain. And a length has to be chosen in advance. By 2026 there are fast models of this kind for program code and drafts, but the best general models still write from left to right.
:::

## Plan your project: copying against remembering

Compare one layer of attention with a gated linear recurrence on two tasks: (a) *copy* a list of 8 tokens after a separator (as in Module 4), (b) *remember* the first token of a sequence of 16 until the end.

**What to build.** (1) The recurrence $s_t = a_t\odot s_{t-1}+(1-a_t)\odot v_t$ with $a_t = \sigma(\cdot)$ depending on the input. (2) Attention with positions. (3) Both tasks, both models.

**Milestones.** Both solve (b). The recurrence is clearly worse at (a).

:::answer Full solution with line-by-line explanation
*This program trains real models. It takes roughly 1 minute in the browser, longer on a phone, and about 7 seconds with Python on a computer (copy it next to `tinyllm.py`).*

```python
import numpy as np
from tinyllm import T, Adam, cross_entropy

rng = np.random.default_rng(0)
V, d, L = 12, 24, 16
w = lambda *s: T((rng.standard_normal(s) * 0.2).astype(np.float32))

def copy_task(size):
    a = rng.integers(1, V, (size, 8))
    s = np.concatenate([a, np.zeros((size, 1), int), a], 1)
    m = np.zeros((size, L)); m[:, 8:] = 1
    return s[:, :-1], s[:, 1:], m

def remember_task(size):
    x = rng.integers(1, V, (size, L)); x[:, -1] = 0                 # at the 0 the model must say the first token
    y = np.zeros((size, L), int); y[:, -1] = x[:, 0]
    m = np.zeros((size, L)); m[:, -1] = 1
    return x, y, m

def attention_model():
    E, P, q, k, v, o = w(V, d), w(L, d), w(d, d), w(d, d), w(d, d), w(d, V)
    mask = np.where(np.tril(np.ones((L, L))) > 0, 0, -1e9).astype(np.float32)
    def f(x):
        h = E[x] + P[np.arange(L)]
        a = (((h @ q) @ (h @ k).transpose(0, 2, 1)) * (1 / np.sqrt(d)) + mask).softmax()
        return (a @ (h @ v)) @ o
    return f, [E, P, q, k, v, o]

def recurrent_model():
    E, P, g, b, v, o, oh = w(V, d), w(L, d), w(d, d), T(np.linspace(-1, 4, d).astype(np.float32)), w(d, d), w(d, V), w(d, V)
    def f(x):
        h = E[x] + P[np.arange(L)]
        a, u = (h @ g + b).sigmoid(), h @ v
        s, out = u[:, 0] * 0.0, []
        for t in range(L):
            s = a[:, t] * s + (1 - a[:, t]) * u[:, t]
            out.append(s @ o + h[:, t] @ oh)
        return out
    return f, [E, P, g, b, v, o, oh]

def run(make, task, steps=500):
    f, params = make()
    opt = Adam(params, lr=0.01)
    for _ in range(steps):
        x, y, m = task(48)
        z = f(x)
        loss = (sum((cross_entropy(z[t], y[:, t], m[:, t]) * float(m[0, t]) for t in range(L)), T(0.0)) * (1 / m[0].sum())
                if isinstance(z, list) else cross_entropy(z, y, m))
        loss.backward()
        opt.step()
    x, y, m = task(500)
    z = f(x)
    z = np.stack([t.data for t in z], 1) if isinstance(z, list) else z.data
    return ((z.argmax(-1) == y) * m).sum() / m.sum()

for name, make in (("attention ", attention_model), ("recurrence", recurrent_model)):
    print(f"{name}  copy 8 tokens: {run(make, copy_task):4.0%}   remember 1 token: {run(make, remember_task):4.0%}")
```

**`b`** gives the components different forgetting times at the start, from quick to slow. Without this the long memory would have to be discovered first.

**The recurrence** is calculated step by step here, since that's easy to read. For speed one would use the scan of section 9.3.

**Reading the results.** Attention solves both. The recurrence keeps one token without difficulty: the gate learns to write at the first position and to close afterwards. Eight tokens in 24 mixed numbers are too many for a state in which everything is blended. A larger state would help, but it must grow with the list. That's the point.
:::
