---
title: "Fast Inference: Serving Many Users"
part: Part V · Using Language Models
focus: ★★★ Essential
time: 7 h
summary: Why writing a word is limited by memory and not by computing. The key-value cache, counted and built; reading and writing as two different problems; batching, continuous batching and paged memory; speculative decoding with the proof that it changes nothing; what an answer costs. Project - speculative decoding with a small and a large model.
---

Training happens once. After that a model writes billions of words per day, and each one costs. This module is about how to write quickly and cheaply, and about why it's done the way it is.

## 17.1 The cache

To write token $t+1$, attention needs the queries of the new token, and keys and values of *all* the earlier ones. These don't change any more (the mask forbids looking ahead). So one stores them: the **KV cache**.

Without a cache, writing $n$ tokens after a prompt means reading the whole text again for each token: work $\propto n^2$ (even $n^3$ in attention). With it, only one token passes through the network in each step.

:::widget memory
:::

:::exercise Attention with a cache
Write `step(x, cache, Wq, Wk, Wv)` for one head and *one* new token vector `x` (d,). `cache` is a dictionary with lists `"k"` and `"v"`. Append the new key and value, and return the output.

```python starter
import numpy as np

def step(x, cache, Wq, Wk, Wv):
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    K, V = np.array([k]), np.array([v])
    a = K @ q / np.sqrt(len(q))
    a = np.exp(a - a.max())
    return a / a.sum() @ V
```

```python solution
import numpy as np

def step(x, cache, Wq, Wk, Wv):
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    cache["k"].append(k)
    cache["v"].append(v)
    K, V = np.array(cache["k"]), np.array(cache["v"])
    a = K @ q / np.sqrt(len(q))
    a = np.exp(a - a.max())
    return a / a.sum() @ V
```

```python tests
import numpy as np
rng = np.random.default_rng(0)
X, (Wq, Wk, Wv) = rng.normal(size=(6, 8)), rng.normal(size=(3, 8, 4))
S = X @ Wq @ (X @ Wk).T / 2
S = np.where(np.tril(np.ones((6, 6))) > 0, S, -np.inf)
A = np.exp(S - S.max(1, keepdims=True)); A /= A.sum(1, keepdims=True)
cache = {"k": [], "v": []}
out = np.array([step(x, cache, Wq, Wk, Wv) for x in X])
check_close(out, A @ X @ Wv, "token by token the same as all at once", tol=1e-9)
check(len(cache["k"]) == 6, "one key per token in the cache")
```

**Line by line.** The mask has vanished from the code: the future simply isn't in the cache yet. That's also why models with a causal mask are so practical.
:::

## 17.2 Reading and writing

Two phases with a completely different nature:

- **Reading** (*prefill*): all the tokens of the prompt pass at the same time. Large matrix products. Limited by **computing speed**. Determines the time to the first word.
- **Writing** (*decode*): one token per step. To calculate it, *all the weights* must be loaded from memory once. Limited by **memory bandwidth**.

$$\boxed{\;\text{tokens per second (one user)}\lesssim\frac{\text{memory bandwidth}}{\text{size of the weights}}\;}$$

Example: 8 billion parameters in 16 bits = 16 GB. A laptop with 100 GB/s: at most 6 tokens per second. In 4 bits: 25. A server card with 3000 GB/s: 190.

And the computing units? They need 16 GFLOP per token, and could do 60 000 per second. They're idle 99 % of the time. **That's why one serves many users at the same time**: the weights are loaded once and used for all of them.

:::quiz single
A model runs on a laptop at 6 tokens per second. What makes it faster?
- [ ] A processor with twice the computing power and the same memory
- [x] Quantisation to 4 bits
- [ ] A longer prompt
- [ ] A higher temperature
> A quarter of the bytes per token means up to four times the speed.
:::

## 17.3 Many users

- **Static batching**: collect 32 requests and process them together. But the answers have different lengths, and all wait for the longest one.
- **Continuous batching** (Orca, 2022): decide anew after *each token*. Whoever has finished leaves, whoever is waiting moves up. Several times more throughput.
- **Paged memory** (vLLM, 2023): the cache is divided into small blocks, as in the virtual memory of an operating system. Without this one would have to reserve the maximum length for every request, and most of it would stay empty.
- **Shared beginnings** (*prefix caching*): if a thousand requests start with the same long instruction, its cache is calculated once. So: put the fixed part at the front of the prompt, the variable part at the end. Providers give large discounts for this.

:::exercise Simulate the queue
All requests are there at time 0. `lengths` are the numbers of tokens to be written; there are `slots` places. Each step writes one token for every occupied place. Write `static(lengths, slots)` (groups of `slots`, the next group begins when all have finished) and `continuous(lengths, slots)` (a free place is filled immediately, in order). Return the number of steps until everything is done.

```python starter
def static(lengths, slots):
    return sum(lengths) // slots

def continuous(lengths, slots):
    return sum(lengths) // slots
```

```python solution
import heapq

def static(lengths, slots):
    return sum(max(lengths[i:i + slots]) for i in range(0, len(lengths), slots))

def continuous(lengths, slots):
    free = [0] * slots                         # when does each place become free?
    for n in lengths:
        t = heapq.heappop(free)
        heapq.heappush(free, t + n)
    return max(free)
```

```python tests
check(static([10, 1, 1, 1, 10, 1], 2) == 21, "groups: 10 + 1 + 10")
check(continuous([10, 1, 1, 1, 10, 1], 2) == 13, "places are filled at once")
import random
random.seed(0)
L = [int(random.expovariate(1 / 200)) + 1 for _ in range(400)]
s, c = static(L, 16), continuous(L, 16)
check(s / c > 2.0, "answers of very different length: more than twice as fast")
check(c >= sum(L) / 16, "nobody can be faster than fully occupied places")
```

**Line by line.** The heap contains the times at which places become free. The next request always takes the earliest one. In reality new requests keep arriving, and their prompts must be read as well, which briefly slows down everybody else.
:::

## 17.4 Speculative decoding

Can one user be served faster, without changing the model? The key observation: *checking* $k$ tokens costs about as much as writing one, since they pass through the network together, as in reading.

So a small, fast model $q$ **drafts** $k$ tokens. The large model $p$ checks them all in one pass. Token $x$ is accepted with the probability

$$\min\!\left(1,\frac{p(x)}{q(x)}\right).$$

At the first rejection one draws a replacement from the *rest* $\propto\max(0,\,p-q)$ and throws away the other drafts.

**Claim: the result is distributed exactly according to $p$.** The proof is short. Token $x$ comes out if it's drafted and accepted: $q(x)\min(1,\frac{p(x)}{q(x)}) = \min(q,p)$. Or something is rejected, with the total probability $R = 1-\sum_y\min(q,p) = \sum_y\max(0,p-q)$, and $x$ is drawn from the rest: $R\cdot\frac{\max(0,p-q)}{R}$. Together:

$$\min(p,q)+\max(0,p-q) = p(x).\qquad\checkmark$$

So no quality is lost, whatever the draft model is. A bad one only brings no gain. In practice: 2 to 3 times faster.

:::exercise Accept or replace
Write `speculate(p, q, x, u, rng)`: `x` is the token drafted from `q`, `u` a random number in [0,1). Return (token, accepted).

```python starter
import numpy as np

def speculate(p, q, x, u, rng):
    if p[x] >= q[x]:
        return x, True
    return int(rng.choice(len(p), p=p)), False
```

```python solution
import numpy as np

def speculate(p, q, x, u, rng):
    if u < min(1.0, p[x] / q[x]):
        return x, True
    rest = np.maximum(p - q, 0)
    return int(rng.choice(len(p), p=rest / rest.sum())), False
```

```python tests
import numpy as np
p, q = np.array([0.5, 0.3, 0.2]), np.array([0.2, 0.2, 0.6])
rng = np.random.default_rng(0)
n, count, acc = 40000, np.zeros(3), 0
for _ in range(n):
    x = int(rng.choice(3, p=q))
    t, a = speculate(p, q, x, rng.random(), rng)
    count[t] += 1; acc += a
check_close(count / n, p, "the result has the distribution of the large model", tol=0.012)
check_close(acc / n, np.minimum(p, q).sum(), "accepted: the overlap of both", tol=0.012)
```

**Line by line.** If the draft model proposes token 2 too often (0.6 instead of 0.2), only a third of these proposals are accepted. The replacement comes only from tokens that were proposed too *seldom*. Drawing from `p` itself, as in the starter, would give token 2 a second chance and distort the result.
:::

:::quiz multi
Which statements are correct?
- [x] Prefill is limited by computing, decoding mostly by memory bandwidth
- [x] Speculative decoding doesn't change the distribution of the output
- [ ] A larger batch makes each single user's answer faster
- [x] The cache of 100 users with long texts can need more memory than the weights
> A larger batch raises the *throughput*. The single user gets his words at the same speed or a little more slowly.
:::

## Challenge questions

1. **What does an answer cost?** A server with 8 cards costs 20 € per hour and writes 10 000 tokens per second for all users together. What do a million tokens cost? Why is the price for *input* tokens usually lower?

:::answer Answer
36 million tokens per hour for 20 €: about 0.56 € per million. If the server is only 30 % busy (at night), nearly 2 €. Input tokens are processed all together in the prefill, at the full computing speed, ten to a hundred times more per second than when writing. If they're already in the cache of an earlier request, hardly any work is needed at all.
:::

2. **How many drafts?** Each draft is accepted with the probability $a$, independently. How many tokens come out per pass of the large model with $k$ drafts? What's sensible at $a = 0.8$?

:::answer Answer
The expected number is $1+a+a^2+\dots+a^k = \frac{1-a^{k+1}}{1-a}$, since one token (the replacement, or an additional one after complete success) always comes. For $a = 0.8$: $k = 4$ gives 3.4, $k = 8$ gives 4.3, $k = \infty$ gives 5. Since drafting costs time too, about 4 to 6 is best. In text with much fixed wording (code) $a$ is higher, in poems lower. Good programs adapt $k$.
:::

## Plan your project: a small model helps a large one

Train a large and a small model on the stories. Implement speculative decoding, and compare with ordinary sampling: number of passes of the large model, and whether the distributions agree.

**What to build.** (1) Two models. (2) The drafting loop. (3) Checking in one pass. (4) The statistics.

**Milestones.** Clearly fewer than one pass per token.

:::answer Full solution with line-by-line explanation
*This program trains real models. It takes roughly 2 minutes in the browser, longer on a phone, and about 15 seconds with Python on a computer (copy it next to `tinyllm.py`).*

```python
import numpy as np
from tinyllm import GPT, Words, stories, train

text = "<end> " + " <end> ".join(stories(6000, 0))
tok = Words(text)
ids = np.array(tok.encode(text))
large = GPT(tok.size, dim=48, heads=4, layers=2, block=48)
small = GPT(tok.size, dim=16, heads=2, layers=1, block=48, seed=1)
train(large, ids, steps=400)
train(small, ids, steps=400, lr=6e-3)
print("parameters:", large.n_params(), "and", small.n_params())

def probs(model, seq):
    z = model([seq]).data[0]
    p = np.exp(z - z.max(-1, keepdims=True)).astype(float)
    return p / p.sum(-1, keepdims=True)

rng = np.random.default_rng(0)
draw = lambda p: int(rng.choice(len(p), p=p))

def speculative(start, n, k):
    seq, passes = list(start), 0
    while len(seq) < len(start) + n:
        draft, Q = list(seq), []
        for _ in range(k):                                  # the small model writes k tokens
            Q.append(probs(small, draft)[-1])
            draft.append(draw(Q[-1]))
        P = probs(large, draft)[len(seq) - 1:]              # the large one checks them all in one pass
        passes += 1
        for i in range(k):
            x = draft[len(seq)] if len(seq) < len(draft) else None
            if rng.random() < P[i][x] / Q[i][x]:
                seq.append(x)
            else:
                rest = np.maximum(P[i] - Q[i], 0)
                seq.append(draw(rest / rest.sum()))
                break
        else:
            seq.append(draw(P[k]))                          # all accepted: one more token for free
    return seq[:len(start) + n], passes

start = tok.encode("<end>")
for k in (1, 2, 4, 6):
    total = sum(speculative(start, 30, k)[1] for _ in range(20))
    print(f"{k} drafts: {20 * 30 / total:.2f} tokens per pass of the large model")

first = tok.encode("<end> Lea has the key. Lea is in the")     # compare the distributions of the next word
exact = probs(large, first)[-1]
count = np.zeros(tok.size)
for _ in range(1500):
    count[speculative(first, 1, 2)[0][-1]] += 1
for t in np.argsort(-exact)[:4]:
    print(f"{tok.decode([t]):10s} large model {exact[t]:.3f}, small model {probs(small, first)[-1][t]:.3f}, speculative {count[t] / 1500:.3f}")
```

**`P`** contains the distributions of the large model for all the drafted places, plus one more behind the last draft.

**`for … else`**: the `else` branch runs only if the loop wasn't left by `break`, that is, if all the drafts were accepted.

**Reading the results.** Even though the small model has only a tenth of the parameters, the large one needs far fewer passes. The last lines show the proof at work: the frequencies follow the *large* model, up to statistical scatter. In this toy Python version nothing gets faster, since both models are tiny. On a graphics card with a large model it does.
:::
