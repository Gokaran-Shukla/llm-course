---
title: "What a Language Model Does"
part: Part I · Foundations
focus: ★★★ Start here
time: 5 h
summary: A language model predicts the next token, and nothing else. This module builds the simplest one by counting pairs of words, turns scores into probabilities, measures a model with cross-entropy and perplexity, and makes it write. Everything later in the course improves this one machine. Project - a small-n model of English-like stories, with smoothing and an honest test.
---

Cover the end of a sentence with your hand: "The cat sat on the …". You expect *mat*, or *sofa*, but not *Tuesday*. A language model does the same. It reads some text and gives every possible continuation a **probability**. That's all it does. Answering questions, writing programs and translating are uses of this one ability.

## 1.1 One word after the other

Write a text as a list of tokens $w_1,w_2,\dots,w_T$ (words, for the moment). The probability of the whole text can always be split into steps:

$$P(w_1,\dots,w_T) = \prod_{t=1}^TP(w_t\mid w_1,\dots,w_{t-1}).$$

This is the product rule of probability, no approximation. So a model that knows the probability of the *next* token knows the probability of every text. The difficulty is the condition on the right side: all that was written before.

The simplest way out is to look back one word only, $P(w_t\mid w_{t-1})$: a **bigram** model. To train it, count.

```python
from collections import Counter, defaultdict

text = "the cat sat on the mat . the dog sat on the sofa . the cat saw the dog ."
words = text.split()
after = defaultdict(Counter)
for a, b in zip(words, words[1:]):
    after[a][b] += 1

for w in ("the", "sat", "."):
    n = sum(after[w].values())
    print(w, {b: round(c / n, 2) for b, c in after[w].most_common()})
```

After "the", four words are possible. After "sat" the model is certain. The table *is* the model.

:::quiz single
Which statement describes what a large language model calculates when it answers a question?
- [ ] It looks the answer up in a data base of texts
- [x] A probability for every token that could come next, again and again
- [ ] The most probable complete answer, all at once
- [ ] A plan of the answer, which is then written down
> One token is chosen from these probabilities and appended, and the calculation starts again. Whatever looks like looking up or planning has to happen inside this one step.
:::

## 1.2 From scores to probabilities

A neural network doesn't produce probabilities but **logits**: any real numbers, one for each token. The **softmax** turns them into probabilities:

$$p_i = \frac{e^{z_i}}{\sum_je^{z_j}}.$$

All $p_i$ are positive, and their sum is 1. Only *differences* of logits matter: adding the same number to all of them changes nothing. If one logit is larger by $\ln2\approx0.69$, its token is twice as probable.

Before drawing, one may divide the logits by a **temperature** $T$. A small $T$ makes the differences larger and the text predictable; a large $T$ makes it wild.

:::widget sampling
:::

:::exercise A softmax that doesn't break
Write `softmax(z)` for a one-dimensional array. Large logits such as 1000 must work too. Use the freedom to add a constant.

```python starter
import numpy as np

def softmax(z):
    e = np.exp(z)
    return e / e.sum()
```

```python solution
import numpy as np

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()
```

```python tests
import numpy as np
check_close(softmax(np.array([0.0, np.log(2.0)])), [1 / 3, 2 / 3], "one token twice as probable")
check_close(softmax(np.array([1.0, 2.0, 3.0])).sum(), 1.0, "the sum is 1")
p = softmax(np.array([1000.0, 1001.0]))
check(np.isfinite(p).all(), "large logits don't overflow")
check_close(p, [0.26894142, 0.73105858], "and give the right result")
```

**Line by line.** `np.exp(1000)` is infinite, and infinity divided by infinity isn't a number. After subtracting the maximum the largest exponent is 0, so nothing can overflow. Very negative exponents become 0, which is harmless. Every serious library does the same.
:::

## 1.3 How good is a model?

Give the model a text that it hasn't seen, and ask how surprised it is. The **cross-entropy** is the average of the negative logarithm of the probability that it gave to the token which really came:

$$L = -\frac1T\sum_{t=1}^T\ln P(w_t\mid w_{<t}).$$

- A perfect prediction, $P = 1$, costs 0.
- $P = 0.5$ costs 0.69, $P = 0.01$ costs 4.6.
- $P = 0$ costs infinitely much: never give zero to something that can happen.

The **perplexity** $e^L$ is easier to imagine: the model is as uncertain as if it had to choose among $e^L$ equally likely tokens. A model that knows nothing about 50 000 tokens has the perplexity 50 000. A good large model has less than 10 on ordinary text.

With the logarithm to base 2 the same quantity is measured in **bits**: it's the length of the text after ideal compression. Predicting and compressing are the same problem. This was Shannon's insight in 1948.

:::exercise Perplexity
`probs` contains the probabilities that a model gave to the tokens that really came. Return the cross-entropy (natural logarithm) and the perplexity.

```python starter
import numpy as np

def evaluate(probs):
    loss = 1 - np.mean(probs)
    return loss, np.exp(loss)
```

```python solution
import numpy as np

def evaluate(probs):
    loss = -np.mean(np.log(probs))
    return loss, np.exp(loss)
```

```python tests
import numpy as np
l, p = evaluate(np.array([0.25, 0.25, 0.25]))
check_close(p, 4.0, "always 1/4: perplexity 4")
l, p = evaluate(np.array([1.0, 1.0]))
check_close([l, p], [0.0, 1.0], "a perfect prediction")
l, p = evaluate(np.array([0.5, 0.125]))
check_close(p, 4.0, "the geometric mean counts, not the arithmetic one")
```

**Line by line.** The perplexity is 1 divided by the *geometric* mean of the probabilities. The third test shows it: the mean of 1/2 and 1/8 is 1/4 in this sense. A single very small probability ruins the result. That's intended: a model shouldn't be sure of something wrong.
:::

:::quiz multi
A model has the cross-entropy 2.0 (natural logarithm) on a test text. Which statements are correct?
- [x] Its perplexity is about 7.4
- [x] It needs about 2.9 bits per token
- [ ] It predicts the right token in 2 % of the cases
- [x] The same number on the *training* text would say little about its quality
> e² = 7.39, and 2/ln 2 = 2.89 bits. The accuracy can't be calculated from the loss. And a model can know its training text by heart.
:::

## 1.4 Why counting isn't enough

Looking back further makes better predictions: with two words (**trigram**), three, four. But the table explodes. With 50 000 words there are $2.5\cdot10^9$ pairs and $10^{14}$ triples. Nearly all triples that occur in a new text were never seen before, and get the probability 0.

- **Smoothing** helps a little: pretend that everything was seen a bit more often than it was.
- **Backing off** helps more: if the triple is unknown, ask the pair.

But the real problem remains: for a table, *cat* and *dog* are as different as *cat* and *Tuesday*. What it has learned about one is of no use for the other. A neural network represents words by vectors, in which similar words are close. So it can **generalise**. That's Module 3.

## Challenge questions

1. **Long memory.** A bigram model writes: "the cat sat on the dog sat on the cat saw the mat". Each pair is fine. What's missing, and what would a model need to do better?

:::answer Answer
Each step is plausible, but the sentence has no plan: after "on the" the model has forgotten that the verb was "sat", and that it has already named a subject. A better model must have access to *all* the earlier words, and be able to decide which of them matters now. That's exactly what attention does (Module 4).
:::

2. **Fair comparison.** Model A has the perplexity 20 with a vocabulary of 10 000 tokens, model B 35 with 50 000 tokens. Which one is better?

:::answer Answer
That can't be said. The numbers count uncertainty *per token*, and B's tokens are longer: its texts consist of fewer tokens. Compare the loss for the same text as a whole: total negative logarithm divided by the number of *characters* or bytes. "Bits per byte" makes models with different tokenizers comparable.
:::

## Plan your project: a small-n model of stories

The course library contains a generator of tiny stories: `stories(n, seed)`. Build bigram, trigram and 4-gram models from 3000 stories and test them on 300 new ones.

**What to build.** (1) A function that counts what follows each context of $n-1$ words. (2) Smoothing with a small constant. (3) Backing off to shorter contexts. (4) Perplexity on the test stories. (5) A sampler.

**Milestones.** Perplexity falls from bigram to 4-gram; the 4-gram writes sentences that are correct in themselves, but stories that aren't.

:::answer Full solution with line-by-line explanation
```python
import numpy as np
from collections import Counter, defaultdict
from tinyllm import stories, Words

train_s, test_s = stories(3000, seed=1), stories(300, seed=2)
tok = Words(" ".join(train_s))
V = tok.size

def count(n):
    table = defaultdict(Counter)
    for s in train_s:
        ids = [0] * (n - 1) + tok.encode(s) + [0]            # token 0 marks beginning and end
        for t in range(n - 1, len(ids)):
            table[tuple(ids[t - n + 1:t])][ids[t]] += 1
    return table

tables = {n: count(n) for n in (1, 2, 3, 4)}

def prob(context, n, strength=2.0):
    """Probabilities for all tokens; short contexts supply the prior for longer ones."""
    p = np.full(V, 1 / V)
    for m in range(1, n + 1):
        c = tables[m].get(tuple(context[len(context) - m + 1:]))
        if c:
            total = sum(c.values())
            q = np.zeros(V)
            q[list(c)] = list(c.values())
            p = (q + strength * p) / (total + strength)
    return p

for n in (1, 2, 3, 4):
    logs = []
    for s in test_s:
        ids = [0] * (n - 1) + tok.encode(s) + [0]
        logs += [np.log(prob(ids[t - n + 1:t], n)[ids[t]]) for t in range(n - 1, len(ids))]
    print(f"n = {n}: perplexity {np.exp(-np.mean(logs)):5.2f}   contexts in the table: {len(tables[n])}")

rng = np.random.default_rng(0)
for _ in range(3):
    ids = [0, 0, 0]
    while len(ids) < 40:
        ids.append(int(rng.choice(V, p=prob(ids[-3:], 4))))
        if ids[-1] == 0:
            break
    print(tok.decode(ids[3:-1]))
```

**`count`** stores a counter for each context. Padding with token 0 lets the model learn how stories begin and end.

**`prob`** starts with "everything equally likely", then mixes in the counts of longer and longer contexts. `strength` says how many observations the shorter context is worth. If a long context was seen 1000 times, it wins; if it was seen twice, the shorter one still has a say. This is the idea behind Kneser–Ney smoothing.

**The test** uses stories that weren't counted. On the training stories the 4-gram would look much better than it is.

**Reading the results.** The perplexity falls with n. Each sentence that the 4-gram writes is correct. But look at the content: somebody has the ball, and in the next sentence somebody else gives away a book. The model can't connect sentences. In Module 6 a transformer with the same data will learn to.
:::
