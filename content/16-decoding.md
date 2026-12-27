---
title: "Choosing the Next Word: Decoding"
part: Part V · Using Language Models
focus: ★★★ Essential
time: 6 h
summary: The model supplies probabilities; what's written is decided by you. Greedy, temperature, top-k, top-p and min-p; why the most probable text is boring and beam search fell out of use; repetition; forcing a format with a grammar; watermarks and how one detects them. Project - measure correctness against variety.
---

A language model doesn't write. It gives, for each place, a distribution over all tokens. A few lines of code decide what becomes of it. These lines have more influence on the result than most people think.

## 16.1 Temperature and cutting off

:::widget sampling
:::

**Greedy**: always the most probable token. Reproducible, good for facts and code, boring for stories, and it tends to go round in circles.

**Temperature**: $p_i\propto e^{z_i/\tau}$. $\tau\to0$ is greedy, $\tau = 1$ the learned distribution, above that wild.

Even with $\tau = 1$ there's a problem. The tens of thousands of improbable tokens together may have 5 % probability, and one of them comes about every twenty tokens. A single absurd word can derail a whole text. So the tail is cut off:

- **top-k**: only the k best. A fixed number, whether the model is sure or not.
- **top-p** (*nucleus sampling*, Holtzman and others, 2019): the smallest set whose probabilities add up to at least $p$, say 0.9. It adapts: few candidates after "The capital of France is", many after "Once upon a".
- **min-p**: all tokens with at least, say, 5 % of the probability of the best one.

:::exercise Three filters
Write `top_p(p, limit)` and `min_p(p, share)`: they get a distribution and return the cut and renormalised one. For top-p, the token that crosses the limit is still included.

```python starter
import numpy as np

def top_p(p, limit):
    q = np.where(p >= 1 - limit, p, 0)
    return q / q.sum()

def min_p(p, share):
    q = np.where(p >= share, p, 0)
    return q / q.sum()
```

```python solution
import numpy as np

def top_p(p, limit):
    order = np.argsort(-p, kind="stable")
    before = np.cumsum(p[order]) - p[order]
    keep = order[before < limit]
    q = np.zeros_like(p)
    q[keep] = p[keep]
    return q / q.sum()

def min_p(p, share):
    q = np.where(p >= share * p.max(), p, 0)
    return q / q.sum()
```

```python tests
import numpy as np
p = np.array([0.1, 0.5, 0.05, 0.3, 0.05])
check_close(top_p(p, 0.7), [0, 0.625, 0, 0.375, 0], "0.5 isn't enough, 0.5 + 0.3 is")
check_close(top_p(p, 0.4), [0, 1, 0, 0, 0], "the best token is always kept")
check_close(top_p(p, 1.0), p, "limit 1 keeps everything", tol=1e-9)
check_close(min_p(p, 0.5), [0, 0.625, 0, 0.375, 0], "at least half of the best one")
check_close(min_p(np.full(4, 0.25), 0.5), np.full(4, 0.25), "if all are equal, all remain")
```

**Line by line.** `before` is the sum of all better tokens. A token stays if this sum hasn't yet reached the limit. So at least one remains. The filters are applied after the temperature in most programs, but not in all, which is why the same settings can give different results.
:::

## 16.2 The most probable text

Shouldn't one look for the text with the greatest *total* probability? **Beam search** does this approximately: keep the $B$ best beginnings, continue each one, keep the $B$ best again. In translation, where there's nearly one right answer, that helps. For free texts the result is bad: short, flat and repetitive.

Human text isn't the most probable text. A person who always said the most probable thing would say nothing. Good texts have about the *typical* information per word (its entropy), with surprises here and there. Drawing from the distribution yields this by itself.

**Repetitions.** "The city is a city in the city of …": each repetition makes the next one more probable, since copying is a pattern that models learn early (Module 23). Remedies: a penalty for tokens already used (in small doses, otherwise the model invents strange synonyms and breaks names), or forbidding repeated sequences.

:::exercise Beam search
Write `beam(step, start, n, B)`. `step(sequence)` gives the array of log-probabilities for the next token. Return the best sequence of `n` further tokens and its total log-probability.

```python starter
import numpy as np

def beam(step, start, n, B):
    seq, total = list(start), 0.0
    for _ in range(n):
        lp = step(seq)
        t = int(np.argmax(lp))
        seq.append(t)
        total += lp[t]
    return seq, total
```

```python solution
import numpy as np

def beam(step, start, n, B):
    beams = [(0.0, list(start))]
    for _ in range(n):
        new = []
        for total, seq in beams:
            lp = step(seq)
            for t in np.argsort(-lp)[:B]:
                new.append((total + lp[t], seq + [int(t)]))
        beams = sorted(new, key=lambda b: -b[0])[:B]
    return beams[0][1], beams[0][0]
```

```python tests
import numpy as np
P = {(): [0.6, 0.4, 0.0], (0,): [0.4, 0.3, 0.3], (1,): [0.05, 0.9, 0.05]}
step = lambda s: np.log(np.array(P.get(tuple(s), [1 / 3] * 3)) + 1e-12)
s, l = beam(step, [], 2, 1)
check(s == [0, 0], "a beam of width 1 is greedy")
check_close(np.exp(l), 0.24, "with probability 0.6 * 0.4", tol=1e-6)
s, l = beam(step, [], 2, 2)
check(s == [1, 1], "width 2 finds the better way behind the worse beginning")
check_close(np.exp(l), 0.36, "0.4 * 0.9", tol=1e-6)
```

**Line by line.** Each beam is continued with its B best tokens; more can't be needed. Then B of the B² candidates remain. The first word of the best sentence isn't the most probable first word: greedy never finds this sentence.
:::

:::quiz single
A chatbot for a shop's opening hours and a tool for brainstorming use the same model. Which settings fit?
- [ ] Both temperature 1.0
- [x] The first about 0 to 0.2, the second about 0.8 to 1.2 with top-p
- [ ] The first 1.5, the second 0
- [ ] Beam search for both
> Where one answer is right: low. Where variety is wanted: higher, with the tail cut off.
:::

## 16.3 Forcing a format

A program needs valid JSON. Asking politely for it works in 98 % of cases. In 2 % the program crashes. The secure way: before each step, set the probability of all tokens that would *violate the grammar* to zero.

A finite automaton (for regular expressions) or a parser (for JSON and programming languages) knows in each state which characters may come. The only difficulty is that tokens consist of several characters. So for each state one calculates once which tokens are allowed.

:::exercise A grammar as a mask
An answer must match: one or more digits, then optionally a point followed by one or more digits, then the end `$`. Write `allowed(prefix)`: the set of the allowed next characters out of `"0123456789.$"`.

```python starter
def allowed(prefix):
    return set("0123456789.$")
```

```python solution
def allowed(prefix):
    digits = set("0123456789")
    if prefix.endswith("$"):
        return set()
    if prefix == "" or prefix.endswith("."):
        return digits
    if "." in prefix:
        return digits | {"$"}
    return digits | {".", "$"}
```

```python tests
import random, re
check(allowed("") == set("0123456789"), "a number begins with a digit")
check("." not in allowed("3.1"), "only one point")
check("$" not in allowed("3."), "the point must be followed by a digit")
check(allowed("42$") == set(), "after the end nothing comes")
random.seed(0)
ok = True
for _ in range(300):
    s = ""
    while not s.endswith("$"):
        s += random.choice(sorted(allowed(s)))
    ok &= re.fullmatch(r"\d+(\.\d+)?\$", s) is not None
check(ok, "300 random texts under this mask are all valid")
```

**Line by line.** Even a monkey at the typewriter writes only valid numbers under this mask. Validity of the *form* is guaranteed; whether the number is *right* is another question. And a warning: a very narrow format from the first token on prevents thinking (Module 15). Let the model think freely first, and then answer in the format.
:::

## 16.4 Watermarks

Can one recognise text by a model? A **watermark** (Kirchenbauer and others, 2023) makes it possible: a secret hash of the previous token divides the vocabulary into a "green" and a "red" half. When sampling, green tokens get a small bonus $\delta$. Readers notice nothing. But whoever knows the key counts: in $T$ tokens one expects $T/2$ green ones by chance, with a standard deviation of $\sqrt T/2$. So

$$z = \frac{G-T/2}{\sqrt{T}/2} .$$

With 200 tokens and 65 % green: $z = 4.2$, a chance of 1 in 80 000.

Its limits: it works badly where the next word is nearly fixed (code, facts), and rewriting by another model removes it. Without a watermark, "AI detectors" are unreliable, and they accuse especially people who write in a foreign language. They're no proof.

:::quiz multi
Which statements are correct?
- [x] With temperature 0 the output can still vary slightly between runs on real servers
- [x] A grammar mask guarantees the form, not the content
- [ ] Top-p with p = 0.9 always keeps the same number of tokens
- [ ] A detector without a watermark can prove that a text is machine-made
> To the first: the order of the additions depends on how many other requests are being processed at the same time, and rounding then decides between two nearly equal tokens.
:::

## Challenge questions

1. **Temperature and entropy.** The model was trained to match the distribution of the texts. Why do people nevertheless mostly use temperatures below 1?

:::answer Answer
Because the model makes mistakes, and it makes more of them where it gives small probabilities. If the model were perfect, $\tau = 1$ would give texts like those of humans, with their share of strange ones. A lower temperature shifts the weight to what the model is sure of. It buys correctness with variety. After preference training (Module 14) the distributions are already narrow, and 1.0 is a usual setting there.
:::

2. **Best of many, by probability.** Why not draw 20 answers and take the one with the greatest probability?

:::answer Answer
The total log-probability falls with each token, so the shortest answer wins. Dividing by the length helps, but then boring and repetitive texts win. The model's probability measures how *usual* a text is, not how good. A judge is needed that measures quality: a program that checks, a reward model, or a majority vote on the final answer (Module 15).
:::

## Plan your project: correctness against variety

Train a model on the stories. Write 200 stories with each of several settings. For our small world we can check whether a story is *correct*: it is, if it belongs to the set of all possible stories. Measure the share of correct ones and the number of different ones.

**What to build.** (1) The set of possible stories (make very many). (2) Batched sampling with temperature and top-p. (3) A table.

**Milestones.** At low temperature: mostly correct, few different ones. At high temperature: all different, nearly all wrong.

:::answer Full solution with line-by-line explanation
*This program trains real models. It takes roughly 5 minutes in the browser, longer on a phone, and about 29 seconds with Python on a computer (copy it next to `tinyllm.py`).*

```python
import numpy as np
from tinyllm import GPT, Words, stories, train

known = set(stories(60000, 1))
corpus = stories(6000, 0)
text = "<end> " + " <end> ".join(corpus)
tok = Words(text)
ids = np.array(tok.encode(text))
END = ids[0]
model = GPT(tok.size, dim=48, heads=4, layers=2, block=40)
train(model, ids, steps=600)
seen = set(corpus)

def write(n, temperature, top_p, seed=0):
    g = np.random.default_rng(seed)
    x = np.full((n, 1), END)
    for _ in range(38):
        z = model(x).data[:, -1] / temperature
        p = np.exp(z - z.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        order = np.argsort(-p, -1)
        q = np.take_along_axis(p, order, -1)
        q[q.cumsum(-1) - q >= top_p] = 0                    # cut off the tail
        q /= q.sum(-1, keepdims=True)
        pick = (q.cumsum(-1) > g.random((n, 1))).argmax(-1)
        x = np.concatenate([x, np.take_along_axis(order, pick[:, None], -1)], 1)
    out = []
    for r in x:
        stop = np.flatnonzero(r[1:] == END)
        out.append(tok.decode(r[1:stop[0] + 1]) if len(stop) else "")
    return out

print("temperature  top-p   correct   different   correct and not in the training text")
for t, p in ((0.05, 1.0), (0.5, 1.0), (1.0, 1.0), (1.0, 0.9), (1.5, 1.0), (1.5, 0.9), (2.5, 1.0)):
    s = write(200, t, p)
    good = [a in known for a in s]
    new = {a for a, k in zip(s, good) if k and a not in seen}
    print(f"   {t:4.2f}      {p:4.2f}    {np.mean(good):5.0%}       {len(set(s)):4d}        {len(new):4d}")
```

**`known`.** 60 000 random stories contain 99 % of those possible in this small world (about 4600). For real texts there's no such list; that's what makes evaluation difficult (Module 22).

**`write`** does temperature and top-p for all rows at the same time. `argmax` of a truth value gives the first place at which the cumulated probability exceeds the random number.

**Reading the results.** From top to bottom, variety rises and correctness falls. Top-p at temperature 1 wins back correctness at little cost in variety, and even rescues a part at 1.5. The last column is perhaps the most interesting: correct stories that weren't in the training text. The model isn't copying. It has understood the rules of the small world, at least in part. (Even at temperature 0.05 some stories are wrong: those are the model's own mistakes, and no sampling method repairs them. Train longer, and they become fewer.)
:::
