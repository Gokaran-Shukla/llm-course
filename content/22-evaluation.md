---
title: "Is It Any Good? Evaluation"
part: Part VI · Understanding and Judging
focus: ★★★ Essential
time: 6 h
summary: Without measurement there's no progress, only impressions. Perplexity and its limits; multiple choice, exact answers, running programs; confidence intervals, and why most leaderboard differences mean nothing; models as judges and their prejudices; calibration - does the model know what it doesn't know; tests that wear out. Project - calibrate a model with a single number.
---

"The new version feels better." Thousands of decisions are made like that, and many are wrong. Language models are especially difficult to judge: they always sound convincing, and one remembers the brilliant answer, not the thirty average ones.

## 22.1 What can be measured

- **Loss and perplexity** on held-out text. Exact and cheap, good for comparing training runs. Bad for comparing different models: with another tokenizer the numbers mean something else (convert to bits per byte), and after preference training the loss gets worse although the model gets better.
- **Multiple choice.** Which of the answers A–D gets the highest probability? Easy to count. But it tests recognising, not producing.
- **Checkable answers**: a number, a program that must pass tests. The best kind, where it's possible.
- **Free texts**: humans or another model as judges.
- **Use**: do people solve their task faster? Do they come back? In the end only this counts.

:::exercise Choosing by probability
Write `choose(logps, lengths, how)`: `logps` are the total log-probabilities of the possible answers, `lengths` their numbers of tokens. `how="sum"`: the largest sum. `how="mean"`: the largest mean per token. Return the index. And `accuracy(cases, how)`: `cases` is a list of (logps, lengths, right index).

```python starter
def choose(logps, lengths, how="mean"):
    return max(range(len(logps)), key=lambda i: logps[i])

def accuracy(cases, how="mean"):
    return sum(choose(l, n, how) for l, n, r in cases) / len(cases)
```

```python solution
def choose(logps, lengths, how="mean"):
    score = lambda i: logps[i] / (lengths[i] if how == "mean" else 1)
    return max(range(len(logps)), key=score)

def accuracy(cases, how="mean"):
    return sum(choose(l, n, how) == r for l, n, r in cases) / len(cases)
```

```python tests
check(choose([-6.0, -4.0], [6, 1], "sum") == 1, "the sum prefers short answers")
check(choose([-6.0, -4.0], [6, 1], "mean") == 0, "per token the long one is better")
cases = [([-6.0, -4.0], [6, 1], 0), ([-2.0, -9.0], [2, 3], 0), ([-5.0, -1.0], [1, 1], 1)]
check_close(accuracy(cases, "mean"), 1.0, "three of three")
check_close(accuracy(cases, "sum"), 2 / 3, "the same model with another way of counting", tol=1e-9)
```

**Line by line.** Same model, same questions, and two results: 100 % and 67 %. Such details explain why different papers report different numbers for the same model. Always say exactly how it was measured, including the prompt.
:::

## 22.2 How sure is the number?

A model solves 83 of 100 problems. The standard error of a fraction $p$ with $n$ cases is $\sqrt{p(1-p)/n} = 3.8\,\%$, so the 95 % interval is about 75 % to 90 %. A competitor with 86 % isn't demonstrably better.

$$\boxed{\;\text{halving the uncertainty needs four times as many cases}\;}$$

If both models solved the *same* problems, compare in pairs (Module 19): the difficult and the easy ones then cancel out.

**Bootstrap.** For complicated quantities there's no formula. So draw $n$ cases *with replacement* from your $n$ cases, calculate the quantity, repeat a thousand times, and take the 2.5 % and 97.5 % points of the results.

:::exercise Bootstrap
Write `interval(values, stat, rounds, seed)`: the 95 % interval of `stat` (a function of an array) by resampling. And `needed(p, width)`: how many cases does one need so that the 95 % interval ($\pm1.96$ standard errors) of a fraction near `p` is at most ± `width`? Round up.

```python starter
import numpy as np, math

def interval(values, stat=np.mean, rounds=2000, seed=0):
    values = np.asarray(values)
    return float(values.min()), float(values.max())

def needed(p, width):
    return math.ceil(1 / width)
```

```python solution
import numpy as np, math

def interval(values, stat=np.mean, rounds=2000, seed=0):
    values, rng = np.asarray(values), np.random.default_rng(seed)
    n = len(values)
    s = [stat(values[rng.integers(0, n, n)]) for _ in range(rounds)]
    lo, hi = np.percentile(s, [2.5, 97.5])
    return float(lo), float(hi)

def needed(p, width):
    return math.ceil(p * (1 - p) * (1.96 / width) ** 2 - 1e-9)
```

```python tests
import numpy as np
v = np.array([1] * 83 + [0] * 17)
lo, hi = interval(v)
se = np.sqrt(0.83 * 0.17 / 100)
check(abs(lo - (0.83 - 1.96 * se)) < 0.02 and abs(hi - (0.83 + 1.96 * se)) < 0.02, "agrees with the formula")
x = np.random.default_rng(1).exponential(1, 400)
lo, hi = interval(x, np.median)
check(lo < np.log(2) < hi, "works for the median too, without any formula")
check(needed(0.5, 0.01) == 9604, "for ± 1 % one needs nearly ten thousand cases")
```

**Line by line.** Drawing *with* replacement is the point: some cases come twice, others not at all, as if one had collected new data. The last number is sobering: many well-known tests have only some hundred questions, and leaderboards differ by tenths of a per cent.
:::

:::quiz single
Model A solves 71 %, model B 74 % of the same 200 problems. What do you conclude?
- [ ] B is better
- [x] Nothing yet; look at the problems in which they differ, or take more
- [ ] Both are the same
- [ ] A is better at hard problems
> The standard error of each number is over 3 %. A paired test could decide it if, for example, B solved 8 more and lost only 2.
:::

## 22.3 Models as judges

A strong model compares two answers. That's cheap and agrees with humans in about 80 % of the cases, about as often as two humans with each other. Known prejudices:

- **Position**: the first answer (or the second) is preferred. Remedy: ask in both orders.
- **Length**: longer looks better.
- **Kinship**: models like their own style.
- **Confidence**: wrong but certain beats right but hesitant.

Give the judge clear criteria, the reference solution if there's one, and test the judge itself on cases judged by humans.

**Arenas**: people compare the answers of two unnamed models, and from the votes a ranking is calculated as in chess (Module 14). This measures what people *like*. That's not the same as being right.

## 22.4 Does the model know what it doesn't know?

A model is **calibrated** if, of all the answers given with 80 % confidence, 80 % are right. One divides the answers into classes $B_m$ by confidence, and compares:

$$\mathrm{ECE} = \sum_m\frac{|B_m|}{n}\,\big|\,\text{accuracy}(B_m)-\text{mean confidence}(B_m)\,\big| .$$

Pretrained large models are astonishingly well calibrated in their token probabilities. After preference training they often aren't: they're too certain. And what a model *says* ("I am 95 % sure") is yet another thing.

**Repair**: divide all the logits by a single number $\tau$, chosen on held-out data (*temperature scaling*). The order of the answers stays the same, only the confidence changes.

**Hallucinations** are made-up facts in a convincing tone. One of the reasons lies in the evaluation itself: if a test gives a point for a right answer and nothing for a wrong one *or* for "I don't know", guessing is the best strategy. So models learn to guess. A fair test deducts points for wrong answers.

:::exercise Calibration error
Write `ece(conf, right, bins)` with `bins` classes of equal width on [0, 1] (a confidence of exactly 1 belongs to the last class).

```python starter
import numpy as np

def ece(conf, right, bins=10):
    return abs(np.mean(conf) - np.mean(right))
```

```python solution
import numpy as np

def ece(conf, right, bins=10):
    conf, right = np.asarray(conf, float), np.asarray(right, float)
    k = np.minimum((conf * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = k == b
        if m.any():
            total += m.mean() * abs(right[m].mean() - conf[m].mean())
    return total
```

```python tests
import numpy as np
check_close(ece([0.75] * 4, [1, 1, 1, 0]), 0.0, "75 % sure and 75 % right")
check_close(ece([1.0] * 4, [1, 1, 0, 0]), 0.5, "always certain, half of it wrong")
check_close(ece([0.95] * 10 + [0.05] * 10, [0] * 10 + [1] * 10), 0.95, "exactly the wrong way round, though the mean is right")
rng = np.random.default_rng(0)
c = rng.random(40000)
check(ece(c, rng.random(40000) < c) < 0.02, "a perfectly calibrated forecaster")
```

**Line by line.** The third test shows why classes are needed: on the average the confidence is 50 % and the accuracy too, but nothing fits. With few data the ECE is never 0, simply through scatter.
:::

:::quiz multi
Which practices make an evaluation unreliable?
- [x] The test questions were on the internet before the training
- [x] The prompt was optimised on the same questions that are used for the final result
- [ ] The confidence interval is stated
- [x] Only the examples that turned out well are shown
> The second one is the most common, and it happens without bad intentions.
:::

## Challenge questions

1. **A worn-out test.** All good models reach 95 % on a well-known test, and 4 % of its questions have wrong reference solutions. What does the ranking still say?

:::answer Answer
Practically nothing. At most 96 % can be reached honestly. Whoever has more either agrees with the wrong solutions by chance, or has seen them. New, harder, unpublished questions are needed, ideally ones that are generated anew every month, or tasks from real work. That's the life cycle of all tests: difficult, useful, solved, meaningless.
:::

2. **Your own test.** You want to choose a model for summarising medical reports. Sketch the evaluation.

:::answer Answer
Collect 150 real reports, anonymised, including rare and difficult ones. For each one a doctor writes down the 5 facts that must not be missing. Measure: how many of these are there (completeness), how many statements in the summary have no support in the report (errors, weighted by danger), the length. Two doctors judge 30 cases twice, to see how well humans agree. Then all the models on the same cases, with intervals. Keep 50 cases locked away for the final decision. And after the introduction go on taking samples.
:::

## Plan your project: calibrate a model

Train a model with too little data for too long, so that it learns by heart. Such a model is too certain. Measure the calibration of its predictions on new text, draw the reliability table, and repair it with one temperature.

**What to build.** (1) An overtrained model. (2) Confidence and correctness for each token. (3) The table and the ECE. (4) The best τ on one half of the test data, tested on the other half.

**Milestones.** The ECE falls to less than half; the accuracy stays exactly the same.

:::answer Full solution with line-by-line explanation
*This program trains real models. It takes roughly 1 minute in the browser, longer on a phone, and about 7 seconds with Python on a computer (copy it next to `tinyllm.py`).*

```python
import numpy as np
from tinyllm import GPT, Words, stories, train, batch

text = " <end> ".join(stories(6000, 0))
tok = Words(text)
little = np.array(tok.encode(" <end> ".join(stories(60, 1))))              # only 60 stories
test = np.array(tok.encode(" <end> ".join(stories(800, 9))))

model = GPT(tok.size, dim=48, heads=4, layers=2, block=40)
losses = train(model, little, steps=400, lr=4e-3)

x, y = batch(test, 40, 200, np.random.default_rng(0))
z, y = model(x).data[:, 8:].reshape(-1, tok.size), y[:, 8:].ravel()        # skip the beginnings of the windows
half = len(y) // 2

def soft(z, tau):
    p = np.exp((z - z.max(1, keepdims=True)) / tau)
    return p / p.sum(1, keepdims=True)

def nll(z, y, tau):
    return -np.log(soft(z, tau)[np.arange(len(y)), y] + 1e-12).mean()

def table(z, y, tau, show=True):
    p = soft(z, tau)
    conf, right = p.max(1), p.argmax(1) == y
    k, e = np.minimum((conf * 5).astype(int), 4), 0.0
    for b in range(5):
        m = k == b
        if m.any():
            e += m.mean() * abs(conf[m].mean() - right[m].mean())
            if show:
                print(f"   says {conf[m].mean():4.0%}   is right in {right[m].mean():4.0%}   ({m.mean():4.0%} of all tokens)")
    return e, right.mean()

print(f"training loss {np.mean(losses[-20:]):.3f}, on new stories {nll(z, y, 1.0):.3f}")
taus = np.linspace(0.5, 6, 111)
tau = taus[np.argmin([nll(z[:half], y[:half], t) for t in taus])]
for t in (1.0, tau):
    print(f"tau = {t:.2f}")
    e, a = table(z[half:], y[half:], t)
    print(f"   accuracy {a:.1%}, ECE {e:.3f}, loss {nll(z[half:], y[half:], t):.3f}")
```

**`little`** has only 60 stories, seen many times. The training loss becomes tiny, the loss on new text large: overfitting.

**`tau`** is found on the first half of the test data by the smallest loss, and judged on the second half. Otherwise one would be testing on the training data again.

**Reading the results.** Without correction the model says "nearly certain" far more often than it's right. One single number repairs more than half of it, and the loss falls too. The accuracy is exactly the same, since dividing all the logits doesn't change their order. Calibration doesn't make a model cleverer. It makes it more *honest*.
:::
