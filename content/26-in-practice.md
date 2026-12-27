---
title: "Language Models in Science and at Work"
part: Part VI · Understanding and Judging
focus: ★★★ Essential
time: 5 h
summary: Which model for which purpose, where should it run, and what does it cost? Where these tools really save time in research, where they do harm, and how to use them so that the results hold - extracting data from papers with a check, correcting a biased count with a small sample, writing programs with tests, citing honestly. Project - how many of 10 000 papers are about X, with an error bar.
---

You now know how these models work. This module is about using them so that at the end something *correct* comes out. The most important sentence first: **a language model is a fast, well-read, tireless assistant that sometimes makes things up.** Organise the work so that this can't do any harm.

## 26.1 Which model, and where?

- **Size.** Take the best model for trying out whether something works at all. Then look for the smallest one that passes your tests (Module 22). For simple bulk work the difference in price is a factor of 50 or more.
- **Over the network or on your own computer?** Your own: the data stay in the house, no dependence, repeatable; but weaker, and somebody has to look after it. Over the network: the strongest models, no administration; but confidential data go out, and a version can disappear.
- **Repeatability.** Write down: exact model version, date, prompt, settings, and keep the raw answers. Models behind an interface change. For a study that should still be repeatable in five years, open weights are the better choice.

:::exercise What does it cost?
Write `cost(n, tokens_in, tokens_out, price_in, price_out, cached, cached_price)`: `n` calls, prices per million tokens; the fraction `cached` of the input tokens is charged at `cached_price`. And `break_even(monthly, cost_per_call)`: from how many calls per month on is a machine of your own with fixed monthly costs cheaper (rounded up)?

```python starter
import math

def cost(n, tokens_in, tokens_out, price_in, price_out, cached=0.0, cached_price=0.0):
    return n * (tokens_in + tokens_out) * price_in / 1e6

def break_even(monthly, cost_per_call):
    return math.ceil(monthly * cost_per_call)
```

```python solution
import math

def cost(n, tokens_in, tokens_out, price_in, price_out, cached=0.0, cached_price=0.0):
    inp = tokens_in * ((1 - cached) * price_in + cached * cached_price)
    return n * (inp + tokens_out * price_out) / 1e6

def break_even(monthly, cost_per_call):
    return math.ceil(monthly / cost_per_call - 1e-9)
```

```python tests
c = cost(10000, 3000, 200, 1.0, 5.0)
check_close(c, 40.0, "10 000 abstracts with a long instruction: 40")
check_close(cost(10000, 3000, 200, 1.0, 5.0, cached=0.8, cached_price=0.1), 18.4, "the instruction comes from the cache: 18.40", tol=1e-9)
check(break_even(600, 0.004) == 150000, "a machine for 600 a month pays from 150 000 calls on")
```

**Line by line.** Output tokens usually cost several times more than input tokens (Module 17). With long, constant instructions the cache saves more than half. The third number shows: for small amounts, hardware of your own is worth it only for data protection, not for money.
:::

## 26.2 Where they help in research

| Good | With a check | Better not |
|---|---|---|
| improving language, translating | extracting data from papers | final facts without a source |
| explaining an unfamiliar field | writing and converting programs | references from memory |
| finding ideas and objections | summarising many texts | calculating without a tool |
| boilerplate, tables, formats | classifying large amounts of text | judging your own new result |

**References.** A model without a search invents papers that sound perfect: real authors, a plausible title, a journal, and nothing of it exists. Look up *every* reference yourself, and open it.

**Programs.** The most productive use, since programs can be tested. The way of working: describe exactly what the function should do, write the tests *yourself* (or at least read them carefully), let it write the program, run it, read it. Test physical limits: energy conserved? Known special case correct? Units right?

**Your own text.** Many journals demand that the use of AI be stated, and forbid naming a model as an author. You're responsible for each sentence. Unpublished manuscripts by others that you review don't belong in a foreign service.

:::quiz single
A model gives you five references for your introduction. What do you do?
- [ ] Copy them, if the authors are well-known
- [ ] Ask the model whether they're genuine
- [x] Look up each one, open it, and check whether it really says what you cite it for
- [ ] Take only the newest ones
> The second is asking the forger whether the banknote is genuine.
:::

## 26.3 Extracting data with a check

Task: from 2000 papers extract the material, the temperature and the value with its unit. This works well if one builds in the control:

1. **A fixed form** with fields and permitted units (Module 16), and *not stated* as a permitted value.
2. **The quotation**: for each number the sentence it comes from. A program checks whether the sentence really occurs in the text and contains the number. That catches nearly all inventions.
3. **Plausibility**: limits (a temperature below 0 K?), conversion of units by a program.
4. **Twice**: two different prompts or models. Where they differ, a human looks.
5. **A sample by hand**, chosen at random, for the error rate that you report.

:::exercise Trust, but verify
Write `verify(record, text, limits)`: `record` has `"value"` (a string as it stands in the text, e.g. `"92"`), `"unit"` and `"quote"`. Return `"ok"`, or the first applicable error: `"quote not found"` (compare after reducing all white space to single spaces), `"value not in quote"` (value and unit must occur in the quotation, with only spaces between them, and the number mustn't be part of a longer number), `"implausible"` (outside `limits[unit]`), `"unknown unit"` (unit not in `limits`; check this before the plausibility).

```python starter
def verify(record, text, limits):
    if record["value"] in text:
        return "ok"
    return "value not in quote"
```

```python solution
import re

def verify(record, text, limits):
    flat = lambda s: " ".join(s.split())
    quote = flat(record["quote"])
    if not quote or quote not in flat(text):
        return "quote not found"
    pattern = r"(?<![\d.])" + re.escape(record["value"]) + r"\s*" + re.escape(record["unit"]) + r"(?![A-Za-z])"
    if not re.search(pattern, quote):
        return "value not in quote"
    if record["unit"] not in limits:
        return "unknown unit"
    lo, hi = limits[record["unit"]]
    return "ok" if lo <= float(record["value"]) <= hi else "implausible"
```

```python tests
text = """The compound becomes superconducting at
92 K under ambient pressure. At 1920 K it melts."""
L = {"K": (0, 1000)}
R = lambda v, q, u="K": {"value": v, "unit": u, "quote": q}
check(verify(R("92", "superconducting at 92 K"), text, L) == "ok", "a line break in the text does no harm")
check(verify(R("93", "superconducting at 93 K"), text, L) == "quote not found", "an invented sentence")
check(verify(R("39", "superconducting at 92 K"), text, L) == "value not in quote", "digits exchanged")
check(verify(R("20", "At 1920 K it melts."), text, L) == "value not in quote", "a part of a longer number")
check(verify(R("1920", "At 1920 K it melts."), text, L) == "implausible", "right, but not a transition temperature")
check(verify(R("92", "superconducting at 92 K under", "K under"), text, L) == "unknown unit", "a strange unit")
```

**Line by line.** `(?<![\d.])` means: no digit and no point directly before. Such dull checks find more errors than any request in the prompt to be careful. What they don't find: a correct number that's assigned to the wrong material. That's what the sample is for.
:::

## 26.4 Counting with a judge that makes mistakes

A model classifies 10 000 papers: 1450 are about X. It's right in 93 % of the cases. So 14.5 % ± a little? No! If there are few real ones, the false alarms weigh heavily: with a true share of 10 %, 6 % false alarms among the 90 % others make 5.4 % of all.

**The remedy** is a random sample of $n$ papers that you judge yourself. Let $f_i$ be the model's answer (0/1) and $y_i$ yours. Then

$$\hat p = \underbrace{\frac1N\sum_{\text{all}}f_i}_{\text{the model on everything}}+\underbrace{\frac1n\sum_{\text{sample}}(y_i-f_i)}_{\text{correction}},\qquad\sigma^2 = \frac{\mathrm{Var}(f)}N+\frac{\mathrm{Var}(y-f)}n .$$

This is correct *no matter how bad the model is* (**prediction-powered inference**, Angelopoulos and others, 2023). A good model only makes the interval narrower, since $y-f$ is then nearly always 0. That's exactly how one should use such tools in science: they save work, but the correctness doesn't depend on them.

:::exercise An honest share
Write `honest(f_all, f_sample, y_sample)`: the estimate and its standard error by the formulas above (variances with `np.var`).

```python starter
import numpy as np

def honest(f_all, f_sample, y_sample):
    p = np.mean(f_all)
    return p, np.sqrt(p * (1 - p) / len(f_all))
```

```python solution
import numpy as np

def honest(f_all, f_sample, y_sample):
    d = np.asarray(y_sample, float) - np.asarray(f_sample, float)
    p = np.mean(f_all) + d.mean()
    return p, np.sqrt(np.var(f_all) / len(f_all) + np.var(d) / len(d))
```

```python tests
import numpy as np
rng = np.random.default_rng(0)
N, n, inside, width = 10000, 400, 0, []
for _ in range(400):
    y = rng.random(N) < 0.10
    f = np.where(y, rng.random(N) < 0.90, rng.random(N) < 0.06)       # 6 % false alarms
    s = rng.choice(N, n, replace=False)
    p, e = honest(f, f[s], y[s])
    inside += abs(p - 0.10) < 1.96 * e
    width.append(e)
check(0.91 < inside / 400 < 0.98, "the 95 % interval contains the truth in about 95 % of the cases")
check(np.mean(width) < np.sqrt(0.1 * 0.9 / n), "and it's narrower than with the sample alone")
check(abs(f.mean() - 0.10) > 0.03, "the model's own count is far off")
```

**Line by line.** The starter gives a wonderfully small error, and a wrong value: 14.4 % ± 0.35 %. That's the most dangerous kind of result. The correct one has a larger error bar and contains the truth.
:::

:::quiz multi
Which ways of working are sound?
- [x] Writing down the model version, the prompt and the raw answers
- [ ] Reporting the error rate of the model from a sample that the model chose itself
- [x] Demanding the source sentence for each extracted number and checking it with a program
- [x] Testing generated programs with known special cases
> The sample must be random. A model would choose the cases it's sure about.
:::

## Challenge questions

1. **What remains to be learned?** If models write programs and explain textbooks, why should a student still learn it?

:::answer Answer
Whoever can't judge an answer can't use it. A wrong sign, a missing factor or a senseless approximation is recognised only by someone who has calculated it himself. Studies with pupils show that those who practised with a model that simply gave answers did better during the practice and *worse* in the examination without it; with a model that gave only hints the disadvantage disappeared. So: first try it yourself, then compare. Let it question you instead of answering. That's how the solutions in this course are meant too.
:::

2. **A new result?** A model proposes a new material with wonderful properties, with a convincing explanation. How do you proceed?

:::answer Answer
Treat it like a tip from a stranger. (a) Is it really new? Search databases, not the model's memory. (b) Does it violate anything known: charge balance, stability against decay into known phases? (c) Calculate it with an independent method. (d) What would have to be observed if it were *wrong*? (e) Count the failures as well: whoever tests a thousand proposals finds some that look good by chance. The model's value lies in proposing. The proof is your work.
:::

## Plan your project: 10 000 papers

Simulate the whole undertaking: 10 000 "papers" with a hidden truth, and a model as a judge that says how sure it is, with errors. Compare three ways of determining the share: (a) counting by the model, (b) only a sample of your own, (c) both combined. How many papers must you read yourself for an accuracy of ±1 %?

**What to build.** (1) The simulation with a good and with a bad model. (2) The three estimates with intervals. (3) The number needed for (b) and (c).

**Milestones.** (a) is wrong with a tiny error bar. (c) needs far fewer papers than (b).

:::answer Full solution with line-by-line explanation
```python
import numpy as np

rng = np.random.default_rng(3)
N, truth = 10000, 0.12

def judge(y, quality):
    """The model's confidence that a paper is about X: two overlapping distributions."""
    x = rng.normal(np.where(y, quality, -quality), 1.0)
    return 1 / (1 + np.exp(-2 * quality * x))              # as sure as if both classes were equally frequent

def estimates(y, f, n):
    s = rng.choice(N, n, replace=False)
    a = f.mean(), np.sqrt(np.var(f) / N)
    b = y[s].mean(), np.sqrt(np.var(y[s]) / n)
    d = y[s] - f[s]
    c = f.mean() + d.mean(), np.sqrt(np.var(f) / N + np.var(d) / n)
    return a, b, c

y = (rng.random(N) < truth).astype(float)
print(f"true share: {y.mean():.1%}")
for name, q in (("a good model", 2.2), ("a poor model", 0.8)):
    f = (judge(y, q) > 0.5).astype(float)
    print(f"{name}: right in {np.mean(f == y):.0%} of the cases")
    for how, (p, e) in zip(("model alone      ", "300 read by hand ", "both combined    "), estimates(y, f, 300)):
        mark = "contains the truth" if abs(p - y.mean()) < 1.96 * e else "MISSES the truth"
        print(f"   {how} {p:6.1%} ± {1.96 * e:4.1%}   {mark}")
    var_y, var_d = np.var(y), np.var(y - f)
    target = (0.01 / 1.96) ** 2
    print(f"   to be read for ± 1 %: {var_y / target:.0f} by hand alone, {var_d / (target - np.var(f) / N):.0f} with the model's help")
```

**`judge`** gives a confidence from two overlapping bell curves. The larger `quality`, the farther apart they lie. The model assumes that both classes are equally frequent, a typical mistake with rare things.

**`estimates`** contains the three ways. In the third one the sample corrects the systematic error of the model.

**Reading the results.** The model alone gives a precise and wrong number: "the larger the data, the more certain" doesn't hold for systematic errors. The combination corrects this, and with a good model far less has to be read by hand. With a poor model the help vanishes, and it even does harm: then read by hand. That too is a result one can rely on: the formula tells you by itself whether the model is of any use.
:::
