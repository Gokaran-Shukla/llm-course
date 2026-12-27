---
title: "Data: What a Model Is Made Of"
part: Part III · Scale
focus: ★★★ Essential
time: 6 h
summary: Two models with the same architecture and size can differ like day and night, because of their data. Where the text comes from; extraction, language identification and quality filters; removing duplicates with MinHash, derived and built; contamination of tests; the mixture; synthetic data and model collapse; rights and responsibility. Project - a cleaning pipeline for a small dirty corpus.
---

Architectures are published, and training programs too. What the laboratories don't publish is how they made their data. It's the part of the work with the least glamour and the greatest effect.

## 11.1 Where the text comes from

- **The web**: Common Crawl, a free archive with billions of pages. Most of it is rubbish: menus, advertising, spam, copies.
- **Books, articles, encyclopedias**: long, coherent, careful.
- **Program code**: improves not only programming, but logical tasks in general.
- **Conversations and questions**: forums, documentation.
- **Synthetic text**: written by other models.

From raw web pages to the training text often less than 10 % is left. The steps are always similar: extract the text → identify the language → filter → remove duplicates → remove personal data and test questions → mix.

**Filters.** Simple rules catch a lot: too few letters, too many repeated lines, no full stops, a list of forbidden words. More powerful is a small classifier that has learned what good text looks like, for example text that's cited by an encyclopedia, or that a large model judged as "educational". Such a filter can replace many times more raw text. But it also decides *whose* language counts as good.

:::exercise Rules for a filter
Write `keep(page)`: True if (1) there are at least 20 words, (2) at least 70 % of all characters that aren't spaces are letters, (3) no word makes up more than 20 % of all words, and (4) at least half of the lines are different from each other.

```python starter
def keep(page):
    words = page.split()
    letters = sum(c.isalpha() for c in page)
    return len(words) >= 20 and letters / len(page) >= 0.7
```

```python solution
from collections import Counter

def keep(page):
    words = page.lower().split()
    if len(words) < 20:
        return False
    chars = [c for c in page if not c.isspace()]
    if sum(c.isalpha() for c in chars) / len(chars) < 0.7:
        return False
    if Counter(words).most_common(1)[0][1] / len(words) > 0.2:
        return False
    lines = [l.strip() for l in page.splitlines() if l.strip()]
    return len(set(lines)) / len(lines) >= 0.5
```

```python tests
good = "The river rises in the mountains and flows through three countries before it reaches the sea. People have lived on its banks for a very long time."
check(keep(good), "an ordinary sentence")
check(not keep("Home | News | Contact"), "a menu is too short")
check(not keep("$ 12.99 " * 20 + "buy it here today for a very good price"), "too many digits and signs")
check(not keep("cheap " * 10 + "shoes and bags for all of your friends and your family every day"), "one word again and again")
check(not keep("Click here to read more about it\n" * 8 + "The end of this page is here"), "the same line many times")
```

**Line by line.** Each rule catches a typical kind of rubbish. Each also throws away good text: poems with a refrain, tables, lists of formulas. One must look at samples of what was removed, not only at what was kept.
:::

## 11.2 Duplicates

The web is full of copies: licences, news from agencies, whole mirrored sites. Copies waste computing time, and texts that were seen hundreds of times are learned **by heart**, including personal data (Module 24). Removing them measurably improves models.

Exact copies are found with a hash. *Nearly* equal texts are harder: comparing each of a billion pages with each other one would need $10^{18}$ comparisons.

**Similarity.** Cut a text into **shingles** (say, all sequences of 3 words) and compare the sets with Jaccard's index:

$$J(A,B) = \frac{|A\cap B|}{|A\cup B|} .$$

**MinHash** (Broder, 1997). Take a random hash function $h$ and keep only the smallest value of each set, $m(A) = \min_{a\in A}h(a)$. Then

$$P\big(m(A) = m(B)\big) = J(A,B).$$

*Why?* The smallest value of the union $A\cup B$ belongs to a random element of it. The two minima agree exactly if this element lies in both sets, and that has the probability $|A\cap B|/|A\cup B|$. With 100 hash functions, the fraction of agreeing minima estimates $J$ with an error of about 0.05: a text becomes 100 numbers.

**Buckets** (locality-sensitive hashing). Divide the 100 numbers into $b$ bands of $r$ numbers. Two texts are compared only if at least one band agrees completely: the probability is $1-(1-J^r)^b$, a steep step at $J\approx(1/b)^{1/r}$. So nearly all useless comparisons disappear.

:::exercise MinHash
Write `signature(text, n)`: `n` minima for the set of all sequences of 3 words. Use `h(i, s)`, which is given: hash function number i applied to the string s. And `similarity(a, b)`: the fraction of equal entries.

```python starter
import zlib
import numpy as np

def h(i, s):
    return zlib.crc32(f"{i}:{s}".encode())

def signature(text, n=128):
    w = text.lower().split()
    return np.array([h(i, " ".join(w)) for i in range(n)])

def similarity(a, b):
    return float(np.mean(a == b))
```

```python solution
import zlib
import numpy as np

def h(i, s):
    return zlib.crc32(f"{i}:{s}".encode())

def signature(text, n=128):
    w = text.lower().split()
    shingles = {" ".join(w[k:k + 3]) for k in range(len(w) - 2)}
    return np.array([min(h(i, s) for s in shingles) for i in range(n)])

def similarity(a, b):
    return float(np.mean(a == b))
```

```python tests
a = "the old man goes to the river every morning and sits there until the sun is high above the trees"
b = a.replace("old man", "old woman")
c = "a new study shows that sleeping well helps students to remember what they have learned during the day"
S = lambda t: {" ".join(t.split()[k:k + 3]) for k in range(len(t.split()) - 2)}
true = len(S(a) & S(b)) / len(S(a) | S(b))
check(abs(similarity(signature(a), signature(b)) - true) < 0.15, "one word changed: close to the true Jaccard index")
check(similarity(signature(a), signature(a)) == 1.0, "the same text")
check(similarity(signature(a), signature(c)) < 0.05, "different texts")
```

**Line by line.** The minimum is taken over the *shingles*, once for each hash function. The starter hashes the whole text: a single changed word changes everything, so it finds only exact copies.
:::

:::quiz single
Why does one remove near-duplicates with MinHash and buckets instead of comparing all pairs?
- [ ] It's more exact
- [x] The number of pairs grows with the square of the number of texts; with buckets only likely pairs are compared
- [ ] Exact comparison isn't possible for long texts
- [ ] It saves disk space for the texts
> It's less exact. That's the price for making it possible at all.
:::

## 11.3 Contamination

If the questions of a test are in the training text, the test measures memory. This **contamination** happens all the time, since tests are published on the web. Laboratories search for long common sequences (for example 13 words) and remove them. Translated or rephrased questions are hardly found. Be sceptical of results on old, public tests, and compare them with new questions of the same kind (Module 22).

## 11.4 The mixture, and machine-made text

Which share should code, science or other languages have? One trains small models with different mixtures and extrapolates. Rules of thumb: high-quality sources are repeated up to about four times; more hardly helps. The order matters too: the most valuable text at the end.

**Synthetic data** is a large part of today's training: exercises with solutions, rephrased web pages, textbooks written for models. It works when something *checks* it: a program that runs, a calculation that's right, a better model as judge.

Without checking there's a danger. If models learn from the output of models, and so on, rare things disappear in each generation, since a model prefers the probable. The distribution gets narrower: **model collapse** (Shumailov and others, 2023). Here's the effect with nothing but a normal distribution:

```python
import numpy as np

rng = np.random.default_rng(0)
data = rng.normal(0, 1, 2000)
for g in range(6):
    print(f"generation {g}: spread {data.std():.2f}, share beyond 2: {np.mean(abs(data) > 2):.3f}")
    model = rng.normal(data.mean(), data.std(), 4000)                       # the "model" learns mean and spread
    data = model[np.argsort(abs(model - data.mean()))][:3600]               # it prefers what is typical
```

If each generation also gets fresh real data, the effect nearly vanishes.

:::quiz multi
Which measures protect against model collapse?
- [x] Mixing real text into each generation
- [x] Checking synthetic examples, for example by running the programs
- [ ] A larger model
- [x] Marking or recognising machine-made pages on the web
> Size doesn't help if the information isn't in the data any more.
:::

## 11.5 Rights and responsibility

Much of the text belongs to somebody. Whether training on it is allowed is being fought out in courts, with different results in different countries. Independent of the law there are questions of fairness: authors who weren't asked, people whose data are in it, workers who sort terrible content for little money, and languages that hardly occur. A **data sheet** should at least say what's in the data, how it was filtered, and what's known to be missing.

## Challenge questions

1. **The filter's taste.** A classifier learns "good" text from pages that an English encyclopedia links to. What's systematically lost?

:::answer Answer
Everything that isn't written like an encyclopedia's sources: dialects and African American or Indian English, oral stories, forums with practical knowledge, texts by young people, religious and everyday topics of cultures that are weakly represented there. Studies have found that such filters remove texts by certain groups more often. The model then understands these people less well. One can train the classifier on several kinds of good text, filter each source by its own standards, and measure what's removed.
:::

2. **Quality or quantity?** You can have 100 billion tokens of excellent text or 5 trillion of average text for a model with 7 billion parameters. What do you do?

:::answer Answer
Use both. 100 billion tokens are only 14 per parameter; repeated many times, the model would learn them by heart. The large part supplies breadth: words, facts, languages. Then finish with the excellent part, repeated a few times. And use the excellent text to train a filter that finds the best fifth of the 5 trillion.
:::

## Plan your project: clean a small web

Build a "dirty web" from stories: exact copies, copies with small changes, menus, spam. Clean it with filter and MinHash with buckets, and count what remains.

**What to build.** (1) The generator, with a label for each page. (2) Filter. (3) Signatures and buckets. (4) A report: how much rubbish was found, how much good text was lost, and how many comparisons were saved.

**Milestones.** Nearly all copies found with a small fraction of the comparisons.

:::answer Full solution with line-by-line explanation
```python
import zlib
import numpy as np
from collections import Counter, defaultdict
from tinyllm import stories

rng = np.random.default_rng(0)
sent = [s for s in stories(4000, 0)]
pages, label = [], []
def add(t, l):
    pages.append(t); label.append(l)
for k in range(300):                                                   # 300 originals of about 40 words
    page = " ".join(sent[4 * k:4 * k + 4])
    add(page, "original")
    if k % 3 == 0:
        add(page, "exact copy")
    if k % 3 == 1:
        w = page.split()
        w[int(rng.integers(len(w)))] = "indeed"
        add(" ".join(w), "near copy")
for k in range(60):
    add("Home | News | Contact | Login", "rubbish")
    add("cheap " * 12 + "shoes for you and all of your friends today and tomorrow", "rubbish")

def keep(p):
    w = p.lower().split()
    return len(w) >= 20 and Counter(w).most_common(1)[0][1] / len(w) <= 0.25

n, bands = 60, 15
def signature(p):
    w = p.lower().split()
    s = [" ".join(w[k:k + 3]).encode() for k in range(len(w) - 2)]
    base = np.array([zlib.crc32(x) for x in set(s)], dtype=np.uint64)
    a, b = np.arange(1, 2 * n, 2, dtype=np.uint64) * np.uint64(2654435761), np.arange(n, dtype=np.uint64) * np.uint64(40503)
    return ((base[:, None] * a + b) % np.uint64(4294967291)).min(0)

alive = [i for i in range(len(pages)) if keep(pages[i])]
sig = {i: signature(pages[i]) for i in alive}
buckets = defaultdict(list)
removed, compared = set(), 0
for i in alive:
    r = n // bands
    keys = [(b, tuple(sig[i][b * r:b * r + r])) for b in range(bands)]
    for j in sorted({j for k in keys for j in buckets[k]}):
        compared += 1
        if np.mean(sig[i] == sig[j]) > 0.6:
            removed.add(i)
            break
    if i not in removed:
        for k in keys:
            buckets[k].append(i)

final = [i for i in alive if i not in removed]
print("before:", dict(Counter(label)))
print("after: ", dict(Counter(label[i] for i in final)))
print(f"comparisons: {compared} instead of {len(alive) * (len(alive) - 1) // 2}")
```

**The generator** marks each page. In real life one doesn't have labels, and must look at samples.

**`signature`** uses 60 simple hash functions of the form $(ax+b)\bmod p$ on the checksum of each shingle: much faster than calling a hash function 60 times.

**The buckets.** 15 bands of 4 numbers. The step lies at $(1/15)^{1/4}\approx0.5$. A page is compared only with those that share a whole band.

**Reading the results.** The rubbish is gone, the exact copies too, and nearly all near copies. If a few originals are missing, look at them: our small world has few words, so different pages can really be similar. On the web the same method works on billions of pages, distributed over thousands of machines.
:::
