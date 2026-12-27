---
title: "Capstone: An Assistant from Scratch"
part: Part VI · Understanding and Judging
focus: ★★★ Essential
time: 12 h
summary: Everything together in one program of about 150 lines - clean the data, train the tokenizer and the model, teach it to answer, give it a tool, measure it with error bars, make it smaller, and write its data sheet. Then the way on - how to repeat the same with a real model on a graphics card, and what to read.
---

You've built all the parts. Now you put them together: a small assistant for the world of our stories. It's tiny, but it goes through all the stages that a large one goes through too. Nothing in it is a black box to you.

$$\text{data}\to\text{tokens}\to\text{pretraining}\to\text{instruction tuning}\to\text{tool}\to\text{evaluation}\to\text{quantisation}\to\text{use}$$

## 27.1 The specification

Before the first line of code, write down what the thing should be able to do, what it shouldn't, and how you'll check that:

| Ability | Test | Goal |
|---|---|---|
| "Who has the key?" | 150 new questions | ≥ 95 % |
| "Where is Lea?" | 150 new questions | ≥ 95 % |
| "What is 17 plus 25?" | 150 new problems, with the tool | ≥ 95 % |
| refuse what it can't know | 150 questions without an answer | ≥ 95 % says "I don't know." |
| 6-bit version | the same tests | loses at most 2 % |

The fourth line is the most important one. A model that's never taught to say "I don't know" will always answer *something*. (Think of Module 22.)

:::exercise The scorer
Write `score(results)`: `results` is a list of (kind, answer, right answer). Return a dictionary kind → (fraction right, half width of the 95 % interval by the **Wilson** formula, which also works near 0 and 1): with $z = 1.96$, half width $= \frac{z}{1+z^2/n}\sqrt{\frac{p(1-p)}n+\frac{z^2}{4n^2}}$. Answers are compared after removing outer spaces.

```python starter
def score(results):
    right = sum(a == r for k, a, r in results)
    return {"all": (right / len(results), 0.0)}
```

```python solution
from math import sqrt

def score(results):
    z, groups = 1.96, {}
    for kind, a, r in results:
        groups.setdefault(kind, []).append(a.strip() == r.strip())
    out = {}
    for kind, v in groups.items():
        n, p = len(v), sum(v) / len(v)
        out[kind] = (p, z / (1 + z * z / n) * sqrt(p * (1 - p) / n + z * z / (4 * n * n)))
    return out
```

```python tests
r = score([("who", "Lea.", "Lea."), ("who", " Tom. ", "Tom."), ("who", "Ana.", "Ben."), ("sum", "42.", "42.")])
check_close(r["who"][0], 2 / 3, "each kind counted by itself", tol=1e-9)
check(r["sum"][0] == 1.0 and r["sum"][1] > 0.3, "one of one right isn't a proof")
p, h = score([("x", "a", "a")] * 150)["x"]
check(0.005 < h < 0.02, "150 of 150: still not exactly 100 %")
p, h = score([("x", "a", "a")] * 50 + [("x", "a", "b")] * 50)["x"]
check_close(h, 0.0962, "in the middle nearly the usual formula", tol=1e-3)
```

**Line by line.** An average over all kinds would hide that the model calculates perfectly and never admits ignorance. The usual formula $\sqrt{p(1-p)/n}$ gives an uncertainty of zero for 150 of 150: obviously wrong.
:::

## 27.2 Decisions

**Tokens.** Whole words suffice for our world; numbers are cut into digits, so that the model can copy numbers it has never seen (Module 2).

**Data.** Stories for the pretraining, 20 000 of them. For the instruction tuning, questions of four kinds. The questions without an answer must look *just like* the others: "Lea has the key. Who has the cup?"

**The tool.** Sums are done by the program (Module 21).

**Sizes.** The rule from Module 10: about 20 tokens per parameter would be ideal. We've less time, and train briefly.

:::quiz single
The refusals make up 25 % of the training examples. What would probably happen with 90 %?
- [ ] The model would be more honest and otherwise the same
- [x] It would refuse too often, even where it knows the answer
- [ ] It would learn to calculate faster
- [ ] Nothing
> The proportions in the data become habits of the model. Too much caution is a mistake too, and must be measured as such.
:::

## Plan your project: the assistant

Write the complete program: data, tokenizer, pretraining, instruction tuning, tool loop, evaluation, quantisation, and a short dialogue.

**What to build.** All the stages above. Try it yourself first, stage by stage, with a test after each one. It's a matter of some evenings.

**Milestones.** After the pretraining: correct stories. After the tuning: the table of section 27.1 fulfilled, or nearly so, and you know *why* not where it isn't.

:::answer Full solution with line-by-line explanation
*This program trains real models. It takes roughly 4 minutes in the browser, longer on a phone, and about 24 seconds with Python on a computer (copy it next to `tinyllm.py`).*

```python
import re
import numpy as np
from math import sqrt
from tinyllm import GPT, Adam, stories, train

NAMES, THINGS = ["Ana", "Ben", "Lea", "Mia", "Sam", "Tom"], ["ball", "book", "cup", "hat", "key", "map"]
PLACES = ["garden", "kitchen", "library", "station"]
rng = np.random.default_rng(0)

# ---------- 1. tokens: words and signs, numbers in single digits
split = lambda s: re.findall(r"<\w+>|[A-Za-z']+|\d|[^\w\s]", s)
def join(tokens):
    s = ""
    for t in tokens:
        glue = not s or t in ".?,>" or (t.isdigit() and s[-1].isdigit())
        s += t if glue else " " + t
    return s

# ---------- 2. data
def task():
    kind = ["who", "where", "sum", "unknown"][rng.integers(4)]
    a, b, c = rng.choice(NAMES, 3, replace=False)
    x, y = rng.choice(THINGS, 2, replace=False)
    p, q = rng.choice(PLACES, 2, replace=False)
    if kind == "who":
        if rng.integers(2):
            return kind, f"{a} has the {x}. {a} gives the {x} to {b}. Who has the {x}?", f"{b}."
        return kind, f"{a} has the {x}. {b} has the {y}. Who has the {y}?", f"{b}."
    if kind == "where":
        return kind, f"{a} is in the {p}. {a} goes to the {q}. Where is {a}?", f"In the {q}."
    if kind == "sum":
        m, n = rng.integers(2, 100, 2)
        return kind, f"What is {m} plus {n}?", f"{m + n}."
    if rng.integers(2):
        return kind, f"{a} has the {x}. {b} is in the {p}. Who has the {y}?", "I don't know."
    return kind, f"{a} is in the {p}. {b} has the {x}. Where is {b}?", "I don't know."

def example():
    kind, q, r = task()
    parts = [(f"<user> {q} <bot>", 0)]
    if kind == "sum":
        m, n = re.findall(r"\d+", q)
        parts += [(f"<call> {m} + {n} <end>", 1), (f"<result> {int(m) + int(n)} <bot>", 0)]
    return parts + [(f"{r} <end>", 1)]

corpus = sorted(set(stories(20000, 0)))                                       # without duplicates
rng.shuffle(corpus)
seen = " <end> ".join(corpus)
vocab = sorted(set(split(seen)) | {t for _ in range(2000) for s, _ in example() for t in split(s)} | set("0123456789"))
idx = {t: i for i, t in enumerate(vocab)}
enc = lambda s: [idx[t] for t in split(s)]
print(f"{len(corpus)} different stories, vocabulary {len(vocab)}")

# ---------- 3. pretraining
W = 44
model = GPT(len(vocab), dim=48, heads=4, layers=2, block=W)
losses = train(model, np.array(enc(seen)), steps=350)
print(f"pretraining: {model.n_params()} parameters, loss {np.mean(losses[-20:]):.3f}")

# ---------- 4. instruction tuning
def pack(n):
    X, M = np.full((n, W + 1), idx["<end>"]), np.zeros((n, W + 1))
    for k in range(n):
        t, m = [], []
        for s, counts in example():
            e = enc(s)
            t += e; m += [counts] * len(e)
        X[k, :len(t)], M[k, :len(t)] = t, m
    return X[:, :-1], X[:, 1:], M[:, 1:]

opt, STEPS = Adam(model.params()), 700
for s in range(STEPS):
    model.loss(*pack(24)).backward()
    opt.step(3e-3 * min(1, (s + 1) / 20) * (1 - s / (STEPS + 10)))

# ---------- 5. the loop with the tool
def write(m, ids):
    cache, new, feed = {}, [], ids
    while len(ids) + len(new) < W:
        t = int(m([feed], cache).data[0, -1].argmax())
        new.append(t)
        feed = [t]
        if vocab[t] == "<end>":
            break
    return new

def ask(m, question, show=False):
    ids = enc(f"<user> {question} <bot>")
    for _ in range(3):
        new = write(m, ids)
        text = [vocab[t] for t in new if vocab[t] != "<end>"]
        if text[:1] != ["<call>"]:
            return join(text)
        call = "".join(text[1:])
        ok = re.fullmatch(r"(\d+)\+(\d+)", call)                                # check the arguments
        result = int(ok[1]) + int(ok[2]) if ok else "error"
        if show:
            print(f"      [the program calculates {call} = {result}]")
        if not ok:
            return "error"
        ids = ids + new + enc(f"<result> {result} <bot>")
    return "error"

# ---------- 6. evaluation
def evaluate(m, n=600):
    global rng
    keep, rng = rng, np.random.default_rng(99)                                  # always the same new questions
    groups = {}
    for _ in range(n):
        kind, q, r = task()
        groups.setdefault(kind, []).append(ask(m, q) == r)
    rng = keep
    out = []
    for kind in ("who", "where", "sum", "unknown"):
        v = groups[kind]; k = len(v); p = sum(v) / k; z = 1.96
        out.append(f"{kind} {p:.1%} ± {z / (1 + z * z / k) * sqrt(p * (1 - p) / k + z * z / 4 / k / k):.1%}")
    return ",  ".join(out)
print("full precision:", evaluate(model))

# ---------- 7. quantisation
small, bits = GPT(len(vocab), dim=48, heads=4, layers=2, block=W), 6
for k, t in model.p.items():
    w = t.data
    if w.ndim == 2:
        s = np.abs(w).max(1, keepdims=True) / (2 ** (bits - 1) - 1)
        w = np.round(w / s) * s
    small.p[k].data = w.astype(np.float32)
print(f"{bits} bits:        ", evaluate(small))

# ---------- 8. use
for q in ("Mia has the map. Mia gives the map to Ben. Who has the map?", "Tom is in the garden. Tom goes to the library. Where is Tom?",
          "What is 68 plus 57?", "Lea has the cup. Sam is in the kitchen. Who has the hat?"):
    print("you:", q)
    print("bot:", ask(small, q, show=True))
```

**1. Tokens.** The regular expression recognises tags, words, single digits and signs. `join` puts them together again.

**2. Data.** Four kinds of task in equal parts. Each story occurs only once. `example` marks what the model has to produce (1) and what comes from others (0): question and tool result.

**3. and 4. Training.** The same function as in Module 6, then the same loop with a mask.

**5. The tool.** If an answer begins with `<call>`, the program checks its form, calculates, and lets the model go on writing with the result in the text. At most three rounds. `write` uses the KV cache.

**6. Evaluation.** A generator of its own with a fixed start gives the same new questions each time, so that full precision and 6 bits are compared in a fair way.

**7. and 8.** The version with 6 bits passes the same tests and is used for the dialogue.

**Reading the results.** Compare with the table in section 27.1. If one line misses its goal, look at the wrong answers one by one: that's where the next improvement comes from, not from a larger model.
:::

## 27.3 The data sheet

Whoever hands on a model describes it. For ours: *Purpose*: teaching. *Data*: 20 000 generated stories, English, invented; no personal data. *Abilities and test results*: the table above. *Known weaknesses*: knows six names; other kinds of question lead to senseless answers with a confident tone; numbers above 99 untested. *Not intended for*: anything else. Write such a sheet for everything you publish. It's the most honest part of the work.

## 27.4 The way on

**The same thing in real size.** With PyTorch and a rented graphics card:

1. Rewrite Module 5 in PyTorch: about 200 lines. Check it by loading the weights of GPT-2 and comparing the outputs.
2. Train a model with 10 to 100 million parameters on a few billion tokens of filtered web text. One card, a day or two.
3. Take an open model with 1 to 8 billion parameters and adapt it with LoRA to a task of your own (Module 13).
4. Write 100 test cases *before* you start (Module 22).

**Staying up to date.** Details change monthly, the foundations slowly. When a new method appears, ask four questions: Which cost does it reduce (computing, memory, data, people's work)? Compared with what, and was that baseline well tuned? How large is the uncertainty? What does it make worse?

:::quiz multi
What have you learned in this course that will probably still hold in ten years?
- [x] How to measure whether a system is any good, with uncertainty
- [ ] Which model is the best at the moment
- [x] That predicting is a way to understanding, and where it ends
- [x] That data, not architecture, make most of the difference
> The second one was out of date before you got here.
:::

## Challenge questions

1. **Extend it.** Give your assistant one more ability that needs *two* tool calls one after the other, for example "What is 12 plus 30 plus 9?". What has to change?

:::answer Answer
The training examples: call, result, second call *using the first result*, result, answer. The loop already allows three rounds. The window may have to be longer. Then the interesting question: does the model also manage four summands, although it has only seen three? Mostly not at first. With training examples of different lengths it learns the rule "as long as there's a number left, call again". Such generalisation to greater length must always be tested, never assumed.
:::

2. **Looking back.** Which single idea of this course explains most? Choose, and give your reasons.

:::answer Answer
There's no right answer, but good candidates. *Predict the next token*: whoever can do that perfectly must know everything that the text depends on. *Attention as a soft lookup*: one mechanism for reference, copying, and learning from the context. *Scaling laws*: improvement can be planned. *The text as working memory*: thinking, tools and agents all follow from it. Or the sober one: *measure*, because everything here sounds convincing, including the mistakes.
:::
