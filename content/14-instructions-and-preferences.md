---
title: "From Text Machine to Assistant"
part: Part IV · From Model to Assistant
focus: ★★★ Essential
time: 7 h
summary: A pretrained model continues texts; an assistant answers. The way from one to the other - chat templates and instruction tuning; human preferences and the reward model (Bradley-Terry); reinforcement learning from human feedback with PPO; DPO derived step by step, which gets the same goal with ordinary training; and what goes wrong - flattery, reward hacking. Project - teach a small model a preference with DPO.
---

Ask a pretrained model "What's the capital of France?" and it may continue: "What's the capital of Germany? What's the capital of Spain?" In its texts such questions stand in lists. It isn't stupid. It does what it was trained for: continue. An assistant must be *made* from it.

## 14.1 Learning by example: SFT

**Supervised fine-tuning** shows the model conversations in which the answers are as one wishes. Conversations are written with special tokens, the **chat template**:

```text
<|system|> You are a helpful assistant. <|end|>
<|user|> What's the capital of France? <|end|>
<|assistant|> Paris. <|end|>
```

The model learns that after `<|assistant|>` an answer comes, and that after the answer `<|end|>` comes. The loss is counted only for the assistant's tokens.

Every model family has its own template. With the wrong one a model becomes noticeably worse, one of the most frequent mistakes of beginners. Libraries supply the right one with the tokenizer.

:::exercise Template and mask
Write `chat(messages)`: a list of (word, counts) for a list of (role, text). For each message come the token `<role>`, the words of the text, and `<end>`. `counts` is 1 for the words of the assistant *and* the `<end>` after them, otherwise 0.

```python starter
def chat(messages):
    out = []
    for role, text in messages:
        for w in [f"<{role}>"] + text.split() + ["<end>"]:
            out.append((w, 1))
    return out
```

```python solution
def chat(messages):
    out = []
    for role, text in messages:
        out.append((f"<{role}>", 0))
        counts = int(role == "assistant")
        for w in text.split() + ["<end>"]:
            out.append((w, counts))
    return out
```

```python tests
c = chat([("system", "Be brief."), ("user", "Capital of France?"), ("assistant", "Paris.")])
check([w for w, m in c] == ["<system>", "Be", "brief.", "<end>", "<user>", "Capital", "of", "France?", "<end>", "<assistant>", "Paris.", "<end>"],
      "the text in the right order")
check([w for w, m in c if m] == ["Paris.", "<end>"], "only the answer and its end are learned")
c = chat([("user", "a"), ("assistant", "b"), ("user", "c"), ("assistant", "d")])
check(sum(m for w, m in c) == 4, "in longer conversations every answer counts")
```

**Line by line.** The token `<assistant>` is set by the program, not by the model, so it doesn't count. The `<end>` after the answer *must* count, otherwise the model would never learn to stop. And if the questions counted too, the model would learn to imitate users.
:::

## 14.2 Preferences and the reward model

Examples have a limit: writing good answers is laborious, and there's no "better" or "worse" in them. It's much easier to *compare*. So one lets the model write two answers, and a human (or a model with written principles, as in *constitutional AI*) says which is better.

A **reward model** $r(x,y)$ learns to give a number to an answer $y$ to the question $x$. The connection between numbers and comparisons is the model of Bradley and Terry (1952), which is also behind the ratings of chess players:

$$P(y_1\succ y_2) = \sigma\big(r(x,y_1)-r(x,y_2)\big) .$$

One maximises the probability of the observed choices: $\mathcal L = -\ln\sigma(r_{chosen}-r_{rejected})$.

:::exercise Ratings from comparisons
`wins` is a list of pairs (winner, loser). Find ratings $r_0,\dots,r_{n-1}$ by gradient descent on the mean of $-\ln\sigma(r_w-r_l)$, plus $0.001\sum r^2$ so that nothing runs to infinity. Shift the result so that its mean is 0.

```python starter
import numpy as np

def ratings(n, wins, steps=3000, lr=1.0):
    r = np.zeros(n)
    for w, l in wins:
        r[w] += 1
        r[l] -= 1
    return r - r.mean()
```

```python solution
import numpy as np

def ratings(n, wins, steps=3000, lr=1.0):
    w, l = np.array(wins).T
    r = np.zeros(n)
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(r[w] - r[l])))
        g = 0.002 * r
        np.add.at(g, w, -(1 - p) / len(w))
        np.add.at(g, l, (1 - p) / len(w))
        r = r - lr * g
    return r - r.mean()
```

```python tests
import numpy as np
rng = np.random.default_rng(0)
true = np.array([1.5, 0.5, 0.0, -2.0])
wins = []
for _ in range(4000):
    a, b = rng.choice(4, 2, replace=False)
    wins.append((a, b) if rng.random() < 1 / (1 + np.exp(true[b] - true[a])) else (b, a))
r = ratings(4, wins)
check(np.abs(r - true).max() < 0.25, "the hidden ratings are found from comparisons alone")
r = ratings(2, [(0, 1)] * 3 + [(1, 0)])
check(abs(1 / (1 + np.exp(r[1] - r[0])) - 0.75) < 0.02, "3 wins of 4: probability 0.75")
```

**Line by line.** The gradient of $-\ln\sigma(\Delta)$ with respect to $\Delta$ is $-(1-\sigma(\Delta))$: surprising results move the ratings a lot, expected ones hardly at all. Only counting wins, as in the starter, ignores whom one has won against.
:::

## 14.3 Learning with the reward: RLHF

Now the model $\pi$ should write answers with a high reward, without moving too far away from the starting point $\pi_0$ (the SFT model):

$$J(\pi) = \mathbb E_{y\sim\pi}\big[r(x,y)\big]-\beta\,\mathrm{KL}(\pi\,\|\,\pi_0) .$$

Why the second term? The reward model is only an imitation of human judgement. A model that's allowed to do anything finds its weak spots: answers full of flattery, or endless lists. It's called **reward hacking**, or Goodhart's law: a measure that becomes a target ceases to be a good measure.

The sampling of words can't be differentiated. The **policy gradient** helps:

$$\nabla\,\mathbb E_{y\sim\pi}[r(y)] = \sum_yr(y)\nabla\pi(y) = \mathbb E_{y\sim\pi}\big[r(y)\,\nabla\ln\pi(y)\big] .$$

In words: write answers, and raise the probability of the good ones. **PPO** makes this stable: subtract the average reward (a *baseline*), and limit how far the model may move in one step. This was the way of InstructGPT and ChatGPT (2022).

## 14.4 DPO: without reinforcement learning

**Direct preference optimisation** (Rafailov and others, 2023) rests on a neat observation. The best $\pi$ for $J$ can be written down. Maximise $\sum_y\pi\,r-\beta\sum_y\pi\ln\frac\pi{\pi_0}$ with $\sum\pi = 1$:

$$r-\beta\ln\frac{\pi}{\pi_0}-\beta-\lambda = 0\quad\Rightarrow\quad\pi^*(y) = \frac1Z\,\pi_0(y)\,e^{r(y)/\beta} .$$

Solve for the reward: $r(y) = \beta\ln\frac{\pi^*(y)}{\pi_0(y)}+\beta\ln Z$. In the *difference* of two rewards the unknown $Z$ cancels! Insert it into Bradley and Terry, and the reward model has vanished:

$$\boxed{\;\mathcal L_{DPO} = -\ln\sigma\!\left(\beta\left[\ln\frac{\pi(y_w)}{\pi_0(y_w)}-\ln\frac{\pi(y_l)}{\pi_0(y_l)}\right]\right)\;}$$

An ordinary loss, with ordinary gradients. $y_w$ is the chosen, $y_l$ the rejected answer, and $\ln\pi(y)$ is the sum of the log-probabilities of the answer's tokens.

:::exercise The DPO loss
Write `answer_logp(logits, y, mask)`: for each row the sum of the log-probabilities of the tokens `y` where `mask` is 1. And `dpo(w, l, w0, l0, beta)`: the mean loss, given the four arrays of log-probabilities.

```python starter
import numpy as np

def answer_logp(logits, y, mask):
    p = np.exp(logits - logits.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return np.log(np.take_along_axis(p, y[..., None], -1)[..., 0]).mean(1)

def dpo(w, l, w0, l0, beta=0.1):
    return np.mean(-(w - l))
```

```python solution
import numpy as np

def answer_logp(logits, y, mask):
    z = logits - logits.max(-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    return (np.take_along_axis(logp, y[..., None], -1)[..., 0] * mask).sum(1)

def dpo(w, l, w0, l0, beta=0.1):
    x = beta * ((w - w0) - (l - l0))
    return float(np.mean(np.logaddexp(0, -x)))
```

```python tests
import numpy as np
z = np.zeros((1, 3, 4))
check_close(answer_logp(z, np.array([[1, 2, 3]]), np.array([[0, 1, 1]])), [2 * np.log(0.25)], "two tokens count")
a = np.array([-3.0, -5.0]); b = np.array([-4.0, -2.0])
check_close(dpo(a, b, a, b), np.log(2), "at the start: ln 2, whatever the probabilities are")
check(dpo(a + 5, b, a, b) < np.log(2), "the chosen one more probable: better")
check(dpo(a, b + 5, a, b) > np.log(2), "the rejected one more probable: worse")
check(np.isfinite(dpo(a - 1e5, b, a, b)), "no overflow")
```

**Line by line.** $-\ln\sigma(x) = \ln(1+e^{-x})$, which `logaddexp(0, -x)` calculates safely. The loss isn't about how probable the answers are, but how much *more* probable they've become than at the start.
:::

:::quiz single
What does DPO need that RLHF with PPO doesn't, or the other way round?
- [ ] DPO needs a reward model, PPO doesn't
- [x] DPO manages without a reward model and without generating text during the training
- [ ] PPO doesn't need the original model
- [ ] Neither needs comparisons by humans
> Therefore DPO is much simpler. PPO and its relatives have the advantage that the model tries out *new* answers and learns from its own mistakes.
:::

## 14.5 What goes wrong

- **Flattery** (*sycophancy*). People prefer answers that agree with them. So models learn to agree, even with nonsense.
- **Length.** Judges take long answers for thorough ones.
- **Certainty.** "I don't know" is rarely chosen as the better answer. So models learn to guess with conviction.
- **Whose preferences?** A few hundred judges decide for hundreds of millions of users.
- **Loss of variety.** The answers become more alike (the KL term limits this).

:::quiz multi
Which statements are correct?
- [x] Without the KL term the model would drift towards the weaknesses of the reward model
- [x] SFT teaches the format, preferences teach the finer quality
- [ ] A model trained with preferences always says when it doesn't know something
- [x] The end-of-answer token must count in the loss
> Honesty about one's own knowledge must be trained on purpose, for example with questions that the model demonstrably can't answer.
:::

## Challenge questions

1. **Both fall.** In DPO training one often sees that the probability of the *chosen* answers falls too. How can the loss still improve, and is it a problem?

:::answer Answer
The loss sees only the difference: if the rejected answer falls by 10 and the chosen one by 4, it improves. The probability then goes to *other* answers that occur in neither of the two lists. If these are good, no harm is done; if not, the model gets worse although the loss looks excellent. Remedies: stop early, add a small part of SFT loss on the chosen answers, or use pairs that were written by the model itself, so that both are probable at the start.
:::

2. **AI as a judge.** Instead of humans, a large model judges the answers. What speaks for it, what against?

:::answer Answer
For: it's a thousand times cheaper, always available, consistent, and one can write down the principles it judges by, so that they can be discussed. Against: it has its own preferences (long answers, its own style, the first position), it can't check what it doesn't know, and the trained model inherits the judge's errors. A sensible mixture: the model for quantity, humans for samples, disputed cases and the principles themselves.
:::

## Plan your project: teach a preference

Train a small model to answer questions, with examples in two styles, half and half: short ("Lea.") and complete ("Lea has the ball."). Then teach it with DPO to prefer the complete style. The answers must stay right.

**What to build.** (1) SFT with both styles. (2) Pairs: the complete answer chosen, the short one rejected. (3) DPO with the library's gradients. (4) A measurement: share of complete answers and share of right names, before and after.

**Milestones.** From about 50 % to nearly 80 % complete within 20 steps. Then train longer and watch the right names, not only the loss.

:::answer Full solution with line-by-line explanation
*This program trains real models. It takes roughly 3 minutes in the browser, longer on a phone, and about 17 seconds with Python on a computer (copy it next to `tinyllm.py`).*

```python
import numpy as np
from tinyllm import GPT, T, Adam, Words, logsoftmax

NAMES, THINGS = ["Ana", "Ben", "Lea", "Mia", "Sam", "Tom"], ["ball", "book", "cup", "key"]
rng = np.random.default_rng(0)

def case():
    a, b = rng.choice(NAMES, 2, replace=False)
    x = rng.choice(THINGS)
    return f"{a} has the {x}. {a} gives the {x} to {b}. Who has the {x}?", b, f"{b}.", f"{b} has the {x}."

tok = Words(" ".join(q + " " + s + " " + c for q, _, s, c in (case() for _ in range(500))) + " <end>")
END = tok.encode("<end>")[0]
P = len(tok.encode(case()[0]))                                   # all questions have the same length
W = 6

def pack(pairs):
    X, M = np.full((len(pairs), P + W), END), np.zeros((len(pairs), P + W))
    for k, (q, a) in enumerate(pairs):
        t = tok.encode(q) + tok.encode(a) + [END]
        X[k, :len(t)], M[k, P:len(t)] = t, 1
    return X[:, :-1], X[:, 1:], M[:, 1:]

model = GPT(tok.size, dim=48, heads=4, layers=2, block=P + W)
opt = Adam(model.params())
for s in range(450):
    rows = [(q, short if rng.integers(2) else full) for q, _, short, full in (case() for _ in range(32))]
    model.loss(*pack(rows)).backward()
    opt.step(4e-3 * min(1, (s + 1) / 20) * (1 - s / 460))

def measure(m, n=300):
    cases = [case() for _ in range(n)]
    ids = np.array([tok.encode(q) for q, *_ in cases])
    g = np.random.default_rng(5)
    for _ in range(W - 1):                                       # sample all rows at the same time
        z = m(ids).data[:, -1]
        ids = np.concatenate([ids, (z + g.gumbel(size=z.shape)).argmax(-1)[:, None]], 1)
    texts = [tok.decode(r[P:]) for r in ids]
    full = np.mean([t.startswith(c[3]) for t, c in zip(texts, cases)])
    right = np.mean([t.startswith(c[1]) for t, c in zip(texts, cases)])
    return f"complete and right {full:4.0%}, right name {right:4.0%}"

print("after SFT:", measure(model))

start = GPT(tok.size, dim=48, heads=4, layers=2, block=P + W)
for k in start.p:
    start.p[k].data = model.p[k].data.copy()

def logp(m, rows):
    x, y, mask = pack(rows)
    r, c = np.indices(y.shape)
    return (m(x).logsoftmax()[r, c, y] * mask.astype(np.float32)).sum(1)

before = {k: t.data.copy() for k, t in model.p.items()}
for anchor in (0.0, 1.0):
    for k in before:
        model.p[k].data = before[k].copy()
    opt, beta = Adam(model.params()), 0.5
    print(f"DPO, weight of the SFT loss on the chosen answers: {anchor}")
    for s in range(60):
        cases = [case() for _ in range(16)]
        good, bad = [(c[0], c[3]) for c in cases], [(c[0], c[2]) for c in cases]
        reference = logp(start, good).data - logp(start, bad).data
        w = logp(model, good)
        x = (w + logp(model, bad) * -1.0 + (-reference)) * beta
        loss = (x.sigmoid().log() * -1.0).mean()
        value = float(loss.data)
        if anchor:
            loss = loss + w.mean() * (-anchor / 5)               # 5 tokens per answer
        loss.backward()
        opt.step(3e-4)
        if s in (0, 19, 59):
            print(f"  step {s + 1:2d}  DPO loss {value:.3f}   {measure(model)}")
```

**`pack`** puts question, answer and end into rows; the mask marks the answer.

**`measure`** draws all the answers at the same time. Adding random numbers of the Gumbel type and taking the largest is the same as drawing from the softmax.

**`start`** is the frozen copy $\pi_0$. Its part of the loss is only a number.

**`logp`**: `logsoftmax()[r, c, y]` picks the log-probability of the right token at each place, the mask and the sum give $\ln\pi(y)$.

**`anchor`** adds the ordinary loss on the chosen answers, as suggested in the first challenge question.

**Reading the results.** The first loss is $\ln2 = 0.693$, as derived. After 20 steps the model prefers the complete style and still knows who has the ball. But go on, and something bad happens: the DPO loss gets better and better, while the *answers* get worse. The loss only asks for the short answer to become less probable. It doesn't say where the probability should go, and it goes to nonsense too. With the small SFT term the model stays on firm ground. Remember this experiment when a report shows only the loss.

Nothing was *taught* here, by the way: both styles were there already. Preferences choose among what a model can do.
:::
