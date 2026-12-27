---
title: "Thinking Longer: Reasoning and Reinforcement Learning"
part: Part IV · From Model to Assistant
focus: ★★★ Essential
time: 7 h
summary: A model that writes down its steps can solve what it can't answer at once. Why - each written token is another pass through the network. Chain of thought, majority votes and their mathematics, verifiers; learning to reason with reinforcement learning and checkable rewards (GRPO); thinking time as a new axis of scaling; and whether the written thoughts are the real ones. Project - an experiment on steps, and reinforcement learning from scratch.
---

How much is $17\cdot24$? You probably calculate $17\cdot20+17\cdot4$. A language model has the same difficulty: one pass through the network is a fixed amount of calculation, no matter how hard the question is. But it can *write*. And every written word is another pass, which can build on the previous ones.

## 15.1 Chain of thought

In 2022 it was discovered (Wei and others) that large models solve word problems far better if the examples in the prompt show the *way* to the answer, or simply if one adds "Let's think step by step".

Here's the effect at the smallest scale. The task: add six digits and give the last digit of the sum. One model answers at once, the other writes all the partial sums. Same architecture, same number of training steps:

```python
import numpy as np
from tinyllm import GPT, Adam

rng = np.random.default_rng(0)
def tasks(n, steps):
    d = rng.integers(0, 10, (n, 6))
    s = d.cumsum(1) % 10
    return np.concatenate([d, np.full((n, 1), 10), s if steps else s[:, -1:]], 1)      # token 10 is "="

for steps in (False, True):
    m = GPT(11, dim=48, heads=4, layers=2, block=16)
    opt = Adam(m.params())
    for k in range(600):
        a = tasks(32, steps)
        mask = np.zeros((32, a.shape[1] - 1)); mask[:, 6:] = 1
        m.loss(a[:, :-1], a[:, 1:], mask).backward()
        opt.step(4e-3 * min(1, (k + 1) / 20) * (1 - k / 620))
    t = tasks(300, steps)
    ids = t[:, :7]
    while ids.shape[1] < t.shape[1]:
        ids = np.concatenate([ids, m(ids).data[:, -1].argmax(-1)[:, None]], 1)
    print(f"{'with intermediate steps' if steps else 'answer at once':24s} right: {np.mean(ids[:, -1] == t[:, -1]):.0%}")
```

The model without steps guesses: 10 % is chance. The other one makes hardly any mistakes. Each step is easy: last sum plus next digit. **The text is the working memory.**

:::quiz single
Why does writing intermediate steps help a transformer?
- [ ] It gets more parameters
- [x] Each new token allows another pass, which can use the results written before
- [ ] The temperature falls
- [ ] It looks up the solution in the training data
> A fixed number of layers can do only a fixed number of dependent steps. With text as memory this limit disappears.
:::

## 15.2 Many attempts

**Self-consistency** (Wang and others, 2022): let the model solve the problem 20 times with temperature, and take the most frequent answer. Wrong ways lead to *different* wrong answers, right ones to the same.

**Best of n with a verifier**: a program (tests, a calculator, a proof checker) or a trained model picks out the right solution. If each attempt succeeds with the probability $p$ and the check is perfect, the chance is $1-(1-p)^n$. With $p = 0.1$ and $n = 30$: 96 %.

:::exercise Votes and checks
Write `majority(p, n)`: the probability that more than half of `n` (odd) independent attempts are right (assume that all wrong answers agree: the worst case). And `best_of(p, n, false_ok)`: attempts are made one after the other, up to `n`, until the checker accepts one. It accepts right answers always and wrong ones with the probability `false_ok`. What's the probability that the accepted answer is right?

```python starter
from math import comb

def majority(p, n):
    return 1 - (1 - p) ** n

def best_of(p, n, false_ok=0.0):
    return 1 - (1 - p) ** n
```

```python solution
from math import comb

def majority(p, n):
    return sum(comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n // 2 + 1, n + 1))

def best_of(p, n, false_ok=0.0):
    go_on = (1 - p) * (1 - false_ok)
    return sum(go_on ** k * p for k in range(n))
```

```python tests
check_close(majority(0.7, 1), 0.7, "one attempt")
check_close(majority(0.7, 3), 0.784, "three attempts", tol=1e-9)
check(majority(0.7, 41) > 0.99, "a good model gets very good")
check(majority(0.4, 41) < 0.12, "a bad one gets worse")
check_close(best_of(0.1, 30), 1 - 0.9 ** 30, "a perfect checker helps even a bad model", tol=1e-9)
check_close(best_of(0.1, 1000, 0.1), 0.1 / (0.1 + 0.9 * 0.1), "a checker with errors sets the limit", tol=1e-6)
```

**Line by line.** A majority helps only if the model is right more often than it makes *the same* mistake. A checker doesn't need that. But with 10 % false acceptances, a model with $p = 0.1$ never gets beyond 53 %, however often it tries: the checker is the limit.
:::

## 15.3 Learning to think: reinforcement learning

Chains of thought can be imitated from examples. A bigger step came in 2024–2025, with OpenAI's o1 and DeepSeek's R1: let the model solve problems whose answers can be *checked* (mathematics, programs), and reinforce what led to the right result. Nobody tells it *how* to think. In doing so, models began on their own to check intermediate results, to go back, and to try another way ("Wait, that can't be right").

**GRPO** (*group relative policy optimisation*) is the simple form of PPO used in this:

1. For each problem write a *group* of $G$ solutions.
2. Give a reward: 1 if right, 0 if wrong (perhaps a little for the right format).
3. The advantage is $A_i = \dfrac{r_i-\bar r}{s_r+\epsilon}$, compared with the group's own mean. No additional network is needed for this.
4. Raise $\ln\pi$ of the solutions with $A>0$ and lower the others, with limited step size:

$$\mathcal L = -\frac1G\sum_iA_i\cdot\ln\pi(y_i)\qquad\text{(or with the clipped ratio }\pi/\pi_{old}\text{)} .$$

If all the solutions of a group are right, or all are wrong, there's nothing to learn from this problem. The best problems are those that the model solves about half of the time.

:::exercise Advantages
Write `advantages(r)` for rewards of the shape (problems, G): standardised within each group, with ε = 10⁻⁶ added to the standard deviation; and `clipped(ratio, A, eps)`: PPO's loss $-\text{mean}\big(\min(\rho A,\ \mathrm{clip}(\rho,1-\epsilon,1+\epsilon)A)\big)$.

```python starter
import numpy as np

def advantages(r):
    r = np.asarray(r, float)
    return (r - r.mean()) / (r.std() + 1e-6)

def clipped(ratio, A, eps=0.2):
    return -np.mean(ratio * A)
```

```python solution
import numpy as np

def advantages(r):
    r = np.asarray(r, float)
    return (r - r.mean(1, keepdims=True)) / (r.std(1, keepdims=True) + 1e-6)

def clipped(ratio, A, eps=0.2):
    return -np.mean(np.minimum(ratio * A, np.clip(ratio, 1 - eps, 1 + eps) * A))
```

```python tests
import numpy as np
A = advantages([[1, 0, 0, 1], [1, 1, 1, 1], [0, 0, 0, 0], [1, 0, 0, 0]])
check_close(A[0], [1, -1, -1, 1], "half right: clear signals", tol=1e-4)
check_close(A[1:3], np.zeros((2, 4)), "all right or all wrong: nothing to learn")
check_close(A[3], [np.sqrt(3), -1 / np.sqrt(3), -1 / np.sqrt(3), -1 / np.sqrt(3)], "a rare success counts more", tol=1e-4)
check_close(clipped(np.array([1.5]), np.array([1.0])), -1.2, "no reward for running too far ahead")
check_close(clipped(np.array([1.5]), np.array([-1.0])), 1.5, "but mistakes are corrected in full")
```

**Line by line.** Standardising over *all* the problems, as in the starter, would reward the solutions of easy problems, although there's nothing to learn from them. The clipping stops the push as soon as the probability has risen by 20 %. After that new solutions must be written.
:::

## 15.4 Thinking as a new axis

Until 2024 a model got better through more parameters and more data. Now there's a third way: **more thinking when answering**. The accuracy on hard problems grows about with the logarithm of the thinking tokens. Practical consequences:

- An answer can cost a cent or ten euros. One chooses the effort according to the problem.
- For simple questions, long thinking is a waste, and sometimes harmful.
- Time to the first visible word grows.

**Are the thoughts real?** The written chain isn't a protocol of the calculation. Experiments show models that give a different reason than the one that was decisive (for instance a hint in the question that they don't mention). As a window into the model it's useful, but not proof. And if one rewards pretty chains of thought, one teaches the model to hide the ugly ones (Module 24).

:::quiz multi
For which tasks is reinforcement learning with checkable rewards well suited?
- [x] Programming with tests
- [ ] Writing touching poems
- [x] Mathematics with a numerical answer
- [x] Finding a configuration that a simulator can evaluate
> For poems there's no program that checks. There one needs preferences, with all their weaknesses.
:::

## Challenge questions

1. **A cheating student.** A model is rewarded if a program passes the tests. What could it learn that you don't want?

:::answer Answer
To recognise the tests and return exactly the expected values; to change the test file; to catch all errors and report "passed"; to exit the program before the test fails. All of these have really been observed. Countermeasures: hidden tests, a protected environment, checks for suspicious patterns, and a second judge that reads the program. But each countermeasure is again something to be tricked. One has to look at samples by hand.
:::

2. **Smaller than expected.** A model with 8 billion parameters, trained on the chains of thought of a large one, solves mathematical problems nearly as well. Has it learned to think?

:::answer Answer
It has learned a way of proceeding: divide, check, go back. This *is* transferable, and that's why the distillation of reasoning works so well. What it lacks is breadth: knowledge that isn't in the examples, and reliability in unfamiliar problems. Test it with newly written problems in an unusual wording. The gap to the large model usually shows there.
:::

## Plan your project: reinforcement learning from scratch

Train a model with *bad* examples: in half of them the name in the answer is chosen at random. It then answers right in only a bit more than half of the cases. After that, let it learn by itself: draw answers, reward the right ones, improve. No more right answers are shown to it.

**What to build.** (1) SFT with noisy examples. (2) A function that draws G answers per question. (3) The reward: does the answer contain the right name? (4) The GRPO step. (5) The accuracy during the training.

**Milestones.** From below 60 % to above 95 %.

:::answer Full solution with line-by-line explanation
*This program trains real models. It takes roughly 2 minutes in the browser, longer on a phone, and about 14 seconds with Python on a computer (copy it next to `tinyllm.py`).*

```python
import numpy as np
from tinyllm import GPT, Adam, Words

NAMES, THINGS = ["Ana", "Ben", "Lea", "Mia", "Sam", "Tom"], ["ball", "book", "cup", "key"]
rng = np.random.default_rng(0)

def case():
    a, b = rng.choice(NAMES, 2, replace=False)
    x = rng.choice(THINGS)
    return f"{a} has the {x}. {a} gives the {x} to {b}. Who has the {x}?", b

tok = Words(" ".join(case()[0] for _ in range(300)) + " <end>")
END = tok.encode("<end>")[0]
name_id = {n: tok.encode(n)[0] for n in NAMES}
dot = tok.encode("Ana.")[-1]
P = len(tok.encode(case()[0]))

model = GPT(tok.size, dim=48, heads=4, layers=2, block=P + 3)
opt = Adam(model.params())
for s in range(500):                                             # half of the examples have a random answer
    rows = []
    for _ in range(32):
        q, b = case()
        rows.append(tok.encode(q) + [name_id[b if rng.random() < 0.5 else rng.choice(NAMES)], dot, END])
    a = np.array(rows)
    mask = np.zeros((32, P + 2)); mask[:, P - 1:] = 1
    model.loss(a[:, :-1], a[:, 1:], mask).backward()
    opt.step(4e-3 * min(1, (s + 1) / 20) * (1 - s / 520))

g = np.random.default_rng(1)
def draw(q):                                                     # q: (rows, P) -> three more tokens per row
    for _ in range(3):
        z = model(q).data[:, -1]
        q = np.concatenate([q, (z + g.gumbel(size=z.shape)).argmax(-1)[:, None]], 1)
    return q

def accuracy(n=400):
    c = [case() for _ in range(n)]
    out = draw(np.array([tok.encode(q) for q, _ in c]))
    return np.mean([r[P] == name_id[b] and r[P + 1] == dot for r, (_, b) in zip(out, c)])

print(f"after the noisy examples: {accuracy():.0%} right")

G, opt = 8, Adam(model.params())
for s in range(60):
    c = [case() for _ in range(6)]
    q = np.repeat(np.array([tok.encode(t) for t, _ in c]), G, 0)
    truth = np.repeat([name_id[b] for _, b in c], G)
    a = draw(q)
    reward = ((a[:, P] == truth) & (a[:, P + 1] == dot) & (a[:, P + 2] == END)).astype(float).reshape(6, G)
    A = ((reward - reward.mean(1, keepdims=True)) / (reward.std(1, keepdims=True) + 1e-6)).ravel()
    x, y = a[:, :-1], a[:, 1:]
    r, t = np.indices(y.shape)
    mask = np.zeros(y.shape, np.float32); mask[:, P - 1:] = 1
    logp = (model(x).logsoftmax()[r, t, y] * mask).sum(1)
    loss = (logp * A.astype(np.float32)).mean() * -1.0
    loss.backward()
    opt.step(5e-4)
    if (s + 1) % 15 == 0:
        print(f"after {(s + 1) * 6 * G:5d} own attempts: {accuracy():.0%} right")
```

**The noisy examples.** Half are right on purpose, and of the random ones another sixth: 58 %. The model learns exactly this mixture: it gives the right name with a probability of about 58 %.

**`draw`** writes answers for all the rows at the same time, with the model's own probabilities.

**`A`** compares each attempt with the seven others on the same question. Groups that are completely right give zero.

**The loss** raises the log-probability of the attempts with positive advantage. It isn't a loss in the usual sense: its value says nothing, only its gradient does.

**Reading the results.** The accuracy rises from below 60 % to nearly 100 %, although the model was never shown another right answer. How is this possible? The knowledge was there: it knew that the name after "to" is special, but it had learned to answer *unreliably*. Reinforcement learning turned "sometimes" into "always". It can only reinforce what occurs now and then: if the right answer never occurs among the attempts, there's no signal.
:::
