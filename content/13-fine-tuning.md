---
title: "Fine-Tuning and LoRA"
part: Part IV · From Model to Assistant
focus: ★★★ Essential
time: 6 h
summary: Take a trained model and teach it something new, with little data and a small computer. Transfer and why it works; catastrophic forgetting; LoRA derived - why a change of low rank is enough, the scaling, merging; QLoRA; when to fine-tune, and when a better prompt or a search does it. Project - full fine-tuning against LoRA, and what each one forgets.
---

Pretraining costs millions. Hardly anyone does it. But a trained model can be *adapted*, for the price of a meal, on a single graphics card. It already knows language and the world. It only has to learn your task, your tone or your format.

## 13.1 Why so little data is enough

A pretrained model has learned features that are useful for almost everything: grammar, meaning, who does what to whom. A new task needs only a new combination of these. Some hundred to some thousand good examples suffice, where training from scratch would need billions of tokens.

The recipe is the training loop of Module 6, with three changes:

- a learning rate that's 10 to 100 times smaller,
- few passes over the data (1 to 3), otherwise it learns the examples by heart,
- the loss is counted only for the *answer*, not for the question (the *mask* of Module 14).

**Catastrophic forgetting.** Gradients know nothing of what was learned before. If one trains only on contracts, the model gets worse at poems, and sometimes at calculating. Remedies: a small learning rate, few steps, mixing in some of the old data, or freezing most of the parameters.

## 13.2 LoRA

**Low-rank adaptation** (Hu and others, 2021) freezes the whole model. For selected matrices $W$ ($d\times d$) one learns only a change of the form

$$\boxed{\;W' = W+\frac\alpha r\,AB,\qquad A:\ d\times r,\quad B:\ r\times d,\quad r\ll d\;}$$

**Why is that enough?** A task doesn't require a new language. It moves the matrix in a few directions only. Experiments show that the change caused by ordinary fine-tuning lies nearly in a space of low rank.

**How many numbers?** $2dr$ instead of $d^2$. For $d = 4096$ and $r = 16$: 131 thousand instead of 16.8 million, which is 0.8 %.

**The start.** $A$ is random, $B = 0$. Then $AB = 0$, and training begins exactly at the original model. (Both zero would be a dead end: the gradient of each contains the other as a factor.)

**After the training** one can add $\frac\alpha rAB$ to $W$ once and for all. Then the model costs nothing extra. Or one keeps many small adapters and exchanges them: one for each customer.

:::exercise A LoRA layer
Complete the class: `forward(x)` gives $xW+\frac\alpha r(xA)B$, calculated in this order (never form the $d\times d$ matrix $AB$); `merge()` returns the matrix $W'$; `extra()` the number of trainable numbers.

```python starter
import numpy as np

class LoRA:
    def __init__(self, W, r, alpha, seed=0):
        rng = np.random.default_rng(seed)
        self.W, self.scale = W, alpha / r
        self.A = rng.normal(0, 0.02, (W.shape[0], r))
        self.B = rng.normal(0, 0.02, (r, W.shape[1]))

    def forward(self, x):
        return x @ (self.W + self.A @ self.B)

    def merge(self):
        return self.W + self.A @ self.B

    def extra(self):
        return self.W.size
```

```python solution
import numpy as np

class LoRA:
    def __init__(self, W, r, alpha, seed=0):
        rng = np.random.default_rng(seed)
        self.W, self.scale = W, alpha / r
        self.A = rng.normal(0, 0.02, (W.shape[0], r))
        self.B = np.zeros((r, W.shape[1]))

    def forward(self, x):
        return x @ self.W + self.scale * ((x @ self.A) @ self.B)

    def merge(self):
        return self.W + self.scale * self.A @ self.B

    def extra(self):
        return self.A.size + self.B.size
```

```python tests
import numpy as np
rng = np.random.default_rng(1)
W, x = rng.normal(size=(20, 12)), rng.normal(size=(3, 20))
l = LoRA(W, 4, 8)
check_close(l.forward(x), x @ W, "at the start nothing is changed", tol=1e-12)
l.B = rng.normal(size=(4, 12))
check_close(l.forward(x), x @ l.merge(), "merged and separate agree", tol=1e-9)
check_close(l.forward(x) - x @ W, 2 * x @ l.A @ l.B, "the factor alpha / r", tol=1e-9)
check(l.extra() == 128, "4 * (20 + 12) numbers instead of 240")
```

**Line by line.** `B` begins with zeros. The brackets `(x @ A) @ B` need $2dr$ multiplications per token, the matrix $AB$ would need $d^2r$. The factor $\alpha/r$ keeps the size of the change about the same if you try out another rank.
:::

:::quiz single
Why isn't it possible to start LoRA with A = 0 *and* B = 0?
- [ ] The model would be changed at the start
- [x] The gradient of A contains B as a factor, and the other way round. Both would remain zero forever
- [ ] The matrix could no longer be inverted
- [ ] It would work, but more slowly
> With one of them random, the other gets a gradient in the first step, and from the second step on both move.
:::

## 13.3 In practice

- **Rank**: 8 to 32 for tone and format, 64 and more for new knowledge or programming languages.
- **Where**: at least at the Q and V matrices; better at all the linear layers including the feed-forward network.
- **Learning rate**: larger than in full fine-tuning, around $10^{-4}$ to $2\cdot10^{-4}$, since the adapters start at zero.
- **QLoRA** (Dettmers and others, 2023): the frozen weights are kept in 4 bits (Module 18), only the adapters in 16. So a model with 70 billion parameters can be adapted on a single card with 48 GB.

LoRA also forgets less, since most of it is frozen. But if the new task is far away from the old ones, full training learns more.

:::exercise Does it fit?
Write `memory(N, mode, trainable)` in GB for the fine-tuning of N parameters, without activations. `"full"`: 16 bytes per parameter (Module 12). `"lora"`: 2 bytes for each frozen parameter plus 16 for each trainable one. `"qlora"`: 0.5 bytes for each frozen one plus 16 for each trainable one. `trainable` is the *fraction* of N that's trained additionally.

```python starter
def memory(N, mode, trainable=0.01):
    return 16 * N / 1e9
```

```python solution
def memory(N, mode, trainable=0.01):
    if mode == "full":
        return 16 * N / 1e9
    frozen = {"lora": 2, "qlora": 0.5}[mode]
    return (frozen * N + 16 * trainable * N) / 1e9
```

```python tests
check_close(memory(8e9, "full"), 128, "8 billion, full: too much for one card")
check_close(memory(8e9, "lora", 0.01), 17.28, "with LoRA it fits into 24 GB", tol=1e-9)
check_close(memory(8e9, "qlora", 0.01), 5.28, "with QLoRA into a laptop's graphics card", tol=1e-9)
check(memory(70e9, "qlora", 0.005) < 48, "70 billion in 48 GB")
```

**Line by line.** The averages of Adam, the gradients and the master copy are needed only for what's trained. That's the actual saving, more than the smaller number of parameters itself.
:::

## 13.4 Do you need it?

Before you fine-tune, try in this order:

1. **A better prompt**, with examples (Module 19). Costs minutes.
2. **Retrieval** (Module 20), if the model lacks *facts*. Facts in a database can be corrected and cited; facts in weights can't.
3. **Fine-tuning**, if it's about *behaviour*: a format that must always be right, a tone, a special language, or a small cheap model that should do one thing as well as a large one.

Fine-tuning on new facts is risky: the model learns to assert things that it doesn't know, and invents more (Gekhman and others, 2024).

:::quiz multi
For which purposes is fine-tuning a sensible choice?
- [x] Every answer must follow a complicated company format
- [ ] The model should know today's prices
- [x] A small model should take over one narrow task from a large, expensive one
- [x] The model should understand notes written in the abbreviations of a hospital
> Prices change. That's a case for a search or a tool.
:::

## Challenge questions

1. **How many examples?** You have 200 examples of excellent quality. A colleague suggests having another model rewrite them into 20 000. Good idea?

:::answer Answer
Partly. Paraphrases make the model more robust against different wording, and that helps up to a factor of perhaps 5 or 10. But no new cases arise: the 20 000 examples contain the knowledge of 200. Better: let the model invent *new* questions, have the answers checked by a human or a program, and throw away what's bad. The study LIMA (2023) reached astonishing quality with 1000 carefully chosen examples.
:::

2. **Two adapters.** You've trained one LoRA for "legal language" and one for "polite tone". May one add both to the model?

:::answer Answer
Technically yes: $W+\Delta_1+\Delta_2$. It often works surprisingly well if the tasks concern different directions, and badly if both change the same thing. With weights such as $0.7\Delta_1+0.5\Delta_2$ one can mix. *Task arithmetic* even subtracts changes in order to remove a behaviour. There's no guarantee. One has to measure both abilities.
:::

## Plan your project: learn the new, keep the old

Pretrain a model on stories. Then teach it to answer questions, with only 200 examples: (a) full fine-tuning, (b) LoRA with rank 4 at all the matrices. Measure how well it answers, and how much worse it became at telling stories.

**What to build.** (1) The pretraining. (2) `attach`: adapters for a model of the library. (3) The training with a mask. (4) Two measurements before and after.

**Milestones.** Both answer most questions. Compare the loss on stories.

:::answer Full solution with line-by-line explanation
*This program trains real models. It takes roughly 2 minutes in the browser, longer on a phone, and about 15 seconds with Python on a computer (copy it next to `tinyllm.py`).*

```python
import numpy as np
from tinyllm import GPT, T, Adam, Words, stories, questions, train, batch, generate

text = " <end> ".join(stories(6000, 0))
qa = questions(200, 1)
tok = Words(text + " <end> " + " <end> ".join(q + " " + a for q, a in qa + questions(300, 5)))
ids = np.array(tok.encode(text))
val = np.array(tok.encode(" <end> ".join(stories(400, 9))))
END = tok.encode("<end>")[0]

def examples(pairs):
    X = np.full((len(pairs), 40), END)
    M = np.zeros((len(pairs), 40))
    for k, (q, a) in enumerate(pairs):
        p, r = tok.encode(q), tok.encode(a) + [END]
        X[k, :len(p) + len(r)] = p + r
        M[k, len(p):len(p) + len(r)] = 1                       # only the answer counts
    return X[:, :-1], X[:, 1:], M[:, 1:]

def story_loss(m):
    return float(np.mean([m.loss(*batch(val, 40, 64, np.random.default_rng(s))).data for s in range(3)]))

def score(m):
    good = 0
    for q, a in questions(60, 77):
        p = tok.encode(q)
        good += tok.decode(generate(m, p, 6, temperature=0, stop=END)[len(p):-1]) == a
    return good / 60

def fresh():
    m = GPT(tok.size, dim=48, heads=4, layers=2, block=40)
    for k in m.p:
        m.p[k].data = weights[k].copy()
    return m

base = GPT(tok.size, dim=48, heads=4, layers=2, block=40)
train(base, ids, steps=400)
weights = {k: v.data.copy() for k, v in base.p.items()}
print(f"before    : story loss {story_loss(base):.3f}, answers {score(base):.0%}")

X, Y, M = examples(qa)
def tune(m, params, rebuild, steps=120, lr=2e-3):
    opt, rng = Adam(params), np.random.default_rng(0)
    for s in range(steps):
        k = rng.integers(0, len(X), 16)
        rebuild()
        m.loss(X[k], Y[k], M[k]).backward()
        opt.step(lr * (1 - s / steps))
    rebuild()

full = fresh()
tune(full, full.params(), lambda: None)
print(f"full      : story loss {story_loss(full):.3f}, answers {score(full):.0%}, trained numbers {full.n_params()}")

lora, r, g = fresh(), 4, np.random.default_rng(0)
A, B = {}, {}
for k, w in weights.items():
    if w.ndim == 2 and k != "wte":                             # every matrix except the embedding
        A[k] = T((g.standard_normal((w.shape[0], r)) * 0.1).astype(np.float32))
        B[k] = T(np.zeros((r, w.shape[1]), np.float32))
def rebuild():
    for k in A:
        lora.p[k] = T(weights[k]) + A[k] @ B[k]
params = list(A.values()) + list(B.values())
tune(lora, params, rebuild, lr=6e-3)
print(f"LoRA (r=4): story loss {story_loss(lora):.3f}, answers {score(lora):.0%}, trained numbers {sum(p.data.size for p in params)}")
```

**`examples`** writes question, answer and end into rows of equal length. The mask `M` is 1 only where the answer has to be predicted.

**`rebuild`** forms $W+AB$ anew before every step, as a node of the calculation graph. So the gradient flows into `A` and `B`, while the frozen numbers get no update. In a large model one would calculate `(x @ A) @ B` separately.

**Reading the results.** Before, the model can't answer: it has never seen a question mark. Afterwards both variants can, with 200 examples, because the model already knew who has what. At the same time both have become worse at telling stories: they've forgotten something. Compare how much, and how many numbers had to be trained for it.
:::
