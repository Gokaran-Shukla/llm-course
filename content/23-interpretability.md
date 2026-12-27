---
title: "Looking Inside: Interpretability"
part: Part VI · Understanding and Judging
focus: ★★ Important
time: 6 h
summary: All the numbers of a model are known, and yet nobody knows how it does what it does. Tools for finding out - the logit lens, probes, switching parts off, exchanging activations; induction heads, a mechanism that has been understood completely; superposition and sparse autoencoders, which take mixed neurons apart into readable features. Project - find out which parts of a small model answer a question.
---

A language model isn't programmed, it's grown. Its weights lie open before us, billions of numbers, and none of them carries a label. **Interpretability** tries to read from them what the machine is doing. That's a young natural science, with a strange object: a system that can be measured everywhere, repeated exactly, and cut open at will.

## 23.1 Four instruments

- **Logit lens.** Take the residual stream after layer $i$ and apply the *final* output matrix to it. This gives a preliminary prediction, and one sees how the answer forms from layer to layer.
- **Probes.** Train a small linear classifier: can one read off from the activations whether the sentence is in the past tense? If so, the information is there, in linear form. *Is there* doesn't mean *is used*.
- **Ablation.** Switch off a head or a neuron (zero, or its mean) and see what breaks.
- **Activation patching.** Let the model process two sentences that differ in one point ("Lea gives …" and "Tom gives …"). Copy one single activation from the first run into the second. If the answer flips, the decisive information was *there*. This is the strongest instrument, since it shows causes.

:::exercise A probe
Write `probe(X, y, reg)`: train a linear classifier for labels 0/1 by ridge regression on the targets −1/+1, with a constant term. Return a function that predicts labels for new rows.

```python starter
import numpy as np

def probe(X, y, reg=1e-2):
    w = X[y == 1].sum(0)
    return lambda Z: (Z @ w > 0).astype(int)
```

```python solution
import numpy as np

def probe(X, y, reg=1e-2):
    A = np.c_[X, np.ones(len(X))]
    t = 2.0 * np.asarray(y) - 1
    w = np.linalg.solve(A.T @ A + reg * len(X) * np.eye(A.shape[1]), A.T @ t)
    return lambda Z: (np.c_[Z, np.ones(len(Z))] @ w > 0).astype(int)
```

```python tests
import numpy as np
rng = np.random.default_rng(0)
y = rng.integers(0, 2, 600)
X = rng.normal(size=(600, 20)) + 5
X[:, 3] += 3.0 * y; X[:, 7] -= 3.0 * y
f = probe(X[:400], y[:400])
check(np.mean(f(X[400:]) == y[400:]) > 0.95, "the hidden property is read off")
N, l = rng.normal(size=(600, 20)), rng.integers(0, 2, 600)
g = probe(N[:400], l[:400])
check(abs(np.mean(g(N[400:]) == l[400:]) - 0.5) < 0.12, "where there's nothing, nothing is found")
```

**Line by line.** The solution of a linear equation instead of training: quick and unique. The second test is a must for every probe: with many dimensions and few examples, a probe finds "information" even in noise. So always test on new data, and with random labels.
:::

## 23.2 A mechanism that's understood: induction

Text: "… Harry Potter … Harry". What comes next? A simple rule: *search for the earlier place where the same token stood, and copy what came after it.* This needs two heads in two layers, one after the other (Olsson and others, 2022):

1. A **previous-token head** in an early layer writes to each position: "before me stood *Harry*".
2. An **induction head** in a later layer asks: "Who has *Harry* standing before him?", finds *Potter*, and raises its probability.

One layer isn't enough for this, and that can be shown. During the training of large models these heads appear within a short time, the loss makes a visible dent, and at the same moment the model begins to be able to learn from examples in the context (Module 19).

:::exercise Induction by hand
Build it without training. `tokens` is a sequence of numbers below V. (1) `prev[t]` is the one-hot vector of the token before position t (zeros at t = 0). (2) For the last position T−1 the score of each position s is `10 * (one-hot of the last token) · prev[s]`. (3) Softmax over all positions s, then the weighted mean of the one-hot vectors of the tokens. Return this distribution over V.

```python starter
import numpy as np

def induction(tokens, V):
    E = np.eye(V)[tokens]
    s = 10 * E @ E[-1]
    a = np.exp(s - s.max())
    return a / a.sum() @ E
```

```python solution
import numpy as np

def induction(tokens, V):
    E = np.eye(V)[tokens]
    prev = np.zeros_like(E)
    prev[1:] = E[:-1]                       # layer 1: a head that looks one place back
    s = 10 * prev @ E[-1]                   # layer 2: who has my token before him?
    a = np.exp(s - s.max())
    return a / a.sum() @ E
```

```python tests
import numpy as np
p = induction([3, 7, 1, 4, 3], 10)
check(p.argmax() == 7 and p[7] > 0.99, "3 was followed by 7")
p = induction([3, 7, 1, 3, 5, 2, 3], 10)
check_close([p[7], p[5]], [0.5, 0.5], "two different continuations: half and half", tol=1e-3)
p = induction([1, 2, 3, 4], 10)
check_close(p[[1, 2, 3, 4]], [0.25] * 4, "nothing found: undecided", tol=1e-6)
```

**Line by line.** The starter compares with the tokens themselves, so it finds the earlier *3* and copies *3*. Only the additional information "what stands before me" makes it possible to find the *successor*. That's why two layers are needed: the first one prepares, the second one uses it.
:::

A test: sequences in which a random pattern of 5 to 12 tokens repeats. How far does one get with one layer, how far with two?

```python
import numpy as np
from tinyllm import GPT, Adam

rng = np.random.default_rng(0)
V, L = 24, 24
def repeats(n):
    p = rng.integers(5, 13, n)[:, None]
    a = rng.permuted(np.tile(np.arange(V), (n, 1)), axis=1)
    t = np.arange(L)[None]
    return np.take_along_axis(a, t % p, 1), t >= p + 1

for layers in (1, 2):
    m = GPT(V, dim=48, heads=2, layers=layers, block=L, pos="learned")
    opt = Adam(m.params())
    for s in range(500):
        x, count = repeats(32)
        m.loss(x[:, :-1], x[:, 1:], count[:, 1:]).backward()
        opt.step(5e-3 * min(1, (s + 1) / 30) * (1 - s / 520))
    x, count = repeats(300)
    right = m(x[:, :-1]).data.argmax(-1) == x[:, 1:]
    print(f"{layers} layer(s): {right[count[:, 1:]].mean():.0%} of the repeated tokens predicted")
```

Whether the trained model uses exactly the textbook mechanism is another question. Small networks often find ways of their own, and one has to look.

:::quiz single
A probe can read off from layer 5 with 98 % accuracy whether a sentence is ironic. What does this prove?
- [ ] The model uses the irony in its answer
- [x] The information is present in layer 5; whether it's used must be shown by intervening
- [ ] Layer 5 is responsible for irony
- [ ] The model understands irony like a human
> Cause and correlation, as everywhere in science.
:::

## 23.3 Too many ideas for too few neurons

One would like to find neurons with a clear meaning. But most of them react to a mixture: to Korean text, *and* to addresses, *and* to certain chemical formulas. The reason, as it's assumed: **superposition**. A model needs far more concepts than it has dimensions. In $d$ dimensions only $d$ directions are exactly perpendicular, but *exponentially many* are nearly perpendicular. As long as few concepts are active at the same time, they hardly disturb each other.

:::exercise Nearly perpendicular
How many directions fit into d dimensions, if small overlaps are allowed? Write `overlap(n, d, seed)`: the largest absolute scalar product between two of `n` random unit vectors in `d` dimensions. And `recover(D, active, limit)`: for a matrix `D` of unit vectors (n, d), form the sum of the rows listed in `active`, and find the active ones again as those whose scalar product with the sum exceeds `limit`.

```python starter
import numpy as np

def overlap(n, d, seed=0):
    return 0.0

def recover(D, active, limit=0.5):
    x = D[active].sum(0)
    return list(range(len(active)))
```

```python solution
import numpy as np

def directions(n, d, seed=0):
    D = np.random.default_rng(seed).normal(size=(n, d))
    return D / np.linalg.norm(D, axis=1, keepdims=True)

def overlap(n, d, seed=0):
    D = directions(n, d, seed)
    return float(np.abs(D @ D.T - np.eye(n)).max())

def recover(D, active, limit=0.5):
    x = D[active].sum(0)
    return [int(i) for i in np.flatnonzero(D @ x > limit)]
```

```python tests
import numpy as np
check(overlap(2000, 400) < 0.32, "2000 directions in 400 dimensions, all nearly perpendicular")
check(overlap(2000, 20) > 0.8, "in 20 dimensions there's no room for that")
D = np.random.default_rng(1).normal(size=(2000, 400)); D /= np.linalg.norm(D, axis=1, keepdims=True)
check(recover(D, [5, 77, 1234]) == [5, 77, 1234], "three of 2000 concepts, stored in 400 numbers, and found again")
check(len(recover(D, list(range(150)))) != 150, "with 150 at the same time it gets confused")
```

**Line by line.** Random vectors in many dimensions have scalar products of about $1/\sqrt d$. Three active concepts disturb a fourth by about $\sqrt3/\sqrt{400} = 0.09$: far below the limit. With 150 active ones the disturbance is 0.6. *Rare* concepts are the condition.
:::

**Sparse autoencoders** (SAE) reverse the mixing. One learns an enlarged description with, say, 100 000 features, of which only few may be active each time:

$$\mathbf f = \mathrm{ReLU}(\mathbf hE+\mathbf b),\quad\hat{\mathbf h} = \mathbf fD,\qquad\mathcal L = \|\mathbf h-\hat{\mathbf h}\|^2+\lambda\sum_i|f_i| .$$

Many of the features found in this way are readable: "Golden Gate Bridge", "error in program code", "flattery". One can turn them up and watch the behaviour change. In 2024 a laboratory let a model speak for a day with the bridge turned up; it brought every topic round to the bridge.

The limits: part of the activations remains unexplained, the features depend on the chosen size, and a list of features isn't yet an explanation of the *calculation*. Newer work traces whole paths through the layers.

:::quiz multi
What speaks for the assumption of superposition?
- [x] Many neurons react to several unrelated things
- [x] In high dimensions there are very many nearly perpendicular directions
- [ ] Each neuron stands for exactly one word
- [x] Sparse autoencoders find more readable features than there are neurons
> The third would be the opposite.
:::

## Challenge questions

1. **What's it good for?** Give three practical uses of interpretability.

:::answer Answer
(a) Safety: recognise from the inside whether a model is deceiving, or knows that it's being tested, even if its words don't show it. (b) Repair: find out where a wrong fact or a prejudice sits, and change it on purpose. (c) Science: a model that predicts proteins or materials better than any theory has found patterns. Reading them could mean new knowledge. A fourth one: legal obligations to give reasons for decisions. That's still far away.
:::

2. **Is an explanation by the model enough?** One can simply ask the model why it answered like that. What's the difference from this module?

:::answer Answer
The answer is again a predicted text: a plausible reason, as a human would write it. Experiments show that it often doesn't match the actual cause. A model that adds two numbers claims to have "carried the one", while inside it two parallel paths can be found, one for the rough size and one for the last digit. Humans, by the way, aren't much better at this. That's why one measures.
:::

## Plan your project: who answers the question?

Train a model on the stories. Prompt: "Lea has the key. Lea gives the key to Tom. Now" → *Tom*. Find out (a) in which layer the answer appears (logit lens), (b) which heads are necessary (ablation), (c) whether the giver is still readable at the last position (probe).

**What to build.** (1) Training. (2) 200 prompts. (3) The three instruments. A head can be switched off by setting its rows of the output matrix `o` to zero.

**Milestones.** Before the first layer the answer isn't readable, at the end it is. A few heads are decisive, most aren't.

:::answer Full solution with line-by-line explanation
*This program trains real models. It takes roughly 2 minutes in the browser, longer on a phone, and about 9 seconds with Python on a computer (copy it next to `tinyllm.py`).*

```python
import numpy as np
from tinyllm import GPT, T, Words, stories, train

text = " <end> ".join(stories(6000, 0))
tok = Words(text)
ids = np.array(tok.encode(text))
LAYERS, H, D = 2, 4, 48
model = GPT(tok.size, dim=D, heads=H, layers=LAYERS, block=40)
train(model, ids, steps=600)

NAMES, THINGS = ["Ana", "Ben", "Lea", "Mia", "Sam", "Tom"], ["ball", "book", "cup", "key"]
rng = np.random.default_rng(0)
P, giver, taker = [], [], []
for _ in range(200):
    a, b = rng.choice(NAMES, 2, replace=False)
    x = rng.choice(THINGS)
    P.append(tok.encode(f"<end> {a} has the {x}. {a} gives the {x} to {b}. Now"))
    giver.append(a); taker.append(b)
P = np.array(P)
answer = np.array([tok.encode(b)[0] for b in taker])

def right():
    return np.mean(model(P).data[:, -1].argmax(-1) == answer)
print(f"whole model: {right():.0%} right")

hidden = []
model(P, hidden=hidden)
for i, h in enumerate(hidden):                                             # (a) logit lens
    z = (model._norm(T(h[:, -1]), "nf") @ model.p["wte"].transpose(1, 0)).data
    p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    print(f"after {i} layer(s): probability of the right name {p[np.arange(200), answer].mean():.2f}")

for i in range(LAYERS):                                                    # (b) switch off each head
    row = []
    for h in range(H):
        o = model.p[f"{i}.o"]
        old = o.data.copy()
        o.data[h * D // H:(h + 1) * D // H] = 0
        row.append(f"{right():4.0%}")
        o.data = old
    print(f"layer {i + 1}, one head switched off at a time:", " ".join(row))

def read(X, y, n=120):                                                     # (c) linear probe for 6 names
    A = np.c_[X, np.ones(len(X))]
    Y = np.eye(6)[y]
    W = np.linalg.solve(A[:n].T @ A[:n] + 0.1 * np.eye(A.shape[1]), A[:n].T @ Y[:n])
    return np.mean((A[n:] @ W).argmax(1) == y[n:])
g, t = (np.array([NAMES.index(a) for a in l]) for l in (giver, taker))
for i, h in enumerate(hidden):
    print(f"after {i} layer(s): at the last position readable: taker {read(h[:, -1], t):4.0%}, giver {read(h[:, -1], g):4.0%}")
```

**Logit lens.** `hidden` contains the residual stream before the first layer and after each layer. The final norm and the output matrix are applied to it.

**Switching off.** The output matrix `o` takes the heads side by side: head h occupies the rows `h*D/H` to `(h+1)*D/H`. Zeros there silence the head.

**The probe** is trained on 120 prompts and tested on 80. Guessing gives 17 %.

**Reading the results.** Before the first layer the last position knows only the word "Now", and nothing can be read there. Then the answer appears: the first layer finds the name, the second one only makes it surer. Among the heads of the first layer two are dispensable, and without either of the other two the performance collapses: they fetch the name together. No single head of the second layer is needed. (With another random start the roles are distributed differently, but there are nearly always a few decisive heads.) And the giver? See how well he can still be read, although he's not needed for the next word: he will be needed later, or he's simply been carried along. *Readable* doesn't mean *used*.
:::
