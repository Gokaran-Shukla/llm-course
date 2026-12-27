---
title: "Scaling Laws: What Does Size Buy?"
part: Part III · Scale
focus: ★★★ Essential
time: 6 h
summary: The loss of a language model follows a power law over many orders of magnitude, so one can predict what a hundred times more computing will bring before spending it. The rule C = 6ND; Kaplan and Chinchilla; the best split between parameters and data, derived; emergent abilities and whether they're real; energy and money. Project - fit your own scaling law with five small models.
---

In 2020 a discovery changed the field: if one makes model, data and computing time larger, the loss falls *predictably*, along a straight line in a double logarithmic plot. No other property of neural networks has had such consequences. It turned research into engineering, and made it reasonable to spend a hundred million on a single training run.

## 10.1 Counting operations

For each token, every parameter is used for one multiplication and one addition in the forward pass: $2N$ operations. The backward pass costs twice as much. So training a model with $N$ parameters on $D$ tokens needs

$$\boxed{\;C\approx6ND\;}$$

floating-point operations (FLOP). For a mixture of experts $N$ is the number of *active* parameters.

Example: 70 billion parameters, 15 trillion tokens: $6\cdot7\cdot10^{10}\cdot1.5\cdot10^{13} = 6.3\cdot10^{24}$.

:::exercise How long, how much?
Write `training(N, D, gpus, flops, utilisation, watts)`: the time in days, and the energy in GWh. `flops` is the peak of one card per second, `utilisation` the fraction that's really reached (typically 0.3 to 0.5), `watts` the power per card including cooling.

```python starter
def training(N, D, gpus, flops, utilisation, watts):
    seconds = 6 * N * D / flops
    days = seconds / 86400
    energy = watts * seconds / 3.6e12
    return days, energy
```

```python solution
def training(N, D, gpus, flops, utilisation, watts):
    seconds = 6 * N * D / (gpus * flops * utilisation)
    days = seconds / 86400
    energy = gpus * watts * seconds / 3.6e12
    return days, energy
```

```python tests
days, gwh = training(70e9, 15e12, 16000, 1e15, 0.4, 1400)
check_close(days, 11.39, "70 billion parameters on 16 000 cards: 11 days", tol=0.01)
check_close(gwh, 6.125, "about 6 GWh", tol=0.01)
d2, e2 = training(70e9, 15e12, 32000, 1e15, 0.4, 1400)
check_close([d2 / days, e2 / gwh], [0.5, 1.0], "twice the cards: half the time, the same energy", tol=1e-9)
```

**Line by line.** All the cards together do `gpus * flops * utilisation` operations per second. 1 GWh is $3.6\cdot10^{12}$ J. 6 GWh is the yearly electricity of roughly 1500 European households. In practice many cards also lose efficiency because of communication (Module 12), and research before the final run costs several times more.
:::

## 10.2 The laws

**Kaplan and others (OpenAI, 2020)** found power laws $L\propto N^{-0.076}$, $L\propto D^{-0.095}$ and concluded: make the model as large as possible, and stop early.

**Hoffmann and others (DeepMind, 2022, "Chinchilla")** repeated this more carefully, with the learning-rate schedule adapted to each length, and got a different answer. Their fit:

$$L(N,D) = E+\frac A{N^\alpha}+\frac B{D^\beta},\qquad E = 1.69,\ A = 406.4,\ \alpha = 0.34,\ B = 410.7,\ \beta = 0.28 .$$

$E$ is the entropy of language that no model can get below. The second term is the error of a model that's too small, the third that of too little data.

**The best split.** With $D = C/6N$ minimise over $N$:

$$\frac{\partial L}{\partial N} = -\frac{\alpha A}{N^{\alpha+1}}+\frac{\beta B\,6^\beta N^{\beta-1}}{C^\beta} = 0\quad\Rightarrow\quad\frac{\alpha A}{N^\alpha} = \frac{\beta B}{D^\beta} .$$

At the optimum both errors are reduced in the same proportion. Since $\alpha\approx\beta$, $N$ and $D$ both grow about like $\sqrt C$. In numbers: roughly **20 tokens per parameter**. GPT-3 had 1.7. It was ten times too large for its data. Chinchilla, with 70 billion parameters and the same computing budget as a model with 280 billion, was better.

:::widget scaling
:::

:::quiz single
You have four times more computing time than for the last model, which was optimally split. What should you do?
- [ ] Four times more parameters, the same data
- [ ] The same model, four times more data
- [x] About twice as many parameters and twice as much data
- [ ] Twice as many parameters, four times more data
> C = 6ND: 2 × 2 = 4. The fourth option would cost eight times more.
:::

## 10.3 Why today's models are "too small"

The Chinchilla rule minimises the cost of *training*. But a model that's used by millions costs more in *use* than in training. Then it pays to train a smaller model for much longer: 100, 500 or 2000 tokens per parameter. It becomes as good as a larger one that was trained "optimally", and each answer is cheaper. The last bit of loss is bought dearly in training and paid back in use.

:::exercise Find the best model
Write `best_split(C)`: the number of parameters N that minimises the Chinchilla loss for the compute C (search on a fine logarithmic grid from 10⁶ to 10¹³). And `needed_tokens(N, loss)`: how many tokens a model with N parameters needs to reach a given loss (infinity if it can't).

```python starter
import numpy as np

E, A, a, B, b = 1.69, 406.4, 0.34, 410.7, 0.28
L = lambda N, D: E + A / N ** a + B / D ** b

def best_split(C):
    return (C / 6 / 20) ** 0.5

def needed_tokens(N, loss):
    return (B / (loss - E)) ** (1 / b)
```

```python solution
import numpy as np

E, A, a, B, b = 1.69, 406.4, 0.34, 410.7, 0.28
L = lambda N, D: E + A / N ** a + B / D ** b

def best_split(C):
    N = 10 ** np.linspace(6, 13, 70001)
    return N[np.argmin(L(N, C / 6 / N))]

def needed_tokens(N, loss):
    rest = loss - E - A / N ** a
    return (B / rest) ** (1 / b) if rest > 0 else float("inf")
```

```python tests
C = 3.0e23
N = best_split(C)
D = C / 6 / N
check_close(a * A / N ** a / (b * B / D ** b), 1.0, "both error terms are balanced at the optimum", tol=2e-3)
check(2e10 < N < 7e10, "tens of billions of parameters")
t = needed_tokens(1e10, 2.0)
check_close(L(1e10, t), 2.0, "with so many tokens the loss is reached", tol=1e-9)
check(needed_tokens(1e8, 2.0) == float("inf"), "a very small model never gets there")
```

**Line by line.** The first test is the condition derived above. In the starter `needed_tokens` forgets the error of the model itself. The last test shows the limit of "train longer": a model with 100 million parameters can't reach 2.0, even with infinitely much text.
:::

## 10.4 Emergence, and limits

Some abilities seem to appear suddenly: a model with 10 billion parameters can't add three-digit numbers at all, one with 100 billion can. Such **emergent abilities** were seen as a sign of something mysterious. Schaeffer and others (2023) pointed out that it's often a matter of the measurement: if an answer counts only when *all* the digits are right, a smooth improvement per digit looks like a jump. For the user the jump is real all the same.

What limits scaling?

- **Data.** Good human text on the internet amounts to some tens of trillions of tokens, and the largest runs have already used a good part of it. Images, video and synthetic text extend it.
- **Energy and money.** A factor of ten in computing reduces the gap to $E$ by only about 30 % (each of the two error terms shrinks by $\sqrt{10}^{\,-0.3}\approx0.7$).
- **Other ways to spend computing.** Since 2024 a growing part goes into the training *after* the pretraining, and into longer thinking when answering (Module 15). These have scaling laws of their own.

:::quiz multi
Which conclusions from the scaling laws are justified?
- [x] With small, cheap runs one can predict the loss of a large one
- [x] For a fixed budget there's a best model size
- [ ] A lower loss guarantees that a certain task will be solved
- [x] Each further improvement of the same size costs several times more
> The laws predict the loss. What a model *can do* with this loss must be measured.
:::

## Challenge questions

1. **A smooth jump.** A model gets each digit right with the probability $p$, and $p$ grows smoothly with size: 0.5, 0.7, 0.85, 0.93, 0.97, 0.99. How does the accuracy for a ten-digit answer develop?

:::answer Answer
$p^{10}$: 0.001, 0.03, 0.20, 0.48, 0.74, 0.90. For the first two sizes "it can't do it", and then the ability "emerges" within a factor of ten in size. In terms of the probability per digit nothing special happens. So look at the logarithm of the probability too, if you want to know early whether a model is on its way.
:::

2. **Why a power law?** Give a plausible reason why the loss falls with a power of the number of tokens.

:::answer Answer
Knowledge and patterns in language are distributed like words: few are frequent, very many are rare (Zipf's law: the frequency is proportional to 1/rank). A model learns what it has seen often enough. With ten times more text it reaches patterns that are ten times rarer, and each of these contributes less to the loss. Adding up a tail that falls like a power gives a power. It's a sketch, not a proof; a complete theory doesn't exist.
:::

## Plan your project: your own scaling law

Train small models with 1000 to 60 000 parameters on the stories with the same number of tokens. Plot (as text) the loss against the size, subtract the best possible loss, and fit an exponent.

**What to build.** (1) Five dimensions. (2) Training with the same number of steps, validation loss. (3) A fit $L = E+A/N^\alpha$, with $E$ from a search.

**Milestones.** Smaller models are worse in an orderly way; the largest differences are at the small end.

:::answer Full solution with line-by-line explanation
*This program trains real models. It takes roughly 3 minutes in the browser, longer on a phone, and about 18 seconds with Python on a computer (copy it next to `tinyllm.py`).*

```python
import numpy as np
from tinyllm import GPT, Words, stories, train, batch

text = " <end> ".join(stories(6000, 0))
tok = Words(text)
ids = np.array(tok.encode(text))
val = np.array(tok.encode(" <end> ".join(stories(500, 9))))

def val_loss(model):
    r = np.random.default_rng(3)
    return float(np.mean([model.loss(*batch(val, 32, 64, r)).data for _ in range(4)]))

N, L = [], []
for d in (4, 8, 12, 20, 32, 48):
    runs = []
    for seed in (0, 1):
        m = GPT(tok.size, dim=d, heads=2, layers=1, block=32, seed=seed)
        train(m, ids, steps=350, lr=6e-3, seed=seed)
        runs.append(val_loss(m))
    N.append(m.n_params())
    L.append(np.mean(runs))
    print(f"dim {d:3d}: {N[-1]:6d} parameters, validation loss {L[-1]:.3f}  " + "#" * int(40 * (L[-1] - 0.4)))

N, L = np.array(N), np.array(L)
best = None
for E in np.linspace(0.2, L.min() - 0.005, 200):
    k, c = np.polyfit(np.log(N), np.log(L - E), 1)
    err = ((np.log(L - E) - k * np.log(N) - c) ** 2).sum()
    if best is None or err < best[0]:
        best = (err, E, -k, np.exp(c))
_, E, alpha, A = best
print(f"fit: L = {E:.2f} + {A:.1f} / N^{alpha:.2f}")
for n in (N[-1] * 10,):
    print(f"prediction for {n} parameters: {E + A / n ** alpha:.3f}")
```

**Two seeds** per size, since single runs of such small models scatter.

**The fit** goes through all possible values of $E$ and draws a straight line through $\ln(L-E)$ for each one. The best line wins.

**Reading the results.** The curve bends as in the literature, and one can predict the next point. But don't believe the exponent too much: with six points and three parameters, many curves fit. The laws from large laboratories rest on hundreds of runs over six orders of magnitude. And a law for toy stories says nothing about real text: $E$ and the exponents depend on the data.
:::
