---
title: "Training on Many Machines"
part: Part III · Scale
focus: ★★ Important
time: 7 h
summary: A large model fits into no single graphics card, and would take centuries on one. Data, tensor and pipeline parallelism, and what each one has to communicate; ZeRO and sharding; mixed precision and loss scaling; gradient checkpointing; failures. All of it simulated in NumPy and checked against the calculation on one machine. Project - plan a training run on 1024 cards.
---

A model with 70 billion parameters needs 140 GB for its weights in 16 bits. In training gradients and the averages of Adam are added: about ten times more. One card has 80 to 200 GB. So model, data and memory must be divided, and the parts must talk to each other.

## 12.1 What fills the memory

For $N$ parameters with Adam in mixed precision:

| | Bytes per parameter |
|---|---|
| weights in 16 bits | 2 |
| gradients in 16 bits | 2 |
| weights in 32 bits (master copy) | 4 |
| Adam: m and v in 32 bits | 8 |
| **sum** | **16** |

In addition there are the **activations**: all the intermediate results that the backward pass needs. They grow with batch × length × layers × dimension.

**Gradient checkpointing** saves these: keep only the input of each block, and calculate the inside again in the backward pass. That costs a third more time, and reduces the activations by a factor of ten or more.

## 12.2 Three ways to divide

**Data parallelism.** Each card has the whole model and works on its own part of the batch. Then the gradients are averaged (*all-reduce*), and all take the same step. Simple, but the whole model must fit into one card.

**Tensor parallelism.** Each matrix is divided. For $\mathbf y = \mathbf xW$ one can split

- the *columns* of $W$: each card calculates a part of $\mathbf y$,
- the *rows*: each card gets a part of $\mathbf x$, and the partial results are *added*.

In a feed-forward network the first matrix is split by columns and the second by rows. Then the cards must communicate only once per layer. This needs very fast connections, so it's done within one machine.

**Pipeline parallelism.** Card 1 has the layers 1–10, card 2 the layers 11–20, and so on. Only the activations at the borders are sent. So that not all but one are waiting, the batch is cut into small pieces that follow one another like cars on an assembly line.

Large runs combine all three: tensor parallelism in the machine, pipelines between machines, data parallelism over groups of machines.

:::exercise A divided feed-forward network
Calculate `relu(x @ W1) @ W2` on `p` simulated cards. `W1` is split by columns, `W2` by rows. Each card may use only its own parts. At the end the partial results are added. Return the result and the number of floats that each card has to send.

```python starter
import numpy as np

def parallel_ffn(x, W1, W2, p):
    parts1 = np.split(W1, p, axis=1)
    parts2 = np.split(W2, p, axis=1)
    partial = [np.maximum(x @ a, 0) @ b for a, b in zip(parts1, parts2)]
    return np.concatenate(partial, 1), partial[0].size
```

```python solution
import numpy as np

def parallel_ffn(x, W1, W2, p):
    parts1 = np.split(W1, p, axis=1)
    parts2 = np.split(W2, p, axis=0)
    partial = [np.maximum(x @ a, 0) @ b for a, b in zip(parts1, parts2)]
    return sum(partial), partial[0].size
```

```python tests
import numpy as np
rng = np.random.default_rng(0)
x, W1, W2 = rng.normal(size=(3, 8)), rng.normal(size=(8, 32)), rng.normal(size=(32, 8))
exact = np.maximum(x @ W1, 0) @ W2
for p in (1, 2, 4):
    y, sent = parallel_ffn(x, W1, W2, p)
    check_close(y, exact, f"the same result with {p} cards", tol=1e-10)
check(sent == 24, "only the output is sent, not the wide hidden layer")
```

**Line by line.** Each card calculates its own part of the hidden layer: columns of `W1`. ReLU works on each number alone, so no communication is necessary. Its part of the hidden layer meets exactly the matching rows of `W2`. The product is a sum over the hidden units, so the partial sums only have to be added.
:::

## 12.3 Sharding the optimiser

In data parallelism each card keeps the same 16 bytes per parameter. What a waste. **ZeRO** (Rajbhandari and others, 2020), in PyTorch **FSDP**, gives each card only a part:

- stage 1: the averages of Adam are divided,
- stage 2: the gradients too,
- stage 3: the weights too. Before a layer is calculated, its weights are collected from all the cards; afterwards they're thrown away.

With $P$ cards the memory per card falls from $16N$ to $16N/P$. The price is communication.

:::quiz single
A model with 13 billion parameters should be trained on 8 cards with 80 GB each. Which statement is correct?
- [ ] Plain data parallelism is enough
- [x] Plain data parallelism needs 208 GB per card; with full sharding it's 26 GB plus activations
- [ ] It's impossible with 8 cards
- [ ] Sharding halves the memory at best
> 16 × 13 = 208 GB. Divided by 8: 26 GB.
:::

## 12.4 Fewer bits

Calculations in 16 bits are twice as fast as in 32, and need half the memory. There are two formats:

- **fp16**: 5 bits for the exponent. The smallest normal number is $6\cdot10^{-5}$. Gradients are often smaller and become 0 (*underflow*). Remedy: multiply the loss by a large number (say, 65536), and divide the gradients by it afterwards: **loss scaling**.
- **bf16**: 8 bits for the exponent, as in 32 bits, but only 7 for the digits. The range is no problem. The standard today. Newer cards also calculate in 8 bits.

But the *sum* must be kept in 32 bits: with 7 binary digits $1+0.003 = 1$. Small updates would vanish without a trace. That's why the master copy exists.

:::exercise Why the master copy?
Simulate training in a low precision: `to_bf16(x)` rounds to 8 significant binary digits (it's given). Write `train_low(w, updates)`, in which the weight itself is rounded after each step, and `train_mixed(w, updates)`, which keeps a precise copy and rounds only for use.

```python starter
import numpy as np

def to_bf16(x):
    m, e = np.frexp(x)
    return np.ldexp(np.round(m * 256) / 256, e)

def train_low(w, updates):
    for u in updates:
        w = to_bf16(w - u)
    return w

def train_mixed(w, updates):
    return train_low(w, updates)
```

```python solution
import numpy as np

def to_bf16(x):
    m, e = np.frexp(x)
    return np.ldexp(np.round(m * 256) / 256, e)

def train_low(w, updates):
    for u in updates:
        w = to_bf16(w - u)
    return w

def train_mixed(w, updates):
    master = w
    for u in updates:
        used = to_bf16(master)          # what the forward pass would see
        master = master - u
    return to_bf16(master)
```

```python tests
import numpy as np
u = np.full(1000, 1e-3)
check_close(train_low(2.0, u), 2.0, "in low precision the weight never moves")
check_close(train_mixed(2.0, u), 1.0, "with a master copy it arrives", tol=0.01)
check_close(train_low(2.0, np.full(10, 0.125)), 0.75, "large steps are no problem")
```

**Line by line.** Near 2 the distance between neighbouring numbers in bf16 is 1/64 (above) or 1/128 (below). An update of 0.001 is less than half of it, and is rounded away a thousand times in a row. The master copy collects the small steps until together they make a visible one.
:::

## 12.5 Things break

With 16 000 cards something fails every few hours: a card, a cable, a power supply. So one saves **checkpoints** often, restarts automatically, and keeps spare machines. Worse are *silent* errors: a card calculates wrongly without a message. One compares results between cards, and watches the loss.

How much time do checkpoints cost? If saving takes $s$ and a failure occurs every $F$ hours on the average, the best interval is about $\sqrt{2sF}$ (Young's formula).

:::quiz multi
Which statements are correct?
- [x] In data parallelism with the same total batch, the result is the same as on one card, except for rounding
- [x] Pipeline parallelism sends less data than tensor parallelism
- [ ] Gradient checkpointing means saving the model on disk
- [x] In a mixture of experts tokens must be sent between cards
> The word "checkpoint" has two meanings: a saved model, and an activation that's kept for the backward pass.
:::

## Challenge questions

1. **Effective speed.** One card reaches 1000 TFLOP/s on paper. In a large run one gets 400. Where does the rest go?

:::answer Answer
Not everything is matrix multiplication: softmax, normalisation and copying run far below the peak. Matrix products themselves reach perhaps 80 %. Then the cards wait for data from others; in a pipeline there are gaps at the beginning and end; the slowest card determines the speed of all; reading data and checkpoints cost time, and failures too. 40–50 % is good.
:::

2. **Asynchronous?** Why don't the cards simply work on, each at its own speed, with slightly old weights?

:::answer Answer
That was common around 2012. The gradients then belong to weights that no longer exist, and this acts like additional noise, so that one needs more steps. Moreover, a run can't be repeated exactly, and errors can't be found. With fast networks waiting is cheaper. The idea lives on in a different form: distant data centres train independently for some hundred steps and then average their weights (DiLoCo).
:::

## Plan your project: a training plan

You have 1024 cards (128 machines with 8 cards each, 80 GB, 1000 TFLOP/s at 40 % utilisation). Plan the training of a model with 70 billion parameters on 15 trillion tokens: time, memory per card for different divisions, and checkpoint interval. Then test data parallelism with sharding on a small model: does the simulated cluster calculate the same as one machine?

**What to build.** (1) The table. (2) A simulation: 4 cards, each calculates the gradient on a quarter of the batch, the average is formed, and each card updates only its quarter of the parameters.

**Milestones.** The parameters after 5 steps agree to rounding.

:::answer Full solution with line-by-line explanation
```python
import numpy as np
from tinyllm import GPT, Adam

N, D, cards, flops = 70e9, 15e12, 1024, 1000e12 * 0.4
days = 6 * N * D / (cards * flops) / 86400
print(f"time: {days:.0f} days")
for name, tensor, pipe in (("data parallel only", 1, 1), ("tensor 8", 8, 1), ("tensor 8, pipeline 4", 8, 4)):
    model = tensor * pipe                                               # cards that share one copy of the model
    copies = cards // model
    plain, zero = 16 * N / model / 1e9, 4 * N / model / 1e9 + 12 * N / cards / 1e9
    print(f"{name:22s}: {copies:4d} copies, {plain:7.1f} GB per card; with a sharded optimiser {zero:6.1f} GB"
          f"  {'fits' if zero < 60 else 'does not fit'}")
save, fail = 2 / 60, 8.0                                                # hours
print(f"checkpoint every {60 * np.sqrt(2 * save * fail):.0f} minutes")

# --- simulation: 4 cards, data parallel, optimiser sharded
def fresh():
    return GPT(vocab=30, dim=16, heads=2, layers=1, block=8, seed=1)

rng = np.random.default_rng(0)
batches = [(rng.integers(0, 30, (16, 8)), rng.integers(0, 30, (16, 8))) for _ in range(5)]

one = fresh()
opt = Adam(one.params(), clip=0)
for x, y in batches:
    one.loss(x, y).backward()
    opt.step()

P = 4
cluster = [fresh() for _ in range(P)]
owner = [k % P for k in range(len(one.params()))]                       # which card updates which array
opts = [Adam([p for p, o in zip(m.params(), owner) if o == c], clip=0) for c, m in enumerate(cluster)]
for x, y in batches:
    for c, m in enumerate(cluster):
        m.loss(x[c::P], y[c::P]).backward()                             # each card: a quarter of the batch
    for arrays in zip(*(m.params() for m in cluster)):                  # all-reduce: the mean of the gradients
        g = sum(a.grad for a in arrays) / P
        for a in arrays:
            a.grad = g.copy()
    for c, m in enumerate(cluster):                                     # each one updates its own part ...
        opts[c].step()
    for k, arrays in enumerate(zip(*(m.params() for m in cluster))):    # ... and sends it to the others
        for a in arrays:
            a.data = arrays[owner[k]].data.copy()
            a.grad = None
diff = max(np.abs(a.data - b.data).max() for a, b in zip(one.params(), cluster[2].params()))
print(f"largest difference between one machine and the cluster after 5 steps: {diff:.1e}")
```

**The table.** Without dividing the model it doesn't fit, not even with a sharded optimiser: weights and gradients in 16 bits alone need 280 GB. Eight cards with tensor parallelism are just enough, and with a pipeline there's room for activations.

**The simulation.** `x[c::P]` gives each card a quarter of the batch. The mean of the four mean gradients is the mean gradient of the whole batch.

**`owner`.** Each array of parameters belongs to one card, which alone keeps the averages of Adam for it. After the step it distributes the new values.

**Reading the results.** The difference is rounding error. With clipping one more message would be necessary: the length of the *whole* gradient, to which each card contributes its part.
:::
