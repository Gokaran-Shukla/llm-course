---
title: "Smaller Models: Quantisation and Distillation"
part: Part V · Using Language Models
focus: ★★ Important
time: 6 h
summary: A model with 70 billion parameters on a laptop? Fewer bits per number make it possible. Scales and zero points, one scale per channel, why outliers do the damage, the ideas behind GPTQ and AWQ; pruning; and distillation, in which a small model learns from a large one's probabilities instead of from text. Project - from 16 bits to 2, and a student with a teacher.
---

The previous module showed that writing speed depends on the number of *bytes* read per token. So the most effective way to a faster and cheaper model is to make it smaller. There are three ways: fewer bits per number, fewer numbers, or another, smaller model that has learned from the large one.

## 18.1 Rounding well

**Uniform quantisation** with $b$ bits: choose a scale $s$ and store integers,

$$k = \mathrm{round}(w/s),\qquad\hat w = s\,k,\qquad s = \frac{\max|w|}{2^{b-1}-1} .$$

The rounding error is evenly distributed in $[-s/2,s/2]$, with the variance $s^2/12$. One bit less doubles $s$ and quadruples the error.

**One scale for how many numbers?** A single outlier determines $s$ for all. So one takes one scale per row (*per channel*), or per group of 32 or 128 numbers. The extra scales cost about half a bit per weight, and are worth it.

:::exercise Quantise
Write `quantize(W, bits, per_row)`: the rounded matrix $\hat W$. With `per_row` each row has its own scale, otherwise there's one for the whole matrix.

```python starter
import numpy as np

def quantize(W, bits, per_row=True):
    s = np.abs(W).max() / 2 ** bits
    return np.round(W / s) * s
```

```python solution
import numpy as np

def quantize(W, bits, per_row=True):
    top = 2 ** (bits - 1) - 1
    s = np.abs(W).max(1, keepdims=True) if per_row else np.abs(W).max()
    s = np.where(s == 0, 1, s) / top
    return np.round(W / s) * s
```

```python tests
import numpy as np
rng = np.random.default_rng(0)
W = rng.normal(size=(8, 256))
Q = quantize(W, 4)
check(all(len(np.unique(np.round(r, 9))) <= 15 for r in Q), "4 bits: at most 15 different values per row")
s = np.abs(W).max(1, keepdims=True) / 127
check_close(((quantize(W, 8) - W) ** 2).mean() / (s ** 2 / 12).mean(), 1, "the error is s²/12", tol=0.1)
W[0, 0] = 60
e = lambda r: ((quantize(W, 4, r) - W)[1:] ** 2).mean()
check(e(False) > 20 * e(True), "one outlier spoils everything if there's only one scale")
```

**Line by line.** With $b$ bits there are integers from $-(2^{b-1}-1)$ to $2^{b-1}-1$. The last test puts one large number into the first row. With a common scale all the other rows are then rounded to almost nothing.
:::

## 18.2 Better than rounding

- **Rounding with regard to the result** (GPTQ, 2022). What matters isn't the error of $W$ but that of $\mathbf xW$ for typical $\mathbf x$. One rounds one column after the other, and corrects the remaining ones so that the error made is compensated as far as possible.
- **Protecting the important ones** (AWQ, 2023). A few input channels have much larger activations than the others. Their weights are scaled up before rounding, so that they lose less.
- **Training with rounding** (*quantisation-aware training*): round in the forward pass, and in the backward pass act as if nothing had happened.
- **Uneven steps**: numbers near zero are frequent, so put more steps there.

Rules of thumb for large models: 8 bits: no measurable loss. 4 bits: 1 to 3 % worse in tests. Below 3 bits it goes downhill quickly. **Better a larger model in 4 bits than a smaller one in 16** with the same memory.

:::quiz single
You have 24 GB. Which choice will probably give the best answers?
- [ ] 11 billion parameters in 16 bits
- [x] 34 billion parameters in 4 bits
- [ ] 80 billion parameters in 2 bits
- [ ] 5 billion parameters in 32 bits
> All need about 20 GB. Size counts more than precision, down to about 4 bits. At 2 bits the model is badly damaged.
:::

## 18.3 Leaving out

**Pruning** sets small weights to zero. Up to 50 % of the weights can go with little loss. But graphics cards calculate zeros just as fast as other numbers, so it brings nothing unless whole rows, heads or layers disappear. Removing complete layers from the second half of a large model harms surprisingly little, if one trains a little afterwards.

## 18.4 Learning from a teacher

**Distillation** (Hinton and others, 2015). A text says after "Lea is in the": *garden*. One bit of truth. A large model says: garden 25 %, kitchen 24 %, library 26 %, station 25 %, everything else 0. That's far more information: *all* possible answers and their proportions. The student learns this distribution:

$$\mathcal L = \mathrm{KL}(p_T\,\|\,p_S) = \sum_ip_T(i)\ln\frac{p_T(i)}{p_S(i)} .$$

For large models a simpler way is often used: the teacher *writes* texts, questions, chains of thought, and the student is trained on them in the ordinary way. One doesn't need the teacher's probabilities for this. Nearly all the good small models of recent years came about like this. (The terms of use of many providers forbid it for competing models.)

:::exercise The distillation loss
Write `distill(student, teacher, tau)`: both are logits (positions, vocabulary). The mean over the positions of $\tau^2\,\mathrm{KL}(p_T\|p_S)$, with both distributions at temperature τ. Return also the gradient with respect to the student's logits, which is $\frac{\tau}{n}(p_S-p_T)$.

```python starter
import numpy as np

def distill(student, teacher, tau=1.0):
    return float(((student - teacher) ** 2).mean()), 2 * (student - teacher) / student.size
```

```python solution
import numpy as np

def distill(student, teacher, tau=1.0):
    def logp(z):
        z = z / tau
        z = z - z.max(-1, keepdims=True)
        return z - np.log(np.exp(z).sum(-1, keepdims=True))
    s, t = logp(student), logp(teacher)
    n = len(student)
    loss = tau ** 2 * float((np.exp(t) * (t - s)).sum() / n)
    return loss, tau * (np.exp(s) - np.exp(t)) / n
```

```python tests
import numpy as np
rng = np.random.default_rng(0)
S, D = rng.normal(size=(2, 3, 5))
check_close(distill(D, D)[0], 0, "a perfect student")
check_close(distill(D + 7, D)[0], 0, "a constant shift of the logits means nothing", tol=1e-12)
for tau in (1.0, 2.0):
    l, g = distill(S, D, tau)
    E = np.zeros_like(S); E[1, 2] = 1e-6
    num = (distill(S + E, D, tau)[0] - distill(S - E, D, tau)[0]) / 2e-6
    check_close(g[1, 2], num, f"the gradient at tau = {tau}", tol=1e-7)
```

**Line by line.** A higher temperature raises the small probabilities, so that the student hears more about "wrong but not absurd" answers. The factor $\tau^2$ keeps the gradients at about the same size. The second test shows why one doesn't simply compare logits.
:::

:::quiz multi
Which statements are correct?
- [x] Quantising from 16 to 4 bits makes writing up to four times faster on a laptop
- [x] The teacher's probabilities contain more information than the one right token
- [ ] Setting 30 % of the weights to zero makes the calculation on a graphics card 30 % faster
- [x] A scale per group of 32 weights limits the damage by outliers
> Scattered zeros are calculated like all other numbers.
:::

## Challenge questions

1. **Why does it work at all?** A weight like 0.0137 becomes 0.02 in 4 bits, an error of 50 %. Why does the model survive that?

:::answer Answer
Each output is a sum of thousands of products. The rounding errors are nearly independent and have random signs, so they add up like $\sqrt n$ while the signal adds up like $n$ (for the directions that count). In addition the layer normalisation and the residual stream forgive small disturbances; during the training the model was exposed to noise all the time. Errors that point *in the same direction* are dangerous, and these come from outliers. That's why the good methods are all about outliers.
:::

2. **One bit.** There are models with weights from $\{-1,0,+1\}$ only (BitNet). How can that work, when quantising to 2 bits destroys a model?

:::answer Answer
They aren't quantised afterwards, but *trained* like this from the start. The network learns to get along with three values, by distributing the information over more weights. Multiplications become additions, which saves energy on suitable hardware. The price: for the same quality one needs more parameters, and the training itself still runs with precise numbers in the background. Whether it's worthwhile depends on the hardware.
:::

## Plan your project: how far down?

Train a model. Round all its matrices to 8, 6, 4, 3 and 2 bits, with one scale per matrix and with one per row, and measure the loss. Then train a small student: once on text, once with the teacher's probabilities.

**What to build.** (1) Quantisation of a complete model. (2) A table. (3) A training with soft targets with the library.

**Milestones.** 8 bits: no difference. Somewhere below 4 bits it breaks.

:::answer Full solution with line-by-line explanation
*This program trains real models. It takes roughly 3 minutes in the browser, longer on a phone, and about 20 seconds with Python on a computer (copy it next to `tinyllm.py`).*

```python
import numpy as np
from tinyllm import GPT, Adam, Words, stories, train, batch, softmax

text = " <end> ".join(stories(6000, 0))
tok = Words(text)
ids = np.array(tok.encode(text))
val = np.array(tok.encode(" <end> ".join(stories(400, 9))))
teacher = GPT(tok.size, dim=48, heads=4, layers=2, block=40)
train(teacher, ids, steps=500)

def val_loss(m):
    return float(np.mean([m.loss(*batch(val, 40, 64, np.random.default_rng(s))).data for s in range(3)]))

def rounded(m, bits, per_row):
    q = GPT(tok.size, dim=48, heads=4, layers=2, block=40)
    for k, t in m.p.items():
        w = t.data
        if w.ndim == 2:
            top = 2 ** (bits - 1) - 1
            s = (np.abs(w).max(1, keepdims=True) if per_row else np.abs(w).max()) / top
            w = np.round(w / s) * s
        q.p[k].data = w.astype(np.float32)
    return q

size = sum(t.data.size for t in teacher.p.values() if t.data.ndim == 2)
print(f"32 bits: loss {val_loss(teacher):.3f}, {size * 4 / 1000:.0f} kB")
for bits in (8, 6, 5, 4, 3, 2):
    a, b = (val_loss(rounded(teacher, bits, r)) for r in (False, True))
    print(f"{bits:2d} bits: one scale per matrix {a:.3f}, per row {b:.3f}   {size * bits / 8000:.0f} kB")

few = ids[:4000]                                               # the student gets little text
def student(soft, steps=400):
    m = GPT(tok.size, dim=24, heads=2, layers=1, block=40, seed=2)
    opt, rng = Adam(m.params()), np.random.default_rng(0)
    for s in range(steps):
        x, y = batch(few, 40, 16, rng)
        if soft:
            p = softmax(teacher(x).data)
            loss = (m(x).logsoftmax() * (-p)).sum(-1).mean()    # cross-entropy with the whole distribution
        else:
            loss = m.loss(x, y)
        loss.backward()
        opt.step(6e-3 * min(1, (s + 1) / 20) * (1 - s / (steps + 20)))
    return m

print(f"teacher: {teacher.n_params()} parameters")
for soft in (False, True):
    m = student(soft)
    print(f"student, {m.n_params()} parameters, {'learns from the teacher' if soft else 'learns from the text   '}: loss {val_loss(m):.3f}")
```

**`rounded`** builds a copy of the model with rounded matrices. The normalisation factors stay exact: there are so few of them.

**The soft loss** $-\sum_ip_T(i)\ln p_S(i)$ differs from the KL only by the teacher's entropy, a constant.

**Reading the results.** Down to about 5 bits hardly anything happens, then it goes downhill, later with one scale per row. Our model is tiny; in large models, in which errors average out over thousands of numbers, 4 bits are still good. The student with the teacher beats the one with the text only: from the same 4000 tokens it gets more information per token.
:::
