---
title: "Where Am I? Positions and Long Contexts"
part: Part II · Modern Architecture
focus: ★★★ Essential
time: 6 h
summary: Attention alone doesn't know the order of the words. Learned and sinusoidal positions; rotary embeddings derived from one demand, that only distances should count; ALiBi; how contexts are stretched from thousands to millions of tokens, and why a long context isn't the same as a good memory. Project - train short, test long.
---

"The dog bites the man" and "The man bites the dog" contain the same words. For the attention of Module 4 both are the same *set* of vectors. The order must be put in separately.

## 7.1 Adding a position

The first solution: a vector for each position, added to the token vector.

- **Learned** (GPT-2): a matrix with one row for each position. Simple, but position 1025 of a model trained with 1024 has no row.
- **Sinusoidal** (the transformer of 2017): fixed waves with different wavelengths, $\sin(t\,\omega_i)$ and $\cos(t\,\omega_i)$ with $\omega_i = 10000^{-2i/d}$, like the hands of many clocks, from fast to slow.

Both add an *absolute* position to the content. But for language it's mostly the *distance* that counts: an adjective belongs to the noun after it, wherever in the text they stand.

## 7.2 Rotary positions

**RoPE** (Su and others, 2021) is used by most models today. The idea: don't add anything. *Rotate* queries and keys by an angle proportional to their position.

Take two components as a point in the plane. Rotate the query at position $t$ by $t\omega$ and the key at position $s$ by $s\omega$. The scalar product of two rotated vectors is

$$(R_{t\omega}\mathbf q)\cdot(R_{s\omega}\mathbf k) = \mathbf q\cdot(R_{-t\omega}R_{s\omega}\mathbf k) = \mathbf q\cdot(R_{(s-t)\omega}\mathbf k).$$

$$\boxed{\;\text{The score depends only on the distance }s-t.\;}$$

Each pair of components has its own frequency $\omega_i = 10000^{-2i/d}$: the fast pairs tell neighbours apart, the slow ones distant regions. The values aren't rotated, and there are no additional parameters.

:::exercise Rotate
Write `rotate(x, t, base)` for a vector `x` with an even number of components at position `t`: the pair number i (components 2i and 2i+1) is turned by the angle $t\cdot\text{base}^{-2i/d}$.

```python starter
import numpy as np

def rotate(x, t, base=10000.0):
    d = len(x)
    out = np.zeros(d)
    for i in range(d // 2):
        a = t * base ** (-2 * i / d)
        out[2 * i] = x[2 * i] * np.cos(a)
        out[2 * i + 1] = x[2 * i + 1] * np.sin(a)
    return out
```

```python solution
import numpy as np

def rotate(x, t, base=10000.0):
    d = len(x)
    out = np.zeros(d)
    for i in range(d // 2):
        a = t * base ** (-2 * i / d)
        c, s = np.cos(a), np.sin(a)
        out[2 * i] = x[2 * i] * c - x[2 * i + 1] * s
        out[2 * i + 1] = x[2 * i] * s + x[2 * i + 1] * c
    return out
```

```python tests
import numpy as np
rng = np.random.default_rng(0)
q, k = rng.normal(size=(2, 8))
check_close(rotate(q, 0), q, "position 0 changes nothing")
check_close(np.linalg.norm(rotate(q, 17)), np.linalg.norm(q), "the length is preserved")
check_close(rotate(q, 5) @ rotate(k, 2), rotate(q, 105) @ rotate(k, 102), "only the distance counts", tol=1e-9)
check(abs(rotate(q, 5) @ rotate(k, 2) - rotate(q, 2) @ rotate(k, 5)) > 1e-3, "but before and after are different")
from tinyllm import T, rope
check_close(rope(T(q[None]), [7]).data[0], rotate(q, 7), "the same as in the library", tol=1e-5)
```

**Line by line.** A rotation mixes both components; the starter only shrinks them. The third test is the property that we demanded. The fourth one shows that direction isn't lost: three to the left isn't the same as three to the right.
:::

**ALiBi** (Press and others, 2022) is simpler still: subtract from each score a penalty proportional to the distance, with a different slope for each head. Far tokens fade out.

:::quiz single
Why does RoPE rotate queries and keys, but not the values?
- [ ] To save time
- [x] Position should influence *where* one looks, not *what* is read there
- [ ] Values have an odd number of components
- [ ] Because the values are already normalised
> If the values were rotated, the same word would deliver something different at each position, and the following layers would have to undo it.
:::

## 7.3 Longer than trained

A model was trained with 4000 tokens and should read 100 000. With learned positions that's impossible, with RoPE nothing prevents it formally. But the slow rotations then reach angles that never occurred in training, and the quality collapses. Remedies:

- **Position interpolation**: squeeze the positions: $t\to t\cdot\frac{L_{old}}{L_{new}}$. All the angles are known again, but neighbours come closer together.
- **NTK-aware scaling and YaRN**: change the *base*, so that the slow pairs are squeezed and the fast ones aren't.
- In both cases a short additional training on long texts follows.
- **Train with a larger base from the beginning** ($10^6$ instead of $10^4$), which many newer models do.

```python
import numpy as np

d = 64
for base in (1e4, 1e6):
    w = base ** (-np.arange(0, d, 2) / d)
    turns = lambda L: (w * L / (2 * np.pi) > 1).sum()
    print(f"base {base:9.0f}: slowest pair needs {2 * np.pi / w[-1]:10.0f} tokens for one turn;"
          f" pairs that turn more than once within 4000 tokens: {turns(4000)}, within 100000: {turns(100000)}")
```

## 7.4 A long context isn't a memory

Context lengths of 100 000 to several million tokens are advertised. Three cautions:

- **Lost in the middle** (Liu and others, 2023): facts at the beginning or at the end are found more reliably than those in the middle.
- **A needle in a haystack** is an easy test: one strange sentence in a long text. Combining ten facts from ten places is much more difficult, and there the quality falls long before the advertised length.
- **Cost**: every token of the context must be read and kept (Module 17).

Put the important things at the beginning or the end, and leave out what isn't needed.

:::exercise Squeeze the positions
Write `positions(T, trained)`: the array of positions for a text of `T` tokens in a model trained with `trained` tokens. Up to this length use 0, 1, 2, …; beyond it interpolate so that the last position doesn't exceed `trained − 1`.

```python starter
import numpy as np

def positions(T, trained):
    return np.minimum(np.arange(T), trained - 1)
```

```python solution
import numpy as np

def positions(T, trained):
    p = np.arange(T, dtype=float)
    if T > trained:
        p *= (trained - 1) / (T - 1)
    return p
```

```python tests
import numpy as np
check_close(positions(4, 8), [0, 1, 2, 3], "short texts aren't changed")
p = positions(100, 25)
check_close([p[0], p[-1]], [0, 24], "from the first to the last trained position")
check_close(np.diff(p), np.full(99, 24 / 99), "equal distances")
check(len(np.unique(positions(50, 10))) == 50, "all positions are different")
```

**Line by line.** Cutting off, as in the starter, gives the same position to all the later tokens: their order would be lost. Fractions are no problem for rotations. For learned positions there would be no row 3.7.
:::

:::quiz multi
Which statements are correct?
- [x] With learned positions a model can't read further than it was trained
- [x] RoPE needs no additional parameters
- [ ] With a context of a million tokens, a model remembers everything in it equally well
- [x] Position interpolation makes neighbours harder to tell apart
> That's why a short training with the new spacing follows.
:::

## Challenge questions

1. **Why does decoding with RoPE and a cache need care?** In a cache the keys of earlier tokens are stored (Module 17). What must one watch?

:::answer Answer
The keys are stored *after* the rotation, each with its own position. The new token needs its true position, not 0. (The library calculates `start` from the length of the cache.) If one deletes tokens from the beginning to make room, all stored rotations still belong to the old positions. That's harmless, since only distances count: another advantage of relative positions.
:::

2. **Do transformers without any position work?** Models with a causal mask and no position at all ("NoPE") learn language astonishingly well. Where do they get the order from?

:::answer Answer
From the mask. The first token sees only itself, the tenth sees ten. If a head spreads its attention evenly, the average over $t$ tokens depends on $t$ (for example, the share of the first token is $1/t$). From this the next layers can calculate the position. An encoder without a mask couldn't do that.
:::

## Plan your project: train short, test long

Train three small models with a window of 24 tokens: with learned positions, with rotary positions, and without any. Test the loss at windows of 24 and of 72 tokens.

**What to build.** (1) Training on the small stories. (2) A test function for a given length. (3) For the learned positions beyond 24: say what happens.

**Milestones.** At 24 all of them are usable; at 72 one can't be used at all.

:::answer Full solution with line-by-line explanation
*This program trains real models. It takes roughly 4 minutes in the browser, longer on a phone, and about 23 seconds with Python on a computer (copy it next to `tinyllm.py`).*

```python
import numpy as np
from tinyllm import GPT, Words, stories, train, batch, cross_entropy

text = " <end> ".join(stories(6000, 0))
tok = Words(text)
ids = np.array(tok.encode(text))
val = np.array(tok.encode(" <end> ".join(stories(500, 9))))

def test(model, length):
    x, y = batch(val, length, 64, np.random.default_rng(1))
    z = model(x)
    late = np.zeros(y.shape)
    late[:, 12:] = 1                                 # leave out the first tokens, which have little to look at
    return float(cross_entropy(z, y, late).data)

for pos in ("learned", "rope", "none"):
    model = GPT(tok.size, dim=48, heads=4, layers=2, block=24, pos=pos)
    train(model, ids, steps=400, size=24)
    row = [f"{test(model, 24):.3f}"]
    try:
        row.append(f"{test(model, 72):.3f}")
    except IndexError:
        row.append("impossible: there is no row for position 24")
    print(f"{pos:8s} loss at 24 tokens: {row[0]},   at 72 tokens: {row[1]}")
```

**`late`.** At the beginning of a window nobody can know much. Counting these positions would make long windows look better for a trivial reason.

**`IndexError`.** The position matrix has 24 rows. That isn't bad programming, but the nature of the method.

**Reading the results.** The rotary model can read three times as far as it was trained, and it's the best of the three at both lengths. But it isn't free: the loss rises clearly, since distances occur that it never saw. That's why one stretches the positions and trains a little longer, as in section 7.3. The model without positions learns something too, as the second challenge question explains, but it suffers most from the unfamiliar length.
:::
