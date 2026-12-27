---
title: "Embeddings and Learning by Gradient"
part: Part I · Foundations
focus: ★★★ Essential
time: 8 h
summary: The first neural language model. Words as vectors that are learned; a small network that predicts the next word; the gradient of softmax and cross-entropy, derived; backpropagation as bookkeeping, with an automatic differentiation in forty lines; stochastic gradient descent, momentum and Adam. Project - Bengio's model of 2003, trained in your browser, and a look at the vectors it has found.
---

A table can't know that *cat* and *dog* are similar. A neural network can, because it doesn't store words but **vectors**, and adjusts them until its predictions are good. This module contains all the mathematics of learning that the rest of the course needs.

## 3.1 Words as vectors

Give every token $i$ a vector $\mathbf e_i\in\mathbb R^d$, a row of the matrix $E$ with $V$ rows. At the start the numbers are random. During training they move. Tokens that occur in similar surroundings get similar vectors, since that's what helps the prediction. "You shall know a word by the company it keeps", wrote the linguist J. R. Firth in 1957.

Directions acquire meaning too. In good embeddings the difference *king − man + woman* lies near *queen*. Nobody has put this in.

Similarity is measured by the cosine of the angle:

$$\cos(\mathbf a,\mathbf b) = \frac{\mathbf a\cdot\mathbf b}{|\mathbf a||\mathbf b|}.$$

## 3.2 The first neural language model

Bengio and others (2003) looked at the last $n$ tokens, put their vectors side by side, and sent them through a hidden layer:

$$\mathbf x = [\mathbf e_{w_{t-n}};\dots;\mathbf e_{w_{t-1}}],\qquad\mathbf h = \tanh(\mathbf xW_1+\mathbf b),\qquad\mathbf z = \mathbf hW_2,\qquad p = \mathrm{softmax}(\mathbf z).$$

The parameters are $E$, $W_1$, $\mathbf b$ and $W_2$. We look for those that make the cross-entropy small.

## 3.3 The gradient, by hand

How does the loss $L = -\ln p_y$ change if logit $z_i$ changes? With $p_i = e^{z_i}/Z$ and $Z = \sum_je^{z_j}$:

$$L = -z_y+\ln Z,\qquad\frac{\partial L}{\partial z_i} = -\delta_{iy}+\frac{e^{z_i}}Z\quad\Rightarrow\quad\boxed{\;\frac{\partial L}{\partial z_i} = p_i-\delta_{iy}\;}$$

This is the most important formula of the course. In words: *predicted minus true*. If the model gives the right token the probability 0.9, its logit is pushed up with the strength 0.1; if it gives 0.01, with 0.99. All the other logits are pushed down in proportion to their probability. When the prediction is right, nothing happens.

The rest is the **chain rule**. For a layer $\mathbf y = \mathbf xW$ with the known gradient $\mathbf g = \partial L/\partial\mathbf y$ (as a row):

$$\frac{\partial L}{\partial W} = \mathbf x^T\mathbf g,\qquad\frac{\partial L}{\partial\mathbf x} = \mathbf gW^T.$$

One goes through the network backwards, and hands the gradient from layer to layer: **backpropagation**. It costs about twice as much as the forward calculation, for *all* the parameters together. That's why networks with billions of parameters can be trained.

:::exercise The gradient of the last layer
`h` (batch, d) are the hidden vectors, `W` (d, V) the weights, `y` the right tokens. Return the mean loss and its gradients with respect to `W` and `h`.

```python starter
import numpy as np

def last_layer(h, W, y):
    z = h @ W
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    n = len(y)
    loss = -np.log(p[np.arange(n), y]).mean()
    g = p
    return loss, h.T @ g, g @ W.T
```

```python solution
import numpy as np

def last_layer(h, W, y):
    z = h @ W
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    n = len(y)
    loss = -np.log(p[np.arange(n), y]).mean()
    g = p.copy()
    g[np.arange(n), y] -= 1
    g /= n
    return loss, h.T @ g, g @ W.T
```

```python tests
import numpy as np
rng = np.random.default_rng(0)
h, W, y = rng.normal(size=(5, 4)), rng.normal(size=(4, 6)), rng.integers(0, 6, 5)
loss, gW, gh = last_layer(h, W, y)
def num(A, i):
    e = 1e-6; o = A[i]
    A[i] = o + e; a = last_layer(h, W, y)[0]
    A[i] = o - e; b = last_layer(h, W, y)[0]
    A[i] = o
    return (a - b) / (2 * e)
check_close(gW[1, 2], num(W, (1, 2)), "gradient of a weight, against a difference quotient", tol=1e-6)
check_close(gh[3, 0], num(h, (3, 0)), "gradient of a hidden value", tol=1e-6)
check_close(last_layer(h, W, y)[1].sum(1), np.zeros(4), "each row of the weight gradient adds up to 0", tol=1e-9)
```

**Line by line.** `g[np.arange(n), y] -= 1` is the $-\delta_{iy}$. Division by `n` comes from the mean over the batch. `h.T @ g` collects the outer products of all the examples. The last test is a consequence of the softmax: pushing all the logits of an example together changes nothing, so the gradient has no component in this direction.
:::

## 3.4 Automatic differentiation

Nobody writes these formulas for a whole network. One writes the forward calculation, and lets the machine keep a record. Each result remembers its inputs, and how to pass a gradient back to them. Then `backward()` goes through the record in reverse order. Here's a complete one for numbers:

```python
import math

class Value:
    def __init__(self, x, parents=(), back=lambda g: ()):
        self.x, self.parents, self.back, self.grad = x, parents, back, 0.0

    def __add__(self, o):
        return Value(self.x + o.x, (self, o), lambda g: (g, g))

    def __mul__(self, o):
        return Value(self.x * o.x, (self, o), lambda g: (g * o.x, g * self.x))

    def tanh(self):
        t = math.tanh(self.x)
        return Value(t, (self,), lambda g: (g * (1 - t * t),))

    def backward(self):
        order, seen = [], set()
        def visit(v):
            if v not in seen:
                seen.add(v)
                for p in v.parents:
                    visit(p)
                order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):
            for p, g in zip(v.parents, v.back(v.grad)):
                p.grad += g                          # += : a value may be used several times

a, b = Value(0.5), Value(-1.2)
y = (a * b + a).tanh() * b
y.backward()
print("dy/da", round(a.grad, 6), " dy/db", round(b.grad, 6))
f = lambda a, b: math.tanh(a * b + a) * b
print("check", round((f(0.500001, -1.2) - f(0.499999, -1.2)) / 2e-6, 6), round((f(0.5, -1.199999) - f(0.5, -1.200001)) / 2e-6, 6))
```

The class `T` in the course library `tinyllm` does the same with whole arrays. PyTorch does the same with whole arrays on a graphics card.

:::quiz single
Why does `backward` add to `p.grad` instead of setting it?
- [ ] To avoid rounding errors
- [x] Because a value can influence the result in several ways, and the contributions add up
- [ ] Because gradients of several batches must be collected
- [ ] It makes no difference
> In the example a is used twice. With = the second contribution would erase the first. (Collecting several batches is a welcome side effect.)
:::

## 3.5 Going downhill

**Stochastic gradient descent** takes a small random batch, calculates the gradient $\mathbf g$ and moves: $\theta\leftarrow\theta-\eta\,\mathbf g$. The learning rate $\eta$ is the most important number of the whole training: too large, and the loss explodes; too small, and nothing happens.

**Adam** (Kingma and Ba, 2015) gives each parameter its own step size. It keeps running averages of the gradient and of its square:

$$m\leftarrow\beta_1m+(1-\beta_1)g,\qquad v\leftarrow\beta_2v+(1-\beta_2)g^2,\qquad\theta\leftarrow\theta-\eta\frac{\hat m}{\sqrt{\hat v}+\epsilon},$$

with $\hat m = m/(1-\beta_1^t)$ and $\hat v = v/(1-\beta_2^t)$. The correction matters at the beginning, when the averages still contain their starting value 0. The size of the step is about $\eta$, whatever the size of the gradient. Rare tokens, which seldom get a gradient, profit from this.

:::exercise Adam
Write one step. `state` is a dictionary with `m`, `v` and `t`.

```python starter
import numpy as np

def adam_step(theta, g, state, lr=0.1, b1=0.9, b2=0.999, eps=1e-8):
    state["t"] += 1
    state["m"] = b1 * state["m"] + (1 - b1) * g
    state["v"] = b2 * state["v"] + (1 - b2) * g ** 2
    return theta - lr * state["m"] / (np.sqrt(state["v"]) + eps)
```

```python solution
import numpy as np

def adam_step(theta, g, state, lr=0.1, b1=0.9, b2=0.999, eps=1e-8):
    state["t"] += 1
    t = state["t"]
    state["m"] = b1 * state["m"] + (1 - b1) * g
    state["v"] = b2 * state["v"] + (1 - b2) * g ** 2
    m, v = state["m"] / (1 - b1 ** t), state["v"] / (1 - b2 ** t)
    return theta - lr * m / (np.sqrt(v) + eps)
```

```python tests
import numpy as np
new = lambda: {"m": np.zeros(2), "v": np.zeros(2), "t": 0}
x = adam_step(np.zeros(2), np.array([1000.0, -0.001]), new())
check_close(x, [-0.1, 0.1], "the first step has the size lr, for large and small gradients", tol=1e-4)
s, x = new(), np.array([3.0, -4.0])
for _ in range(400):
    x = adam_step(x, 2 * x * np.array([1.0, 100.0]), s)
check(np.abs(x).max() < 0.05, "finds the minimum of a long narrow valley")
```

**Line by line.** Without the correction the first step would be $0.1g/\sqrt{0.001g^2}\approx3.2$ times too large. The first test shows the character of Adam: a gradient of 1000 and one of 0.001 lead to steps of the same length. The second test is a valley that's 100 times steeper in one direction. Plain gradient descent would have to use the small step for both.
:::

## Challenge questions

1. **A check at the start.** Before training the loss of a model with 50 000 tokens should be about 10.8. Why? What would 25 tell you?

:::answer Answer
An untrained model with small weights gives all tokens nearly the same probability, and $\ln50\,000 = 10.8$. A loss of 25 means that it's *sure of wrong things*: the logits are too large, usually because the weights were initialised with too large numbers. The training would waste its first thousand steps on correcting this. Always look at the first loss.
:::

2. **Tied weights.** Many models use the same matrix for the embedding and for the last layer ($W_2 = E^T$). What does this mean, and what's gained?

:::answer Answer
The logit of token $i$ becomes $\mathbf h\cdot\mathbf e_i$: the network must produce a vector that points in the direction of the token that it expects. This saves $V\cdot d$ parameters, in a small model perhaps a third of all. And rare tokens learn twice: as input when they're read, and as output whenever they're pushed down. Very large models often don't tie, since there the matrix is a small part, and the two roles are a little different.
:::

## Plan your project: the model of 2003

Train the model of section 3.2 with the last four words on the small stories, and compare it with the counting models of Module 1. Then look at the vectors of the names, things and places.

**What to build.** (1) Pairs of four tokens and the next one. (2) The network with `T` from the library. (3) Training with Adam. (4) Perplexity on new stories. (5) The nearest neighbours of some words by cosine.

**Milestones.** Perplexity close to the 4-gram model, with far fewer numbers; things lie near things, places near places.

:::answer Full solution with line-by-line explanation
```python
import numpy as np
from tinyllm import T, Adam, Words, cross_entropy, stories

tok = Words(" ".join(stories(2000, 1)))
V, n, d, hidden = tok.size, 4, 12, 64

def pairs(texts):
    X, Y = [], []
    for s in texts:
        ids = [0] * n + tok.encode(s) + [0]
        for t in range(n, len(ids)):
            X.append(ids[t - n:t])
            Y.append(ids[t])
    return np.array(X), np.array(Y)

(X, Y), (Xt, Yt) = pairs(stories(2000, 1)), pairs(stories(300, 2))
rng = np.random.default_rng(0)
w = lambda *s: T((rng.standard_normal(s) / np.sqrt(s[0])).astype(np.float32))
E, W1, b, W2 = w(V, d), w(n * d, hidden), T(np.zeros(hidden, np.float32)), w(hidden, V)

def logits(x):
    return (E[x].reshape(len(x), n * d) @ W1 + b).tanh() @ W2

opt = Adam([E, W1, b, W2], lr=0.01)
for step in range(1501):
    i = rng.integers(0, len(X), 128)
    loss = cross_entropy(logits(X[i]), Y[i])
    loss.backward()
    opt.step(0.01 * (1 - step / 1600))
    if step % 300 == 0:
        print(f"step {step:4d}  loss {float(loss.data):.3f}")
print("perplexity on new stories:", round(float(np.exp(cross_entropy(logits(Xt), Yt).data)), 2),
      " parameters:", sum(p.data.size for p in (E, W1, b, W2)))

U = E.data / np.linalg.norm(E.data, axis=1, keepdims=True)
for word in ("Mia", "ball", "garden", "has"):
    order = np.argsort(-U @ U[tok.index[word]])[1:4]
    print(f"{word:7s} is close to", [tok.words[k] for k in order])
```

**`E[x]`** picks the rows of the embedding matrix; the gradient flows back into exactly these rows.

**Initialisation** divides by the root of the number of inputs, so that the values keep their size from layer to layer.

**The learning rate** falls to nearly zero. At the end the steps must be small, since the gradient of a random batch is noisy.

**Reading the results.** The first loss is close to $\ln27 = 3.3$. The final perplexity is about that of the 4-gram. The neighbours show what the network has understood without being told: things lie near things and places near places. That's why it can handle combinations that it has never seen. Not every neighbourhood makes sense (look at the name): the network only groups what helps it to predict the next token, and with 1500 steps it isn't tidy yet.
:::
