---
title: "Training a GPT"
part: Part I · Foundations
focus: ★★★ Essential
time: 8 h
summary: From an architecture to a model that has learned something. Batches of windows; the first loss; learning rate, warm-up and cosine decay; clipping, weight decay and dropout; training and validation loss; what to log and how to find mistakes. You train a transformer on small stories in the browser and test whether it has understood them. Project - the same with one, two and three layers, and a test of understanding.
---

All the parts are ready. Training is a loop of four lines: draw a batch, calculate the loss, calculate the gradient, take a step. The art lies in the numbers, and in noticing early when something is wrong.

## 6.1 The data

The training text is one long array of tokens. A batch consists of random windows of the length $L+1$: the first $L$ are the input, the last $L$ the targets, shifted by one.

```python
import numpy as np
from tinyllm import stories, Words, batch

text = " <end> ".join(stories(3))
tok = Words(text)
ids = np.array(tok.encode(text))
x, y = batch(ids, block=8, size=1, rng=np.random.default_rng(1))
print("input ", tok.decode(x[0]))
print("target", tok.decode(y[0]))
```

Each of the 8 positions is an example: after "Mia" comes "has", after "Mia has" comes "the", and so on.

## 6.2 The loop

```python
import numpy as np
from tinyllm import GPT, Adam, Words, stories, batch, generate

text = " <end> ".join(stories(4000, 0))
tok = Words(text)
ids = np.array(tok.encode(text))
val = np.array(tok.encode(" <end> ".join(stories(300, 99))))
model = GPT(tok.size, dim=48, heads=4, layers=2, block=40)
opt, rng = Adam(model.params()), np.random.default_rng(0)
steps, top, warm = 400, 3e-3, 20

def schedule(s):
    return top * min((s + 1) / warm, 0.5 * (1 + np.cos(np.pi * s / steps)) + 0.02)

def val_loss():
    r = np.random.default_rng(5)
    return np.mean([float(model.loss(*batch(val, 40, 32, r)).data) for _ in range(4)])

for s in range(steps + 1):
    loss = model.loss(*batch(ids, 40, 16, rng))
    loss.backward()
    norm = opt.step(schedule(s))
    if s % 80 == 0:
        print(f"step {s:3d}  loss {float(loss.data):.3f}  validation {val_loss():.3f}  gradient {norm:5.2f}  rate {schedule(s):.4f}")
for seed in range(3):
    print("-", tok.decode(generate(model, tok.encode("Lea has the"), 30, 0.8, seed=seed, stop=0)))
```

**The first loss** is close to $\ln V$ (here $\ln27 = 3.3$). If not, stop and look for the mistake.

**The size of the first weights** decides how fast learning begins. The number 0.02 from GPT-2 belongs to the dimension 768. The library uses $0.6/\sqrt d$, which gives the same there. With 0.02 this small model of dimension 48 needs three times as many steps until it understands anything. (Positions are put in by rotation, the subject of Module 7.)

**Warm-up.** In the first steps the averages in Adam are unreliable, and the gradients are large. So the rate rises linearly over the first 1–5 % of the training. Then it falls along a half cosine to nearly zero: large steps to explore, small ones to settle.

**Clipping.** If the length of the whole gradient exceeds a limit (usually 1), it's shortened to it. A single odd batch can't ruin the model any more.

:::exercise A learning-rate schedule
Write `lr(s, top, warm, steps, low)`: linear from `top/warm` at step 0 to `top` at step `warm − 1`, then a half cosine from `top` (at step `warm`) to `low` (at step `steps`), and `low` afterwards.

```python starter
import math

def lr(s, top, warm, steps, low):
    if s < warm:
        return top * s / warm
    return low + (top - low) * math.cos(math.pi * (s - warm) / (steps - warm))
```

```python solution
import math

def lr(s, top, warm, steps, low):
    if s < warm:
        return top * (s + 1) / warm
    if s >= steps:
        return low
    return low + (top - low) * 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm)))
```

```python tests
check_close(lr(0, 1.0, 10, 100, 0.1), 0.1, "the first step isn't zero")
check_close(lr(9, 1.0, 10, 100, 0.1), 1.0, "full rate at the end of the warm-up")
check_close(lr(10, 1.0, 10, 100, 0.1), 1.0, "no jump")
check_close(lr(55, 1.0, 10, 100, 0.1), 0.55, "halfway")
check_close([lr(100, 1.0, 10, 100, 0.1), lr(500, 1.0, 10, 100, 0.1)], [0.1, 0.1], "the end, and beyond")
check(all(lr(s, 1.0, 10, 100, 0.1) > 0 for s in range(200)), "never negative")
```

**Line by line.** With `s / warm` the first step would have the rate 0 and be wasted. The cosine runs from 1 to −1, so `0.5 * (1 + cos)` runs from 1 to 0. The starter's version becomes negative in the second half: it would climb instead of descending.
:::

## 6.3 Learning or memorising?

The **training loss** says how well the model knows its text. The **validation loss**, on text that was put aside, says how much it has understood. If the first falls while the second rises, the model memorises: **overfitting**.

Large language models see most of their text only once. So they hardly overfit, and both curves run together. For small data there are three remedies: more data, a smaller model, or **regularisation**:

- **Weight decay**: in each step all the matrices are shrunk a little, $\theta\leftarrow\theta-\eta\lambda\theta$. In AdamW this is done separately from the gradient. Gains, shifts and embeddings are usually left out.
- **Dropout**: a random part of the values is set to zero, so that the network can't rely on single ones. Common in small models, rare in large ones.

:::quiz single
The training loss is 0.4, the validation loss 2.9, and it's rising. What helps most?
- [ ] Train longer
- [x] More, or more varied, training data
- [ ] A larger model
- [ ] A larger batch
> The model knows its text by heart. More steps and more parameters make this worse.
:::

## 6.4 When it doesn't work

| What you see | Probable reason |
|---|---|
| first loss far above $\ln V$ | initial weights too large |
| loss falls to nearly zero very quickly | the mask leaks, or the target is the input |
| loss stays at the value for word frequencies | attention or position does nothing |
| loss jumps, then NaN | learning rate too large, no clipping, overflow in 16 bits |
| training good, validation bad | overfitting, or test text of another kind |
| good loss, bad text | wrong sampling or wrong tokenizer when writing |

**The best test** of a new program: train on *one single batch*. A correct program gets its loss to zero in a few hundred steps. If it can't even learn 16 examples by heart, there's a mistake.

:::exercise Overfit on purpose
Write `can_memorise(model, x, y, steps, rate)`: train on the same batch again and again, and return the first and the last loss. Use `Adam` from the library.

```python starter
from tinyllm import Adam

def can_memorise(model, x, y, steps=80, rate=0.01):
    losses = []
    for _ in range(steps):
        loss = model.loss(x, y)
        loss.backward()
        opt = Adam(model.params(), lr=rate)
        losses.append(float(loss.data))
    return losses[0], losses[-1]
```

```python solution
from tinyllm import Adam

def can_memorise(model, x, y, steps=80, rate=0.01):
    opt = Adam(model.params(), lr=rate)
    losses = []
    for _ in range(steps):
        loss = model.loss(x, y)
        loss.backward()
        opt.step()
        losses.append(float(loss.data))
    return losses[0], losses[-1]
```

```python tests
import numpy as np
from tinyllm import GPT
rng = np.random.default_rng(0)
x = rng.integers(0, 20, (4, 12)); y = rng.integers(0, 20, (4, 12))
first, last = can_memorise(GPT(20, 32, 2, 2, 12), x, y)
check(abs(first - np.log(20)) < 0.3, "the first loss is about ln 20")
check(last < 0.1, "random targets are learned by heart")
```

**Line by line.** The optimiser is created once, before the loop. It remembers the averages. `opt.step()` changes the parameters and clears the gradients. The starter calculates everything and never moves. Even *random* targets can be memorised: this proves that gradients flow, but says nothing about generalisation.
:::

:::quiz multi
Which numbers should one watch during a long training?
- [x] Training and validation loss
- [x] The norm of the gradient
- [x] Tokens per second
- [x] Some generated text at regular intervals
> All of them. Jumps in the gradient announce trouble before the loss shows it; a falling speed points to a problem in the machine; and reading text finds mistakes that no number shows.
:::

## Challenge questions

1. **What is the smallest possible loss?** The validation loss of our model settles near 0.5 and doesn't reach 0. Is the model bad?

:::answer Answer
No. The stories contain real randomness: which name, which thing, which place, which kind of story. Nobody can predict this. A perfect model would know the exact probabilities, and its loss would be the **entropy** of the generator. One can calculate it here: in the first kind of story, name, thing and second name cost ln 6, ln 6 and ln 5, and everything else is certain. A loss *below* the entropy on new text would be a sign of a leak. For real language nobody knows this limit.
:::

2. **Batch size.** You have twice as much memory and double the batch. What should happen to the learning rate and to the number of steps?

:::answer Answer
The gradient of a larger batch is less noisy: its error falls with the root of the size. So one may take larger steps. A common rule for Adam is to multiply the rate by $\sqrt2$ (for plain gradient descent by 2), and to take half as many steps for the same number of tokens. Beyond a *critical batch size* a larger batch brings nothing more: the gradient is then exact enough, and one only wastes work. This size grows during training.
:::

## Plan your project: does it understand?

The text looks right. But has the model understood that a thing goes with its owner? Test it: "Mia has the key. Mia gives the key to Tom. Now … has the key." Which name gets the highest probability? Compare models with one, two and three layers, early and late in the training.

**What to build.** (1) Training in a function. (2) A test with stories of the first kind that weren't in the training text: cut before the last name, and compare the most probable name with the right one. (3) The same for places ("Now Mia is in the …"). (4) A table.

**Milestones.** Guessing gives 1 in 6 for names and 1 in 4 for places. Train for 100 and for 400 steps and compare.

:::answer Full solution with line-by-line explanation
*This program trains real models. It takes roughly 4 minutes in the browser, longer on a phone, and about 25 seconds with Python on a computer (copy it next to `tinyllm.py`).*

```python
import zlib
import numpy as np
from tinyllm import GPT, Words, stories, train

everything = stories(8000, 0)
held_out = lambda s: zlib.crc32(s.encode()) % 5 == 0          # one story in five is never shown to the model
text = " <end> ".join(s for s in everything if not held_out(s))
tok = Words(text)
ids = np.array(tok.encode(text))
new = sorted({s for s in everything if held_out(s)})

def cut(s, word):                                           # the story up to `word` in the last sentence, and what follows
    head, tail = s[:s.rindex("Now")], s[s.rindex("Now"):]
    a, b = tail.split(word, 1)
    return head + a + word, b.strip(" .").split()[0]

owners = [("Now", s) for s in new if "gives" in s][:200]
places = [("is in the", s) for s in new if "Now" in s and "has" not in s][:200]

def accuracy(model, tests):
    good = 0
    for word, s in tests:
        prompt, answer = cut(s, word)
        z = model([tok.encode(prompt)]).data[0, -1]
        good += tok.words[int(z.argmax())] == answer
    return good / len(tests)

print(f"{len(owners)} + {len(places)} stories that weren't in the training text")
for layers in (1, 2, 3):
    for steps in (100, 400):
        model = GPT(tok.size, dim=48, heads=4, layers=layers, block=40)
        losses = train(model, ids, steps=steps)
        print(f"{layers} layer(s), {steps} steps: loss {np.mean(losses[-20:]):.3f}, "
              f"right owner {accuracy(model, owners):4.0%}, right place {accuracy(model, places):4.0%}")
```

**`held_out`.** The generator can only produce a limited number of different stories, so the model would soon have seen nearly all of them. A checksum of the text decides which fifth is put aside. It's always the same fifth, whatever the order. Without this one would test memory.

**`cut`** takes the text up to the point where the answer must come. The last sentence begins with "Now".

**`accuracy`** looks at the most probable token at the last position, without sampling.

**Reading the results.** After 100 steps every model writes correct sentences, and its loss looks reasonable. But it doesn't know who has the key: it gives a random name, as often right as a die. Then, within some hundred steps, the loss falls a little further, and suddenly nearly all the answers are right. The model has found the rule "look for the name after *to*". Even one layer can do that here, since the word *to* stands right beside the name.

Two lessons for large models: language is learned in the order grammar first, meaning later. And small numbers in the loss can hide large differences in ability, which is why models must be tested with tasks (Module 22).
:::
