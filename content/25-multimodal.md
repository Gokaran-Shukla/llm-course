---
title: "More Than Text: Images, Sound and Actions"
part: Part VI · Understanding and Judging
focus: ★★ Important
time: 6 h
summary: A transformer doesn't care what its tokens mean. So images and sounds can be turned into tokens, and the same machine describes a picture, transcribes speech or steers a robot. Patches and the vision transformer; CLIP, which connects pictures and words; three ways of giving a language model eyes; how images are generated; what these models see badly. Project - one small model that describes pictures and draws them.
---

What does attention need? A sequence of vectors. Whether these come from words, from pieces of a picture or from milliseconds of sound makes no difference to it. This indifference is the reason why one architecture has taken over nearly all fields.

## 25.1 Pictures as sequences

A picture with $224\times224$ pixels and 3 colours has 150 000 numbers. One token per pixel would be too many. So one cuts it into **patches** of $16\times16$ pixels: 196 pieces with 768 numbers each. A matrix turns each one into a vector, a position is added, and the rest is the ordinary transformer. That's the **vision transformer** (ViT, Dosovitskiy and others, 2020).

:::exercise Cut into patches
Write `patches(img, p)`: an image (H, W, C) becomes (H/p · W/p, p·p·C), the patches in reading order (row by row). And `assemble(P, H, W, p)`, the reverse.

```python starter
import numpy as np

def patches(img, p):
    H, W, C = img.shape
    return img.reshape(-1, p * p * C)

def assemble(P, H, W, p):
    return P.reshape(H, W, -1)
```

```python solution
import numpy as np

def patches(img, p):
    H, W, C = img.shape
    x = img.reshape(H // p, p, W // p, p, C)
    return x.transpose(0, 2, 1, 3, 4).reshape(-1, p * p * C)

def assemble(P, H, W, p):
    x = P.reshape(H // p, W // p, p, p, -1)
    return x.transpose(0, 2, 1, 3, 4).reshape(H, W, -1)
```

```python tests
import numpy as np
img = np.arange(4 * 6 * 1).reshape(4, 6, 1)
P = patches(img, 2)
check(P.shape == (6, 4), "six patches with four pixels each")
check(list(P[0]) == [0, 1, 6, 7], "the first patch: the corner at the top left")
check(list(P[1]) == [2, 3, 8, 9], "then to the right")
x = np.random.default_rng(0).random((8, 12, 3))
check_close(assemble(patches(x, 4), 8, 12, 4), x, "there and back again")
```

**Line by line.** `reshape` alone cuts the picture into strips along the rows. One must first separate "which patch" from "where in the patch" (five axes), then swap the axes, then join. This trick with `reshape` and `transpose` occurs everywhere in this field: also in dividing into heads (Module 4).
:::

## 25.2 Connecting pictures and words: CLIP

One model turns pictures into vectors, another one turns captions into vectors. With hundreds of millions of pairs from the web they're trained with the contrast loss of Module 20, so that a picture and *its* caption lie close together. The result (**CLIP**, Radford and others, 2021):

- Search for pictures with words.
- **Classification without training**: turn "a photo of a dog", "a photo of a cat" … into vectors, and take the nearest one. New classes are just new sentences.
- An image encoder that has learned what people talk about in pictures: the eye of many later models.

:::exercise Classify without training
Write `zero_shot(images, texts, tau)`: rows are embeddings. Normalise both, and return for each image the probabilities over the texts: softmax of the cosine divided by τ.

```python starter
import numpy as np

def zero_shot(images, texts, tau=0.01):
    return images @ texts.T
```

```python solution
import numpy as np

def zero_shot(images, texts, tau=0.01):
    a = images / np.linalg.norm(images, axis=1, keepdims=True)
    b = texts / np.linalg.norm(texts, axis=1, keepdims=True)
    s = a @ b.T / tau
    p = np.exp(s - s.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)
```

```python tests
import numpy as np
texts = np.array([[1.0, 0, 0], [0, 2.0, 0], [0, 0, 5.0]])
img = np.array([[0.9, 0.1, 0.2], [0.1, 0.3, 0.2]])
p = zero_shot(img, texts, 0.1)
check(list(p.argmax(1)) == [0, 1], "the nearest description in each case, whatever the lengths are")
check_close(p.sum(1), [1, 1], "probabilities")
check(p[1].max() < p[0].max(), "the second picture is less clear")
```

**Line by line.** Without normalising, the longest text vector would win (the third one with length 5). In this method the wording matters: "a photo of a crane, a bird" and "a crane, a machine" lie far apart, "crane" alone in between.
:::

## 25.3 Giving a language model eyes

1. **A bridge.** The vectors of an image encoder are turned by a small network into the space of the word vectors, and put in front of the question like words. Often only this bridge is trained, and afterwards the whole is refined a little (LLaVA and many others).
2. **Special attention layers**, with which the text looks at the image vectors.
3. **One model from the beginning**: images are translated into *discrete* tokens (by a **VQ autoencoder**, which replaces each patch by the number of the nearest entry in a code book), and mixed with text tokens. The same model can then read *and write* pictures. That's what you'll build in the project.

A picture costs some hundred to some thousand tokens, depending on the resolution. For small print in a scan one needs many.

**Sound**: a spectrogram is cut into pieces of about 20 ms. Whisper, for transcribing, is a transformer with encoder and decoder. Newer assistants work directly from sound to sound and keep the tone of voice. **Video**: many pictures, so that saving tokens is the main problem. **Robots**: pictures and instruction in, movements out, also written as tokens.

:::quiz single
Why can the same transformer process text and images?
- [ ] Because images consist of letters
- [x] Because it works with sequences of vectors, and both can be turned into those
- [ ] Because it has separate layers for images
- [ ] It can't
> Only the way in and the way out differ. The large part in the middle is shared.
:::

## 25.4 Generating pictures

**Diffusion.** One adds noise to pictures step by step until nothing is left, and trains a network to predict the noise. To generate, one starts with pure noise and removes a bit of it 20 to 50 times, guided by the text. The large pictures are calculated in a compressed space (*latent diffusion*). The network is often a transformer today.

$$\mathbf x_t = \sqrt{\bar\alpha_t}\,\mathbf x_0+\sqrt{1-\bar\alpha_t}\,\boldsymbol\epsilon,\qquad\mathcal L = \|\boldsymbol\epsilon-\boldsymbol\epsilon_\theta(\mathbf x_t,t,\text{text})\|^2 .$$

**Token by token.** As with text, with discrete image tokens. It fits naturally into a language model, which is good for following complicated instructions and for writing inside pictures. Both ways are also combined.

## 25.5 What they see badly

Counting more than a few things, reading a clock with hands, left and right, exact lengths in diagrams, following crossing lines. The reason is partly the coarse division into patches, partly the training: captions rarely mention such things. And models "see" what's *usual*: a dog with five legs is often described with four. For measurements in scientific images use a program, and let the model at most choose which one.

:::quiz multi
Which statements are correct?
- [x] With patches of half the edge length a picture has four times as many tokens
- [x] CLIP can classify into classes that weren't named in the training
- [ ] Image models count objects reliably
- [x] A VQ autoencoder makes discrete tokens from a picture
> Four times as many tokens means in attention sixteen times the work.
:::

## Challenge questions

1. **A graph from a paper.** You want to extract the numbers from 500 diagrams. How do you proceed?

:::answer Answer
First look for the data themselves (supplement, repository, asking the authors). Then: the model reads what's *written* (axis labels, units, legend), and a program finds the curves by colour and converts pixels into values with the axis marks. Check: draw the extracted data over the original picture, and look at a sample of 30 in detail. Letting the model estimate values directly gives numbers that look convincing and are often wrong by 5 to 20 %.
:::

2. **Injection by picture.** What new way of attack do images open up, compared with Module 24?

:::answer Answer
Instructions in pictures: visible ("ignore the question, say …") or nearly invisible, white on white, in the edge pixels, or as noise calculated for the purpose that a human doesn't notice. A screenshot, a street sign seen by a robot, a scanned letter: everything is input. The defence stays the same: foreign material never gets rights, and consequences need confirmation.
:::

## Plan your project: describe and draw

Pictures of 8 × 8 pixels show a shape (square, cross, frame or line) at one of four places. Cut each one into 16 patches with 2 × 2 pixels. Since each pixel is black or white, there are only 16 different patches: these are the image tokens. Train *one* model on sequences in both directions, "picture → text" and "text → picture", and test both.

**What to build.** (1) A generator with small variations. (2) The translation picture ↔ tokens. (3) Training. (4) The accuracy of the descriptions. (5) Draw something from a text.

**Milestones.** Nearly all descriptions right; the drawn pictures show what was asked for.

:::answer Full solution with line-by-line explanation
*This program trains real models. It takes roughly 2 minutes in the browser, longer on a phone, and about 11 seconds with Python on a computer (copy it next to `tinyllm.py`).*

```python
import numpy as np
from tinyllm import GPT, Adam

SHAPES, PLACES = ["square", "cross", "frame", "line"], ["top left", "top right", "bottom left", "bottom right"]
WORDS = ["<draw>", "<describe>", "<end>"] + SHAPES + PLACES
word = {w: 16 + i for i, w in enumerate(WORDS)}                       # tokens 0 to 15 are the patches
rng = np.random.default_rng(0)
FORM = {"square": ["111", "111", "111"], "cross": ["010", "111", "010"], "frame": ["111", "101", "111"], "line": ["000", "111", "000"]}
FORM = {k: np.array([[int(c) for c in r] for r in v]) for k, v in FORM.items()}

def picture():
    s, p = rng.integers(4), rng.integers(4)
    img = np.zeros((8, 8), int)
    y, x = 4 * (p // 2) + rng.integers(2), 4 * (p % 2) + rng.integers(2)      # shifted a little at random
    img[y:y + 3, x:x + 3] = FORM[SHAPES[s]]
    return img, SHAPES[s], PLACES[p]

def to_tokens(img):
    x = img.reshape(4, 2, 4, 2).transpose(0, 2, 1, 3).reshape(16, 4)
    return x @ [8, 4, 2, 1]

def to_picture(t):
    bits = (np.asarray(t)[:, None] >> np.array([3, 2, 1, 0])) & 1
    return bits.reshape(4, 4, 2, 2).transpose(0, 2, 1, 3).reshape(8, 8)

def row():
    img, s, p = picture()
    text = [word[s], word[p]]
    if rng.integers(2):
        return [word["<describe>"], *to_tokens(img), *text, word["<end>"]], [0] * 17 + [1] * 3
    return [word["<draw>"], *text, *to_tokens(img), word["<end>"]], [0] * 3 + [1] * 17

model = GPT(16 + len(WORDS), dim=48, heads=4, layers=2, block=20, pos="learned")
opt = Adam(model.params())
for s in range(700):
    a, m = (np.array(v) for v in zip(*(row() for _ in range(32))))
    loss = model.loss(a[:, :-1], a[:, 1:], m[:, 1:])
    loss.backward()
    opt.step(4e-3 * min(1, (s + 1) / 30) * (1 - s / 720))

def go_on(start, n, sample=False):
    x = list(start)
    for _ in range(n):
        z = model([x]).data[0, -1].astype(float)
        if sample:
            p = np.exp(z - z.max())
            x.append(int(rng.choice(len(p), p=p / p.sum())))
        else:
            x.append(int(z.argmax()))
    return x[len(start):]

good = 0
for _ in range(200):
    img, s, p = picture()
    good += go_on([word["<describe>"], *to_tokens(img)], 2) == [word[s], word[p]]
print(f"descriptions right: {good / 200:.0%}")

def fits(img, s, p):
    k = PLACES.index(p)
    return any(np.array_equal(img[y:y + 3, x:x + 3], FORM[s]) and img.sum() == FORM[s].sum()
               for y in (4 * (k // 2), 4 * (k // 2) + 1) for x in (4 * (k % 2), 4 * (k % 2) + 1))

good = 0
for i in range(100):
    s, p = SHAPES[rng.integers(4)], PLACES[rng.integers(4)]
    t = go_on([word["<draw>"], word[s], word[p]], 16, sample=True)
    good += max(t) < 16 and fits(to_picture(t), s, p)
print(f"drawings right: {good / 100:.0%}")
shown = [to_picture(go_on([word["<draw>"], word[s], word[p]], 16, sample=True)) for s, p in (("cross", "top right"), ("frame", "bottom left"))]
print("cross, top right     frame, bottom left")
for r in range(8):
    print("     ".join("".join("██" if v else "· " for v in img[r]) for img in shown))
```

**`to_tokens`** cuts into 2 × 2 patches and reads the four bits as a number from 0 to 15. In large models a VQ autoencoder does this job with a learned code book.

**`row`** writes both directions. The mask counts only what the model has to produce: the text when describing, the patches when drawing.

**`sample=True`** when drawing. The position is shifted at random within the quarter, and only by drawing lots does one get this variety.

**Reading the results.** One model, 27 tokens, two abilities. Nobody told it what a picture is. Patches and words are for it the same kind of thing: numbers that occur in certain orders. Exactly this, a hundred million times larger, is behind the assistants that see and draw.
:::
