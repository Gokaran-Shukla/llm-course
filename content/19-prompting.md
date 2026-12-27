---
title: "Prompting and Learning from Examples"
part: Part V · Using Language Models
focus: ★★★ Essential
time: 5 h
summary: A model can take on a new task from a few examples in the prompt, without changing a single weight. What happens there, shown with a small model that learns to learn; how to write good prompts - clear task, context, examples, format, room for thinking; prompts as programs that are tested; what doesn't work. Project - a model that cracks a new code from examples.
---

GPT-3 brought a surprise in 2020: write three examples of a task into the prompt, and the model does the fourth one. No training, no gradient. This **in-context learning** wasn't planned by anybody.

## 19.1 What happens there?

Pretraining texts are full of patterns that begin and must be continued: lists, tables, dictionaries, questions with answers. Whoever wants to predict the next line must recognise *from the text so far* which rule applies. So the model learns to infer rules while reading. The weights contain not only knowledge, but a procedure for learning.

The mechanism is partly understood. **Induction heads** (Module 23) find the earlier place that looks like the present one, and copy what came after it. In the project you'll train a small model that does exactly this and thereby cracks codes that it has never seen.

Two remarkable findings:

- For classifying texts, the *labels* in the examples may even be partly wrong, and it still works. The examples mainly show the format and the kind of task. Large models, on the other hand, really follow reversed labels.
- The **order** of the examples and which label comes last have an influence. That's a source of error, so vary the order.

## 19.2 Writing good prompts

For a model that was trained as an assistant, clear instructions are better than magic formulas. Imagine a capable new colleague who knows nothing about your company:

1. **Say what you want, and what for.** "Summarise this for a doctor with two minutes' time" instead of "Summarise this".
2. **Give the context.** What the model doesn't see, it doesn't know.
3. **Show examples**, if format or tone matter. Three to five, different from each other, including a difficult case.
4. **Separate instruction and material** visibly, for instance with tags such as `<report> … </report>`.
5. **Let it think first**, then answer (Module 15), if the task has several steps.
6. **Say what it should do if something's missing**: "If the report doesn't mention the dose, write *not stated*." Otherwise it will invent something.
7. **Put long material first and the question at the end.**

What *doesn't* help much, or no longer: offering money, threats, "You are the world's best expert". Such tricks worked with older models by a few per cent, and are lost in the noise with newer ones.

:::exercise Build a prompt
Write `few_shot(task, examples, question)`. The text consists of: the task, an empty line, for each example `Input: …` and `Output: …` on separate lines and then an empty line, and finally `Input: question` and `Output:` without anything behind it.

```python starter
def few_shot(task, examples, question):
    text = task
    for a, b in examples:
        text += a + b
    return text + question
```

```python solution
def few_shot(task, examples, question):
    parts = [task]
    parts += [f"Input: {a}\nOutput: {b}" for a, b in examples]
    parts.append(f"Input: {question}\nOutput:")
    return "\n\n".join(parts)
```

```python tests
t = few_shot("Give the plural.", [("cat", "cats"), ("mouse", "mice")], "goose")
check(t == "Give the plural.\n\nInput: cat\nOutput: cats\n\nInput: mouse\nOutput: mice\n\nInput: goose\nOutput:", "exactly the same form everywhere")
check(not t.endswith(" "), "no space at the end")
check(few_shot("T", [], "q") == "T\n\nInput: q\nOutput:", "without examples")
```

**Line by line.** The form must be *exactly* the same everywhere: the model continues a pattern. A space at the end is a classic mistake: in most tokenizers the space belongs to the *next* word, so that " mice" is one token. A lonely space forces the model onto an unusual track (Module 2).
:::

:::quiz single
A model should extract dates of birth from letters. Sometimes a letter contains none. What's most important in the prompt?
- [ ] "You are an experienced secretary"
- [x] An explicit instruction and an example for the case that there's no date
- [ ] A high temperature
- [ ] The request to be especially careful
> Without a way out the model will find a date, if necessary the date of the letter.
:::

## 19.3 A prompt is a program

If a prompt is used thousands of times, it deserves the care of a program:

- **Test cases**: 50 to 200 inputs with the expected output, including the nasty ones.
- **A measured value** for each version (Module 22). "Looks better" is no measurement.
- **Version control**, and a new test whenever the model changes. Prompts aren't portable without loss.
- **Small steps**: a chain of three simple prompts, whose intermediate results can be checked, is often better than one gigantic one.

One can even search automatically: a model proposes variants of the prompt, and the test cases decide.

:::exercise Is version B really better?
Both versions were run on the same test cases. `a` and `b` are lists of 0/1 (wrong/right). Only the cases with *different* results count. If both were equally good, each of them would fall to either side with probability ½. Write `sign_test(a, b)`: the probability (two-sided) of a result at least as uneven as the observed one.

```python starter
def sign_test(a, b):
    return abs(sum(a) - sum(b)) / len(a)
```

```python solution
from math import comb

def sign_test(a, b):
    only_a = sum(x > y for x, y in zip(a, b))
    only_b = sum(y > x for x, y in zip(a, b))
    n, k = only_a + only_b, max(only_a, only_b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n)
```

```python tests
a = [1] * 60 + [0] * 40
check_close(sign_test(a, a), 1.0, "the same results")
b = [1] * 60 + [1] * 4 + [0] * 36
check_close(sign_test(a, b), 0.125, "4 more of 100: this can be chance")
b = [1] * 60 + [1] * 10 + [0] * 30
check(sign_test(a, b) < 0.01, "10 more and none lost: hardly chance")
b = [0] * 20 + [1] * 40 + [1] * 24 + [0] * 16
check(sign_test(a, b) > 0.5, "20 lost and 24 won: no evidence")
```

**Line by line.** 60 % against 64 % looks like progress. But if it rests on 4 cases, it happens by chance in one of eight comparisons. If you try ten variants and take the best, you'll nearly always "find" something. Therefore keep a second set of cases, which is used only at the very end.
:::

## 19.4 The limits

- What the model can't do at all can't be conjured up by a prompt. Then retrieval, tools or fine-tuning are needed.
- Examples cost tokens in *every* call. From some hundred examples on, fine-tuning is cheaper.
- The model can't reliably judge its own knowledge. "Only answer if you are sure" helps a little.
- Text in the prompt can contain foreign instructions (*prompt injection*, Module 24).

:::quiz multi
Which statements are correct?
- [x] In-context learning doesn't change any weights
- [x] The format of the examples should be exactly the same everywhere
- [ ] A prompt that works with one model works equally well with every other
- [x] With a fixed set of test cases you can also find out whether a new model is better
> The tests are more valuable than the prompt: they outlive it.
:::

## Challenge questions

1. **Learning without gradients?** In which sense is it "learning" if the model recognises a rule from three examples? What's the difference from fine-tuning?

:::answer Answer
The behaviour adapts to data, that's learning in the ordinary sense. But the result is only in the activations (or in the cache) and is gone after the conversation. It takes one pass instead of many steps, and works only for rules of a kind that the pretraining has prepared. For simple cases, such as linear regression from examples, one can show that a transformer can carry out something like gradient descent *within its layers*: the learning procedure itself was learned.
:::

2. **Many examples.** With a context of a million tokens one can put a thousand examples into the prompt ("many-shot"). When is this better than fine-tuning?

:::answer Answer
If the task changes often, if one has no access to the weights, or if one has to try things out quickly. With a cached beginning (Module 17) the costs are bearable. For large, constant volumes fine-tuning is cheaper and faster per call. There's also a risk: with hundreds of harmful examples in the prompt, some models could be led to give up their caution. Learning from context is strong, in both directions.
:::

## Plan your project: a model that cracks codes

Each sequence contains a new secret code: a random assignment of 8 letters to 8 letters. The model alternately sees a question ("d = ?") and then the solved example ("d = f"). At each question it must predict the coded letter. The codes are drawn anew for each sequence, so nothing can be learned by heart. The model can only learn *how to look things up*.

**What to build.** (1) A generator: 16 questions with solutions per sequence. (2) Training. (3) The accuracy as a function of how often the letter has occurred before in the sequence.

**Milestones.** At the first occurrence: guessing (1 in 8, or a little better). At the second one: nearly always right.

:::answer Full solution with line-by-line explanation
*This program trains real models. It takes roughly 4 minutes in the browser, longer on a phone, and about 25 seconds with Python on a computer (copy it next to `tinyllm.py`).*

```python
import numpy as np
from tinyllm import GPT, Adam

K, PAIRS = 8, 16
rng = np.random.default_rng(0)

def codes(n):
    x = rng.integers(0, K, (n, PAIRS))                                  # the letters asked for
    perm = rng.permuted(np.tile(np.arange(K), (n, 1)), axis=1)          # a new code for each row
    y = np.take_along_axis(perm, x, 1)                                  # the coded letters
    question, example = K + x, 2 * K + K * x + y                        # token "x = ?" and token "x = y"
    return np.stack([question, example], 2).reshape(n, 2 * PAIRS), x, y

model = GPT(2 * K + K * K, dim=48, heads=4, layers=2, block=2 * PAIRS)
opt = Adam(model.params())
mask = np.zeros((32, 2 * PAIRS)); mask[:, 0::2] = 1                     # predict only at the questions
for s in range(600):
    seq, _, y = codes(32)
    target = np.zeros_like(seq); target[:, 0::2] = y
    loss = model.loss(seq, target, mask)
    loss.backward()
    opt.step(6e-3 * min(1, (s + 1) / 30) * (1 - s / 620))
    if s % 100 == 0 or s == 599:
        print(f"step {s:3d}  loss {float(loss.data):.3f}")

seq, x, y = codes(500)
right = model(seq).data[:, 0::2].argmax(-1) == y
before = np.array([[np.sum(r[:t] == r[t]) for t in range(PAIRS)] for r in x])
for k in range(4):
    print(f"letter has occurred {k} times before: {right[before == k].mean():4.0%} right")
late = (before == 0) & (np.arange(PAIRS) >= 8)
print(f"never seen, but late in the sequence: {right[late].mean():4.0%} right")
```

**`permuted`** mixes each row independently: 500 different codes.

**The tokens.** A question is one token, a solved example another one, 8 × 8 of them. So a single look at the right earlier place is enough. If letter and coded letter were separate tokens, the model would need two attention steps one after the other, and discover them only after a much longer training: exactly the *induction heads* of Module 23.

**`mask`** counts only the questions. The letters themselves are random, there's nothing to predict.

**Reading the results.** After the training a single example is enough: at the second occurrence of a letter the model is always right, in codes that it has never seen. And look at the first and the last line: letters that never occurred before are guessed clearly better than 1 in 8, and late in the sequence in about half of the cases. The model has also found out that a code uses each letter only *once*, and excludes those already taken. All this happens without any change of the weights.
:::
