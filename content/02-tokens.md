---
title: "Tokens: How Text Becomes Numbers"
part: Part I · Foundations
focus: ★★★ Essential
time: 6 h
summary: Between text and model stands the tokenizer. Unicode and bytes; why neither characters nor words are a good choice; byte-pair encoding built from scratch; unigram and WordPiece in brief; special tokens and chat templates; and the strange behaviour of models that comes from their tokens - spelling, arithmetic, spaces and other languages. Project - compare tokenizers on English, German and Hindi.
---

A network calculates with numbers. The **tokenizer** cuts a text into pieces and gives each piece a number. It isn't a part of the network, and it isn't trained with it. But many odd habits of language models come from here.

## 2.1 Characters, bytes, words

**Unicode** gives every character of every script a number: `A` is 65, `é` is 233, `न` is 2344, 🙂 is 128578. **UTF-8** stores these numbers in one to four bytes:

```python
for s in ("cat", "é", "न", "🙂"):
    print(s, [ord(c) for c in s], list(s.encode("utf-8")))
```

Three simple choices, and what's wrong with them:

| One token per | Vocabulary | Length of a text | Problem |
|---|---|---|---|
| byte | 256 | very long | the model must learn first what a word is |
| character | 150 000 | long | the same, and most characters are rare |
| word | millions | short | unknown words, inflections, typing errors, other languages |

Length costs: the work of attention grows with the *square* of the number of tokens (Module 4). An unknown word is worse: it can't be represented at all.

The solution lies between: common words get a token of their own, rare ones are put together from pieces.

## 2.2 Byte-pair encoding

**BPE** began as a compression method (Gage, 1994) and is used by most language models. Training:

1. Begin with the bytes. That's 256 tokens, and *every* text can be written with them.
2. Count all pairs of neighbouring tokens.
3. Replace the most frequent pair by a new token.
4. Repeat until the vocabulary has the wanted size.

To encode a new text, apply the merges in the order in which they were learned.

```python
from tinyllm import BPE

text = "low lower lowest new newer newest wide wider widest " * 5
b = BPE(text, size=270)
print([b.vocab[i].decode() for i in range(256, b.size)])
for w in ("lowest", "newest", "slow"):
    print(w, [b.vocab[i].decode() for i in b.encode(w)])
```

By counting alone it has found " new" and " wide", but also pieces like "west", which no linguist would choose: BPE follows frequency, not grammar. The word "slow" wasn't in the text, and it's written with known pieces.

:::exercise One merge
Write `merge(ids, pair, new)`: replace each occurrence of the pair by the new token, from left to right, without overlaps.

```python starter
def merge(ids, pair, new):
    out = []
    for a, b in zip(ids, ids[1:]):
        out.append(new if (a, b) == pair else a)
    return out
```

```python solution
def merge(ids, pair, new):
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
```

```python tests
check(merge([1, 2, 3, 1, 2], (1, 2), 9) == [9, 3, 9], "two occurrences, one at the end")
check(merge([1, 1, 1], (1, 1), 9) == [9, 1], "no overlap: three equal tokens")
check(merge([1, 2], (2, 1), 9) == [1, 2], "the order matters")
check(merge([5], (1, 2), 9) == [5], "a single token")
check(merge([], (1, 2), 9) == [], "an empty list")
```

**Line by line.** A `while` loop, since the index sometimes jumps by 2. After a merge both tokens are used up: in 1 1 1 only the first two are replaced. The starter loses the last token and keeps the second half of each pair.
:::

**In practice** the text is first cut into rough pieces (words with the space *before* them, numbers, punctuation) by a regular expression, and pairs are never merged across a border. That's why " the" with a leading space is one token, and why `the` and ` the` are different.

**Relatives.** *WordPiece* chooses the merge that increases the probability of the text most. *Unigram* (in SentencePiece) starts with a large vocabulary and removes what's least useful. The differences between them are small compared with the size and the origin of the training text.

:::quiz single
Why does BPE start with the 256 bytes, and not with letters?
- [ ] Bytes are faster to count
- [x] With bytes every possible text can be encoded, in any script, so there are no unknown tokens
- [ ] Letters can't be merged
- [ ] It makes the vocabulary smaller at the end
> The final size is chosen freely. But a letter that wasn't in the training text would have no token.
:::

## 2.3 Special tokens and chat templates

Some tokens don't stand for text but for structure: *end of text*, *beginning of a message*, *user*, *assistant*. A conversation is one long text, for example

```text
<|user|>What's the capital of France?<|end|><|assistant|>Paris.<|end|>
```

The model has learned during fine-tuning (Module 14) what follows after `<|assistant|>`. This **chat template** is part of the model: with a different one its answers get noticeably worse.

Special tokens must never be produced from ordinary text. If a user types the characters `<|assistant|>`, they must be encoded as harmless pieces. Otherwise he could write the assistant's answers himself: a security hole.

## 2.4 What tokens explain

- **Spelling.** "How many r's are in strawberry?" The model doesn't see letters but perhaps `str`, `aw`, `berry`. It must have learned by heart how each token is spelled.
- **Arithmetic.** If 1234 is cut into `123` `4`, and 567 into `567`, the digits don't stand below one another. Many tokenizers therefore split numbers into single digits or groups of three from the *right*.
- **Languages.** A vocabulary learned mostly from English cuts Hindi or Burmese into many small pieces: the same sentence needs several times more tokens, costs more, and fills the context sooner.
- **Trailing spaces.** A prompt that ends with a space forces the model to continue without the usual " word" token, and it does worse.
- **Glitch tokens.** Some tokens occurred often in the text for the tokenizer, but hardly ever in the training text of the model. Their vectors are untrained, and the model reacts strangely to them.

:::exercise What does it cost?
Write `tokens_per_char(encode, text)` and use it in `penalty(encode, a, b)`: how many times more tokens per character does text `a` need than text `b`?

```python starter
def tokens_per_char(encode, text):
    return len(encode(text)) / len(text.encode("utf-8"))

def penalty(encode, a, b):
    return tokens_per_char(encode, a) / tokens_per_char(encode, b)
```

```python solution
def tokens_per_char(encode, text):
    return len(encode(text)) / len(text)

def penalty(encode, a, b):
    return tokens_per_char(encode, a) / tokens_per_char(encode, b)
```

```python tests
raw = lambda s: list(s.encode("utf-8"))
check_close(tokens_per_char(raw, "abcd"), 1.0, "bytes: one per ASCII letter")
check_close(penalty(raw, "नमस्ते", "hello"), 3.0, "Devanagari needs three bytes per character")
from tinyllm import BPE
b = BPE("the cat and the dog and the bird " * 20, 290)
check(tokens_per_char(b.encode, "the cat and the dog") < 0.5, "a trained tokenizer needs fewer")
check(penalty(b.encode, "der Hund und die Katze", "the dog and the cat") > 1.5, "but not for another language")
```

**Line by line.** `len(text)` counts characters, `len(text.encode())` bytes. For English both are the same, so the mistake in the starter goes unnoticed until one tries another script. The last test shows the unfairness: the tokenizer has never seen German, and the reader pays for it.
:::

:::quiz multi
Which of these problems have their cause (at least partly) in the tokenizer?
- [x] Mistakes in counting the letters of a word
- [x] Higher costs for texts in Hindi than in English
- [ ] The model invents a book that doesn't exist
- [x] Different results for "Hello" and " Hello"
> Invented facts come from the model and its training, not from the tokens.
:::

## Challenge questions

1. **How large should the vocabulary be?** What gets better with 200 000 instead of 32 000 tokens, and what gets worse?

:::answer Answer
Better: texts become shorter, so attention is cheaper and more text fits into the context; other languages and program code get their own tokens. Worse: the first and the last matrix of the model grow (vocabulary × dimension; for small models this can be more than half of all the parameters). The softmax over 200 000 entries takes time. And rare tokens get little training. Large models use 100 000 to 250 000, small ones 32 000 to 64 000.
:::

2. **No tokenizer at all?** There are models that read bytes directly. What do they gain, and what must they solve?

:::answer Answer
They have no unknown words, no unfair languages, and are robust against typing errors, and one step with its own hyperparameters disappears. But sequences become four to five times longer. The solution is hierarchy: a small network combines bytes into patches, the large one works on the patches, and a second small one turns them back into bytes. If the borders of the patches are chosen where the next byte is hard to predict, this comes close to the usual models with the same effort.
:::

## Plan your project: a fair tokenizer

Train BPE with 400 tokens (a) on English only, (b) on a mixture of English, German and Hindi. Compare how many tokens each needs for the three languages.

**What to build.** (1) Three short texts of your own. (2) Two tokenizers. (3) A table. (4) A round trip as a test: decoding must give back the original.

**Milestones.** Round trip correct for all the texts; the mixed tokenizer needs somewhat more tokens for English, and far fewer for Hindi.

:::answer Full solution with line-by-line explanation
```python
from tinyllm import BPE

en = ("the children go to the river in the morning and the water is cold . the old man sits under the tree and "
      "tells the children a story about the river and the moon . in the evening the children go home . ")
de = ("die kinder gehen am morgen an den fluss und das wasser ist kalt . der alte mann sitzt unter dem baum und "
      "erzählt den kindern eine geschichte über den fluss und den mond . am abend gehen die kinder nach hause . ")
hi = ("बच्चे सुबह नदी पर जाते हैं और पानी ठंडा है । बूढ़ा आदमी पेड़ के नीचे बैठता है और बच्चों को नदी और चाँद की कहानी सुनाता है । "
      "शाम को बच्चे घर जाते हैं । ")
test = {"English": "the old man goes to the cold river . ", "German": "der alte mann geht an den kalten fluss . ",
        "Hindi": "बूढ़ा आदमी ठंडी नदी पर जाता है । "}

only_en, mixed = BPE(en * 4, 400), BPE((en + de + hi) * 4, 400)
print("tokens per word    English only     mixed")
for name, s in test.items():
    assert only_en.decode(only_en.encode(s)) == s and mixed.decode(mixed.encode(s)) == s
    n = len(s.split())
    print(f"{name:10s} {len(only_en.encode(s)) / n:16.2f} {len(mixed.encode(s)) / n:11.2f}")
print("last merges of the mixed one:", [mixed.vocab[i].decode("utf-8", "replace") for i in range(390, 400)])
```

**The assertion** is the most important line. A tokenizer that loses a character is useless, however short its output is.

**English only.** The merges are all English. Hindi falls back to raw bytes: three tokens per *letter*.

**Mixed.** The 144 merges are shared. English gets a little longer, and Hindi improves several times over.

**What this means.** The distribution of the languages in the tokenizer's training text decides who pays. It's a political decision that looks like a technical one.
:::
