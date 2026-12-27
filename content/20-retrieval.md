---
title: "Knowledge from Outside: Embeddings and Retrieval"
part: Part V · Using Language Models
focus: ★★★ Essential
time: 6 h
summary: A model knows what it was trained on, roughly and without sources. Retrieval gives it the right pages at the right moment. BM25 explained term by term; embeddings of whole texts and how they're trained with contrast; fast search for neighbours; cutting documents; combining two rankings; and measuring each stage by itself. Project - a small search engine with two kinds of search, tested on questions.
---

Ask a language model about your contract, yesterday's meeting or a paper from last week. It can't know, and, worse, it may answer anyway. The remedy is as simple as in an exam with open books: find the right pages first, put them into the prompt, then answer. This is **retrieval-augmented generation**, RAG.

$$\text{question}\to\text{search}\to\text{the best passages}\to\text{prompt with passages}\to\text{answer with sources}$$

The advantages: up to date, verifiable, correctable, and access rights can be respected. The weak point is nearly always the *search*.

## 20.1 Search by words: BM25

The classic. A document is good if it contains the words of the question, with three refinements:

$$s(q,D) = \sum_{t\in q}\underbrace{\ln\!\left(1+\frac{N-n_t+0.5}{n_t+0.5}\right)}_{\text{rare words count more}}\cdot\frac{f_t\,(k_1+1)}{f_t+k_1\big(1-b+b\,\frac{|D|}{\overline{|D|}}\big)}$$

- $n_t$ of the $N$ documents contain the word $t$: "the" says nothing, "photosynthesis" a lot.
- $f_t$ is the number of occurrences in the document. The fraction *saturates*: ten occurrences aren't ten times better than one ($k_1\approx1.5$).
- Long documents contain more words by nature; $b\approx0.75$ corrects for that.

From the 1990s, without any learning, and still hard to beat, especially for names, numbers and technical terms.

:::exercise BM25
Write `bm25(query, docs, k1, b)`: the list of scores for all documents. Words are separated by spaces, everything in lower case.

```python starter
import math

def bm25(query, docs, k1=1.5, b=0.75):
    return [sum(d.lower().split().count(t) for t in query.lower().split()) for d in docs]
```

```python solution
import math

def bm25(query, docs, k1=1.5, b=0.75):
    D = [d.lower().split() for d in docs]
    N, mean = len(D), sum(map(len, D)) / len(D)
    out = [0.0] * N
    for t in query.lower().split():
        n = sum(t in d for d in D)
        idf = math.log(1 + (N - n + 0.5) / (n + 0.5))
        for i, d in enumerate(D):
            f = d.count(t)
            out[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / mean))
    return out
```

```python tests
docs = ["the cat sat on the mat", "the the the the the the", "a whale is a mammal", "the whale swims and the whale sings in the sea"]
s = bm25("the whale", docs)
check(max(s) == s[3], "contains both words")
check(s[2] > s[1], "one rare word beats six times 'the'")
check_close(s[2], bm25("whale", docs)[2], "a word that doesn't occur adds nothing", tol=1e-12)
d = ["x " + "y " * k for k in (1, 30)]
check(bm25("x", d)[0] > bm25("x", d)[1], "the same find weighs more in a short document")
one, ten = bm25("w", ["w " + "z " * 9, "w " * 10, "q " * 10])[:2]
check(ten < 2.5 * one, "ten times isn't ten times better")
```

**Line by line.** The starter counts words. That's how the document full of "the" would win. A real program stores for each word the list of documents containing it (an *inverted index*), so that only a tiny part has to be looked at.
:::

## 20.2 Search by meaning: embeddings

Somebody asks "How do I get my money back?", and the document says "Refunds". No word in common. So one lets a model turn whole texts into vectors, such that similar *meaning* gives similar directions.

**Training with contrast.** One needs pairs that belong together: question and answer, title and text. In a batch of $n$ pairs each question should be closest to *its* text, with the other $n-1$ as wrong answers (**InfoNCE**):

$$\mathcal L = -\frac1n\sum_i\ln\frac{e^{\mathbf q_i\cdot\mathbf d_i/\tau}}{\sum_je^{\mathbf q_i\cdot\mathbf d_j/\tau}} .$$

It's an ordinary cross-entropy: "which of the $n$ texts belongs to this question?" The vectors have length 1, and $\tau$ is about 0.05. (With images and captions as pairs, this is CLIP: Module 25.)

:::exercise InfoNCE
Write `info_nce(Q, D, tau)` for matrices whose rows belong together. First normalise the rows to length 1.

```python starter
import numpy as np

def info_nce(Q, D, tau=0.05):
    return -float(np.mean(np.sum(Q * D, 1))) / tau
```

```python solution
import numpy as np

def info_nce(Q, D, tau=0.05):
    Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    D = D / np.linalg.norm(D, axis=1, keepdims=True)
    S = Q @ D.T / tau
    S = S - S.max(1, keepdims=True)
    logp = S - np.log(np.exp(S).sum(1, keepdims=True))
    return -float(np.mean(np.diag(logp)))
```

```python tests
import numpy as np
rng = np.random.default_rng(0)
check_close(info_nce(np.ones((8, 4)), np.ones((8, 4))), np.log(8), "all the same: guessing among 8")
E = np.eye(6)
check(info_nce(E, E) < 1e-6, "each one closest to its partner")
check(info_nce(E, np.roll(E, 1, 0)) > 15, "all assigned wrongly")
Q, D = rng.normal(size=(2, 5, 3))
check_close(info_nce(Q, D), info_nce(3 * Q, 0.1 * D), "lengths don't matter", tol=1e-9)
```

**Line by line.** Only pulling the pairs together, as in the starter, has a trivial solution: all the vectors the same. The denominator pushes the others apart. The larger the batch, the harder and the more instructive the choice. Especially useful are *hard negatives*: texts that look similar but don't answer the question.
:::

**Fast search.** Comparing with 100 million vectors takes seconds. *Approximate* nearest-neighbour search takes milliseconds: divide the space into cells and search only the nearest (IVF), or walk along a network of neighbours from coarse to fine (HNSW). About 95 to 99 % of the true neighbours are found.

## 20.3 The parts of a good system

- **Cutting** (*chunking*). Whole books don't fit, single sentences lack context. Common: 200 to 800 tokens, cut at headings and paragraphs, with some overlap. It helps to put title and chapter in front of each piece.
- **Both kinds of search.** Words find "error E-4711", embeddings find "refund". One combines the *ranks*: $\sum\frac1{60+\text{rank}}$ (*reciprocal rank fusion*).
- **Reranking.** A larger model reads question and passage *together* and puts the best 50 in order. Slow, but much more exact.
- **The prompt**: "Answer only from the following passages. Name the number of the passage. If the answer isn't there, say so."

:::quiz single
Why is the separate embedding of question and document (bi-encoder) less exact than a model that reads both together (cross-encoder), but still used first?
- [ ] It's newer
- [x] The document vectors can be calculated once in advance; a cross-encoder would have to run anew for every document
- [ ] It needs no training
- [ ] It works only for short texts
> So: the quick method picks 50 out of a million, the exact one orders the 50.
:::

## 20.4 Measuring

If the answer is wrong, *where* did it go wrong? Measure the stages separately:

- **Search**: *recall@k*: in what fraction of the questions is the right passage among the first $k$? For this one needs perhaps 100 questions with known passages. One can have a model write them, and check them.
- **Answer**: is every statement supported by the passages (*faithfulness*)? Does it answer the question?
- **Refusal**: does it say "not in the documents" when that's the case?

If recall@10 is 60 %, no prompt can save the system.

:::quiz multi
A RAG system gives a wrong answer. Which causes are possible?
- [x] The right passage wasn't found
- [x] The passage was cut in such a way that the decisive half was missing
- [x] The passage was there, but the model preferred its own knowledge
- [ ] The vectors were normalised
> Look at the found passages first, always.
:::

## Challenge questions

1. **RAG or long context?** Models read a million tokens. Does one still need a search?

:::answer Answer
For a single book: just put all of it in. For a company with ten million documents: it doesn't fit. In between it's a matter of money and time: a million tokens per question costs much more than a search. A long context also doesn't guarantee that everything is used (Module 7). A sensible combination: a generous search (the best 50 instead of 5 passages) and then a long context.
:::

2. **When search by similarity fails.** Give three kinds of question for which finding similar passages can't work.

:::answer Answer
(a) *Counting and overview*: "How many contracts end in 2027?" No passage contains the answer; a database is needed. (b) *Several steps*: "Who's the boss of the author of report X?" One must first find the author, then the boss: search several times (Module 21). (c) *Negation and exceptions*: "Which contracts have no notice period?" Embeddings hardly notice a "no". The solution in all cases isn't a better embedding but a different tool.
:::

## Plan your project: a small search engine

Build a search over 24 short texts (given in the solution) about 8 topics. Compare BM25, embeddings from word statistics (a small version of the word vectors of Module 3), and the combination. Measure recall@1 and recall@3 with questions that partly use *different* words than the texts.

**What to build.** (1) BM25. (2) Vectors: words by documents, weighted, reduced to 8 directions with the singular value decomposition. (3) Rank fusion. (4) Evaluation.

**Milestones.** Don't assume that the more modern method wins. Measure.

:::answer Full solution with line-by-line explanation
```python
import math
import numpy as np

docs = """the bank lends money and takes interest on the loan every month
a loan with low interest is paid back to the bank over many years
savings earn interest when money stays in the bank account
the river floods the fields when heavy rain falls in spring
rain fills the river and water runs down to the sea
a dam in the river stores water for dry summer months
the doctor prescribes a medicine against the pain and fever
fever and pain are signs that the body fights an infection
a nurse gives the patient medicine and measures the fever
the engine of the car burns fuel and turns the wheels
a car with an electric motor needs no fuel but a battery
the driver stops the car when the engine gets too hot
the teacher explains the lesson and the pupils write an exam
pupils learn for the exam with books from the school library
the school gives every pupil a report after the exam
bread is made from flour water and yeast in a hot oven
the baker puts the bread into the oven early in the morning
dough with yeast rises in a warm kitchen before it goes into the oven
the telescope shows the planet and its moons at night
a planet moves around its star on an ellipse
astronomers discover a new planet with a large telescope
the lawyer explains the contract before the client signs it
the court decides whether the contract is valid
a client pays the lawyer for advice about the contract""".split("\n")
ask = [("how much interest do i pay on borrowed money", 0), ("what does a dam do", 5), ("treatment against fever", 6),
       ("vehicle with battery", 10), ("motor too hot", 11), ("how do children prepare for an exam", 13), ("why does dough rise", 17),
       ("orbit of a planet around the sun", 19), ("who found the new planet", 20), ("is this agreement valid", 22),
       ("costs of legal advice", 23), ("inundation after rain", 3), ("baker morning", 16), ("infection signs", 7), ("savings account", 2)]
stop = set("the a an and of in on is are with to it its for when that this do i how what does much who whether after before".split())
words = lambda s: [w for w in s.lower().split() if w not in stop]

W = sorted({w for d in docs for w in words(d)})
index = {w: i for i, w in enumerate(W)}
F = np.zeros((len(docs), len(W)))
for i, d in enumerate(docs):
    for w in words(d):
        F[i, index[w]] += 1
df = (F > 0).sum(0)
idf = np.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
L = F.sum(1, keepdims=True)
B = idf * F * 2.5 / (F + 1.5 * (0.25 + 0.75 * L / L.mean()))              # all the BM25 weights in advance

X = F * idf
U, S, Vt = np.linalg.svd(X, full_matrices=False)
k = 8
norm = lambda M: M / (np.linalg.norm(M, axis=-1, keepdims=True) + 1e-12)
DV = norm(X @ Vt[:k].T)                                                    # texts as 8 numbers

def rank(score):
    return np.argsort(-score, kind="stable")

def search(q):
    v = np.zeros(len(W))
    for w in words(q):
        if w in index:
            v[index[w]] += 1
    r1 = rank(B @ v)
    r2 = rank(DV @ norm((v * idf) @ Vt[:k].T))
    fused = np.zeros(len(docs))
    for r in (r1, r2):
        fused[r] += 1 / (60 + np.arange(len(docs)))
    return {"words": r1, "vectors": r2, "both": rank(fused)}

found = [search(q) for q, _ in ask]
for m in ("words", "vectors", "both"):
    r1, r3 = (np.mean([t in f[m][:n] for f, (_, t) in zip(found, ask)]) for n in (1, 3))
    topic = np.mean([t // 3 in f[m][:3] // 3 for f, (_, t) in zip(found, ask)])
    print(f"{m:8s} recall@1 {r1:4.0%}   recall@3 {r3:4.0%}   right topic among the first 3: {topic:4.0%}")
for q, t in ask:
    f = search(q)
    if (f["words"][0] == t) != (f["vectors"][0] == t):
        print(f"'{q}': words -> {docs[f['words'][0]][:45]}..., vectors -> {docs[f['vectors'][0]][:45]}...")
```

**`B`.** The BM25 weights can be calculated in advance for all texts and words. A search is then one matrix product.

**`Vt[:k]`** are the 8 most important directions in the space of words. Words that occur in the same texts (car, engine, fuel) lie close together there.

**The fusion** uses only the ranks. The scores of two methods have different scales and mustn't simply be added.

**Reading the results.** The old search by words wins here, with 87 % in first place against 60 %. The vectors always find the right *topic* among the first three, but they blur the details: they can't tell the three texts about planets apart. The combination lies in between.

That's typical for vectors made from very little text. Words like "inundation" or "vehicle" don't occur in the 24 texts at all, so our vectors can't know what they mean; the questions were found through their *other* words. An embedding model trained on billions of texts does know. With such a model, and with questions in the users' own words, the vectors catch up, and the combination usually wins. But you only know after you've measured it with your own texts.
:::
