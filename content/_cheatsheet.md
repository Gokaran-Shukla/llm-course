# Cheat sheet

<p class="lede">The formulas and rules of the course on one page.</p>

## The model

| Quantity | Formula |
|---|---|
| Softmax with temperature | $p_i = e^{z_i/\tau}/\sum_je^{z_j/\tau}$ |
| Cross-entropy, perplexity | $\mathcal L = -\frac1T\sum_t\ln p(x_t)$, $\ e^{\mathcal L}$ |
| Attention | $\mathrm{softmax}(QK^T/\sqrt{d_k}+\text{mask})\,V$ |
| Block | $\mathbf x\leftarrow\mathbf x+\mathrm{Att}(\mathrm{N}(\mathbf x))$, $\ \mathbf x\leftarrow\mathbf x+\mathrm{FFN}(\mathrm{N}(\mathbf x))$ |
| RMSNorm | $\gamma\odot\mathbf x/\sqrt{\overline{x^2}+\epsilon}$ |
| SwiGLU | $(\mathrm{SiLU}(\mathbf xW_g)\odot\mathbf xW_1)W_2$ |
| Rotary positions | pair $i$ is turned by $t\cdot10000^{-2i/d}$ |
| Parameters (GPT-2 style) | about $12\,\text{layers}\,d^2+\text{vocabulary}\cdot d$ |

## Scale

| Quantity | Rule |
|---|---|
| Operations for training | $6ND$ |
| Operations per written token | $2N$ (active parameters) |
| Best split of a training budget | about 20 tokens per parameter; far more if the model is used a lot |
| Memory for training with Adam | 16 bytes per parameter, plus activations |
| Memory for use | bits/8 bytes per parameter, plus cache |
| KV cache | $2\cdot\text{layers}\cdot\text{KV heads}\cdot\text{head size}\cdot\text{tokens}\cdot\text{bytes}$ |
| Tokens per second, one user | at most memory bandwidth / size of the weights |

## After the pretraining

| Method | Formula |
|---|---|
| LoRA | $W' = W+\frac\alpha rAB$, $\ B = 0$ at the start |
| Reward model | $-\ln\sigma(r_w-r_l)$ |
| RLHF | maximise $\mathbb E[r]-\beta\,\mathrm{KL}(\pi\|\pi_0)$ |
| DPO | $-\ln\sigma\big(\beta[\ln\frac{\pi(y_w)}{\pi_0(y_w)}-\ln\frac{\pi(y_l)}{\pi_0(y_l)}]\big)$ |
| GRPO | $A_i = (r_i-\bar r)/s_r$, $\ -\frac1G\sum A_i\ln\pi(y_i)$ |
| Distillation | $\tau^2\,\mathrm{KL}(p_T\|p_S)$ |

## Use and measurement

| Quantity | Formula |
|---|---|
| Speculative decoding | accept with $\min(1,p/q)$, otherwise draw from $\max(0,p-q)$ |
| Success of a chain | $p^n$ |
| Best of $n$ with a perfect check | $1-(1-p)^n$ |
| Error of a share | $\sqrt{p(1-p)/n}$; ± 1 % needs nearly 10 000 cases |
| MinHash | $P(\text{equal minima}) = |A\cap B|/|A\cup B|$ |
| Corrected count | $\frac1N\sum f+\frac1n\sum(y-f)$ |

## Which setting?

| Task | Temperature | Further |
|---|---|---|
| facts, code, extraction | 0 to 0.3 | fixed format, sources |
| ordinary writing | 0.7 to 1 | top-p 0.9 to 0.95 |
| collecting ideas | 1 to 1.2 | several drafts |

## When something goes wrong

| Symptom | Look at |
|---|---|
| loss doesn't fall | overfit one batch first; learning rate; targets shifted by one? |
| loss becomes "not a number" | clipping, warm-up, 16-bit format |
| good loss, bad answers | wrong chat template; end token without loss |
| same phrase again and again | temperature, top-p, damaged quantisation |
| wrong facts from documents | first the search (recall), then the prompt |
| repeats questions instead of answering | it's a base model, not a tuned one |
