# Assignment 3 — Dependency Parsing (Written Answers)

## 1. Machine Learning & Neural Networks

### (a) Adam Optimizer
1. **First moment (momentum) $\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1)\mathbf{g}_t$:**
   By maintaining an exponentially weighted moving average of past gradients, momentum smooths out noisy mini-batch gradient fluctuations and accelerates movement along directions with consistent slope, reducing oscillation across steep ravines.
2. **Second moment (adaptive scaling) $\mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2)(\mathbf{g}_t \odot \mathbf{g}_t)$:**
   Dividing by $\sqrt{\mathbf{v}_t} + \epsilon$ shrinks the effective step size for parameters with historically large gradients and enlarges it for parameters with small or sparse gradients (such as rare word embeddings), allowing all parameters to make balanced progress.

### (b) Inverted Dropout Scaling
During training, each hidden unit $h_i$ is zeroed with probability $p_{\text{drop}}$ and scaled by $\gamma$:
$$\mathbb{E}[h_{\text{drop}, i}] = (1 - p_{\text{drop}}) \cdot (\gamma h_i) + p_{\text{drop}} \cdot 0 = \gamma (1 - p_{\text{drop}}) h_i$$
To keep $\mathbb{E}[h_{\text{drop}, i}] = h_i$, we set:
$$\gamma = \frac{1}{1 - p_{\text{drop}}}$$
Dropout is applied **only during training** to prevent co-adaptation of hidden units (acting as an implicit ensemble of sub-networks). At evaluation time, all units are kept active without masking so predictions are deterministic and use the full model capacity.

---

## 2. Transition-Based Dependency Parsing

### (a) Arc-Standard Transition Sequence
For the sentence *"I parsed this sentence correctly"*:

| Step | Stack | Buffer | Transition | New Dependency |
| :---: | :--- | :--- | :---: | :--- |
| 0 | `[ROOT]` | `[I, parsed, this, sentence, correctly]` | Initial | — |
| 1 | `[ROOT, I]` | `[parsed, this, sentence, correctly]` | SHIFT | — |
| 2 | `[ROOT, I, parsed]` | `[this, sentence, correctly]` | SHIFT | — |
| 3 | `[ROOT, parsed]` | `[this, sentence, correctly]` | LEFT-ARC | `parsed -> I` |
| 4 | `[ROOT, parsed, this]` | `[sentence, correctly]` | SHIFT | — |
| 5 | `[ROOT, parsed, this, sentence]` | `[correctly]` | SHIFT | — |
| 6 | `[ROOT, parsed, sentence]` | `[correctly]` | LEFT-ARC | `sentence -> this` |
| 7 | `[ROOT, parsed]` | `[correctly]` | RIGHT-ARC | `parsed -> sentence` |
| 8 | `[ROOT, parsed, correctly]` | `[]` | SHIFT | — |
| 9 | `[ROOT, parsed]` | `[]` | RIGHT-ARC | `parsed -> correctly` |
| 10 | `[ROOT]` | `[]` | RIGHT-ARC | `ROOT -> parsed` |

### (b) Total Number of Parsing Steps
For a sentence of $n$ words:
- Every word must be shifted from the buffer onto the stack once: **$n$ SHIFT transitions**.
- Every word must be attached to a head and popped from the stack once (via LEFT-ARC or RIGHT-ARC), leaving only `ROOT`: **$n$ ARC transitions**.
- Total transitions: **$2n$ steps**.

### (c) Common Dependency Parsing Error Types
1. **Prepositional Phrase (PP) Attachment Error:** Attaching a prepositional phrase to the wrong head (e.g., attaching *"with a telescope"* to *"man"* vs. *"saw"*).
2. **Verb Phrase (VP) Attachment Error:** Misattaching a subordinate clause or adverbial phrase to the matrix verb instead of the embedded verb (or vice versa).
3. **Modifier Attachment Error:** Attaching an adjective or adverb to an unintended noun/verb within a multi-word phrase.
4. **Coordination Attachment Error:** Misidentifying the scope of conjunctions (`and`, `or`), attaching the second conjunct to a local modifier instead of the true parallel head.
