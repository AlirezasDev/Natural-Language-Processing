# Assignment 4 — Neural Machine Translation (Written Answers)

## 1. Architecture & Attention Mechanisms

### (a) Why Mask Padding Positions in Attention?
During batched encoding, shorter source sentences are right-padded with `<pad>` tokens. Setting attention logits $e_{t,i} = -\infty$ at padded positions forces $\alpha_{t,i} = 0$ after softmax, ensuring the decoder never allocates probability mass to meaningless padding vectors when forming the context vector $\mathbf{a}_t = \sum_i \alpha_{t,i}\mathbf{h}_i^{\text{enc}}$.

### (b) Multiplicative vs. Additive vs. Dot-Product Attention
- **Dot-Product ($e_{t,i} = \mathbf{s}_t^\top \mathbf{h}_i$):** Zero extra parameters, fastest, but requires $\dim(\mathbf{s}_t) = \dim(\mathbf{h}_i)$.
- **Multiplicative / Luong ($e_{t,i} = \mathbf{s}_t^\top \mathbf{W} \mathbf{h}_i$):** Allows differing encoder/decoder dimensions (such as $2H$ from a BiLSTM and $H$ from the decoder) and executes as a single matrix multiply.
- **Additive / Bahdanau ($e_{t,i} = \mathbf{v}^\top \tanh(\mathbf{W}_1 \mathbf{h}_i + \mathbf{W}_2 \mathbf{s}_t)$):** More expressive nonlinear alignment, but higher memory and compute overhead for long sequences.

### (c) Input Feeding ($\bar{\mathbf{y}}_t = [\mathbf{y}_t; \mathbf{o}_{t-1}]$)
Concatenating the previous attentional output $\mathbf{o}_{t-1}$ with the current target embedding $\mathbf{y}_t$ informs the decoder of what source positions were already attended to in previous steps, reducing word skipping and repetition.

---

## 2. BLEU Score Evaluation

Given candidate translation $c$ of length $l_c$ and reference translation $r$ of length $l_r$:
1. **Modified $n$-gram precision ($p_n$):** Clip each candidate $n$-gram count by its maximum count in the reference(s) so repeating a single common word cannot inflate precision:
   $$p_n = \frac{\sum_{g \in \text{ngrams}_n(c)} \min\big(\text{count}_c(g), \text{count}_r(g)\big)}{\sum_{g \in \text{ngrams}_n(c)} \text{count}_c(g)}$$
2. **Brevity Penalty ($BP$):** Penalizes overly short candidates that game precision:
   $$BP = \begin{cases} 1 & \text{if } l_c > l_r \\ \exp\!\left(1 - \frac{l_r}{l_c}\right) & \text{if } l_c \le l_r \end{cases}$$
3. **BLEU-4 Score:**
   $$\text{BLEU} = BP \cdot \exp\left(\sum_{n=1}^{4} w_n \log p_n\right), \qquad w_n = \frac{1}{4}$$

---

## 3. NMT Error Analysis Categories
1. **Out-of-Vocabulary (OOV) / Rare Entities:** Word-level vocabularies replace rare proper nouns or domain terms with `<unk>`; mitigated by subword tokenization (BPE / SentencePiece).
2. **Idiomatic & Figurative Expressions:** Translating idioms word-for-word instead of conveying semantic intent; mitigated by larger parallel corpora and pretraining.
3. **Long-Range Agreement & Omission:** Dropping clauses or losing gender/number agreement in long sentences; mitigated by Transformer self-attention and coverage penalties.
4. **Repetition in Decoding:** Greedy or narrow beam search getting trapped in high-probability loops; mitigated by length normalization and $n$-gram blocking.
