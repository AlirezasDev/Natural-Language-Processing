# Assignment 5 — Transformers and Self-Attention (Written Answers)

## 1. Self-Attention Properties

### (a) Permutation Equivariance & Positional Embeddings
Pure self-attention computes pairwise dot products between token projections without any notion of sequence index: permuting the input rows produces the exact same permutation of output rows. Because word order carries critical syntactic and semantic meaning (*"dog bites man"* vs. *"man bites dog"*), Transformers add learned or sinusoidal **positional embeddings** to the token embeddings before the first attention layer.

### (b) Scaling by $1/\sqrt{d_k}$
If queries $\mathbf{q}$ and keys $\mathbf{k}$ have independent zero-mean, unit-variance components, then $\text{Var}(\mathbf{q}^\top \mathbf{k}) = d_k$. For large $d_k$, dot products grow in magnitude and push the softmax into saturation regions where gradients vanish. Dividing by $\sqrt{d_k}$ restores unit variance and keeps gradients well-conditioned.

### (c) Causal Masking in Autoregressive Language Models
To train a decoder-only language model via teacher forcing in parallel across all positions $t = 1, \dots, T$, position $t$ must not attend to future tokens $j > t$. Applying an upper-triangular mask of $-\infty$ before softmax zeroes out $\alpha_{t,j}$ for all $j > t$, preserving strict left-to-right causality.

### (d) Computational Complexity
For sequence length $T$ and hidden dimension $d$:
- Computing $\mathbf{Q}\mathbf{K}^\top$ and multiplying by $\mathbf{V}$ requires $O(T^2 d)$ FLOPs and $O(T^2)$ memory per attention head.
- Unlike RNNs ($O(T d^2)$ sequential steps), self-attention has $O(1)$ sequential path length between any two tokens, enabling massive parallelization on GPUs at the cost of quadratic scaling in $T$.

---

## 2. Synthesizer Attention vs. Scaled Dot-Product Attention
In Dense Synthesizer Attention (Tay et al., 2020), attention weights are computed directly from each token's hidden state via a two-layer feed-forward network ($\text{ReLU}(\mathbf{X}\mathbf{W}_1 + \mathbf{b}_1)\mathbf{W}_2 + \mathbf{b}_2$) rather than token-to-token $\mathbf{Q}\mathbf{K}^\top$ interactions:
- **Advantage:** Eliminates explicit pairwise query-key dot products and can learn position-specific attention templates directly.
- **Limitation:** Because $\mathbf{W}_2$ maps to a fixed maximum length $L$, it cannot generalize dynamically to arbitrary sequence lengths beyond `block_size`, and lacks content-dependent pairwise matching between arbitrary query and key tokens (which often hurts factual retrieval compared to standard dot-product attention).

---

## 3. Pretraining (Span Corruption) and Fine-Tuning
- **Pretraining objective:** Masking contiguous spans of text (e.g., Wikipedia biographical passages) and training the model to reconstruct the masked spans forces the Transformer to encode factual associations and linguistic structure directly in its parameters.
- **Fine-tuning without pretraining:** Training a Transformer from scratch solely on a small QA dataset (birthplace prediction) overfits the training pairs and fails on unseen people because the model has no world knowledge to generalize from.
- **Pretraining + Fine-tuning:** Pretraining supplies parametric world knowledge, and fine-tuning aligns the model's output format to the QA task, dramatically improving development and test accuracy.
