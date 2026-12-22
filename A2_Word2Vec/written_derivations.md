# Assignment 2 — Word2Vec Mathematical Derivations

## 1. Understanding Word2Vec

### (a) Cross-Entropy Loss Equivalence
Let $\mathbf{y} \in \{0, 1\}^V$ be the one-hot vector with $y_o = 1$ and $y_w = 0$ for $w \neq o$, and let $\hat{y}_w = P(O = w \mid C = c) = \frac{\exp(\mathbf{u}_w^\top \mathbf{v}_c)}{\sum_{k=1}^V \exp(\mathbf{u}_k^\top \mathbf{v}_c)}$. Then:
$$-\sum_{w=1}^{V} y_w \log(\hat{y}_w) = -1 \cdot \log(\hat{y}_o) - \sum_{w \neq o} 0 \cdot \log(\hat{y}_w) = -\log(\hat{y}_o) = J_{\text{naive-softmax}}(\mathbf{v}_c, o, \mathbf{U})$$
Because only the true outside word $o$ has a non-zero indicator $y_o = 1$, cross-entropy collapses to the negative log-probability of the true target word.

### (b) Gradient of Naive Softmax Loss with Respect to $\mathbf{v}_c$
$$J = -\log \frac{\exp(\mathbf{u}_o^\top \mathbf{v}_c)}{\sum_{w=1}^{V} \exp(\mathbf{u}_w^\top \mathbf{v}_c)} = -\mathbf{u}_o^\top \mathbf{v}_c + \log\sum_{w=1}^{V} \exp(\mathbf{u}_w^\top \mathbf{v}_c)$$
Differentiating with respect to $\mathbf{v}_c$:
$$\frac{\partial J}{\partial \mathbf{v}_c} = -\mathbf{u}_o + \frac{\sum_{w=1}^{V} \exp(\mathbf{u}_w^\top \mathbf{v}_c)\,\mathbf{u}_w}{\sum_{k=1}^{V} \exp(\mathbf{u}_k^\top \mathbf{v}_c)} = -\mathbf{u}_o + \sum_{w=1}^{V} \hat{y}_w \mathbf{u}_w = \mathbf{U}(\hat{\mathbf{y}} - \mathbf{y})$$
The gradient is zero when $\mathbf{u}_o = \sum_{w} \hat{y}_w \mathbf{u}_w$, i.e., when the expected outside vector under the model matches the true outside vector $\mathbf{u}_o$ (which occurs as $\hat{y}_o \to 1$).

### (c) Gradient of Naive Softmax Loss with Respect to Outside Vectors $\mathbf{u}_w$
- For $w = o$:
  $$\frac{\partial J}{\partial \mathbf{u}_o} = -\mathbf{v}_c + \hat{y}_o \mathbf{v}_c = (\hat{y}_o - 1)\mathbf{v}_c$$
- For $w \neq o$:
  $$\frac{\partial J}{\partial \mathbf{u}_w} = \hat{y}_w \mathbf{v}_c$$

In matrix form (where columns of $\mathbf{U} \in \mathbb{R}^{d \times V}$ are $\mathbf{u}_w$):
$$\frac{\partial J}{\partial \mathbf{U}} = \mathbf{v}_c (\hat{\mathbf{y}} - \mathbf{y})^\top$$

### (d) Derivative of the Sigmoid Function
For $\sigma(x) = \frac{1}{1 + e^{-x}}$:
$$\sigma'(x) = \frac{e^{-x}}{(1 + e^{-x})^2} = \frac{1}{1 + e^{-x}} \cdot \frac{e^{-x}}{1 + e^{-x}} = \sigma(x)\big(1 - \sigma(x)\big)$$

### (e) Negative Sampling Loss and Gradients
The negative sampling objective for center word $\mathbf{v}_c$, positive outside word $o$, and $K$ negative samples $k \in \{1, \dots, K\}$ is:
$$J_{\text{neg-sample}}(\mathbf{v}_c, o, \mathbf{U}) = -\log \sigma(\mathbf{u}_o^\top \mathbf{v}_c) - \sum_{k=1}^{K} \log \sigma(-\mathbf{u}_k^\top \mathbf{v}_c)$$
Using $\frac{d}{dx}[-\log \sigma(x)] = \sigma(x) - 1$ and $\frac{d}{dx}[-\log \sigma(-x)] = 1 - \sigma(-x)$:
- With respect to $\mathbf{v}_c$:
  $$\frac{\partial J_{\text{neg-sample}}}{\partial \mathbf{v}_c} = -\big(1 - \sigma(\mathbf{u}_o^\top \mathbf{v}_c)\big)\mathbf{u}_o + \sum_{k=1}^{K} \big(1 - \sigma(-\mathbf{u}_k^\top \mathbf{v}_c)\big)\mathbf{u}_k$$
- With respect to $\mathbf{u}_o$:
  $$\frac{\partial J_{\text{neg-sample}}}{\partial \mathbf{u}_o} = -\big(1 - \sigma(\mathbf{u}_o^\top \mathbf{v}_c)\big)\mathbf{v}_c$$
- With respect to each negative sample $\mathbf{u}_k$ (if a word is sampled $m$ times, its gradient contributions sum):
  $$\frac{\partial J_{\text{neg-sample}}}{\partial \mathbf{u}_k} = \big(1 - \sigma(-\mathbf{u}_k^\top \mathbf{v}_c)\big)\mathbf{v}_c$$

**Computational efficiency:** Naive softmax requires $O(V d)$ operations per center-context pair to compute the partition function over the entire vocabulary $V$. Negative sampling only updates $K + 1$ outside vectors, reducing per-step complexity to $O(K d)$ where $K \ll V$ (typically $K \in [5, 20]$).

### (f) Skip-Gram Objective Over a Context Window
For window radius $m$, the total loss is:
$$J_{\text{skip-gram}}(\mathbf{v}_c, w_{t-m}, \dots, w_{t+m}, \mathbf{U}) = \sum_{\substack{-m \le j \le m \\ j \neq 0}} J(\mathbf{v}_c, w_{t+j}, \mathbf{U})$$
By linearity of differentiation:
- $\dfrac{\partial J_{\text{skip-gram}}}{\partial \mathbf{U}} = \sum_{j \neq 0} \dfrac{\partial J(\mathbf{v}_c, w_{t+j}, \mathbf{U})}{\partial \mathbf{U}}$
- $\dfrac{\partial J_{\text{skip-gram}}}{\partial \mathbf{v}_c} = \sum_{j \neq 0} \dfrac{\partial J(\mathbf{v}_c, w_{t+j}, \mathbf{U})}{\partial \mathbf{v}_c}$
- $\dfrac{\partial J_{\text{skip-gram}}}{\partial \mathbf{v}_w} = \mathbf{0}$ for every $w \neq c$.
