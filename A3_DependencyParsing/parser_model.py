"""
Neural Transition-Based Dependency Parser (Chen & Manning, 2014) in NumPy.

Architecture:
    Embedding Lookup (n_features * embed_size)
      -> Linear(input_dim, hidden_size) + ReLU + Inverted Dropout
      -> Linear(hidden_size, n_classes=3)
      -> Softmax Cross-Entropy Loss
"""

from typing import Tuple
import numpy as np


class ParserModel:
    """Feed-forward neural network predicting arc-standard parser transitions."""

    def __init__(
        self,
        embeddings: np.ndarray,
        n_features: int = 36,
        hidden_size: int = 200,
        n_classes: int = 3,
        dropout_prob: float = 0.5,
        seed: int = 42,
    ):
        rng = np.random.RandomState(seed)
        self.embeddings = embeddings.astype(np.float64).copy()
        self.n_features = n_features
        self.embed_size = embeddings.shape[1]
        self.hidden_size = hidden_size
        self.n_classes = n_classes
        self.dropout_prob = dropout_prob

        in_dim = n_features * self.embed_size
        # Xavier / Glorot uniform initialization
        lim1 = np.sqrt(6.0 / (in_dim + hidden_size))
        self.W1 = rng.uniform(-lim1, lim1, size=(in_dim, hidden_size))
        self.b1 = np.zeros(hidden_size, dtype=np.float64)

        lim2 = np.sqrt(6.0 / (hidden_size + n_classes))
        self.W2 = rng.uniform(-lim2, lim2, size=(hidden_size, n_classes))
        self.b2 = np.zeros(n_classes, dtype=np.float64)

        # Adam optimizer state
        self._adam_t = 0
        self._m = {k: np.zeros_like(v) for k, v in self._params().items()}
        self._v = {k: np.zeros_like(v) for k, v in self._params().items()}

    def _params(self):
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def embedding_lookup(self, w: np.ndarray) -> np.ndarray:
        """Map (batch_size, n_features) token indices to (batch_size, n_features * embed_size)."""
        emb = self.embeddings[w]  # (B, n_features, E)
        return emb.reshape(w.shape[0], -1)

    def forward(
        self,
        w: np.ndarray,
        training: bool = False,
        rng: np.random.RandomState = None,
    ) -> Tuple[np.ndarray, dict]:
        """Compute transition logits and cache intermediates for backprop."""
        x = self.embedding_lookup(w)        # (B, in_dim)
        z1 = x @ self.W1 + self.b1          # (B, H)
        h = np.maximum(0.0, z1)             # ReLU

        if training and self.dropout_prob > 0.0:
            r = rng if rng is not None else np.random
            keep = 1.0 - self.dropout_prob
            mask = (r.rand(*h.shape) < keep).astype(np.float64) / keep
            h_drop = h * mask
        else:
            mask = np.ones_like(h)
            h_drop = h

        logits = h_drop @ self.W2 + self.b2  # (B, C)
        cache = {"x": x, "z1": z1, "h_drop": h_drop, "mask": mask}
        return logits, cache

    def loss_and_grad(
        self,
        w: np.ndarray,
        y: np.ndarray,
        training: bool = True,
        rng: np.random.RandomState = None,
    ) -> Tuple[float, dict]:
        """Compute mean cross-entropy loss and gradients with respect to weights."""
        logits, cache = self.forward(w, training=training, rng=rng)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=1, keepdims=True)

        B = w.shape[0]
        loss = float(-np.mean(np.log(np.maximum(probs[np.arange(B), y], 1e-15))))

        dlogits = probs.copy()
        dlogits[np.arange(B), y] -= 1.0
        dlogits /= B

        dW2 = cache["h_drop"].T @ dlogits
        db2 = np.sum(dlogits, axis=0)

        dh_drop = dlogits @ self.W2.T
        dh = dh_drop * cache["mask"]
        dz1 = dh * (cache["z1"] > 0.0)

        dW1 = cache["x"].T @ dz1
        db1 = np.sum(dz1, axis=0)

        grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
        return loss, grads

    def adam_step(
        self,
        grads: dict,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        """Apply one Adam parameter update."""
        self._adam_t += 1
        params = self._params()
        for name, p in params.items():
            g = grads[name]
            self._m[name] = beta1 * self._m[name] + (1.0 - beta1) * g
            self._v[name] = beta2 * self._v[name] + (1.0 - beta2) * (g * g)
            m_hat = self._m[name] / (1.0 - beta1 ** self._adam_t)
            v_hat = self._v[name] / (1.0 - beta2 ** self._adam_t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def predict_classes(self, w: np.ndarray) -> np.ndarray:
        logits, _ = self.forward(w, training=False)
        return np.argmax(logits, axis=1)
