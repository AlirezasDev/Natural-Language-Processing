"""
CS224n / IUST NLP Assignment 5: Transformers, Causal Multi-Head Self-Attention,
Synthesizer Attention, and Mini-GPT Autoregressive Language Model (NumPy).
"""

from typing import Tuple
import numpy as np


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=axis, keepdims=True)


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x ** 3))))


class LayerNorm:
    def __init__(self, d_model: int, eps: float = 1e-5):
        self.gamma = np.ones(d_model, dtype=np.float64)
        self.beta = np.zeros(d_model, dtype=np.float64)
        self.eps = eps

    def __call__(self, x: np.ndarray) -> np.ndarray:
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        return self.gamma * (x - mean) / np.sqrt(var + self.eps) + self.beta


class CausalSelfAttention:
    """Multi-head scaled dot-product causal self-attention."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, seed: int = 42):
        assert n_embd % n_head == 0
        rng = np.random.RandomState(seed)
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.block_size = block_size

        scale = 0.02
        self.W_q = rng.randn(n_embd, n_embd) * scale
        self.W_k = rng.randn(n_embd, n_embd) * scale
        self.W_v = rng.randn(n_embd, n_embd) * scale
        self.W_proj = rng.randn(n_embd, n_embd) * scale
        self.mask = np.tril(np.ones((block_size, block_size), dtype=bool))

    def __call__(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        B, T, C = x.shape
        q = (x @ self.W_q).reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        k = (x @ self.W_k).reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        v = (x @ self.W_v).reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)

        scores = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(self.head_dim)
        causal = self.mask[:T, :T][None, None, :, :]
        scores = np.where(causal, scores, -1e9)
        attn = _softmax(scores, axis=-1)

        out = (attn @ v).transpose(0, 2, 1, 3).reshape(B, T, C)
        return out @ self.W_proj, attn


class SynthesizerAttention:
    """
    CS224n A5 Dense Synthesizer Attention:
    Computes attention logits directly from queries via a 2-layer MLP without
    explicit query-key dot products, while preserving causal masking.
    """

    def __init__(self, n_embd: int, n_head: int, block_size: int, seed: int = 42):
        assert n_embd % n_head == 0
        rng = np.random.RandomState(seed)
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.block_size = block_size

        scale = 0.02
        self.W_1 = rng.randn(n_embd, n_embd) * scale
        self.b_1 = np.zeros(n_embd)
        self.W_2 = rng.randn(n_head, self.head_dim, block_size) * scale
        self.b_2 = np.zeros((n_head, block_size))
        self.W_v = rng.randn(n_embd, n_embd) * scale
        self.W_proj = rng.randn(n_embd, n_embd) * scale
        self.mask = np.tril(np.ones((block_size, block_size), dtype=bool))

    def __call__(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        B, T, C = x.shape
        h = np.maximum(0.0, x @ self.W_1 + self.b_1)
        h = h.reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)  # (B, H, T, D)
        v = (x @ self.W_v).reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)

        # Project each head's query representation directly to sequence positions
        scores = np.einsum("bhtd,hds->bhts", h, self.W_2[:, :, :T]) + self.b_2[None, :, None, :T]
        causal = self.mask[:T, :T][None, None, :, :]
        scores = np.where(causal, scores, -1e9)
        attn = _softmax(scores, axis=-1)

        out = (attn @ v).transpose(0, 2, 1, 3).reshape(B, T, C)
        return out @ self.W_proj, attn


class TransformerBlock:
    """Pre-LayerNorm Transformer block with residual connections and GELU MLP."""

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        block_size: int,
        use_synthesizer: bool = False,
        seed: int = 42,
    ):
        rng = np.random.RandomState(seed)
        self.ln1 = LayerNorm(n_embd)
        self.ln2 = LayerNorm(n_embd)
        if use_synthesizer:
            self.attn = SynthesizerAttention(n_embd, n_head, block_size, seed=seed)
        else:
            self.attn = CausalSelfAttention(n_embd, n_head, block_size, seed=seed)

        self.W_fc1 = rng.randn(n_embd, 4 * n_embd) * 0.02
        self.b_fc1 = np.zeros(4 * n_embd)
        self.W_fc2 = rng.randn(4 * n_embd, n_embd) * 0.02
        self.b_fc2 = np.zeros(n_embd)

    def __call__(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        attn_out, attn_weights = self.attn(self.ln1(x))
        x = x + attn_out
        mlp_in = self.ln2(x)
        mlp_out = _gelu(mlp_in @ self.W_fc1 + self.b_fc1) @ self.W_fc2 + self.b_fc2
        x = x + mlp_out
        return x, attn_weights


class MiniGPT:
    """GPT-style decoder-only Transformer language model."""

    def __init__(
        self,
        vocab_size: int,
        block_size: int = 64,
        n_layer: int = 2,
        n_head: int = 4,
        n_embd: int = 32,
        use_synthesizer: bool = False,
        seed: int = 42,
    ):
        rng = np.random.RandomState(seed)
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.tok_emb = rng.randn(vocab_size, n_embd) * 0.02
        self.pos_emb = rng.randn(block_size, n_embd) * 0.02
        self.blocks = [
            TransformerBlock(n_embd, n_head, block_size, use_synthesizer=use_synthesizer, seed=seed + i)
            for i in range(n_layer)
        ]
        self.ln_f = LayerNorm(n_embd)
        self.lm_head = rng.randn(n_embd, vocab_size) * 0.02

    def forward(self, idx: np.ndarray, targets: np.ndarray = None):
        """
        idx: (B, T) integer token indices.
        Returns logits (B, T, V), optional cross-entropy loss, and attention maps.
        """
        B, T = idx.shape
        assert T <= self.block_size, f"Sequence length {T} exceeds block_size {self.block_size}"
        x = self.tok_emb[idx] + self.pos_emb[None, :T, :]
        attns = []
        for block in self.blocks:
            x, attn = block(x)
            attns.append(attn)
        x = self.ln_f(x)
        logits = x @ self.lm_head

        loss = None
        if targets is not None:
            probs = _softmax(logits, axis=-1)
            flat_probs = probs.reshape(-1, self.vocab_size)
            flat_tgt = targets.reshape(-1)
            loss = float(-np.mean(np.log(np.maximum(flat_probs[np.arange(len(flat_tgt)), flat_tgt], 1e-15))))

        return logits, loss, attns

    def generate(self, idx: np.ndarray, max_new_tokens: int) -> np.ndarray:
        """Autoregressively decode tokens greedily."""
        seq = idx.copy()
        for _ in range(max_new_tokens):
            cond = seq[:, -self.block_size :]
            logits, _, _ = self.forward(cond)
            next_tok = np.argmax(logits[:, -1, :], axis=-1, keepdims=True)
            seq = np.concatenate([seq, next_tok], axis=1)
        return seq
