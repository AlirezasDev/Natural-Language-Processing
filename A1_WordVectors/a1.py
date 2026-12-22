"""
CS224n / IUST NLP Assignment 1: Exploring Word Vectors.

Formatted according to the IUST NLP99 submission specification (`# Q1.x` and
`# Q1.x-Explanation` sections).
"""

from typing import Dict, List, Tuple
import numpy as np
from sklearn.decomposition import TruncatedSVD

START_TOKEN = "<START>"
END_TOKEN = "<END>"


# Q1.1
# ——————
def distinct_words(corpus: List[List[str]]) -> Tuple[List[str], int]:
    """Determine the sorted list of distinct words in a tokenized corpus."""
    corpus_words = sorted({word for doc in corpus for word in doc})
    num_corpus_words = len(corpus_words)
    return corpus_words, num_corpus_words
# ——————
# Q1.1-Explanation
# Collect every token across all documents into a set to remove duplicates,
# then sort lexicographically so word-to-index mappings are deterministic.
# ——————


# Q1.2
# ——————
def compute_co_occurrence_matrix(
    corpus: List[List[str]], window_size: int = 4
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Compute a symmetric word-word co-occurrence matrix with given window size."""
    words, num_words = distinct_words(corpus)
    word2ind = {w: i for i, w in enumerate(words)}
    M = np.zeros((num_words, num_words), dtype=np.float64)

    for doc in corpus:
        doc_len = len(doc)
        for idx, center_word in enumerate(doc):
            center_i = word2ind[center_word]
            left = max(0, idx - window_size)
            right = min(doc_len, idx + window_size + 1)
            for ctx_idx in range(left, right):
                if ctx_idx == idx:
                    continue
                ctx_i = word2ind[doc[ctx_idx]]
                M[center_i, ctx_i] += 1.0

    return M, word2ind
# ——————
# Q1.2-Explanation
# Slide a symmetric window of radius `window_size` around every token in each
# document and increment M[center, context] for every neighboring token inside
# the document boundary (excluding the center position itself).
# ——————


# Q1.3
# ——————
def reduce_to_k_dim(M: np.ndarray, k: int = 2) -> np.ndarray:
    """Reduce a co-occurrence matrix to k dimensions via Truncated SVD."""
    n_iters = 10
    svd = TruncatedSVD(n_components=k, n_iter=n_iters, random_state=42)
    M_reduced = svd.fit_transform(M)
    return M_reduced
# ——————
# Q1.3-Explanation
# TruncatedSVD computes the top-k singular components directly without forming
# the full dense eigendecomposition, scaling cleanly to large vocabularies.
# ——————


# Q1.4
# ——————
def plot_embeddings(
    M_reduced: np.ndarray,
    word2ind: Dict[str, int],
    words: List[str],
    save_path: str = "",
) -> None:
    """Plot 2D word embeddings for a selected list of words."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6))
    for word in words:
        if word not in word2ind:
            continue
        x, y = M_reduced[word2ind[word], 0], M_reduced[word2ind[word], 1]
        ax.scatter(x, y, marker="x", color="tab:red")
        ax.text(x + 0.01, y + 0.01, word, fontsize=9)
    ax.set_title("2D Word Embeddings (Truncated SVD)")
    ax.grid(True, linestyle="--", alpha=0.4)
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=120)
    plt.close(fig)
# ——————
# Q1.4-Explanation
# Projects each requested word's 2D reduced vector onto a scatter plot and
# annotates each point with its token label to inspect semantic clusters.
# ——————


# Q2.1
# ——————
def normalize_rows(X: np.ndarray) -> np.ndarray:
    """Row-normalize a 2D matrix to unit L2 norm."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return X / norms


def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors."""
    denom = float(np.linalg.norm(u) * np.linalg.norm(v))
    if denom == 0.0:
        return 0.0
    return float(np.dot(u, v) / denom)


def most_similar(
    word: str,
    embeddings: np.ndarray,
    word2ind: Dict[str, int],
    top_n: int = 5,
) -> List[Tuple[str, float]]:
    """Return top_n nearest neighbors by cosine similarity."""
    ind2word = {i: w for w, i in word2ind.items()}
    normed = normalize_rows(embeddings)
    idx = word2ind[word]
    sims = normed @ normed[idx]
    order = np.argsort(-sims)
    results = []
    for i in order:
        if i == idx:
            continue
        results.append((ind2word[int(i)], float(sims[i])))
        if len(results) >= top_n:
            break
    return results


def solve_analogy(
    a: str,
    b: str,
    c: str,
    embeddings: np.ndarray,
    word2ind: Dict[str, int],
) -> Tuple[str, float]:
    """Solve 'a is to b as c is to ?' using 3CosAdd: argmax cos(d, b - a + c)."""
    ind2word = {i: w for w, i in word2ind.items()}
    normed = normalize_rows(embeddings)
    target = normed[word2ind[b]] - normed[word2ind[a]] + normed[word2ind[c]]
    target_norm = np.linalg.norm(target)
    if target_norm > 0:
        target = target / target_norm
    sims = normed @ target
    excluded = {word2ind[a], word2ind[b], word2ind[c]}
    best_idx = max((i for i in range(len(sims)) if i not in excluded), key=lambda i: sims[i])
    return ind2word[int(best_idx)], float(sims[best_idx])
# ——————
# Q2.1-Explanation
# Cosine similarity measures directional alignment independent of frequency
# magnitude. Vector offset analogies (b - a + c) recover linear semantic and
# syntactic regularities encoded in distributed word representations.
# ——————
