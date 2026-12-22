"""
CS224n / IUST NLP Assignment 2: Word2Vec (Skip-Gram) with Naive Softmax,
Negative Sampling, and Stochastic Gradient Descent.
"""

from typing import Callable, Dict, List, Tuple
import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable element-wise sigmoid."""
    x = np.asarray(x, dtype=np.float64)
    pos = x >= 0
    out = np.empty_like(x, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax for 1D or 2D arrays (row-wise)."""
    orig_shape = x.shape
    if x.ndim == 1:
        shifted = x - np.max(x)
        exps = np.exp(shifted)
        return exps / np.sum(exps)
    shifted = x - np.max(x, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return (exps / np.sum(exps, axis=1, keepdims=True)).reshape(orig_shape)


def naiveSoftmaxLossAndGradient(
    centerWordVec: np.ndarray,
    outsideWordIdx: int,
    outsideVectors: np.ndarray,
    dataset=None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Naive Softmax loss and gradients for Word2Vec.

    Parameters
    ----------
    centerWordVec : (D,) ndarray
        Center word vector v_c.
    outsideWordIdx : int
        Index of the true outside word o.
    outsideVectors : (V, D) ndarray
        Matrix U of outside word vectors (rows are u_w).

    Returns
    -------
    loss : float
    gradCenterVec : (D,) ndarray
    gradOutsideVecs : (V, D) ndarray
    """
    scores = outsideVectors @ centerWordVec  # (V,)
    y_hat = softmax(scores)                  # (V,)
    loss = float(-np.log(max(y_hat[outsideWordIdx], 1e-15)))

    diff = y_hat.copy()
    diff[outsideWordIdx] -= 1.0              # (y_hat - y)

    gradCenterVec = outsideVectors.T @ diff  # U^T (y_hat - y), shape (D,)
    gradOutsideVecs = np.outer(diff, centerWordVec)  # (V, D)
    return loss, gradCenterVec, gradOutsideVecs


def getNegativeSamples(
    outsideWordIdx: int,
    dataset,
    K: int,
) -> List[int]:
    """Sample K negative word indices != outsideWordIdx."""
    neg_indices = []
    while len(neg_indices) < K:
        idx = dataset.sampleTokenIdx()
        if idx != outsideWordIdx:
            neg_indices.append(idx)
    return neg_indices


def negSamplingLossAndGradient(
    centerWordVec: np.ndarray,
    outsideWordIdx: int,
    outsideVectors: np.ndarray,
    dataset,
    K: int = 10,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Negative sampling loss and gradients for Word2Vec."""
    neg_indices = getNegativeSamples(outsideWordIdx, dataset, K)
    gradOutsideVecs = np.zeros_like(outsideVectors)

    u_o = outsideVectors[outsideWordIdx]
    sig_pos = float(sigmoid(np.dot(u_o, centerWordVec)))
    loss = -np.log(max(sig_pos, 1e-15))
    gradCenterVec = -(1.0 - sig_pos) * u_o
    gradOutsideVecs[outsideWordIdx] += -(1.0 - sig_pos) * centerWordVec

    u_neg = outsideVectors[neg_indices]               # (K, D)
    sig_neg = sigmoid(-u_neg @ centerWordVec)         # (K,)
    loss += float(-np.sum(np.log(np.maximum(sig_neg, 1e-15))))

    weights = 1.0 - sig_neg                           # (K,)
    gradCenterVec += weights @ u_neg                  # (D,)
    for k_idx, w in zip(neg_indices, weights):
        gradOutsideVecs[k_idx] += w * centerWordVec

    return float(loss), gradCenterVec, gradOutsideVecs


def skipgram(
    currentCenterWord: str,
    windowSize: int,
    outsideWords: List[str],
    word2Ind: Dict[str, int],
    centerWordVectors: np.ndarray,
    outsideVectors: np.ndarray,
    dataset,
    word2vecLossAndGradient: Callable = naiveSoftmaxLossAndGradient,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Skip-gram model loss and gradients over all context words in a window."""
    loss = 0.0
    gradCenterVecs = np.zeros_like(centerWordVectors)
    gradOutsideVectors = np.zeros_like(outsideVectors)

    center_idx = word2Ind[currentCenterWord]
    v_c = centerWordVectors[center_idx]

    for outside_word in outsideWords:
        o_idx = word2Ind[outside_word]
        l_i, g_c, g_o = word2vecLossAndGradient(v_c, o_idx, outsideVectors, dataset)
        loss += l_i
        gradCenterVecs[center_idx] += g_c
        gradOutsideVectors += g_o

    return float(loss), gradCenterVecs, gradOutsideVectors


def gradcheck_naive(f: Callable, x: np.ndarray, tol: float = 1e-5) -> float:
    """Finite-difference gradient check; returns maximum relative error."""
    rndstate = np.random.get_state()
    np.random.set_state(rndstate)
    _, grad = f(x)
    h = 1e-4
    max_rel_err = 0.0

    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        ix = it.multi_index
        old_val = x[ix]

        x[ix] = old_val + h
        np.random.set_state(rndstate)
        fxh_pos, _ = f(x)

        x[ix] = old_val - h
        np.random.set_state(rndstate)
        fxh_neg, _ = f(x)

        x[ix] = old_val
        numgrad = (fxh_pos - fxh_neg) / (2.0 * h)
        rel_err = abs(numgrad - grad[ix]) / max(1.0, abs(numgrad), abs(grad[ix]))
        max_rel_err = max(max_rel_err, rel_err)
        assert rel_err < tol, f"Gradient check failed at {ix}: num={numgrad}, analytic={grad[ix]}"
        it.iternext()

    return max_rel_err


def sgd(
    f: Callable,
    x0: np.ndarray,
    step: float,
    iterations: int,
    anneal_every: int = 20000,
) -> Tuple[np.ndarray, List[float]]:
    """Stochastic Gradient Descent with step-size annealing."""
    x = x0.copy()
    history: List[float] = []
    for it in range(1, iterations + 1):
        cost, grad = f(x)
        x -= step * grad
        history.append(float(cost))
        if anneal_every > 0 and it % anneal_every == 0:
            step *= 0.5
    return x, history
