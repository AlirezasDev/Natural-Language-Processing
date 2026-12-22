import numpy as np

from word2vec import (
    sigmoid,
    naiveSoftmaxLossAndGradient,
    negSamplingLossAndGradient,
    skipgram,
    gradcheck_naive,
    sgd,
)


class DummyDataset:
    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size

    def sampleTokenIdx(self) -> int:
        return int(np.random.randint(0, self.vocab_size))


def test_sigmoid_values():
    x = np.array([-100.0, 0.0, 100.0])
    s = sigmoid(x)
    assert np.isclose(s[0], 0.0, atol=1e-7)
    assert np.isclose(s[1], 0.5)
    assert np.isclose(s[2], 1.0, atol=1e-7)


def test_naive_softmax_gradcheck():
    np.random.seed(42)
    V, D = 7, 4
    outside = np.random.randn(V, D)
    center = np.random.randn(D)

    def f_center(v):
        loss, gc, _ = naiveSoftmaxLossAndGradient(v, 2, outside)
        return loss, gc

    def f_outside(U):
        loss, _, go = naiveSoftmaxLossAndGradient(center, 2, U)
        return loss, go

    assert gradcheck_naive(f_center, center.copy()) < 1e-6
    assert gradcheck_naive(f_outside, outside.copy()) < 1e-6


def test_neg_sampling_gradcheck():
    np.random.seed(7)
    V, D = 8, 4
    ds = DummyDataset(V)
    outside = np.random.randn(V, D)
    center = np.random.randn(D)

    def f_all(params):
        c = params[:D]
        U = params[D:].reshape(V, D)
        loss, gc, go = negSamplingLossAndGradient(c, 3, U, ds, K=4)
        return loss, np.concatenate([gc, go.ravel()])

    init = np.concatenate([center, outside.ravel()])
    assert gradcheck_naive(f_all, init) < 1e-5


def test_skipgram_and_sgd_convergence():
    np.random.seed(123)
    w2i = {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4}
    V, D = len(w2i), 3
    ds = DummyDataset(V)
    params = np.random.randn(2 * V * D) * 0.1

    def obj(p):
        C = p[: V * D].reshape(V, D)
        U = p[V * D :].reshape(V, D)
        loss, gC, gU = skipgram("a", 2, ["b", "c"], w2i, C, U, ds, naiveSoftmaxLossAndGradient)
        return loss, np.concatenate([gC.ravel(), gU.ravel()])

    assert gradcheck_naive(obj, params.copy()) < 1e-5
    _, hist = sgd(obj, params, step=0.2, iterations=60)
    assert hist[-1] < hist[0] * 0.5 and hist[-1] < 1.45
