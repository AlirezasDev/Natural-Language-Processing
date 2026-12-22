import numpy as np

from parser_transitions import PartialParse, minibatch_parse
from parser_model import ParserModel


class DummyModel:
    """Shifts until buffer is empty, then applies RIGHT-ARC."""

    def predict(self, partial_parses):
        return ["RA" if len(pp.buffer) == 0 else "S" for pp in partial_parses]


def test_partial_parse_sequence():
    sentence = ["I", "parsed", "this", "sentence", "correctly"]
    pp = PartialParse(sentence)
    deps = pp.parse(["S", "S", "LA", "S", "S", "LA", "RA", "S", "RA", "RA"])
    assert pp.is_finished()
    assert len(deps) == len(sentence)
    assert ("parsed", "I") in deps
    assert ("sentence", "this") in deps
    assert ("parsed", "sentence") in deps
    assert ("parsed", "correctly") in deps
    assert ("ROOT", "parsed") in deps


def test_minibatch_parse():
    sentences = [
        ["the", "cat", "sat"],
        ["a", "dog", "barked", "loudly"],
        ["birds", "fly"],
    ]
    results = minibatch_parse(sentences, DummyModel(), batch_size=2)
    assert len(results) == 3
    for s, deps in zip(sentences, results):
        assert len(deps) == len(s)


def test_parser_model_training_and_grad():
    rng = np.random.RandomState(0)
    embeddings = rng.randn(20, 8) * 0.2
    model = ParserModel(embeddings, n_features=6, hidden_size=16, n_classes=3, dropout_prob=0.0, seed=1)

    w = rng.randint(0, 20, size=(12, 6))
    y = rng.randint(0, 3, size=(12,))

    # Finite-difference check on W2
    loss0, grads = model.loss_and_grad(w, y, training=False)
    eps = 1e-5
    model.W2[0, 0] += eps
    lp, _ = model.loss_and_grad(w, y, training=False)
    model.W2[0, 0] -= 2 * eps
    lm, _ = model.loss_and_grad(w, y, training=False)
    model.W2[0, 0] += eps
    num_grad = (lp - lm) / (2 * eps)
    assert np.isclose(num_grad, grads["W2"][0, 0], atol=1e-6)

    # Adam convergence on synthetic batch
    for _ in range(80):
        loss, g = model.loss_and_grad(w, y, training=False)
        model.adam_step(g, lr=0.02)
    assert loss < loss0 * 0.2
    preds = model.predict_classes(w)
    assert np.mean(preds == y) >= 0.9
