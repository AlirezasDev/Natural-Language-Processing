import os
import tempfile
import numpy as np

from a1 import (
    START_TOKEN,
    END_TOKEN,
    distinct_words,
    compute_co_occurrence_matrix,
    reduce_to_k_dim,
    plot_embeddings,
    cosine_similarity,
    most_similar,
    solve_analogy,
)


def test_distinct_words():
    corpus = [
        [START_TOKEN, "all", "that", "glitters", "isnt", "gold", END_TOKEN],
        [START_TOKEN, "all", "well", "that", "ends", "well", END_TOKEN],
    ]
    words, n = distinct_words(corpus)
    assert n == 9
    assert words == sorted(words)
    assert START_TOKEN in words and END_TOKEN in words


def test_co_occurrence_matrix_symmetry_and_counts():
    corpus = [
        [START_TOKEN, "all", "that", "glitters", "isnt", "gold", END_TOKEN],
        [START_TOKEN, "all", "well", "that", "ends", "well", END_TOKEN],
    ]
    M, w2i = compute_co_occurrence_matrix(corpus, window_size=1)
    assert M.shape == (9, 9)
    assert np.allclose(M, M.T)
    assert M[w2i["all"], w2i[START_TOKEN]] == 2.0
    assert M[w2i["well"], w2i["that"]] == 1.0
    assert M[w2i["all"], w2i["all"]] == 0.0


def test_reduce_to_k_dim_and_plot():
    corpus = [
        [START_TOKEN, "oil", "crude", "energy", "barrels", END_TOKEN],
        [START_TOKEN, "oil", "petroleum", "barrels", "export", END_TOKEN],
        [START_TOKEN, "bank", "loan", "rate", "finance", END_TOKEN],
        [START_TOKEN, "bank", "credit", "finance", "market", END_TOKEN],
    ]
    M, w2i = compute_co_occurrence_matrix(corpus, window_size=2)
    M_red = reduce_to_k_dim(M, k=2)
    assert M_red.shape == (len(w2i), 2)
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "emb.png")
        plot_embeddings(M_red, w2i, ["oil", "barrels", "bank", "finance"], save_path=out)
        assert os.path.exists(out) and os.path.getsize(out) > 0


def test_similarity_and_analogy():
    w2i = {"man": 0, "woman": 1, "king": 2, "queen": 3, "apple": 4}
    emb = np.array([
        [1.0, 0.0, 0.0],   # man
        [0.0, 1.0, 0.0],   # woman
        [1.0, 0.0, 1.0],   # king = man + royal
        [0.0, 1.0, 1.0],   # queen = woman + royal
        [0.0, 0.0, -1.0],  # apple
    ])
    assert cosine_similarity(emb[0], emb[0]) == 1.0
    nbrs = most_similar("king", emb, w2i, top_n=2)
    assert nbrs[0][0] in {"man", "queen"}
    ans, score = solve_analogy("man", "king", "woman", emb, w2i)
    assert ans == "queen"
    assert score > 0.9
