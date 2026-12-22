import numpy as np

from attention import CausalSelfAttention, SynthesizerAttention, MiniGPT


def test_causal_self_attention_is_strictly_causal():
    attn = CausalSelfAttention(n_embd=16, n_head=4, block_size=10, seed=1)
    rng = np.random.RandomState(0)
    x1 = rng.randn(2, 6, 16)
    x2 = x1.copy()
    x2[:, 4:, :] = rng.randn(2, 2, 16)  # perturb future tokens t=4,5

    y1, w1 = attn(x1)
    y2, _ = attn(x2)
    # Outputs at positions 0..3 must be completely unaffected by positions 4..5
    assert np.allclose(y1[:, :4, :], y2[:, :4, :], atol=1e-7)
    # Attention weights must be lower-triangular and sum to 1
    assert np.allclose(np.sum(w1, axis=-1), 1.0, atol=1e-6)
    assert np.allclose(np.triu(w1[0, 0], k=1), 0.0, atol=1e-6)


def test_synthesizer_attention_causal_and_shapes():
    synth = SynthesizerAttention(n_embd=16, n_head=4, block_size=10, seed=2)
    x = np.random.RandomState(3).randn(2, 6, 16)
    out, w = synth(x)
    assert out.shape == (2, 6, 16)
    assert w.shape == (2, 4, 6, 6)
    assert np.allclose(np.sum(w, axis=-1), 1.0, atol=1e-6)
    assert np.allclose(np.triu(w[0, 0], k=1), 0.0, atol=1e-6)


def test_minigpt_forward_and_generate():
    for use_synth in (False, True):
        model = MiniGPT(
            vocab_size=30,
            block_size=12,
            n_layer=2,
            n_head=4,
            n_embd=16,
            use_synthesizer=use_synth,
            seed=7,
        )
        idx = np.array([[1, 4, 7, 2, 9], [3, 5, 6, 8, 1]])
        targets = np.array([[4, 7, 2, 9, 0], [5, 6, 8, 1, 2]])
        logits, loss, attns = model.forward(idx, targets)
        assert logits.shape == (2, 5, 30)
        assert np.isfinite(loss) and loss > 0.0
        assert len(attns) == 2

        gen = model.generate(idx[:, :3], max_new_tokens=4)
        assert gen.shape == (2, 7)
