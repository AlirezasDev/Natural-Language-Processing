import numpy as np

from vocab import Vocab, VocabEntry
from nmt_model import NMTModel


def _build_dummy_model():
    src_corpus = [["je", "suis", "etudiant"], ["il", "est", "grand"]]
    tgt_corpus = [["<s>", "i", "am", "a", "student", "</s>"], ["<s>", "he", "is", "tall", "</s>"]]
    vocab = Vocab(VocabEntry.from_corpus(src_corpus), VocabEntry.from_corpus(tgt_corpus))
    return NMTModel(embed_size=8, hidden_size=12, vocab=vocab, seed=42), src_corpus, tgt_corpus


def test_vocab_roundtrip():
    v = VocabEntry.from_corpus([["hello", "world"], ["hello", "nlp"]])
    ids = v.words2indices([["hello", "unknown_word", "nlp"]])[0]
    assert ids[1] == v.unk_id
    words = v.indices2words(ids)
    assert words == ["hello", "<unk>", "nlp"]


def test_nmt_forward_and_attention_weights():
    model, src, tgt = _build_dummy_model()
    loss, alphas = model.forward(src, tgt)
    assert np.isfinite(loss) and loss > 0.0
    # Attention weights across source positions must sum to 1 at every step
    assert np.allclose(np.sum(alphas, axis=-1), 1.0, atol=1e-6)
    # Padded position in sentence 0? Sentence 0 has length 3, sentence 1 has length 3 (equal here)
    # Test unequal lengths to verify padding mask
    loss2, alphas2 = model.forward([["je", "suis", "etudiant"], ["il"]], tgt)
    assert np.isfinite(loss2)
    assert np.allclose(alphas2[1, :, 1:], 0.0, atol=1e-6)


def test_beam_search_returns_ranked_hypotheses():
    model, src, _ = _build_dummy_model()
    hyps = model.beam_search(src[0], beam_size=3, max_decoding_time_step=6)
    assert len(hyps) >= 1
    scores = [h.score for h in hyps]
    assert scores == sorted(scores, reverse=True)
