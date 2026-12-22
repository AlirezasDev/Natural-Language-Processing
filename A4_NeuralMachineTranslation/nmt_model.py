"""
CS224n / IUST NLP Assignment 4: Neural Machine Translation with
Bidirectional LSTM Encoder, LSTM Decoder, Multiplicative Luong Attention,
and Beam Search Decoding (NumPy implementation).
"""

from collections import namedtuple
from typing import List, Tuple
import numpy as np

from vocab import Vocab, pad_sents

Hypothesis = namedtuple("Hypothesis", ["value", "score"])


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=axis, keepdims=True)


class LSTMCell:
    """Single-step LSTM cell."""

    def __init__(self, input_size: int, hidden_size: int, rng: np.random.RandomState):
        self.input_size = input_size
        self.hidden_size = hidden_size
        scale = 1.0 / np.sqrt(hidden_size)
        self.Wx = rng.uniform(-scale, scale, size=(input_size, 4 * hidden_size))
        self.Wh = rng.uniform(-scale, scale, size=(hidden_size, 4 * hidden_size))
        self.b = np.zeros(4 * hidden_size, dtype=np.float64)

    def step(
        self, x_t: np.ndarray, state: Tuple[np.ndarray, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        h_prev, c_prev = state
        gates = x_t @ self.Wx + h_prev @ self.Wh + self.b
        H = self.hidden_size
        i = _sigmoid(gates[:, 0:H])
        f = _sigmoid(gates[:, H : 2 * H])
        g = np.tanh(gates[:, 2 * H : 3 * H])
        o = _sigmoid(gates[:, 3 * H : 4 * H])
        c_t = f * c_prev + i * g
        h_t = o * np.tanh(c_t)
        return h_t, c_t


class NMTModel:
    """Sequence-to-Sequence NMT with BiLSTM encoder and Luong multiplicative attention."""

    def __init__(self, embed_size: int, hidden_size: int, vocab: Vocab, seed: int = 42):
        rng = np.random.RandomState(seed)
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.vocab = vocab

        self.src_embed = rng.randn(len(vocab.src), embed_size) * 0.1
        self.tgt_embed = rng.randn(len(vocab.tgt), embed_size) * 0.1

        self.enc_fwd = LSTMCell(embed_size, hidden_size, rng)
        self.enc_bwd = LSTMCell(embed_size, hidden_size, rng)
        self.dec_cell = LSTMCell(embed_size + hidden_size, hidden_size, rng)

        scale = 1.0 / np.sqrt(hidden_size)
        self.h_projection = rng.uniform(-scale, scale, size=(2 * hidden_size, hidden_size))
        self.c_projection = rng.uniform(-scale, scale, size=(2 * hidden_size, hidden_size))
        self.att_projection = rng.uniform(-scale, scale, size=(2 * hidden_size, hidden_size))
        self.combined_output_projection = rng.uniform(
            -scale, scale, size=(3 * hidden_size, hidden_size)
        )
        self.target_vocab_projection = rng.uniform(
            -scale, scale, size=(hidden_size, len(vocab.tgt))
        )

    def encode(
        self, src_padded: np.ndarray, source_lengths: List[int]
    ) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Encode source batch.
        src_padded: (B, S) integer token ids.
        Returns enc_hiddens (B, S, 2H) and initial decoder state (h_0, c_0) each (B, H).
        """
        B, S = src_padded.shape
        H = self.hidden_size
        X = self.src_embed[src_padded]  # (B, S, E)

        # Forward pass
        h_f = np.zeros((B, H))
        c_f = np.zeros((B, H))
        fwd_h = np.zeros((B, S, H))
        last_hf = np.zeros((B, H))
        last_cf = np.zeros((B, H))
        for t in range(S):
            h_f, c_f = self.enc_fwd.step(X[:, t, :], (h_f, c_f))
            fwd_h[:, t, :] = h_f
            for b in range(B):
                if t == source_lengths[b] - 1:
                    last_hf[b] = h_f[b]
                    last_cf[b] = c_f[b]

        # Backward pass
        h_b = np.zeros((B, H))
        c_b = np.zeros((B, H))
        bwd_h = np.zeros((B, S, H))
        for t in range(S - 1, -1, -1):
            active = np.array([1.0 if t < l else 0.0 for l in source_lengths])[:, None]
            h_new, c_new = self.enc_bwd.step(X[:, t, :], (h_b, c_b))
            h_b = active * h_new + (1.0 - active) * h_b
            c_b = active * c_new + (1.0 - active) * c_b
            bwd_h[:, t, :] = h_b

        enc_hiddens = np.concatenate([fwd_h, bwd_h], axis=-1)  # (B, S, 2H)
        init_h = np.concatenate([last_hf, h_b], axis=-1) @ self.h_projection
        init_c = np.concatenate([last_cf, c_b], axis=-1) @ self.c_projection
        return enc_hiddens, (init_h, init_c)

    def step(
        self,
        Ybar_t: np.ndarray,
        dec_state: Tuple[np.ndarray, np.ndarray],
        enc_hiddens: np.ndarray,
        enc_hiddens_proj: np.ndarray,
        enc_masks: np.ndarray,
    ) -> Tuple[Tuple[np.ndarray, np.ndarray], np.ndarray, np.ndarray]:
        """Single decoder step with multiplicative Luong attention."""
        dec_hidden, dec_cell = self.dec_cell.step(Ybar_t, dec_state)
        # e_t: (B, S) = enc_hiddens_proj (B, S, H) dot dec_hidden (B, H, 1)
        e_t = np.einsum("bsh,bh->bs", enc_hiddens_proj, dec_hidden)
        if enc_masks is not None:
            e_t = np.where(enc_masks, -1e9, e_t)
        alpha_t = _softmax(e_t, axis=-1)  # (B, S)
        a_t = np.einsum("bs,bsh->bh", alpha_t, enc_hiddens)  # (B, 2H)
        u_t = np.concatenate([a_t, dec_hidden], axis=-1)      # (B, 3H)
        o_t = np.tanh(u_t @ self.combined_output_projection)  # (B, H)
        return (dec_hidden, dec_cell), o_t, alpha_t

    def forward(
        self, source: List[List[str]], target: List[List[str]]
    ) -> Tuple[float, np.ndarray]:
        """Compute mean negative log-likelihood over a batch of (source, target) pairs."""
        src_ids = self.vocab.src.words2indices(source)
        tgt_ids = self.vocab.tgt.words2indices(target)
        src_lens = [len(s) for s in src_ids]
        src_padded = np.array(pad_sents(src_ids, self.vocab.src["<pad>"]))
        tgt_padded = np.array(pad_sents(tgt_ids, self.vocab.tgt["<pad>"]))

        enc_hiddens, dec_state = self.encode(src_padded, src_lens)
        enc_hiddens_proj = enc_hiddens @ self.att_projection  # (B, S, H)
        enc_masks = src_padded == self.vocab.src["<pad>"]

        B, T = tgt_padded.shape
        o_prev = np.zeros((B, self.hidden_size))
        total_loss = 0.0
        total_tokens = 0
        all_alphas = []

        for t in range(T - 1):
            y_t = self.tgt_embed[tgt_padded[:, t]]
            Ybar_t = np.concatenate([y_t, o_prev], axis=-1)
            dec_state, o_t, alpha_t = self.step(
                Ybar_t, dec_state, enc_hiddens, enc_hiddens_proj, enc_masks
            )
            all_alphas.append(alpha_t)
            logits = o_t @ self.target_vocab_projection
            probs = _softmax(logits, axis=-1)
            gold = tgt_padded[:, t + 1]
            mask = gold != self.vocab.tgt["<pad>"]
            for b in range(B):
                if mask[b]:
                    total_loss += -np.log(max(probs[b, gold[b]], 1e-15))
                    total_tokens += 1
            o_prev = o_t

        return float(total_loss / max(total_tokens, 1)), np.stack(all_alphas, axis=1)

    def beam_search(
        self,
        src_sent: List[str],
        beam_size: int = 5,
        max_decoding_time_step: int = 20,
    ) -> List[Hypothesis]:
        """Run beam search decoding for a single source sentence."""
        src_ids = np.array([self.vocab.src.words2indices([src_sent])[0]])
        enc_hiddens, dec_state = self.encode(src_ids, [len(src_sent)])
        enc_hiddens_proj = enc_hiddens @ self.att_projection

        start_id = self.vocab.tgt["<s>"]
        end_id = self.vocab.tgt["</s>"]
        o_zero = np.zeros((1, self.hidden_size))

        # Active beams: (token_id_list, log_prob, dec_state, o_prev)
        beams = [([start_id], 0.0, dec_state, o_zero)]
        completed: List[Hypothesis] = []

        for _ in range(max_decoding_time_step):
            if len(completed) >= beam_size:
                break
            candidates = []
            for seq, score, state, o_prev in beams:
                y_t = self.tgt_embed[seq[-1]][None, :]
                Ybar_t = np.concatenate([y_t, o_prev], axis=-1)
                new_state, o_t, _ = self.step(
                    Ybar_t, state, enc_hiddens, enc_hiddens_proj, None
                )
                logits = (o_t @ self.target_vocab_projection)[0]
                log_probs = np.log(np.maximum(_softmax(logits), 1e-15))
                top_ids = np.argsort(-log_probs)[:beam_size]
                for wid in top_ids:
                    wid_int = int(wid)
                    new_score = score + float(log_probs[wid_int])
                    if wid_int == end_id:
                        words = self.vocab.tgt.indices2words(seq[1:])
                        completed.append(Hypothesis(value=words, score=new_score))
                    else:
                        candidates.append((seq + [wid_int], new_score, new_state, o_t))
            candidates.sort(key=lambda c: -c[1])
            beams = candidates[: beam_size - len(completed)]
            if not beams:
                break

        if not completed:
            for seq, score, _, _ in beams:
                completed.append(Hypothesis(value=self.vocab.tgt.indices2words(seq[1:]), score=score))

        completed.sort(key=lambda h: -h.score)
        return completed
