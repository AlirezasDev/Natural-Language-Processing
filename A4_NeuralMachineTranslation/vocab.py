"""
Vocabulary utilities for CS224n / IUST NLP Assignment 4 (Neural Machine Translation).
"""

from collections import Counter
from typing import Dict, List


class VocabEntry:
    def __init__(self, word2id: Dict[str, int] = None):
        if word2id is not None:
            self.word2id = dict(word2id)
        else:
            self.word2id = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
        self.unk_id = self.word2id["<unk>"]
        self.id2word = {v: k for k, v in self.word2id.items()}

    def __getitem__(self, word: str) -> int:
        return self.word2id.get(word, self.unk_id)

    def __len__(self) -> int:
        return len(self.word2id)

    def add(self, word: str) -> int:
        if word not in self.word2id:
            wid = len(self.word2id)
            self.word2id[word] = wid
            self.id2word[wid] = word
            return wid
        return self.word2id[word]

    def words2indices(self, sents: List[List[str]]) -> List[List[int]]:
        return [[self[w] for w in s] for s in sents]

    def indices2words(self, word_ids: List[int]) -> List[str]:
        return [self.id2word[i] for i in word_ids]

    @staticmethod
    def from_corpus(corpus: List[List[str]], size: int = 50000, freq_cutoff: int = 1) -> "VocabEntry":
        vocab = VocabEntry()
        counts = Counter(w for s in corpus for w in s)
        valid = [(w, c) for w, c in counts.items() if c >= freq_cutoff]
        valid.sort(key=lambda x: (-x[1], x[0]))
        for w, _ in valid[:size]:
            vocab.add(w)
        return vocab


def pad_sents(sents: List[List[int]], pad_token: int = 0) -> List[List[int]]:
    max_len = max((len(s) for s in sents), default=0)
    return [s + [pad_token] * (max_len - len(s)) for s in sents]


class Vocab:
    def __init__(self, src_vocab: VocabEntry, tgt_vocab: VocabEntry):
        self.src = src_vocab
        self.tgt = tgt_vocab
