"""
Phase 1 - Step 2: Modular Data Preprocessing.

Produces stage-by-stage outputs under:
  - data/cleaned/<label>/cleaned.jsonl
  - data/sentence_broken/<label>/sentences.jsonl
  - data/word_broken/<label>/tokens.jsonl
  - data/splits/{train,dev,test}.jsonl  (balanced 80/10/10 split)
"""

import argparse
import json
import random
import re
from pathlib import Path
from typing import Dict, List


def clean_text(text: str) -> str:
    """Normalize whitespace, strip URLs/control chars, and preserve sentence punctuation."""
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[^A-Za-z0-9\s\.\,\!\?\-\']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_sentences(text: str) -> List[str]:
    """Rule-based sentence boundary splitter."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def tokenize_words(sentence: str) -> List[str]:
    """Lowercase alphabetic/numeric word tokenizer."""
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", sentence.lower())


def run_preprocessing(data_root: Path, seed: int = 42) -> Dict[str, dict]:
    raw_dir = data_root / "raw"
    cleaned_dir = data_root / "cleaned"
    sent_dir = data_root / "sentence_broken"
    word_dir = data_root / "word_broken"
    splits_dir = data_root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    all_records_by_label: Dict[str, List[dict]] = {}

    for label_path in sorted(raw_dir.iterdir()):
        if not label_path.is_dir():
            continue
        label = label_path.name
        in_file = label_path / "articles.jsonl"
        if not in_file.exists():
            continue

        (cleaned_dir / label).mkdir(parents=True, exist_ok=True)
        (sent_dir / label).mkdir(parents=True, exist_ok=True)
        (word_dir / label).mkdir(parents=True, exist_ok=True)

        raw_chars = 0
        clean_chars = 0
        records = []

        with in_file.open("r", encoding="utf-8") as fin, \
             (cleaned_dir / label / "cleaned.jsonl").open("w", encoding="utf-8") as f_clean, \
             (sent_dir / label / "sentences.jsonl").open("w", encoding="utf-8") as f_sent, \
             (word_dir / label / "tokens.jsonl").open("w", encoding="utf-8") as f_tok:
            for line in fin:
                rec = json.loads(line)
                raw_chars += len(rec["text"])
                cleaned = clean_text(rec["text"])
                clean_chars += len(cleaned)
                sents = split_sentences(cleaned)
                tokenized_sents = [tokenize_words(s) for s in sents]

                f_clean.write(json.dumps({"id": rec["id"], "label": label, "text": cleaned}) + "\n")
                f_sent.write(json.dumps({"id": rec["id"], "label": label, "sentences": sents}) + "\n")
                tok_rec = {
                    "id": rec["id"],
                    "label": label,
                    "sentences": sents,
                    "tokens": tokenized_sents,
                }
                f_tok.write(json.dumps(tok_rec) + "\n")
                records.append(tok_rec)

        summary[label] = {
            "docs": len(records),
            "raw_chars": raw_chars,
            "clean_chars": clean_chars,
        }
        all_records_by_label[label] = records

    # Balanced 80 / 10 / 10 train / dev / test split per label
    rng = random.Random(seed)
    train_set, dev_set, test_set = [], [], []
    for label, recs in all_records_by_label.items():
        shuffled = list(recs)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(0.8 * n)
        n_dev = int(0.1 * n)
        train_set.extend(shuffled[:n_train])
        dev_set.extend(shuffled[n_train : n_train + n_dev])
        test_set.extend(shuffled[n_train + n_dev :])

    rng.shuffle(train_set)
    rng.shuffle(dev_set)
    rng.shuffle(test_set)

    for name, subset in [("train", train_set), ("dev", dev_set), ("test", test_set)]:
        with (splits_dir / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for item in subset:
                fh.write(json.dumps(item) + "\n")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess raw corpus into cleaned/sentence/word stages.")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = run_preprocessing(args.data_root, seed=args.seed)
    print(f"Preprocessing summary: {summary}")


if __name__ == "__main__":
    main()
