"""
Phase 1 - Step 3: Corpus Statistics and Visualization.

Computes all Phase 1 required statistics per class:
  a. Unit count (documents)
  b. Sentence count
  c. Word count
  d. Unique word count
  e. Shared vs. non-shared unique words across labels
  f. Top-10 frequent non-shared words per label
  g. Top-10 shared words by RelativeNormalizedFrequency per label
  h. Top-10 words by TF-IDF per label (one document per label)
  i. Word frequency histogram (descending rank) saved to reports/
"""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List


def compute_phase1_stats(data_root: Path, reports_dir: Path) -> Dict:
    reports_dir.mkdir(parents=True, exist_ok=True)
    word_dir = data_root / "word_broken"

    labels = sorted([p.name for p in word_dir.iterdir() if p.is_dir()])
    assert len(labels) >= 2, "Need at least two labels in data/word_broken"

    doc_counts: Dict[str, int] = {}
    sent_counts: Dict[str, int] = {}
    word_counts: Dict[str, int] = {}
    counters: Dict[str, Counter] = {}

    for label in labels:
        c = Counter()
        n_docs = 0
        n_sents = 0
        with (word_dir / label / "tokens.jsonl").open("r", encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                n_docs += 1
                n_sents += len(rec["tokens"])
                for sent_toks in rec["tokens"]:
                    c.update(sent_toks)
        doc_counts[label] = n_docs
        sent_counts[label] = n_sents
        word_counts[label] = sum(c.values())
        counters[label] = c

    l1, l2 = labels[0], labels[1]
    vocab1, vocab2 = set(counters[l1].keys()), set(counters[l2].keys())
    shared = vocab1 & vocab2
    only1 = vocab1 - vocab2
    only2 = vocab2 - vocab1

    top10_nonshared = {
        l1: sorted([(w, counters[l1][w]) for w in only1], key=lambda x: (-x[1], x[0]))[:10],
        l2: sorted([(w, counters[l2][w]) for w in only2], key=lambda x: (-x[1], x[0]))[:10],
    }

    # RelativeNormalizedFrequency(w_i) = (count_1(w)/N_1) / (count_2(w)/N_2)
    rnf_1 = []
    rnf_2 = []
    for w in shared:
        p1 = counters[l1][w] / word_counts[l1]
        p2 = counters[l2][w] / word_counts[l2]
        rnf_1.append((w, p1 / p2))
        rnf_2.append((w, p2 / p1))
    rnf_1.sort(key=lambda x: (-x[1], x[0]))
    rnf_2.sort(key=lambda x: (-x[1], x[0]))

    # Label-level TF-IDF (treating all docs of each label as one document, smoothed IDF)
    num_docs = len(labels)
    tfidf_top10: Dict[str, List] = {}
    for label in labels:
        scores = []
        total_w = word_counts[label]
        for w, cnt in counters[label].items():
            tf = cnt / total_w
            df = sum(1 for other in labels if w in counters[other])
            idf = math.log((1 + num_docs) / (1 + df)) + 1.0
            scores.append((w, tf * idf))
        scores.sort(key=lambda x: (-x[1], x[0]))
        tfidf_top10[label] = scores[:10]

    # Save summary table CSV
    with (reports_dir / "phase1_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["label", "documents", "sentences", "words", "unique_words", "shared_unique", "non_shared_unique"])
        for label in labels:
            non_sh = len(vocab1 - vocab2) if label == l1 else len(vocab2 - vocab1)
            writer.writerow([label, doc_counts[label], sent_counts[label], word_counts[label], len(counters[label]), len(shared), non_sh])

    stats_payload = {
        "labels": labels,
        "documents": doc_counts,
        "sentences": sent_counts,
        "words": word_counts,
        "unique_words": {l: len(counters[l]) for l in labels},
        "shared_unique_count": len(shared),
        "non_shared_unique_count": {l1: len(only1), l2: len(only2)},
        "top10_nonshared": top10_nonshared,
        "top10_rnf": {l1: rnf_1[:10], l2: rnf_2[:10]},
        "top10_tfidf": tfidf_top10,
    }
    with (reports_dir / "phase1_stats.json").open("w", encoding="utf-8") as fh:
        json.dump(stats_payload, fh, indent=2)

    # Plot word frequency histogram (Zipf distribution per label)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label in labels:
        freqs = sorted(counters[label].values(), reverse=True)
        ax.plot(range(1, len(freqs) + 1), freqs, label=label, linewidth=1.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Word Rank (log scale)")
    ax.set_ylabel("Frequency (log scale)")
    ax.set_title("Word Frequency Distribution by Class (Phase 1)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.savefig(reports_dir / "word_freq_histogram.png", bbox_inches="tight", dpi=120)
    plt.close(fig)

    return stats_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Phase 1 corpus statistics.")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    stats = compute_phase1_stats(args.data_root, args.reports_dir)
    print(f"Phase 1 stats written. Words per label: {stats['words']}")


if __name__ == "__main__":
    main()
