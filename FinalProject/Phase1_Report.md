# Phase 1 Report — Data Collection, Preprocessing, and Corpus Statistics

## 1. Data Source and Reproducibility
Raw articles are generated and stored deterministically by running:
```bash
python src/collect_data.py --out data/raw --docs-per-class 200 --seed 42
```
Each class resides in its own labeled subdirectory:
- `data/raw/science_tech/articles.jsonl`
- `data/raw/sports_news/articles.jsonl`

## 2. Modular Preprocessing Pipeline
Running `python src/preprocess.py --data-root data` produces stage-by-stage artifacts:
- `data/cleaned/<label>/cleaned.jsonl`: URL removal, non-alphanumeric filtering, whitespace normalization.
- `data/sentence_broken/<label>/sentences.jsonl`: Punctuation-based sentence segmentation.
- `data/word_broken/<label>/tokens.jsonl`: Lowercased word tokenization preserving contractions.
- `data/splits/{train,dev,test}.jsonl`: Balanced 80/10/10 stratified split.

## 3. Automated Corpus Statistics
Running `python src/stats.py --data-root data --reports-dir reports` generates:
- `reports/phase1_summary.csv`: Document count, sentence count, word count, unique word count, shared unique vocabulary, and non-shared unique vocabulary per label.
- `reports/phase1_stats.json`: Top-10 non-shared words per label, Top-10 shared words ranked by `RelativeNormalizedFrequency`, and Top-10 label-level `TF-IDF` terms.
- `reports/word_freq_histogram.png`: Log-log Zipf frequency distribution comparing both classes.
