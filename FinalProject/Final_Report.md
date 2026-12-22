# Phase 2 Final Report — Analysis, Feature Engineering, and Classification

## Reproducibility
Execute the full Phase 1 + Phase 2 pipeline from scratch with a single command:
```bash
python run.py
```
All intermediate logs are written to `logs/<step>.log` and top-level status to `run.log`. Every table and plot referenced in this report and in `latex/final_report.tex` is generated automatically inside `reports/`.

## Summary of Experiments

1. **Word2Vec (`models/<label>.word2vec.npy`, `models/all.word2vec.npy`):**
   Separate Skip-Gram models are trained for `science_tech`, `sports_news`, and the combined corpus. Shared vocabulary terms are compared via nearest-neighbor overlap in `reports/word2vec_comparison.csv`.
2. **Tokenization (`reports/tokenization_oov.csv`):**
   5-fold cross-validation evaluates `<unk>` OOV rates across vocabulary sizes `{50, 120, 250, 500}` and persists the best vocabulary to `models/tokenizer.vocab.json`.
3. **Dependency Parsing (`reports/parsing_eval.csv`):**
   Evaluates unlabeled attachment score (UAS) on 10 gold-annotated sentences and extracts structural tree features (height, maximum branching degree, mean arc length).
4. **Language Modeling (`models/<label>.language_model.json`, `reports/generated_sentences.txt`):**
   Trains per-label trigram language models and generates representative sentences from each domain, confirming clear lexical and stylistic divergence between classes.
5. **Feature Engineering (`reports/feature_engineering_results.csv`, `reports/feature_comparison.png`):**
   Compares 8 distinct feature families (`sentence_length`, `word_length`, `parse_only`, `words`, `lexicalized_parse`, `word_bigrams`, `word2vec`, `word2vec_bigram`) on the balanced 80/10/10 split.
6. **Model Architectures (`reports/model_comparison.csv`):**
   Benchmarks three distinct classifiers on combined features:
   - L2-regularized Logistic Regression
   - Multi-Layer Perceptron (MLP)
   - Self-Attention Transformer Classifier (`models/transformer_classifier.npz`)
7. **Interpretability (`reports/attention_interpretation.csv`):**
   Extracts token-level attention weights from the Self-Attention Classifier on held-out test articles to highlight the domain-specific cues driving each prediction.
