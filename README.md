# Natural Language Processing

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/) [![NLP](https://img.shields.io/badge/Coursework-IUST%20%2F%20CS224n-informational.svg)]()

Coursework, implementations, written mathematical derivations, and end-to-end final project for **Natural Language Processing** (Spring 2021, Iran University of Science and Technology — Dr. Sauleh Eetemadi, assignments adapted from Stanford CS224n).

## Repository Structure

| Directory | Description | Key Files |
| :--- | :--- | :--- |
| `A1_WordVectors/` | Count-based co-occurrence matrix, Truncated SVD reduction, cosine similarity, and 3CosAdd analogies (formatted per IUST `# Q1.x` submission spec) | `a1.py`, `written_answers.md`, `test_a1.py` |
| `A2_Word2Vec/` | Skip-Gram Word2Vec with Naive Softmax, Negative Sampling, SGD, finite-difference gradient check, and full LaTeX derivations | `word2vec.py`, `written_derivations.md`, `test_a2.py` |
| `A3_DependencyParsing/` | Arc-standard transition system (`PartialParse`, `minibatch_parse`) and neural feed-forward dependency parser with Adam + inverted dropout | `parser_transitions.py`, `parser_model.py`, `written_answers.md`, `test_a3.py` |
| `A4_NeuralMachineTranslation/` | BiLSTM Encoder + LSTM Decoder with Multiplicative Luong Attention, input feeding, padding masks, and Beam Search | `vocab.py`, `nmt_model.py`, `written_answers.md`, `test_a4.py` |
| `A5_Transformers/` | Multi-Head Causal Self-Attention, Dense Synthesizer Attention, Pre-LN Transformer Block, and Mini-GPT autoregressive model | `attention.py`, `written_answers.md`, `test_a5.py` |
| `FinalProject/` | Complete reproducible two-phase NLP project (`run.py` entry point, modular `src/`, Word2Vec, 5-fold tokenization, dependency parsing, LM generation, 8 feature sets, 3 architectures incl. Transformer, attention interpretability, LaTeX report) | `run.py`, `Proposal.md`, `Phase1_Report.md`, `Final_Report.md`, `latex/final_report.tex` |

## Running All Tests

```bash
python -m pytest -v
```

To run the Final Project pipeline directly and regenerate all data, models, logs, and reports:
```bash
cd FinalProject
python run.py
```

## License & Contact

- **License:** See repository `LICENSE` file (if present); otherwise all rights reserved for educational/portfolio viewing.
- **Author:** [Alireza Sepehri](https://github.com/AlirezasDev) · [LinkedIn](https://www.linkedin.com/in/alsep/) · [alsep.ir](https://alsep.ir)
