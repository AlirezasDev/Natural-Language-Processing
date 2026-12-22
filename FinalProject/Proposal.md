# Project Proposal (RFP Response)

1. **Topic:** Comparative Discourse Analysis and Binary Classification of Science/Technology vs. Sports News Articles.
2. **Language:** English.
3. **Register:** Formal journalistic prose (news reports, research summaries, and match recaps).
4. **Classes (2 Categories):**
   - `science_tech`: Research breakthroughs, spacecraft missions, hardware engineering, and computational modeling.
   - `sports_news`: Match recaps, tournament standings, player milestones, and coaching commentary.
5. **Motivation:** Both domains frequently share quantitative reporting conventions (percentages, scores, records, rankings, analytics) while using distinct domain lexicons and syntactic patterns, making them an informative testbed for comparing lexical, structural, and embedding-based NLP features.
6. **Hypothesis:** Purely structural features (sentence length, dependency tree height) will carry modest discriminative power compared to lexical and Word2Vec features, while shared analytical terms (*analysts*, *report*, *performance*, *teams*) will exhibit shifted semantic neighborhoods across the two class-specific Word2Vec spaces.
7. **Data Collection Method:** Modular Python collector (`src/collect_data.py`) storing raw JSONL records per class under `data/raw/<label>/articles.jsonl`, followed by deterministic cleaning, sentence splitting, tokenization, and balanced 80/10/10 train/dev/test splitting (`src/preprocess.py`).
8. **Libraries / APIs:** Standard Python (`json`, `re`, `logging`, `argparse`), `numpy`, `scikit-learn`, and `matplotlib`. No restricted external API keys are required, ensuring full offline reproducibility.
9. **Limitations & Expected Volume:** The pipeline is parameterized (`--docs-per-class`) so researchers can scale from rapid verification runs to full 50,000+ words per class seamlessly while preserving identical file formats and evaluation metrics.
