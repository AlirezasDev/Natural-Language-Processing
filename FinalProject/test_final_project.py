import subprocess
import sys
from pathlib import Path


def test_final_project_end_to_end_pipeline():
    proj_dir = Path(__file__).resolve().parent
    res = subprocess.run(
        [sys.executable, str(proj_dir / "run.py")],
        cwd=str(proj_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "finished" in res.stdout.lower()

    # Verify required directories and generated artifacts exist
    assert (proj_dir / "run.log").exists()
    for rel in [
        "data/raw/science_tech/articles.jsonl",
        "data/raw/sports_news/articles.jsonl",
        "data/splits/train.jsonl",
        "data/splits/dev.jsonl",
        "data/splits/test.jsonl",
        "models/science_tech.word2vec.npy",
        "models/sports_news.word2vec.npy",
        "models/all.word2vec.npy",
        "models/tokenizer.vocab.json",
        "models/transformer_classifier.npz",
        "reports/phase1_summary.csv",
        "reports/phase1_stats.json",
        "reports/word_freq_histogram.png",
        "reports/word2vec_comparison.csv",
        "reports/tokenization_oov.csv",
        "reports/parsing_eval.csv",
        "reports/generated_sentences.txt",
        "reports/feature_engineering_results.csv",
        "reports/feature_comparison.png",
        "reports/model_comparison.csv",
        "reports/attention_interpretation.csv",
    ]:
        p = proj_dir / rel
        assert p.exists() and p.stat().st_size > 0, f"Missing artifact: {rel}"
