"""
Single reproducible entry point for the NLP Final Project (Phase 1 & Phase 2).

Running `python run.py` regenerates `data/`, `models/`, `reports/`, `logs/`,
and `run.log` end-to-end.
"""

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from collect_data import generate_corpus
from preprocess import run_preprocessing
from stats import compute_phase1_stats
from phase2_experiments import (
    run_word2vec_section,
    run_tokenization_section,
    run_parsing_section,
    run_language_model_section,
    run_feature_and_model_sections,
)


def _setup_logger(name: str, log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(fh)
    return logger


def main() -> None:
    data_root = ROOT / "data"
    models_dir = ROOT / "models"
    reports_dir = ROOT / "reports"
    logs_dir = ROOT / "logs"

    main_log = _setup_logger("run", ROOT / "run.log")
    main_log.info("Starting NLP Final Project end-to-end pipeline.")

    steps = [
        ("collect_data", lambda: generate_corpus(data_root / "raw", docs_per_class=200, sentences_per_doc=6, seed=42)),
        ("preprocess", lambda: run_preprocessing(data_root, seed=42)),
        ("phase1_stats", lambda: compute_phase1_stats(data_root, reports_dir)),
        ("word2vec", lambda: run_word2vec_section(data_root, models_dir, reports_dir)),
        ("tokenization", lambda: run_tokenization_section(data_root, models_dir, reports_dir)),
        ("parsing", lambda: run_parsing_section(reports_dir)),
        ("language_model", lambda: run_language_model_section(data_root, models_dir, reports_dir)),
        ("feature_and_models", lambda: run_feature_and_model_sections(data_root, models_dir, reports_dir)),
    ]

    for step_name, fn in steps:
        step_log = _setup_logger(step_name, logs_dir / f"{step_name}.log")
        main_log.info("Running step: %s", step_name)
        step_log.info("Step %s started.", step_name)
        result = fn()
        step_log.info("Step %s finished successfully: %s", step_name, result)
        main_log.info("Completed step %s -> %s", step_name, result)

    main_log.info("All pipeline stages completed successfully.")
    print("NLP Final Project pipeline finished. Reports generated in:", reports_dir)


if __name__ == "__main__":
    main()
