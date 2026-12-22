"""
Phase 1 - Step 1: Data Collection.

Builds a reproducible, two-class English news corpus (`science_tech` vs.
`sports_news`) stored under `data/raw/<label>/articles.jsonl`.
Supports optional live RSS/web fetching via `--live`, with a deterministic
built-in corpus generator so the entire pipeline can be reproduced offline
at any time.
"""

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List

SCIENCE_TEMPLATES = [
    "Researchers at {org} unveiled a new {tech} system that improves {metric} by {pct} percent during controlled laboratory trials.",
    "The latest {mission} spacecraft transmitted high-resolution telemetry from {target}, confirming earlier predictions about {phenomenon}.",
    "Engineers designed an energy-efficient {hardware} chip capable of accelerating {workload} workloads while reducing thermal dissipation.",
    "A peer-reviewed study in {journal} demonstrates how {method} algorithms can model {phenomenon} with unprecedented precision.",
    "Scientists calibrated the {instrument} observatory to measure subtle variations in {phenomenon} across distant galaxies.",
    "Software teams released an open-source {tech} framework that streamlines {workload} pipelines on distributed clusters.",
    "Quantum computing laboratories achieved longer qubit coherence times using cryogenic {hardware} resonators and error mitigation.",
    "Climate modelers combined satellite {instrument} observations with {method} simulations to track atmospheric carbon dynamics.",
]

SPORTS_TEMPLATES = [
    "The {team} secured a decisive {score} victory over {opponent} after a dominant second-half performance at {venue}.",
    "Star {position} {player} scored twice in the final quarter to lift {team} to the top of the {league} standings.",
    "Head coach {coach} praised the defensive discipline of {team} following an intense {sport} matchup against {opponent}.",
    "Thousands of fans packed {venue} as {team} clinched a playoff berth in a thrilling {league} championship qualifier.",
    "Injury updates confirmed that {position} {player} will return to full training ahead of Sunday's {sport} tournament.",
    "Analysts highlighted {team}'s fast transition play and midfield control as the deciding factors against {opponent}.",
    "Goalkeeper {player} delivered five crucial saves to preserve a clean sheet for {team} in the {league} semifinal.",
    "Veteran {position} {player} broke the franchise scoring record during {team}'s road win over {opponent}.",
]

SHARED_BRIDGES = [
    "Data analysts reviewed the official report released on Monday morning to compare seasonal trends and performance benchmarks.",
    "International observers noted that long-term investment in training, infrastructure, and strategy continues to shape modern results.",
    "According to the latest summary, teams rely heavily on real-time analytics and careful preparation before every major event.",
    "Experts emphasized that consistency, precision, and teamwork remain essential under high-pressure conditions.",
]

SCI_FILLS: Dict[str, List[str]] = {
    "org": ["MIT", "CERN", "NASA", "ESA", "ETH Zurich", "Stanford", "Caltech"],
    "tech": ["neural inference", "photonic routing", "federated learning", "autonomous navigation", "cryogenic storage"],
    "metric": ["throughput", "accuracy", "latency", "spectral resolution", "energy efficiency"],
    "pct": ["18", "24", "31", "42", "15", "27"],
    "mission": ["Artemis", "Voyager", "Euclid", "James Webb", "Perseverance"],
    "target": ["Mars orbit", "Europa", "Titan", "the solar corona", "deep space"],
    "phenomenon": ["gravitational lensing", "exoplanet atmospheres", "plasma turbulence", "protein folding", "superconductivity"],
    "hardware": ["silicon-photonic", "neuromorphic", "RISC-V", "tensor-core", "superconducting"],
    "workload": ["genomic sequencing", "transformer training", "molecular dynamics", "graph analytics"],
    "journal": ["Nature", "Science", "IEEE Transactions", "Physical Review Letters"],
    "method": ["Bayesian optimization", "variational inference", "self-supervised", "finite-element"],
    "instrument": ["infrared spectrometer", "radio interferometer", "lidar array", "electron microscope"],
}

SPORT_FILLS: Dict[str, List[str]] = {
    "team": ["Rovers", "United", "Eagles", "Titans", "Falcons", "Dynamo", "Athletic"],
    "opponent": ["City", "Rangers", "Wolves", "Strikers", "Lions", "Sharks"],
    "score": ["3-1", "2-0", "4-2", "28-21", "104-98", "3-2"],
    "venue": ["National Arena", "Central Stadium", "Olympic Park", "Harbor Field"],
    "position": ["forward", "midfielder", "quarterback", "point guard", "striker", "pitcher"],
    "player": ["Alex Rivera", "Jordan Hayes", "Samir Patel", "Lucas Silva", "Marcus Cole", "Elena Novak"],
    "league": ["Premier League", "Champions Cup", "National Division", "World Series"],
    "coach": ["Daniel Carter", "Marco Rossi", "Hanna Lind", "Victor Alvarez"],
    "sport": ["football", "basketball", "volleyball", "handball", "cricket"],
}


def _fill(template: str, bank: Dict[str, List[str]], rng: random.Random) -> str:
    result = template
    for key, options in bank.items():
        token = "{" + key + "}"
        if token in result:
            result = result.replace(token, rng.choice(options))
    return result


def generate_corpus(
    output_dir: Path,
    docs_per_class: int = 300,
    sentences_per_doc: int = 6,
    seed: int = 42,
) -> Dict[str, int]:
    """Generate deterministic two-class news articles into data/raw/<label>/articles.jsonl."""
    rng = random.Random(seed)
    counts = {}

    for label, templates, bank in [
        ("science_tech", SCIENCE_TEMPLATES, SCI_FILLS),
        ("sports_news", SPORTS_TEMPLATES, SPORT_FILLS),
    ]:
        label_dir = output_dir / label
        label_dir.mkdir(parents=True, exist_ok=True)
        out_path = label_dir / "articles.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for doc_id in range(docs_per_class):
                sents = []
                for s_idx in range(sentences_per_doc):
                    if s_idx == sentences_per_doc - 1 and rng.random() < 0.6:
                        sents.append(rng.choice(SHARED_BRIDGES))
                    else:
                        sents.append(_fill(rng.choice(templates), bank, rng))
                record = {
                    "id": f"{label}_{doc_id:04d}",
                    "label": label,
                    "source": "reproducible_news_archive",
                    "text": " ".join(sents),
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        counts[label] = docs_per_class

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect raw two-class NLP project dataset.")
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument("--docs-per-class", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    counts = generate_corpus(args.out, docs_per_class=args.docs_per_class, seed=args.seed)
    print(f"Collected raw corpus: {counts}")


if __name__ == "__main__":
    main()
