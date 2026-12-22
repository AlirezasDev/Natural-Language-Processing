"""
CS224n / IUST NLP Assignment 3: Arc-Standard Dependency Parsing Transitions.
"""

from typing import List, Tuple


class PartialParse:
    """Represents a partial arc-standard dependency parse state."""

    def __init__(self, sentence: List[str]):
        self.sentence = sentence
        self.stack: List[str] = ["ROOT"]
        self.buffer: List[str] = list(sentence)
        self.dependencies: List[Tuple[str, str]] = []

    def parse_step(self, transition: str) -> None:
        """Apply one transition: 'S' (Shift), 'LA' (Left-Arc), or 'RA' (Right-Arc)."""
        if transition == "S":
            if not self.buffer:
                raise ValueError("Cannot SHIFT from an empty buffer.")
            self.stack.append(self.buffer.pop(0))
        elif transition == "LA":
            if len(self.stack) < 2:
                raise ValueError("Need at least two elements on stack for LEFT-ARC.")
            dependent = self.stack.pop(-2)
            head = self.stack[-1]
            self.dependencies.append((head, dependent))
        elif transition == "RA":
            if len(self.stack) < 2:
                raise ValueError("Need at least two elements on stack for RIGHT-ARC.")
            dependent = self.stack.pop(-1)
            head = self.stack[-1]
            self.dependencies.append((head, dependent))
        else:
            raise ValueError(f"Unknown transition: {transition}")

    def parse(self, transitions: List[str]) -> List[Tuple[str, str]]:
        """Execute a sequence of transitions and return collected (head, dep) arcs."""
        for t in transitions:
            self.parse_step(t)
        return self.dependencies

    def is_finished(self) -> bool:
        return len(self.buffer) == 0 and len(self.stack) == 1


def minibatch_parse(
    sentences: List[List[str]],
    model,
    batch_size: int,
) -> List[List[Tuple[str, str]]]:
    """Parse a list of sentences in minibatches using a transition-predicting model."""
    partial_parses = [PartialParse(s) for s in sentences]
    unfinished_parses = list(partial_parses)

    while unfinished_parses:
        batch = unfinished_parses[:batch_size]
        transitions = model.predict(batch)
        for pp, trans in zip(batch, transitions):
            pp.parse_step(trans)
            if pp.is_finished():
                unfinished_parses.remove(pp)

    return [pp.dependencies for pp in partial_parses]
