# Gem annoteringer som tekst, så instansformatets unionstyper også kan indlæses på Python 3.9.
from __future__ import annotations

from dataclasses import dataclass # Tillader brug af dataclasses
from pathlib import Path # Tillader brug af Path til filhåndtering

@dataclass(frozen=True)
class Instance:
    vertices: dict[int, tuple[float, float]] # Dictionary der mapper node ID'er til deres koordinater
    scores: dict[int, float]
    sink: int
    source: int
    budget: float


def load_instance(filename: str | Path) -> Instance:
    """Load an instance and normalize its node IDs to 1..n.

    The first node is always the source (node 1), and the last node is always
    the sink (node n). The first line contains ``budget``.
    """
    path = Path(filename) # Konverterer filnavnet til et Path-objekt
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()] # Læser filen, fjerner tomme linjer og whitespace
    budget = float(lines[0].split()[0]) # Henter budgettet fra den første linje og konverterer det til float
    vertices: dict[int, tuple[float, float]] = {} # Opretter en tom dictionary til vertices
    scores: dict[int, float] = {} # Opretter en tom dictionary til scores

    for node, line in enumerate(lines[1:], start=1):
        x, y, score = map(float, line.split()) # Splitter linjen i x, y og score og konverterer dem til float
        vertices[node] = (x, y) # Tilføjer vertex til vertices dictionary
        scores[node] = score # Tilføjer score til scores dictionary

    return Instance(
        vertices=vertices,
        scores=scores,
        sink=len(vertices),
        source=1,
        budget=budget,
    )