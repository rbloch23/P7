# Importér annoteringstypen, så funktionen også kan indlæses ved runtime.
from typing import Mapping


def route_score(route: list[int], scores: Mapping[int, float], sink: int, source: int) -> float:
    return sum(
        scores[node]
        for node in set(route)
        if node not in {sink, source}
    )