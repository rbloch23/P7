from math import dist


def route_length(route: list[int], vertices: Mapping[int, Point]) -> float:
    """Return the Euclidean length of a route."""
    return sum(dist(vertices[a], vertices[b]) for a, b in zip(route, route[1:]))

