from __future__ import annotations

import math
import random
from math import dist
from time import perf_counter

from main.setup.load_instance import Instance
from main.setup.route_length import route_length
from main.setup.route_score import route_score
from main.setup.solver_time_limit import SolverTimeLimitExceeded


def _check_time_limit(deadline: float | None, start_time: float) -> None:
    if deadline is not None and perf_counter() >= deadline:
        raise SolverTimeLimitExceeded(perf_counter() - start_time)


def _best_insertion(route, node, vertices):
    best_delta = float("inf") # Initialiserer den bedste ændring i ruten til uendelig
    best_pos = 1 # Initialiserer den bedste position for indsættelse til 1 (mellem source og sink)

    for pos in range(1, len(route)): # Itererer gennem alle mulige positioner i ruten (mellem source og sink)
        u = route[pos - 1] # Henter den forrige node i ruten
        v = route[pos] # Henter den næste node i ruten

        delta = (dist(vertices[u], vertices[node]) + dist(vertices[node], vertices[v]) - dist(vertices[u], vertices[v])) # Beregner ændringen i ruten ved at indsætte den ubesøgte node mellem u og v

        if delta < best_delta: # Hvis den beregnede ændring er mindre end den bedste ændring, opdateres best_delta og best_pos
            best_delta = delta
            best_pos = pos

    return best_delta, best_pos # Returnerer den bedste ændring i ruten og den bedste position for indsættelse


def _construct(
    instance,
    alpha,
    rng,
    deadline: float | None = None,
    start_time: float | None = None,
):
    route = [instance.source, instance.sink] # Initialiserer ruten med kun source og sink

    unvisited = (set(instance.vertices) - {instance.source, instance.sink}) # Initialiserer mængden af ubesøgte vertecies som alle noder undtagen source og sink

    while unvisited: # Kører indtil der ikke er flere ubesøgte vertecies
        if start_time is not None:
            _check_time_limit(deadline, start_time)
        candidates = [] # Initialiserer en tom liste til at holde kandidater for indsættelse

        current_length = route_length(route, instance.vertices) # Beregner den nuværende længde af ruten ved hjælp af route_length-funktionen

        for node in unvisited: # Itererer gennem alle ubesøgte vertecies
            if start_time is not None:
                _check_time_limit(deadline, start_time)
            delta, pos = _best_insertion(route, node, instance.vertices) # Beregner ændringen i ruten ved at indsætte den ubesøgte node på den bedste position

            if current_length + delta <= instance.budget: # Hvis den nye længde af ruten efter indsættelse af den ubesøgte node ikke overskrider budgettet, tilføjes node, gain og pos til kandidater
                gain = instance.scores[node] / delta
                candidates.append((node, gain, pos))

        if not candidates:
            break

        g_max = max(g for _, g, _ in candidates) # Finder den maksimale gain blandt kandidaterne
        g_min = min(g for _, g, _ in candidates) # Finder den minimale gain blandt kandidaterne

        threshold = g_max - alpha * (g_max - g_min) # Beregner tærskelværdien for gain baseret på alpha-parameteren

        rcl = [ # Opretter en liste over kandidater, der har gain større end eller lig med tærskelværdien
            (node, pos)
            for node, g, pos in candidates
            if g >= threshold
        ]

        node, pos = rng.choice(rcl) # Vælger tilfældigt en kandidat fra rcl (restricted candidate list) ved hjælp af random number generatoren

        route.insert(pos, node) # Indsætter den valgte ubesøgte node på den bedste position i ruten
        unvisited.remove(node) # Fjerner den valgte ubesøgte node fra mængden af ubesøgte vertecies

    return route


def _local_search(
    route,
    instance,
    deadline: float | None = None,
    start_time: float | None = None,
):
    improved = True

    while improved:
        if start_time is not None:
            _check_time_limit(deadline, start_time)
        improved = False

        current_score = route_score(route, instance.scores, instance.sink, instance.source) # Beregn den nuværende score for ruten ved hjælp af route_score-funktionen
        # 1. INSERTION

        unvisited = (set(instance.vertices) - set(route) - {instance.source, instance.sink}) # Initialiserer mængden af ubesøgte vertecies som alle noder undtagen dem, der allerede er i ruten, source og sink

        for node in unvisited: # Itererer gennem alle ubesøgte vertecies
            if start_time is not None:
                _check_time_limit(deadline, start_time)

            delta, pos = _best_insertion(route, node, instance.vertices) # Beregner ændringen i ruten ved at indsætte den ubesøgte node på den bedste position

            candidate = route[:] # Opretter en kopi af den nuværende rute for at teste indsættelsen af den ubesøgte node
            candidate.insert(pos, node) # Indsætter den ubesøgte node på den bedste position i kandidat-ruten

            if ( # Tjekker om den nye rute er gyldig (dvs. ikke overskrider budgettet) og om den nye score er bedre end den nuværende score
                route_length(candidate, instance.vertices) 
                <= instance.budget
                and route_score(candidate, instance.scores, instance.sink, instance.source) > current_score
            ):
                route = candidate
                improved = True
                break

        if improved:
            continue

        # 2. NODE EXCHANGE (1-1 SWAP)
        visited = (set(route) - {instance.source, instance.sink}) # Initialiserer mængden af besøgte vertecies som alle noder i ruten undtagen source og sink

        unvisited = (set(instance.vertices) - visited - {instance.source, instance.sink}) # Initialiserer mængden af ubesøgte vertecies som alle noder undtagen dem, der allerede er i ruten, source og sink

        for old_node in visited: # Itererer gennem alle besøgte vertecies
            for new_node in unvisited: # Itererer gennem alle ubesøgte vertecies
                if start_time is not None:
                    _check_time_limit(deadline, start_time)

                candidate = route[:]

                idx = candidate.index(old_node)
                candidate[idx] = new_node

                if ( # Tjekker om den nye rute er gyldig (dvs. ikke overskrider budgettet) og om den nye score er bedre end den nuværende score
                    route_length(candidate, instance.vertices)
                    <= instance.budget
                    and route_score(
                        candidate,
                        instance.scores,
                        instance.sink,
                        instance.source,
                    ) > current_score
                ):
                    route = candidate
                    improved = True
                    break

            if improved:
                break

        if improved:
            continue

        # ==================================================
        # 3. REMOVE-INSERT
        # ==================================================

        removal_pos = None # Initialiserer positionen for fjernelse af en node til None
        worst_ratio = float("inf") # Initialiserer den værste score/afstand ratio til uendelig

        for pos in range(1, len(route) - 1): # Itererer gennem alle positioner i ruten undtagen source og sink

            if start_time is not None:
                _check_time_limit(deadline, start_time)
            node = route[pos] # Henter den nuværende node i ruten

            u = route[pos - 1]
            v = route[pos + 1]

            saved_distance = ( # Beregner den afstand, der spares ved at fjerne den nuværende node fra ruten
                dist(instance.vertices[u], instance.vertices[node])
                + dist(instance.vertices[node], instance.vertices[v])
                - dist(instance.vertices[u], instance.vertices[v])
            )

            if saved_distance <= 1e-12: # Hvis den beregnede afstand, der spares ved at fjerne den nuværende node, er mindre end eller lig med en lille tærskelværdi (1e-12), springes denne iteration over for at undgå division med nul eller meget små værdier
                continue

            ratio = ( # Beregner forholdet mellem den score, der mistes ved at fjerne den nuværende node, og den afstand, der spares ved at fjerne den nuværende node
                instance.scores[node]
                / saved_distance
            )

            if ratio < worst_ratio: # Hvis det beregnede forhold er mindre end den værste score/afstand ratio, opdateres worst_ratio og removal_pos
                worst_ratio = ratio
                removal_pos = pos

        if removal_pos is not None: # Hvis der er fundet en node, der kan fjernes (dvs. removal_pos ikke er None), oprettes en reduceret rute ved at fjerne den valgte node fra ruten

            reduced_route = ( # Opretter en reduceret rute ved at fjerne den valgte node fra ruten
                route[:removal_pos]
                + route[removal_pos + 1:]
            )

            available_nodes = (set(instance.vertices) - set(reduced_route) - {instance.source, instance.sink}) # Opretter en mængde af tilgængelige ubesøgte vertecies ved at fjerne de noder, der allerede er i den reducerede rute, samt source og sink

            best_candidate = None # Initialiserer den bedste kandidat-rute til None
            best_candidate_score = current_score # Initialiserer den bedste kandidat-score til den nuværende score

            for node in available_nodes: # Itererer gennem alle tilgængelige ubesøgte vertecies
                if start_time is not None:
                    _check_time_limit(deadline, start_time)

                delta, pos = _best_insertion(reduced_route, node, instance.vertices) # Beregner ændringen i ruten ved at indsætte den ubesøgte node på den bedste position i den reducerede rute

                candidate = reduced_route[:] # Opretter en kopi af den reducerede rute for at teste indsættelsen af den ubesøgte node
                candidate.insert(pos, node) # Indsætter den ubesøgte node på den bedste position i kandidat-ruten

                candidate_score = route_score(candidate, instance.scores, instance.sink, instance.source) # Beregner scoren for kandidat-ruten ved hjælp af route_score-funktionen

                if ( # Tjekker om den nye kandidat-rute er gyldig (dvs. ikke overskrider budgettet) og om den nye score er bedre end den bedste kandidat-score
                    route_length(candidate, instance.vertices)
                    <= instance.budget
                    and candidate_score > best_candidate_score
                ):
                    best_candidate = candidate
                    best_candidate_score = candidate_score

            if best_candidate is not None: # Hvis der er fundet en bedre kandidat-rute, opdateres den nuværende rute til den bedste kandidat-rute, og improved sættes til True for at indikere, at der er sket en forbedring
                route = best_candidate
                improved = True
                continue

        # 4. BEST-IMPROVEMENT 2-OPT
        n = len(route) # Initialiserer n som længden af den nuværende rute

        best_candidate = None # Initialiserer den bedste kandidat-rute til None
        best_candidate_score = current_score # Initialiserer den bedste kandidat-score til den nuværende score

        for i in range(1, n - 2): # Itererer gennem alle positioner i ruten undtagen source og sink, og stopper to positioner før slutningen for at sikre, at der er mindst to noder til at udføre 2-opt swap
            for j in range(i + 1, n - 1):
                if start_time is not None:
                    _check_time_limit(deadline, start_time)

                candidate = ( # Opretter en kandidat-rute ved at udføre en 2-opt swap mellem positionerne i og j i den nuværende rute
                    route[:i]
                    + route[i:j + 1][::-1]
                    + route[j + 1:]
                )

                if ( # Tjekker om den nye kandidat-rute er gyldig (dvs. ikke overskrider budgettet)
                    route_length(candidate, instance.vertices)
                    <= instance.budget
                ):
                    candidate_score = route_score(candidate, instance.scores, instance.sink, instance.source) # Beregner scoren for kandidat-ruten ved hjælp af route_score-funktionen

                    if candidate_score > best_candidate_score: # Hvis den nye score for kandidat-ruten er bedre end den bedste kandidat-score, opdateres best_candidate og best_candidate_score
                        best_candidate = candidate
                        best_candidate_score = candidate_score

        if best_candidate is not None: # Hvis der er fundet en bedre kandidat-rute, opdateres den nuværende rute til den bedste kandidat-rute, og improved sættes til True for at indikere, at der er sket en forbedring
            route = best_candidate
            improved = True

    return route

def _run_grasp_core(
    instance: Instance,
    iterations: int,
    alpha: float,
    k: int,
    seed: int | None = None,
    unique_solutions: list[dict] | None = None,
    time_limit_seconds: float | None = None,
) -> tuple[list[int], float, list[list[int]], list[tuple[float, list[int]]], float]:
    """Find the best route and top-K routes; return total runtime for the full run."""
    if time_limit_seconds is not None and (
        isinstance(time_limit_seconds, bool)
        or not math.isfinite(time_limit_seconds)
        or time_limit_seconds <= 0.0
    ):
        raise ValueError("time_limit_seconds must be a finite positive number.")
    start_time = perf_counter()
    deadline = (
        start_time + time_limit_seconds
        if time_limit_seconds is not None
        else None
    )
    rng = random.Random(seed)

    best_route = [instance.source, instance.sink]
    best_score = 0.0

    # Hele historikken (én rute pr. iteration)
    history = []

    # Gemmer de bedste unikke ruter som (score, route)
    best_routes = []
    seen_routes = set()

    for iteration in range(iterations):
        _check_time_limit(deadline, start_time)
        if deadline is None:
            route = _construct(instance, alpha, rng)
            route = _local_search(route, instance)
        else:
            route = _construct(
                instance,
                alpha,
                rng,
                deadline,
                start_time,
            )
            route = _local_search(
                route,
                instance,
                deadline,
                start_time,
            )

        score = route_score( # Beregner scoren for den endelige rute ved hjælp af route_score-funktionen
            route,
            instance.scores,
            instance.sink,
            instance.source,
        )

        # Gem ruten i historikken
        history.append(route.copy())

        # Opdater global bedste løsning
        if score > best_score:
            best_route = route.copy()
            best_score = score

        route_tuple = tuple(route)
        if route_tuple not in seen_routes:
            seen_routes.add(route_tuple)
            if unique_solutions is not None:
                unique_solutions.append(
                    {
                        "iteration": iteration + 1,
                        "score": score,
                        "route": route.copy(),
                    }
                )
            best_routes.append((score, route.copy())) # Tilføjer den nuværende rute og dens score til listen over bedste ruter, hvis den ikke allerede findes der

            # Sortér efter score (højeste først)
            best_routes.sort(
                key=lambda x: x[0],
                reverse=True,
            )

            # Behold kun de k bedste
            best_routes = best_routes[:k]

    _check_time_limit(deadline, start_time)
    result = (
        best_route,
        best_score,
        history,
        best_routes,
    )
    return (*result, perf_counter() - start_time)


def run_grasp(
    instance: Instance,
    iterations: int,
    alpha: float,
    k: int,
    seed: int | None = None,
) -> tuple[list[int], float, list[list[int]], list[tuple[float, list[int]]]]:
    """Bevar den eksisterende firefelts GRASP-returværdi for hidtidige kald."""
    route, score, history, best_routes, _ = _run_grasp_core(
        instance,
        iterations,
        alpha,
        k,
        seed,
    )
    return route, score, history, best_routes


def run_grasp_with_runtime(
    instance: Instance,
    iterations: int,
    alpha: float,
    k: int,
    seed: int | None = None,
    time_limit_seconds: float | None = None,
) -> tuple[list[int], float, list[list[int]], list[tuple[float, list[int]]], float]:
    """Return the legacy GRASP results with total runtime for all iterations."""
    return _run_grasp_core(
        instance,
        iterations,
        alpha,
        k,
        seed,
        time_limit_seconds=time_limit_seconds,
    )


def run_grasp_with_unique_solutions(
    instance: Instance,
    iterations: int,
    alpha: float,
    k: int,
    seed: int | None = None,
) -> tuple[
    list[int],
    float,
    list[list[int]],
    list[tuple[float, list[int]]],
    float,
    list[dict],
]:
    """Return each unique route in its first-discovery iteration order."""
    unique_solutions = []
    result = _run_grasp_core(
        instance,
        iterations,
        alpha,
        k,
        seed,
        unique_solutions,
    )
    return (*result, unique_solutions)