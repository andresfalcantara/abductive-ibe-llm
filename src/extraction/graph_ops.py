from __future__ import annotations

from itertools import islice
from typing import Callable, Optional

import networkx as nx

EntBatchFn = Callable[[list[tuple[str, str]]], list[float]]

MAX_CYCLES_COUNTED = 10_000


def count_cycles(G: nx.DiGraph, cap: int = MAX_CYCLES_COUNTED) -> int:
    return sum(1 for _ in islice(nx.simple_cycles(G), cap))


def valid_dag_soft(n_cycles: int, n_edges: int) -> float:
    """Eq. 3.6: 1 - cycles / max(|E|, 1)"""
    return max(0.0, 1.0 - n_cycles / max(n_edges, 1))


def repair_cycles(G: nx.DiGraph, ent_batch: EntBatchFn) -> list[dict]:
    """Make G acyclic IN PLACE; return the removed edges.

    While a cycle exists: score every edge of that cycle with Ent(cause_text -> effect_text) and
    remove the lowest one. We use node labels as a tiebreaker.
    """
    removed: list[dict] = []
    cache: dict[tuple[str, str], float] = {}
    max_iter = G.number_of_edges()

    for _ in range(max_iter + 1):
        cycle = next(nx.simple_cycles(G), None)
        if cycle is None:
            return removed
        edges = [(cycle[i], cycle[(i + 1) % len(cycle)]) for i in range(len(cycle))]
        missing = [e for e in edges if e not in cache]
        if missing:
            pairs = [(G.nodes[u].get("text", u), G.nodes[v].get("text", v)) for u, v in missing]
            cache.update(zip(missing, ent_batch(pairs)))
        worst = min(edges, key=lambda e: (cache[e], e))
        G.remove_edge(*worst)
        removed.append({"cause": worst[0], "effect": worst[1], "ent": float(cache[worst])})

    raise RuntimeError("cycle repair did not terminate; this should be impossible")


def root_nodes(G: nx.DiGraph) -> list[str]:
    return [n for n in G.nodes if G.in_degree(n) == 0]


def directed_distance(G: nx.DiGraph, src: str, dst: str) -> Optional[int]:
    """Length of the shortest directed path src -> dst, or None if there is no path."""
    if src not in G or dst not in G or not nx.has_path(G, src, dst):
        return None
    return nx.shortest_path_length(G, src, dst)