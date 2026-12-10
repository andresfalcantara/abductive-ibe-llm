from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Optional

import networkx as nx

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


def normalize_text(s: str) -> str:
    """Lowercase, drop apostrophes, replace other punctuation with spaces, collapse whitespace."""
    s = unicodedata.normalize("NFKC", s).lower()
    s = s.replace("'", "").replace("\u2019", "")
    s = re.sub(r"[^\w\s]", " ", s)
    s = s.replace("_", " ")
    return re.sub(r"\s+", " ", s).strip()


@dataclass
class ParsedGraph:
    ok: bool
    error: Optional[str] = None
    nodes: dict[int, str] = field(default_factory=dict)
    edges: list[tuple[int, int]] = field(default_factory=list)  # (cause_id, effect_id)
    n_unresolved_edges: int = 0


def _as_int(v: Any, default: int) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _extract_object(raw: str) -> tuple[Optional[dict], Optional[str]]:
    text = raw.strip()
    m = _FENCE.search(text)
    if m:
        text = m.group(1).strip()
    start = text.find("{")
    if start == -1:
        return None, "no JSON object found"
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as e:
        return None, f"invalid JSON: {e.msg}"
    if not isinstance(obj, dict):
        return None, "top-level JSON is not an object"
    return obj, None


def _resolve(x: Any, key_to_id: dict[str, int]) -> Optional[int]:
    if x is None:
        return None
    key = str(x).strip()
    if key in key_to_id:
        return key_to_id[key]
    return key_to_id.get(normalize_text(key))


def parse_graph_json(raw: str) -> ParsedGraph:
    obj, err = _extract_object(raw)
    if obj is None:
        return ParsedGraph(ok=False, error=err)

    nodes_raw, edges_raw = obj.get("nodes"), obj.get("edges")
    if not isinstance(nodes_raw, list) or not nodes_raw:
        return ParsedGraph(ok=False, error="missing or empty 'nodes' list")
    if not isinstance(edges_raw, list):
        return ParsedGraph(ok=False, error="missing 'edges' list")

    nodes: dict[int, str] = {}
    key_to_id: dict[str, int] = {}
    for i, n in enumerate(nodes_raw, start=1):
        raw_id = None
        if isinstance(n, str):
            text = n
        elif isinstance(n, dict):
            text = n.get("text") or n.get("name") or n.get("label")
            raw_id = n.get("id")
        else:
            continue
        if not isinstance(text, str) or not text.strip():
            continue
        nid = _as_int(raw_id, i)
        if nid in nodes:
            continue
        nodes[nid] = text.strip()
        key_to_id[str(nid)] = nid
        if raw_id is not None:
            key_to_id[str(raw_id).strip()] = nid
        key_to_id.setdefault(normalize_text(text), nid)

    if not nodes:
        return ParsedGraph(ok=False, error="no valid nodes")

    edges: list[tuple[int, int]] = []
    unresolved = 0
    for e in edges_raw:
        if isinstance(e, dict):
            c, f = e.get("cause"), e.get("effect")
        elif isinstance(e, (list, tuple)) and len(e) == 2:
            c, f = e
        else:
            unresolved += 1
            continue
        cid, fid = _resolve(c, key_to_id), _resolve(f, key_to_id)
        if cid is None or fid is None:
            unresolved += 1
            continue
        edges.append((cid, fid))

    return ParsedGraph(ok=True, nodes=nodes, edges=edges, n_unresolved_edges=unresolved)


def build_graph(parsed: ParsedGraph) -> tuple[nx.DiGraph, dict[str, int]]:
    """DiGraph keyed by normalised text, plus counts of what was dropped."""
    G = nx.DiGraph()
    id2label: dict[int, str] = {}
    stats = {
        "n_unresolved_edges": parsed.n_unresolved_edges,
        "n_empty_nodes": 0,
        "n_merged_nodes": 0,
        "n_self_loops": 0,
        "n_duplicate_edges": 0,
    }
    for nid, text in parsed.nodes.items():
        label = normalize_text(text)
        if not label:
            stats["n_empty_nodes"] += 1
            continue
        id2label[nid] = label
        if label in G:
            stats["n_merged_nodes"] += 1
        else:
            G.add_node(label, text=text)

    for c, f in parsed.edges:
        if c not in id2label or f not in id2label:
            stats["n_unresolved_edges"] += 1
            continue
        u, v = id2label[c], id2label[f]
        if u == v:
            stats["n_self_loops"] += 1
            continue
        if G.has_edge(u, v):
            stats["n_duplicate_edges"] += 1
            continue
        G.add_edge(u, v)
    return G, stats