from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import networkx as nx

from .graph_ops import EntBatchFn, count_cycles, repair_cycles, valid_dag_soft
from .parsing import build_graph, parse_graph_json
from .prompt import PROMPT_VERSION, build_prompt


@dataclass
class ExtractionResult:
    prompt: str
    raw_output: str
    json_ok: bool
    parse_error: Optional[str]
    graph_raw: nx.DiGraph                  # before cycle repair
    graph: nx.DiGraph                      # after cycle repair
    n_cycles: Optional[int]
    valid_dag_soft: Optional[float]
    removed_edges: list[dict] = field(default_factory=list)
    build_stats: dict[str, int] = field(default_factory=dict)

    @property
    def non_trivial(self) -> bool:
        return self.graph.number_of_nodes() >= 2 and self.graph.number_of_edges() >= 1

    def to_record(self) -> dict[str, Any]:
        return {
            "prompt_version": PROMPT_VERSION,
            "prompt": self.prompt,
            "raw_output": self.raw_output,
            "json_ok": self.json_ok,
            "parse_error": self.parse_error,
            "nodes": [{"label": n, "text": d.get("text", n)} for n, d in self.graph_raw.nodes(data=True)],
            "edges_raw": [list(e) for e in self.graph_raw.edges],
            "edges": [list(e) for e in self.graph.edges],
            "n_cycles": self.n_cycles,
            "valid_dag_soft": self.valid_dag_soft,
            "removed_edges": self.removed_edges,
            "build_stats": self.build_stats,
            "n_nodes": self.graph.number_of_nodes(),
            "n_edges": self.graph.number_of_edges(),
            "non_trivial": self.non_trivial,
        }


def graph_from_record(rec: dict[str, Any]) -> nx.DiGraph:
    G = nx.DiGraph()
    for n in rec["nodes"]:
        G.add_node(n["label"], text=n["text"])
    G.add_edges_from(tuple(e) for e in rec["edges"])
    return G


def extract_graph(
    llm: Any,
    E: str,
    H: str,
    O: str,
    ent_batch: EntBatchFn,
    max_new_tokens: int = 512,
) -> ExtractionResult:
    prompt = build_prompt(E, H, O)
    raw = llm.generate(prompt, temperature=0.0, max_new_tokens=max_new_tokens)
    parsed = parse_graph_json(raw)

    if not parsed.ok:
        empty = nx.DiGraph()
        return ExtractionResult(prompt, raw, False, parsed.error, empty, empty.copy(), None, None)

    graph_raw, stats = build_graph(parsed)
    n_cycles = count_cycles(graph_raw)
    vds = valid_dag_soft(n_cycles, graph_raw.number_of_edges())
    graph = graph_raw.copy()
    removed = repair_cycles(graph, ent_batch) if n_cycles > 0 else []
    return ExtractionResult(prompt, raw, True, None, graph_raw, graph, n_cycles, vds, removed, stats)