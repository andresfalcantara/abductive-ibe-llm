"""Unit tests for Phase causal graph extraction. 

Run from the project root:
    python -m pytest tests -q
"""
import itertools
import random

import networkx as nx

from src.extraction.graph_ops import (
    count_cycles,
    directed_distance,
    repair_cycles,
    root_nodes,
    valid_dag_soft,
)
from src.extraction.parsing import build_graph, normalize_text, parse_graph_json
from src.extraction.pipeline import extract_graph, graph_from_record
from src.extraction.prompt import build_prompt


def make_graph(edges):
    G = nx.DiGraph()
    for u, v in edges:
        G.add_node(u, text=u)
        G.add_node(v, text=v)
        G.add_edge(u, v)
    return G


def ent_from(scores):
    """Deterministic fake NLI: scores keyed by (cause_text, effect_text)."""
    return lambda pairs: [scores.get(p, 0.5) for p in pairs]


class FakeLLM:
    def __init__(self, output):
        self.output = output

    def generate(self, prompt, temperature=0.0, max_new_tokens=512):
        return self.output


def test_normalize_text():
    assert normalize_text("  Zoe's  Arm, broken!! ") == "zoes arm broken"
    assert normalize_text("Chad\u2019s car") == "chads car"


def test_parse_with_fences_and_trailing_text():
    raw = 'Sure!\n```json\n{"nodes":[{"id":1,"text":"a"},{"id":2,"text":"b"}],"edges":[{"cause":1,"effect":2}]}\n```\nHope it helps'
    p = parse_graph_json(raw)
    assert p.ok and p.nodes == {1: "a", 2: "b"} and p.edges == [(1, 2)]


def test_parse_edges_by_text_and_string_nodes():
    raw = '{"nodes": ["Zoe slips", "Zoe breaks arm"], "edges": [{"cause": "zoe slips", "effect": "Zoe breaks arm"}]}'
    p = parse_graph_json(raw)
    assert p.ok and p.edges == [(1, 2)]


def test_parse_failures():
    assert not parse_graph_json("no json here").ok
    assert not parse_graph_json('{"nodes": [], "edges": []}').ok
    assert not parse_graph_json('{"nodes": [{"id":1,"text":"a"}]}').ok
    assert not parse_graph_json('{"nodes": [{"id":1,"text":"a"').ok


def test_build_graph_merges_duplicates_and_drops_self_loops():
    raw = (
        '{"nodes":[{"id":1,"text":"Zoe slips."},{"id":2,"text":"zoe slips"},{"id":3,"text":"zoe breaks arm"}],'
        '"edges":[{"cause":1,"effect":2},{"cause":2,"effect":3},{"cause":1,"effect":3},{"cause":9,"effect":3}]}'
    )
    G, stats = build_graph(parse_graph_json(raw))
    assert set(G.nodes) == {"zoe slips", "zoe breaks arm"}
    assert list(G.edges) == [("zoe slips", "zoe breaks arm")]
    assert stats["n_merged_nodes"] == 1 and stats["n_self_loops"] == 1
    assert stats["n_duplicate_edges"] == 1 and stats["n_unresolved_edges"] == 1


def test_valid_dag_soft():
    assert valid_dag_soft(0, 5) == 1.0
    assert valid_dag_soft(1, 4) == 0.75
    assert valid_dag_soft(0, 0) == 1.0
    assert valid_dag_soft(10, 3) == 0.0

def test_count_cycles():
    assert count_cycles(make_graph([("a", "b"), ("b", "c")])) == 0
    assert count_cycles(make_graph([("a", "b"), ("b", "a")])) == 1


def test_repair_multi_cycle_removes_lowest_ent_edges():
    edges = [("a", "b"), ("b", "c"), ("c", "a"), ("c", "d"), ("d", "b")]
    scores = {("a", "b"): 0.9, ("b", "c"): 0.8, ("c", "a"): 0.1, ("c", "d"): 0.7, ("d", "b"): 0.2}
    G = make_graph(edges)
    assert count_cycles(G) == 2
    removed = repair_cycles(G, ent_from(scores))
    assert nx.is_directed_acyclic_graph(G)
    assert {(r["cause"], r["effect"]) for r in removed} == {("c", "a"), ("d", "b")}
    assert len(removed) <= len(edges)


def test_repair_termination_bound_on_complete_digraphs():
    rng = random.Random(0)
    for n in (3, 4, 5, 6):
        edges = list(itertools.permutations(range(n), 2))
        G = make_graph([(f"n{u}", f"n{v}") for u, v in edges])
        n_edges = G.number_of_edges()
        removed = repair_cycles(G, lambda pairs: [rng.random() for _ in pairs])
        assert nx.is_directed_acyclic_graph(G)
        assert len(removed) <= n_edges


def test_repair_is_noop_on_dag():
    G = make_graph([("a", "b"), ("b", "c")])
    assert repair_cycles(G, ent_from({})) == []


def test_roots_and_distances():
    G = make_graph([("e", "h"), ("h", "o")])
    G.add_node("lonely", text="lonely")
    assert set(root_nodes(G)) == {"e", "lonely"}
    assert directed_distance(G, "e", "o") == 2
    assert directed_distance(G, "o", "e") is None
    assert directed_distance(G, "lonely", "o") is None


def test_prompt_contains_inputs_and_rules():
    p = build_prompt("Zoe left home.", "She slipped.", "Zoe broke her arm.")
    assert "BEGINNING: Zoe left home." in p and "ENDING: Zoe broke her arm." in p
    assert p.rstrip().endswith("GRAPH:")


def test_pipeline_happy_path_and_roundtrip():
    out = (
        '{"nodes":[{"id":1,"text":"zoe leaves home"},{"id":2,"text":"zoe slips on stairs"},'
        '{"id":3,"text":"zoe breaks arm"}],"edges":[{"cause":1,"effect":2},{"cause":2,"effect":3}]}'
    )
    res = extract_graph(FakeLLM(out), "E", "H", "O", ent_batch=ent_from({}))
    assert res.json_ok and res.non_trivial and res.n_cycles == 0 and res.valid_dag_soft == 1.0
    G = graph_from_record(res.to_record())
    assert set(G.edges) == set(res.graph.edges) and set(G.nodes) == set(res.graph.nodes)


def test_pipeline_cycle_is_counted_before_repair():
    out = (
        '{"nodes":[{"id":1,"text":"a"},{"id":2,"text":"b"},{"id":3,"text":"c"}],'
        '"edges":[{"cause":1,"effect":2},{"cause":2,"effect":3},{"cause":3,"effect":1}]}'
    )
    res = extract_graph(FakeLLM(out), "E", "H", "O", ent_batch=ent_from({("c", "a"): 0.0}))
    assert res.n_cycles == 1 and abs(res.valid_dag_soft - (1 - 1 / 3)) < 1e-9
    assert nx.is_directed_acyclic_graph(res.graph) and not nx.is_directed_acyclic_graph(res.graph_raw)
    assert res.removed_edges[0]["cause"] == "c"


def test_pipeline_garbage_output():
    res = extract_graph(FakeLLM("I cannot do that."), "E", "H", "O", ent_batch=ent_from({}))
    assert not res.json_ok and not res.non_trivial and res.n_cycles is None
    assert res.to_record()["parse_error"]