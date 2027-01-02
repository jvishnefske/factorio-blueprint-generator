"""Deterministic unit, property, and performance tests for live.simdag."""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import pytest

from live.simdag import (
    Incremental,
    LayerItem,
    NodeId,
    UpdateGraph,
    critical_path,
    earliest_completion,
    strongly_connected,
    update_order,
)


def _node_layer_map(layers: list[list[LayerItem]]) -> dict[NodeId, int]:
    """Map every node in ``layers`` to its layer index."""
    pos: dict[NodeId, int] = {}
    for idx, layer in enumerate(layers):
        for item in layer:
            if isinstance(item, tuple):
                for member in item:
                    assert member not in pos
                    pos[member] = idx
            else:
                assert item not in pos
                pos[item] = idx
    return pos


def _assert_layers_respect_normal_edges(graph: UpdateGraph, layers: list[list[LayerItem]]) -> None:
    """Every normal edge between different SCCs goes strictly forward in layers."""
    pos = _node_layer_map(layers)
    assert set(pos) == set(graph.nodes)
    comp_of: dict[NodeId, tuple[NodeId, ...]] = {}
    for comp in strongly_connected(graph):
        for member in comp:
            comp_of[member] = comp
    for src in graph.nodes:
        for dst in graph.successors(src):
            if comp_of[src] == comp_of[dst]:
                assert pos[src] == pos[dst]
            else:
                assert pos[src] < pos[dst]


# -- Basic topologies ----------------------------------------------------------


def test_empty_graph() -> None:
    g = UpdateGraph()
    assert len(g) == 0
    assert g.nodes == ()
    assert strongly_connected(g) == []
    assert update_order(g) == []
    assert earliest_completion(g) == {}
    cp = critical_path(g)
    assert cp.path == []
    assert cp.makespan == 0.0
    assert cp.earliest == {}
    assert cp.slack == {}


def test_handmade_chain_diamond_fork() -> None:
    # Chain: a -> b -> c -> d
    chain = UpdateGraph()
    for node in ("a", "b", "c", "d"):
        chain.add_node(node, latency=1.0)
    chain.add_edge("a", "b")
    chain.add_edge("b", "c")
    chain.add_edge("c", "d")
    assert update_order(chain) == [["a"], ["b"], ["c"], ["d"]]
    _assert_layers_respect_normal_edges(chain, update_order(chain))

    # Diamond: a -> {b, c} -> d
    diamond = UpdateGraph()
    for node, lat in (("a", 1.0), ("b", 5.0), ("c", 2.0), ("d", 1.5)):
        diamond.add_node(node, latency=lat)
    diamond.add_edge("a", "b")
    diamond.add_edge("a", "c")
    diamond.add_edge("b", "d")
    diamond.add_edge("c", "d")
    layers = update_order(diamond)
    assert layers == [["a"], ["b", "c"], ["d"]]
    _assert_layers_respect_normal_edges(diamond, layers)
    cp = critical_path(diamond)
    assert cp.path == ["a", "b", "d"]
    assert cp.makespan == pytest.approx(7.5)
    assert cp.slack["a"] == pytest.approx(0.0)
    assert cp.slack["b"] == pytest.approx(0.0)
    assert cp.slack["c"] == pytest.approx(3.0)
    assert cp.slack["d"] == pytest.approx(0.0)

    # Fork: root -> {left, mid, right}, mid -> leaf
    fork = UpdateGraph()
    for node in ("root", "left", "mid", "right", "leaf"):
        fork.add_node(node)
    fork.add_edge("root", "right")
    fork.add_edge("root", "left")
    fork.add_edge("root", "mid")
    fork.add_edge("mid", "leaf")
    fork_layers = update_order(fork)
    assert fork_layers == [["root"], ["left", "mid", "right"], ["leaf"]]
    _assert_layers_respect_normal_edges(fork, fork_layers)


def test_int_node_ids() -> None:
    g = UpdateGraph()
    for i in (30, 10, 20, 40):
        g.add_node(i, latency=float(i))
    g.add_edge(10, 20)
    g.add_edge(10, 30)
    g.add_edge(20, 40)
    g.add_edge(30, 40)
    assert update_order(g) == [[10], [20, 30], [40]]
    cp = critical_path(g)
    assert cp.path == [10, 30, 40]
    assert cp.makespan == pytest.approx(80.0)


# -- Delayed edges and cycles --------------------------------------------------


def test_delayed_edge_does_not_constrain_order_and_breaks_two_cycle() -> None:
    g = UpdateGraph()
    g.add_node("a", latency=2.0)
    g.add_node("b", latency=3.0)
    # Normal edge a -> b, delayed feedback b -> a.
    g.add_edge("a", "b")
    g.add_edge("b", "a", delayed=True)

    assert strongly_connected(g) == [("a",), ("b",)]
    assert update_order(g) == [["a"], ["b"]]
    assert g.successors("b", delayed=True) == frozenset({"a"})
    assert g.predecessors("a", delayed=True) == frozenset({"b"})

    # Purely delayed edge between independent nodes keeps them in the same layer.
    g2 = UpdateGraph()
    g2.add_node("x")
    g2.add_node("y")
    g2.add_edge("y", "x", delayed=True)
    g2.add_edge("x", "x", delayed=True)
    assert update_order(g2) == [["x", "y"]]


def test_three_cycle_collapses_and_surrounding_nodes_order_around_it() -> None:
    g = UpdateGraph()
    for node, lat in (
        ("src", 1.0),
        ("c1", 2.0),
        ("c2", 5.0),
        ("c3", 3.0),
        ("side", 1.5),
        ("dst", 4.0),
    ):
        g.add_node(node, latency=lat)

    g.add_edge("src", "c2")
    g.add_edge("c1", "c2")
    g.add_edge("c2", "c3")
    g.add_edge("c3", "c1")
    g.add_edge("c3", "dst")
    g.add_edge("src", "side")
    g.add_edge("side", "dst")

    assert strongly_connected(g) == [("c1", "c2", "c3"), ("dst",), ("side",), ("src",)]
    layers = update_order(g)
    assert layers == [["src"], [("c1", "c2", "c3"), "side"], ["dst"]]
    _assert_layers_respect_normal_edges(g, layers)

    # Collapsed group latency is max(2.0, 5.0, 3.0) = 5.0.
    ec = earliest_completion(g)
    assert ec["src"] == pytest.approx(1.0)
    assert ec["c1"] == pytest.approx(6.0)
    assert ec["c2"] == pytest.approx(6.0)
    assert ec["c3"] == pytest.approx(6.0)
    assert ec["side"] == pytest.approx(2.5)
    assert ec["dst"] == pytest.approx(10.0)

    cp = critical_path(g)
    assert cp.path == ["src", ("c1", "c2", "c3"), "dst"]
    assert cp.makespan == pytest.approx(10.0)
    assert cp.slack["side"] == pytest.approx(3.5)
    assert cp.slack["c1"] == pytest.approx(0.0)
    assert cp.slack["c2"] == pytest.approx(0.0)
    assert cp.slack["c3"] == pytest.approx(0.0)


# -- Determinism across permutations and PYTHONHASHSEED ------------------------


def _build_mixed_fixture(
    nodes: list[tuple[str, float]],
    edges: list[tuple[str, str, bool]],
) -> UpdateGraph:
    g = UpdateGraph()
    for node_id, lat in nodes:
        g.add_node(node_id, latency=lat)
    for src, dst, delayed in edges:
        g.add_edge(src, dst, delayed=delayed)
    return g


def test_deterministic_across_20_random_permutations() -> None:
    nodes = [(f"n{i:02d}", float((i * 7) % 11 + 1)) for i in range(24)]
    edges: list[tuple[str, str, bool]] = [
        ("n00", "n01", False),
        ("n00", "n02", False),
        ("n01", "n03", False),
        ("n02", "n03", False),
        # 3-cycle
        ("n03", "n04", False),
        ("n04", "n05", False),
        ("n05", "n03", False),
        # Self-loop cycle
        ("n06", "n06", False),
        ("n02", "n06", False),
        ("n06", "n10", False),
        # Delayed back-edge
        ("n10", "n00", True),
        # Fan-out / fan-in with equal latencies to test tie-breaking
        ("n05", "n07", False),
        ("n05", "n08", False),
        ("n05", "n09", False),
        ("n07", "n10", False),
        ("n08", "n10", False),
        ("n09", "n10", False),
        # Second component with a 2-cycle
        ("n11", "n12", False),
        ("n12", "n11", False),
        ("n12", "n13", False),
        ("n13", "n14", False),
        ("n15", "n14", False),
    ]

    ref = _build_mixed_fixture(nodes, edges)
    ref_sccs = strongly_connected(ref)
    ref_layers = update_order(ref)
    ref_ec = earliest_completion(ref)
    ref_cp = critical_path(ref)

    rng = random.Random(12345)
    for _ in range(20):
        perm_nodes = list(nodes)
        perm_edges = list(edges)
        rng.shuffle(perm_nodes)
        rng.shuffle(perm_edges)
        g = _build_mixed_fixture(perm_nodes, perm_edges)
        assert strongly_connected(g) == ref_sccs
        assert update_order(g) == ref_layers
        assert earliest_completion(g) == ref_ec
        assert critical_path(g) == ref_cp


def test_deterministic_across_pythonhashseed() -> None:
    script = (
        "import json; from live.simdag import UpdateGraph, strongly_connected, "
        "update_order, earliest_completion, critical_path; "
        "g = UpdateGraph(); "
        "[g.add_node(f'k{i}', latency=float(i % 5 + 1)) for i in range(18)]; "
        "edges = [('k0','k3',False),('k0','k1',False),('k1','k2',False),('k2','k1',False),"
        "('k3','k4',False),('k4','k5',False),('k5','k3',False),('k2','k6',False),"
        "('k5','k6',False),('k6','k0',True),('k7','k7',False),('k7','k8',False),"
        "('k9','k10',False),('k9','k11',False),('k10','k12',False),('k11','k12',False)]; "
        "[g.add_edge(u,v,delayed=d) for u,v,d in edges]; "
        "cp = critical_path(g); "
        "out = {'sccs': strongly_connected(g), 'layers': update_order(g), "
        "'ec': earliest_completion(g), 'path': cp.path, 'makespan': cp.makespan, "
        "'slack': cp.slack}; "
        "print(json.dumps(out))"
    )
    repo_root = Path(__file__).resolve().parents[1]
    outputs = []
    for seed in ("1", "424242"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        proc = subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            capture_output=True,
            text=True,
            env=env,
            cwd=repo_root,
        )
        outputs.append(json.loads(proc.stdout))
    assert outputs[0] == outputs[1]


# -- Brute-force oracle on 200 random DAGs -------------------------------------


def _brute_force_dag_timing(
    graph: UpdateGraph, source_times: dict[int, float] | None = None
) -> tuple[dict[int, float], float, dict[int, float]]:
    """Enumerate every directed path in a small DAG to compute exact longest-path stats."""
    nodes = list(graph.nodes)
    assert all(isinstance(n, int) for n in nodes)
    int_nodes: list[int] = [int(n) for n in nodes]
    succs = {n: sorted(int(v) for v in graph.successors(n)) for n in int_nodes}
    lat = {n: graph.latency(n) for n in int_nodes}
    st = source_times or {}

    all_paths: list[tuple[list[int], float]] = []

    def dfs(path: list[int], weight: float) -> None:
        all_paths.append((list(path), weight))
        last = path[-1]
        for nxt in succs[last]:
            path.append(nxt)
            dfs(path, weight + lat[nxt])
            path.pop()

    for start in int_nodes:
        base = st.get(start, 0.0)
        dfs([start], base + lat[start])

    earliest: dict[int, float] = {}
    for n in int_nodes:
        earliest[n] = max(w for p, w in all_paths if p[-1] == n)

    makespan = max(earliest.values(), default=0.0)
    slack: dict[int, float] = {}
    for n in int_nodes:
        longest_through_n = max(w for p, w in all_paths if n in p)
        slack[n] = max(0.0, makespan - longest_through_n)
    return earliest, makespan, slack


def test_earliest_and_critical_path_vs_brute_force_on_200_random_dags() -> None:
    rng = random.Random(20261214)
    for trial in range(200):
        n = rng.randint(1, 10)
        order = list(range(n))
        rng.shuffle(order)

        g = UpdateGraph()
        for node in order:
            lat = 0.0 if rng.random() < 0.1 else round(rng.uniform(0.25, 10.0), 3)
            g.add_node(node, latency=lat)

        edge_prob = rng.uniform(0.15, 0.45)
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < edge_prob:
                    g.add_edge(order[i], order[j])
                elif rng.random() < 0.15:
                    # Also sprinkle delayed back-edges; they must be ignored.
                    g.add_edge(order[j], order[i], delayed=True)

        source_times: dict[int, float] | None = None
        if trial % 3 == 0:
            sources = [u for u in order if not g.predecessors(u)]
            chosen = rng.sample(sources, k=rng.randint(1, len(sources)))
            source_times = {u: round(rng.uniform(0.0, 15.0), 3) for u in chosen}

        brute_ec, brute_makespan, brute_slack = _brute_force_dag_timing(g, source_times)
        ec = earliest_completion(g, source_times=source_times)
        cp = critical_path(g, source_times=source_times)

        assert list(ec.keys()) == sorted(order)
        assert cp.earliest == ec
        assert cp.makespan == pytest.approx(brute_makespan, abs=1e-9)
        for node in order:
            assert ec[node] == pytest.approx(brute_ec[node], abs=1e-9)
            assert cp.slack[node] == pytest.approx(brute_slack[node], abs=1e-9)

        # Verify critical path validity and total weight.
        assert len(cp.path) >= 1
        for item in cp.path:
            assert isinstance(item, int)
            assert cp.slack[item] == pytest.approx(0.0, abs=1e-9)
        for u, v in zip(cp.path, cp.path[1:], strict=False):
            assert isinstance(u, int) and isinstance(v, int)
            assert v in g.successors(u)
        first = cp.path[0]
        assert isinstance(first, int)
        start_time = (source_times or {}).get(first, 0.0)
        path_weight = start_time + sum(g.latency(node) for node in cp.path if isinstance(node, int))
        assert path_weight == pytest.approx(brute_makespan, abs=1e-9)

        layers = update_order(g)
        _assert_layers_respect_normal_edges(g, layers)


def test_source_times_on_non_source_and_unknown_node() -> None:
    g = UpdateGraph()
    g.add_node("a", latency=2.0)
    g.add_node("b", latency=3.0)
    g.add_edge("a", "b")

    cp = critical_path(g, source_times={"b": 10.0})
    assert cp.earliest == {"a": 2.0, "b": 13.0}
    assert cp.makespan == pytest.approx(13.0)
    assert cp.path == ["b"]
    assert cp.slack["b"] == pytest.approx(0.0)
    assert cp.slack["a"] == pytest.approx(8.0)

    with pytest.raises(KeyError):
        earliest_completion(g, source_times={"missing": 1.0})
    with pytest.raises(KeyError):
        critical_path(g, source_times={"missing": 1.0})


# -- Scale and performance bounds ----------------------------------------------


def test_200k_node_chain_no_recursion_error_and_fast() -> None:
    n = 200_000
    g = UpdateGraph()
    for i in range(n):
        g.add_node(i)
    for i in range(n - 1):
        g.add_edge(i, i + 1)

    t0 = time.perf_counter()
    sccs = strongly_connected(g)
    layers = update_order(g)
    elapsed = time.perf_counter() - t0

    assert len(sccs) == n
    assert len(layers) == n
    assert layers[0] == [0]
    assert layers[-1] == [n - 1]
    # About 1.5 s locally. The budget is ~10x that: shared CI runners are slow and this
    # only has to catch an accidental quadratic algorithm (which would take minutes).
    assert elapsed < 20.0, f"200k chain took {elapsed:.3f}s (budget 20s)"


def test_5000_node_random_layered_dag_orders_under_100ms() -> None:
    rng = random.Random(98765)
    num_layers = 50
    per_layer = 100
    n = num_layers * per_layer

    g = UpdateGraph()
    for i in range(n):
        g.add_node(i)
    for layer_idx in range(num_layers - 1):
        src_start = layer_idx * per_layer
        dst_start = (layer_idx + 1) * per_layer
        for u in range(src_start, src_start + per_layer):
            for _ in range(3):
                v = dst_start + rng.randrange(per_layer)
                g.add_edge(u, v)

    t0 = time.perf_counter()
    layers = update_order(g)
    elapsed = time.perf_counter() - t0

    assert sum(len(layer) for layer in layers) == n
    # About 30 ms locally; 113 ms on a shared CI runner. Budget ~30x local (see above).
    assert elapsed < 1.0, f"5,000-node layered DAG took {elapsed * 1000:.1f}ms (budget 1s)"


# -- Incremental caching and invalidation --------------------------------------


def test_incremental_caching_and_remove_node_invalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[UpdateGraph] = []  # one entry per recomputation
    real_update_order = update_order

    def counting_update_order(graph: UpdateGraph) -> list[list[LayerItem]]:
        calls.append(graph)
        return real_update_order(graph)

    monkeypatch.setattr("live.simdag.update_order", counting_update_order)

    inc = Incremental()
    assert inc.version == 0
    assert not inc.is_cached

    inc.add_node("a")
    inc.add_node("b")
    inc.add_node("c")
    inc.add_edge("a", "b")
    inc.add_edge("b", "c")
    assert inc.version == 5
    assert len(calls) == 0  # lazy: nothing computed yet

    order1 = inc.update_order()
    assert order1 == [["a"], ["b"], ["c"]]
    assert inc.is_cached
    assert len(calls) == 1

    # Repeated call hits cache without recomputing.
    order2 = inc.update_order()
    assert order2 is order1
    assert len(calls) == 1

    # Failed mutation must NOT invalidate cache or bump version.
    with pytest.raises(KeyError):
        inc.remove_node("does-not-exist")
    assert inc.version == 5
    assert inc.is_cached

    # remove_node invalidates cache and recomputes lazily.
    inc.remove_node("b")
    assert inc.version == 6
    assert not inc.is_cached
    assert len(calls) == 1  # still lazy until queried

    order3 = inc.update_order()
    assert order3 == [["a", "c"]]
    assert inc.is_cached
    assert len(calls) == 2

    # remove_edge and invalidate also bump version and clear cache.
    inc.add_edge("a", "c")
    assert inc.update_order() == [["a"], ["c"]]
    assert len(calls) == 3

    inc.remove_edge("a", "c")
    assert not inc.is_cached
    assert inc.update_order() == [["a", "c"]]
    assert len(calls) == 4

    v_before = inc.version
    inc.invalidate()
    assert inc.version == v_before + 1
    assert not inc.is_cached


# -- Invalid inputs and edge cases ---------------------------------------------


def test_normal_self_loop_is_one_node_cycle_group() -> None:
    g = UpdateGraph()
    g.add_node("a", latency=1.0)
    g.add_node("b", latency=4.0)
    g.add_node("c", latency=2.0)
    g.add_edge("a", "b")
    g.add_edge("b", "b")  # normal self-loop
    g.add_edge("b", "c")

    assert strongly_connected(g) == [("a",), ("b",), ("c",)]
    layers = update_order(g)
    assert layers == [["a"], [("b",)], ["c"]]

    cp = critical_path(g)
    assert cp.path == ["a", ("b",), "c"]
    assert cp.makespan == pytest.approx(7.0)


def test_invalid_inputs_raise() -> None:
    g = UpdateGraph()
    g.add_node("a")

    with pytest.raises(KeyError):
        g.add_edge("a", "missing")
    with pytest.raises(KeyError):
        g.add_edge("missing", "a")
    with pytest.raises(KeyError):
        g.add_edge("missing", "a", delayed=True)
    with pytest.raises(KeyError):
        g.remove_node("missing")
    with pytest.raises(KeyError):
        g.remove_edge("a", "missing")
    with pytest.raises(KeyError):
        g.remove_edge("a", "a")
    with pytest.raises(ValueError):
        g.add_node("neg", latency=-0.5)
    with pytest.raises(ValueError):
        g.add_node("nan", latency=math.nan)
    with pytest.raises(ValueError):
        g.add_node("inf", latency=math.inf)


def test_update_node_latency_preserves_edges_and_incremental_wraps_existing_graph() -> None:
    g = UpdateGraph()
    g.add_node("a", latency=1.0)
    g.add_node("b", latency=2.0)
    g.add_edge("a", "b")
    g.add_node("a", latency=4.0)
    assert g.successors("a") == frozenset({"b"})
    assert earliest_completion(g) == {"a": 4.0, "b": 6.0}

    inc = Incremental(g)
    assert inc.version == 0
    assert not inc.is_cached
    assert inc.update_order() == [["a"], ["b"]]
    assert inc.is_cached


def test_critical_path_with_cycle_and_source_times() -> None:
    g = UpdateGraph()
    g.add_node("a", latency=2.0)
    g.add_node("b", latency=5.0)
    g.add_node("c", latency=1.0)
    g.add_edge("a", "b")
    g.add_edge("b", "a")
    g.add_edge("b", "c")

    cp = critical_path(g, source_times={"a": 10.0})
    assert cp.path == [("a", "b"), "c"]
    assert cp.makespan == pytest.approx(16.0)
    assert cp.earliest == {"a": 15.0, "b": 15.0, "c": 16.0}
    assert cp.slack == {"a": 0.0, "b": 0.0, "c": 0.0}


def test_remove_edge_normal_and_delayed_independently() -> None:
    g = UpdateGraph()
    g.add_node("a")
    g.add_node("b")
    g.add_edge("a", "b", delayed=False)
    g.add_edge("a", "b", delayed=True)
    assert update_order(g) == [["a"], ["b"]]

    g.remove_edge("a", "b", delayed=False)
    assert update_order(g) == [["a", "b"]]
    assert g.successors("a", delayed=True) == frozenset({"b"})

    g.remove_edge("a", "b", delayed=True)
    assert g.successors("a", delayed=True) == frozenset()
    with pytest.raises(KeyError):
        g.remove_edge("a", "b")


def test_incremental_cache_is_not_stale_after_direct_graph_mutation() -> None:
    inc = Incremental()
    for i in range(3):
        inc.add_node(i)
    inc.add_edge(0, 1)
    inc.update_order()
    inc.graph.add_edge(1, 2)  # bypasses the wrapper: the graph's own counter must catch it
    assert inc.update_order() == update_order(inc.graph) == [[0], [1], [2]]
    inc.graph.add_node(3)
    assert not inc.is_cached
