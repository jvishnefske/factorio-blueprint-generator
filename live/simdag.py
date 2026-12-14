"""Pure, game-free dependency graph and topological scheduler for simulator updates.

Orders entity updates upstream-before-downstream within each simulation step:

- Normal edge ``src -> dst``: ``dst`` must update after ``src`` in the same step.
- Delayed edge ``src -> dst``: ``dst`` reads ``src``'s state from the previous
  step; it does not constrain same-step order and breaks cycles.
- Cycles of normal edges (including a normal self-loop) collapse into a single
  sorted tuple element, signalling the caller to run that group with a one-step
  delay.

Node IDs may be ``int`` or ``str``, but must not be mixed within one graph. All
outputs are deterministic and independent of insertion order or ``PYTHONHASHSEED``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from graphlib import TopologicalSorter
from typing import TypeAlias

NodeId: TypeAlias = int | str
LayerItem: TypeAlias = NodeId | tuple[NodeId, ...]


class UpdateGraph:
    """Directed dependency graph with per-node latencies and optional delayed edges.

    Node IDs must be homogeneous within a graph (all ``int`` or all ``str``).
    """

    def __init__(self) -> None:
        self._version = 0  # bumped by every mutation, so caches can never go stale
        self._latencies: dict[NodeId, float] = {}
        self._edges: dict[NodeId, set[NodeId]] = {}
        self._preds: dict[NodeId, set[NodeId]] = {}
        self._delayed_edges: dict[NodeId, set[NodeId]] = {}
        self._delayed_preds: dict[NodeId, set[NodeId]] = {}

    def __len__(self) -> int:
        return len(self._latencies)

    @property
    def version(self) -> int:
        """Mutation counter: changes whenever a node, edge or latency changes."""
        return self._version

    def __contains__(self, node_id: object) -> bool:
        return node_id in self._latencies

    @property
    def nodes(self) -> tuple[NodeId, ...]:
        """All node IDs in deterministic ascending order."""
        return tuple(sorted(self._latencies))

    def latency(self, id: NodeId) -> float:
        return self._latencies[id]

    def successors(self, id: NodeId, *, delayed: bool = False) -> frozenset[NodeId]:
        return frozenset(self._delayed_edges[id] if delayed else self._edges[id])

    def predecessors(self, id: NodeId, *, delayed: bool = False) -> frozenset[NodeId]:
        return frozenset(self._delayed_preds[id] if delayed else self._preds[id])

    def add_node(self, id: NodeId, latency: float = 0.0) -> None:
        """Add node ``id`` with finite non-negative ``latency`` (or update its latency)."""
        val = float(latency)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"latency must be finite and non-negative, got {latency!r}")
        self._version += 1
        self._latencies[id] = val
        for table in (self._edges, self._preds, self._delayed_edges, self._delayed_preds):
            table.setdefault(id, set())

    def remove_node(self, id: NodeId) -> None:
        """Remove node ``id`` and all incident edges (raises ``KeyError`` if absent)."""
        if id not in self._latencies:
            raise KeyError(id)
        self._version += 1
        del self._latencies[id]
        for out_map, in_map in (
            (self._edges, self._preds),
            (self._delayed_edges, self._delayed_preds),
        ):
            for dst in out_map.pop(id):
                if dst != id:
                    in_map[dst].discard(id)
            for src in in_map.pop(id):
                if src != id:
                    out_map[src].discard(id)

    def add_edge(self, src: NodeId, dst: NodeId, delayed: bool = False) -> None:
        """Add edge ``src -> dst``; raises ``KeyError`` if either endpoint is unknown."""
        if src not in self._latencies:
            raise KeyError(src)
        if dst not in self._latencies:
            raise KeyError(dst)
        out_map, in_map = (
            (self._delayed_edges, self._delayed_preds) if delayed else (self._edges, self._preds)
        )
        self._version += 1
        out_map[src].add(dst)
        in_map[dst].add(src)

    def remove_edge(self, src: NodeId, dst: NodeId, delayed: bool | None = None) -> None:
        """Remove edge ``src -> dst`` (normal, delayed, or either when ``delayed=None``)."""
        if src not in self._latencies:
            raise KeyError(src)
        if dst not in self._latencies:
            raise KeyError(dst)
        removed = False
        if delayed is not True and dst in self._edges[src]:
            self._edges[src].remove(dst)
            self._preds[dst].remove(src)
            removed = True
        if delayed is not False and dst in self._delayed_edges[src]:
            self._delayed_edges[src].remove(dst)
            self._delayed_preds[dst].remove(src)
            removed = True
        if not removed:
            raise KeyError((src, dst))
        self._version += 1


def _tarjan_scc(graph: UpdateGraph) -> tuple[list[NodeId], list[list[int]], list[list[int]]]:
    """Iterative Tarjan SCC over normal edges; components sorted by smallest member."""
    nodes = sorted(graph._latencies)
    n = len(nodes)
    if n == 0:
        return nodes, [], []

    node_to_idx = {node: i for i, node in enumerate(nodes)}
    edges = graph._edges
    adj: list[list[int]] = [[node_to_idx[dst] for dst in edges[node]] for node in nodes]

    index = [-1] * n
    lowlink = [0] * n
    on_stack = [False] * n
    tarjan_stack: list[int] = []
    next_index = 0
    components: list[list[int]] = []

    for start in range(n):
        if index[start] != -1:
            continue
        index[start] = lowlink[start] = next_index
        next_index += 1
        tarjan_stack.append(start)
        on_stack[start] = True
        stack_node = [start]
        stack_pos = [0]

        while stack_node:
            v = stack_node[-1]
            pos = stack_pos[-1]
            neighbors = adj[v]
            if pos < len(neighbors):
                stack_pos[-1] = pos + 1
                w = neighbors[pos]
                if index[w] == -1:
                    index[w] = lowlink[w] = next_index
                    next_index += 1
                    tarjan_stack.append(w)
                    on_stack[w] = True
                    stack_node.append(w)
                    stack_pos.append(0)
                elif on_stack[w] and index[w] < lowlink[v]:
                    lowlink[v] = index[w]
            else:
                stack_node.pop()
                stack_pos.pop()
                if stack_node and lowlink[v] < lowlink[stack_node[-1]]:
                    lowlink[stack_node[-1]] = lowlink[v]
                if lowlink[v] == index[v]:
                    comp: list[int] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack[w] = False
                        comp.append(w)
                        if w == v:
                            break
                    if len(comp) > 1:
                        comp.sort()
                    components.append(comp)

    components.sort(key=lambda c: c[0])
    return nodes, adj, components


def strongly_connected(graph: UpdateGraph) -> list[tuple[NodeId, ...]]:
    """Strongly connected components of ``graph``'s normal edges (iterative Tarjan)."""
    nodes, _, components = _tarjan_scc(graph)
    return [tuple(nodes[i] for i in comp) for comp in components]


def _component_items(
    graph: UpdateGraph, nodes: list[NodeId], components: list[list[int]]
) -> tuple[list[LayerItem], list[int]]:
    """Build condensation ``LayerItem`` per SCC and node-index -> component-id map."""
    items: list[LayerItem] = []
    cid_of = [0] * len(nodes)
    edges = graph._edges
    for cid, comp in enumerate(components):
        for idx in comp:
            cid_of[idx] = cid
        if len(comp) > 1:
            items.append(tuple(nodes[i] for i in comp))
        else:
            node = nodes[comp[0]]
            items.append((node,) if node in edges[node] else node)
    return items, cid_of


def update_order(graph: UpdateGraph) -> list[list[LayerItem]]:
    """Return deterministic parallel update layers via ``graphlib.TopologicalSorter``."""
    nodes, adj, components = _tarjan_scc(graph)
    if not components:
        return []

    items, cid_of = _component_items(graph, nodes, components)
    ts: TopologicalSorter[int] = TopologicalSorter()
    for cid in range(len(components)):
        ts.add(cid)
    for u_idx, neighbors in enumerate(adj):
        u_cid = cid_of[u_idx]
        for v_idx in neighbors:
            v_cid = cid_of[v_idx]
            if u_cid != v_cid:
                ts.add(v_cid, u_cid)

    ts.prepare()
    layers: list[list[LayerItem]] = []
    while ts.is_active():
        ready = ts.get_ready()
        ordered = sorted(ready) if len(ready) > 1 else ready
        layers.append([items[cid] for cid in ordered])
        ts.done(*ready)
    return layers


@dataclass(frozen=True)
class CriticalPathResult:
    """Longest-path timing analysis over the condensation DAG."""

    path: list[LayerItem]
    makespan: float
    earliest: dict[NodeId, float]
    slack: dict[NodeId, float]


def critical_path(
    graph: UpdateGraph, source_times: Mapping[NodeId, float] | None = None
) -> CriticalPathResult:
    """Longest-path times, critical predecessor chain, and per-node slack."""
    if source_times is not None:
        for node in source_times:
            if node not in graph:
                raise KeyError(node)

    nodes, adj, components = _tarjan_scc(graph)
    if not components:
        return CriticalPathResult(path=[], makespan=0.0, earliest={}, slack={})

    items, cid_of = _component_items(graph, nodes, components)
    num_comps = len(components)
    comp_latency = [max(graph._latencies[nodes[i]] for i in comp) for comp in components]
    comp_preds: list[set[int]] = [set() for _ in range(num_comps)]
    comp_succs: list[set[int]] = [set() for _ in range(num_comps)]
    for u_idx, neighbors in enumerate(adj):
        u_cid = cid_of[u_idx]
        for v_idx in neighbors:
            v_cid = cid_of[v_idx]
            if u_cid != v_cid:
                comp_preds[v_cid].add(u_cid)
                comp_succs[u_cid].add(v_cid)

    ts: TopologicalSorter[int] = TopologicalSorter()
    for cid, preds in enumerate(comp_preds):
        ts.add(cid, *preds)
    topo = list(ts.static_order())

    ef = [0.0] * num_comps
    best_pred: list[int | None] = [None] * num_comps
    for cid in topo:
        best_p: int | None = None
        best_t = float("-inf")
        for p in comp_preds[cid]:
            t = ef[p]
            if t > best_t or (t == best_t and (best_p is None or p < best_p)):
                best_t, best_p = t, p

        base: float | None = None
        if source_times:
            bases = [
                float(source_times[nodes[i]]) for i in components[cid] if nodes[i] in source_times
            ]
            if bases:
                base = max(bases)

        if best_p is not None and (base is None or best_t >= base):
            start, best_pred[cid] = best_t, best_p
        else:
            start, best_pred[cid] = (base if base is not None else 0.0), None
        ef[cid] = start + comp_latency[cid]

    latest_cid = 0
    for cid in range(1, num_comps):
        if ef[cid] > ef[latest_cid]:
            latest_cid = cid
    makespan = ef[latest_cid]

    lf = [makespan] * num_comps
    ls = [0.0] * num_comps
    for cid in reversed(topo):
        if comp_succs[cid]:
            lf[cid] = min(ls[s] for s in comp_succs[cid])
        ls[cid] = lf[cid] - comp_latency[cid]

    chain_cids: list[int] = []
    cur: int | None = latest_cid
    while cur is not None:
        chain_cids.append(cur)
        cur = best_pred[cur]
    chain_cids.reverse()

    earliest_map: dict[NodeId, float] = {}
    slack_map: dict[NodeId, float] = {}
    for cid, comp in enumerate(components):
        finish, comp_slack = ef[cid], max(0.0, lf[cid] - ef[cid])
        for idx in comp:
            node = nodes[idx]
            earliest_map[node] = finish
            slack_map[node] = comp_slack

    return CriticalPathResult(
        path=[items[cid] for cid in chain_cids],
        makespan=makespan,
        earliest={node: earliest_map[node] for node in nodes},
        slack={node: slack_map[node] for node in nodes},
    )


def earliest_completion(
    graph: UpdateGraph, source_times: Mapping[NodeId, float] | None = None
) -> dict[NodeId, float]:
    """Earliest completion time per node over the condensation DAG."""
    return critical_path(graph, source_times=source_times).earliest


class Incremental:
    """Versioned wrapper around ``UpdateGraph`` with lazy cached ``update_order``."""

    def __init__(self, graph: UpdateGraph | None = None) -> None:
        self.graph: UpdateGraph = graph if graph is not None else UpdateGraph()
        self._base: int = self.graph.version  # `version` counts changes since wrapping
        self._forced: int = 0  # explicit invalidate() calls
        self._cached_order: list[list[LayerItem]] | None = None
        self._cached_key: tuple[int, int] = (-1, -1)

    @property
    def version(self) -> int:
        return self.graph.version - self._base + self._forced

    @property
    def is_cached(self) -> bool:
        # Keyed on the graph's own mutation counter, so changing ``self.graph``
        # directly (it is public) can never leave a stale order behind.
        return self._cached_order is not None and self._cached_key == self._key()

    def _key(self) -> tuple[int, int]:
        return (id(self.graph), self.graph.version + self._forced)

    def _bump(self) -> None:
        self._forced += 1
        self._cached_order = None

    def invalidate(self) -> None:
        self._bump()

    def add_node(self, id: NodeId, latency: float = 0.0) -> None:
        self.graph.add_node(id, latency=latency)

    def remove_node(self, id: NodeId) -> None:
        self.graph.remove_node(id)

    def add_edge(self, src: NodeId, dst: NodeId, delayed: bool = False) -> None:
        self.graph.add_edge(src, dst, delayed=delayed)

    def remove_edge(self, src: NodeId, dst: NodeId, delayed: bool | None = None) -> None:
        self.graph.remove_edge(src, dst, delayed=delayed)

    def update_order(self) -> list[list[LayerItem]]:
        """Return cached ``update_order``, recomputing lazily when invalidated."""
        if not self.is_cached:
            self._cached_order = update_order(self.graph)
            self._cached_key = self._key()
        assert self._cached_order is not None
        return self._cached_order
