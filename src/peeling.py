"""k = 2 peeling of hypergraphs.

Three independent implementations:

* ``peel`` / ``peel_graph``: the main queue-based algorithm.  Vertex degrees
  (number of *active* incident edges), an active-edge indicator and a LIFO
  queue of degree-1 vertices.  Popping a vertex v with deg(v) == 1 removes its
  unique active edge and decrements the degrees of that edge's vertices.
  Degree-0 vertices have no edges and are trivially "peeled".  Runs in
  O(sum of degrees) = O(n d) total, because a vertex's degree only decreases,
  so it reaches 1 (and is queued) at most once.
* ``reference_core``: a deliberately naive fixpoint loop (recompute all
  degrees from scratch, delete every edge touching a degree-<2 vertex,
  repeat).  Used only for cross-checking on small inputs.
* ``core_numpy``: vectorised "parallel rounds" peeling (all degree-<2 vertices
  removed per round) used for the large Experiment-1 sweep.

The 2-core is unique and independent of the removal order, so all three must
return the same set of surviving edges; the tests check this.

No function here mutates a ``Hypergraph``.  Mutable per-run state lives in
``PeelState`` objects, which are created fresh (or copied) per trial.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .generator import Hypergraph


class PyGraph:
    """Pure-Python view (tuples / lists) of a Hypergraph for fast scalar loops.
    Built once per graph and shared read-only by all algorithms."""

    __slots__ = ("m", "n", "d", "edges", "adj", "deg0")

    def __init__(self, g: Hypergraph):
        self.m = g.m
        self.n = g.n
        self.d = g.d
        self.edges = [tuple(r) for r in g.edges.tolist()]
        ptr = g.inc_ptr.tolist()
        idx = g.inc_idx.tolist()
        self.adj = [tuple(idx[ptr[v]:ptr[v + 1]]) for v in range(g.m)]
        self.deg0 = [ptr[v + 1] - ptr[v] for v in range(g.m)]


@dataclass
class PeelState:
    """Mutable peeling state for one run on one graph."""
    pg: PyGraph
    deg: list
    alive: bytearray
    n_alive: int
    ops: dict = field(default_factory=lambda: {"edge_removals": 0, "adj_scans": 0})

    @classmethod
    def fresh(cls, pg: PyGraph) -> "PeelState":
        return cls(pg=pg, deg=list(pg.deg0), alive=bytearray(b"\x01") * pg.n, n_alive=pg.n)

    def copy(self) -> "PeelState":
        return PeelState(pg=self.pg, deg=list(self.deg), alive=bytearray(self.alive),
                         n_alive=self.n_alive, ops=dict(self.ops))

    def active_edges(self) -> list:
        a = self.alive
        return [e for e in range(self.pg.n) if a[e]]

    def core_vertices(self) -> list:
        return [v for v, k in enumerate(self.deg) if k > 0]


def peel(state: PeelState, queue: list | None = None) -> list:
    """Peel to the fixpoint.  ``queue`` holds candidate vertices (stale entries
    are fine).  If None, all vertices currently of degree 1 are used.
    Returns the list of edge ids removed by this call (in removal order)."""
    deg, alive = state.deg, state.alive
    edges, adj = state.pg.edges, state.pg.adj
    if queue is None:
        queue = [v for v, k in enumerate(deg) if k == 1]
    removed = []
    scans = 0
    while queue:
        v = queue.pop()
        if deg[v] != 1:
            continue
        for e in adj[v]:
            scans += 1
            if alive[e]:
                break
        else:  # pragma: no cover - would indicate corrupted degrees
            raise RuntimeError("degree/alive mismatch")
        alive[e] = 0
        removed.append(e)
        for u in edges[e]:
            k = deg[u] - 1
            deg[u] = k
            if k == 1:
                queue.append(u)
    state.n_alive -= len(removed)
    state.ops["edge_removals"] += len(removed)
    state.ops["adj_scans"] += scans
    return removed


def stash_edge(state: PeelState, e: int) -> list:
    """Remove edge e (not by peeling).  Returns vertices that became degree 1."""
    if not state.alive[e]:
        raise ValueError(f"edge {e} is not active")
    state.alive[e] = 0
    state.n_alive -= 1
    q = []
    deg = state.deg
    for u in state.pg.edges[e]:
        deg[u] -= 1
        if deg[u] == 1:
            q.append(u)
    return q


@dataclass
class PeelReport:
    fully_peelable: bool
    core_edges: list          # edge ids of the remaining 2-core
    core_vertices: list       # vertex ids with degree >= 2 in the core
    core_size: int            # number of core edges
    n_removed: int            # edges removed by peeling
    ops: dict
    state: PeelState


def peel_graph(g: Hypergraph | PyGraph, removed_edges=()) -> PeelReport:
    """Peel a graph (optionally after deleting ``removed_edges``) from scratch."""
    pg = g if isinstance(g, PyGraph) else PyGraph(g)
    st = PeelState.fresh(pg)
    q = []
    for e in removed_edges:
        q.extend(stash_edge(st, e))
    q.extend(v for v, k in enumerate(st.deg) if k == 1)
    rem = peel(st, q)
    core = st.active_edges()
    return PeelReport(fully_peelable=(len(core) == 0), core_edges=core,
                      core_vertices=st.core_vertices(), core_size=len(core),
                      n_removed=len(rem), ops=dict(st.ops), state=st)


# --------------------------------------------------------------------------
# Independent reference implementation (slow; for tests only)
# --------------------------------------------------------------------------
def reference_core(m: int, edges, k: int = 2) -> set:
    """Return the set of edge indices in the k-core, by naive fixpoint iteration."""
    edges = [tuple(e) for e in edges]
    active = set(range(len(edges)))
    while True:
        deg = [0] * m
        for e in active:
            for u in edges[e]:
                deg[u] += 1
        low = {v for v in range(m) if deg[v] < k}
        kill = {e for e in active if any(u in low for u in edges[e])}
        if not kill:
            return active
        active -= kill


def reference_is_peelable(m: int, edges) -> bool:
    return len(reference_core(m, edges)) == 0


# --------------------------------------------------------------------------
# Vectorised parallel-rounds peeling (for large Experiment-1 sweeps)
# --------------------------------------------------------------------------
def core_numpy(g: Hypergraph) -> tuple[np.ndarray, int]:
    """Return (boolean active-edge mask of the 2-core, number of rounds)."""
    E = g.edges
    alive = np.ones(g.n, dtype=bool)
    deg = np.bincount(E.reshape(-1), minlength=g.m)
    rounds = 0
    while True:
        low = deg < 2
        kill = alive & low[E].any(axis=1)
        if not kill.any():
            return alive, rounds
        rounds += 1
        alive &= ~kill
        deg -= np.bincount(E[kill].reshape(-1), minlength=g.m)
