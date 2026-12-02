"""Stash-selection heuristics for k = 2 peeling.

Common loop (``run_stash``):
    peel the graph; while the residual 2-core is non-empty:
        choose an active core edge e with a *selector*,
        stash (delete) e, re-peel from e's endpoints.
The stash is the sequence of chosen edges.  Every edge chosen is in the current
core (edges outside the core are already peeled, so stashing them is useless).

Selectors
---------
* ``RandomSelector``        – Algorithm A: uniform random active core edge.
* ``Degree2Selector``       – Algorithm B: maximise S(e) = #{v in e : deg(v) = 2},
                              random tie-break.  Scores are maintained
                              incrementally in buckets (only edges touching a
                              vertex whose degree changed are re-scored).
* ``Degree2NaiveSelector``  – Algorithm B recomputed from scratch each step
                              (reference implementation, used by tests/timing).
* ``CascadeSelector``       – Algorithm C: for each candidate e, simulate
                              "delete e and peel" on a copy-free overlay and
                              let C(e) = #additional edges removed.  Choose
                              argmax C, random tie-break.  ``budget=None`` means
                              every active edge is a candidate (full search);
                              ``budget=B`` evaluates B uniformly random distinct
                              candidates.  ``prune_zero=True`` skips candidates
                              with S(e)=0, which provably have C(e)=0 (see
                              ANALYSIS.md); this does not change the choice
                              distribution when some S(e)>0.

All work done by selectors (including simulated cascades of rejected
candidates) is counted in ``ops`` and included in the timed stash phase.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

from .peeling import PeelState, PyGraph, peel, stash_edge


class IndexedSet:
    """Set with O(1) add/remove/uniform random element."""
    __slots__ = ("items", "pos")

    def __init__(self, it=()):
        self.items = []
        self.pos = {}
        for x in it:
            self.add(x)

    def add(self, x):
        if x not in self.pos:
            self.pos[x] = len(self.items)
            self.items.append(x)

    def remove(self, x):
        i = self.pos.pop(x)
        last = self.items.pop()
        if i < len(self.items):
            self.items[i] = last
            self.pos[last] = i

    def discard(self, x):
        if x in self.pos:
            self.remove(x)

    def choice(self, rnd: random.Random):
        return self.items[rnd.randrange(len(self.items))]

    def __len__(self):
        return len(self.items)

    def __contains__(self, x):
        return x in self.pos

    def __iter__(self):
        return iter(self.items)


def degree2_score(state: PeelState, e: int) -> int:
    deg = state.deg
    return sum(1 for u in state.pg.edges[e] if deg[u] == 2)


def cascade_size(state: PeelState, e: int) -> tuple[int, int]:
    """C(e): number of edges (other than e) removed by peeling after deleting e.
    Read-only w.r.t. ``state`` (uses a local degree overlay).  Returns
    (C(e), adjacency scans performed)."""
    deg, alive = state.deg, state.alive
    edges, adj = state.pg.edges, state.pg.adj
    over = {}
    dead = {e}
    q = []
    for u in edges[e]:
        k = deg[u] - 1
        over[u] = k
        if k == 1:
            q.append(u)
    cnt = 0
    scans = 0
    while q:
        v = q.pop()
        if over[v] != 1:
            continue
        for f in adj[v]:
            scans += 1
            if alive[f] and f not in dead:
                break
        dead.add(f)
        cnt += 1
        for u in edges[f]:
            k = over.get(u, deg[u]) - 1
            over[u] = k
            if k == 1:
                q.append(u)
    return cnt, scans


class Selector:
    name = "base"

    def __init__(self):
        self.ops = {}

    def init(self, st: PeelState, active: IndexedSet, rnd: random.Random):
        pass

    def choose(self, st: PeelState, active: IndexedSet, rnd: random.Random) -> int:
        raise NotImplementedError

    def update(self, st: PeelState, removed: list):
        pass


class RandomSelector(Selector):
    name = "random"

    def choose(self, st, active, rnd):
        return active.choice(rnd)


class Degree2NaiveSelector(Selector):
    name = "degree2_naive"

    def __init__(self):
        super().__init__()
        self.ops = {"score_evals": 0}

    def choose(self, st, active, rnd):
        best, ties = -1, []
        for e in active:
            s = degree2_score(st, e)
            if s > best:
                best, ties = s, [e]
            elif s == best:
                ties.append(e)
        self.ops["score_evals"] += len(active)
        self.last_best = best
        return ties[rnd.randrange(len(ties))]


class Degree2Selector(Selector):
    """Incremental bucket implementation of the degree-2 rule."""
    name = "degree2"

    def __init__(self):
        super().__init__()
        self.ops = {"score_evals": 0}

    def init(self, st, active, rnd):
        d = st.pg.d
        self.buckets = [IndexedSet() for _ in range(d + 1)]
        self.score = {}
        for e in active:
            s = degree2_score(st, e)
            self.score[e] = s
            self.buckets[s].add(e)
        self.ops["score_evals"] += len(active)

    def choose(self, st, active, rnd):
        for s in range(len(self.buckets) - 1, -1, -1):
            b = self.buckets[s]
            if len(b):
                self.last_best = s
                return b.choice(rnd)
        raise RuntimeError("no active edges")

    def update(self, st, removed):
        edges, adj, alive = st.pg.edges, st.pg.adj, st.alive
        touched = set()
        for e in removed:
            s = self.score.pop(e, None)
            if s is not None:
                self.buckets[s].remove(e)
            touched.update(edges[e])
        evals = 0
        for u in touched:
            for f in adj[u]:
                if alive[f]:
                    s_new = degree2_score(st, f)
                    evals += 1
                    s_old = self.score[f]
                    if s_new != s_old:
                        self.buckets[s_old].remove(f)
                        self.buckets[s_new].add(f)
                        self.score[f] = s_new
        self.ops["score_evals"] += evals


class CascadeSelector(Selector):
    def __init__(self, budget: int | None = None, prune_zero: bool = False):
        super().__init__()
        self.budget = budget
        self.prune_zero = prune_zero
        if budget is None:
            self.name = "cascade_pruned" if prune_zero else "cascade_full"
        else:
            self.name = f"cascade_s{budget}"
        self.ops = {"candidates": 0, "sim_edge_removals": 0, "sim_adj_scans": 0}

    def choose(self, st, active, rnd):
        if self.budget is None or self.budget >= len(active):
            cands = active.items
        else:
            cands = rnd.sample(active.items, self.budget)
        if self.prune_zero:
            pruned = [e for e in cands if degree2_score(st, e) > 0]
            self.ops["sim_adj_scans"] += len(cands)  # score checks
            if pruned:
                cands = pruned
            else:  # every candidate has C = 0; all tie
                self.last_best = 0
                return cands[rnd.randrange(len(cands))]
        best, ties = -1, []
        rem = scans = 0
        for e in cands:
            c, sc = cascade_size(st, e)
            rem += c
            scans += sc
            if c > best:
                best, ties = c, [e]
            elif c == best:
                ties.append(e)
        self.ops["candidates"] += len(cands)
        self.ops["sim_edge_removals"] += rem
        self.ops["sim_adj_scans"] += scans
        self.last_best = best
        return ties[rnd.randrange(len(ties))]


def make_selector(name: str) -> Selector:
    if name == "random":
        return RandomSelector()
    if name == "degree2":
        return Degree2Selector()
    if name == "degree2_naive":
        return Degree2NaiveSelector()
    if name == "cascade_full":
        return CascadeSelector(None)
    if name == "cascade_pruned":
        return CascadeSelector(None, prune_zero=True)
    if name.startswith("cascade_s"):
        return CascadeSelector(int(name[len("cascade_s"):]))
    raise ValueError(name)


@dataclass
class StashResult:
    heuristic: str
    stash: list                 # stashed edge ids, in order
    stash_size: int
    initial_core_edges: int
    initial_core_vertices: int
    completed: bool             # True iff the graph became fully peelable
    timed_out: bool
    t_initial_peel: float       # seconds
    t_stash_phase: float        # seconds, includes ALL candidate evaluation
    ops: dict = field(default_factory=dict)
    verified: bool | None = None


def run_stash(pg: PyGraph, selector: Selector | str, seed: int,
              time_limit: float | None = None, max_stash: int | None = None,
              verify: bool = True) -> StashResult:
    """Run the peel-and-stash loop.  ``seed`` drives the selector's randomness
    only (the graph is fixed), so paired comparisons on one graph are possible."""
    if isinstance(selector, str):
        selector = make_selector(selector)
    rnd = random.Random(seed)
    t0 = time.perf_counter()
    st = PeelState.fresh(pg)
    peel(st)
    t1 = time.perf_counter()
    core0 = st.active_edges()
    nv0 = sum(1 for k in st.deg if k > 0)
    active = IndexedSet(core0)
    selector.init(st, active, rnd)
    stash = []
    timed_out = False
    while len(active):
        if max_stash is not None and len(stash) >= max_stash:
            timed_out = True
            break
        if time_limit is not None and time.perf_counter() - t1 > time_limit:
            timed_out = True
            break
        e = selector.choose(st, active, rnd)
        stash.append(e)
        q = stash_edge(st, e)
        removed = peel(st, q)
        active.remove(e)
        for f in removed:
            active.remove(f)
        selector.update(st, [e] + removed)
    t2 = time.perf_counter()
    ops = {"peel_" + k: v for k, v in st.ops.items()}
    ops.update(selector.ops)
    res = StashResult(heuristic=selector.name, stash=stash, stash_size=len(stash),
                      initial_core_edges=len(core0), initial_core_vertices=nv0,
                      completed=(len(active) == 0), timed_out=timed_out,
                      t_initial_peel=t1 - t0, t_stash_phase=t2 - t1, ops=ops)
    if verify and res.completed:
        from .peeling import peel_graph
        res.verified = peel_graph(pg, removed_edges=stash).fully_peelable
        if not res.verified:  # pragma: no cover
            raise AssertionError("stash failed independent verification")
    return res
