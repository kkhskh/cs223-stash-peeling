"""Exact and certified bounds for the minimum k=2 edge stash.

Facts used (proved in ANALYSIS.md, checked by tests):

(F1) Core reduction.  For any edge set S, core(G - S) = core(core(G) - S).
     Hence a minimum stash can be taken inside the 2-core of G, and
     opt(G) = opt(core(G)).
(F2) Component decomposition.  Stashing/peeling in one connected component of
     the core never changes degrees in another, so
     opt(core) = sum over components C of opt(C).
(F3) Counting lower bound.  If H is a non-empty d-uniform hypergraph with
     empty 2-core, then |E(H)| <= |V(H)| - (d-1) * (#components of H with an
     edge): assign each edge to the vertex whose peeling removed it (distinct
     vertices), and the last-peeled edge of each component leaves its d-1 other
     vertices unassigned.  For a non-empty core component C with E_C edges
     and V_C vertices, this gives
         opt(C) >= LB_C := max(1, E_C - V_C + d - 1).
     For d = 2, LB_C = E_C - V_C + 1 is the cyclomatic number, which is exact.
(F4) d = 2: opt(G) = h(G) = |E| - |V| + c  (Mitzenmacher-Nathan, Sec. 3),
     with V = all m vertices and c counting isolated vertices as components.

(F5) Small-budget branch test for large components.  opt(C) <= 1 iff some
     single edge e has C(e) = |E_C| - 1 (its deletion peels everything).
     For opt(C) <= 2 it suffices to try pairs {e, f} with f in the residual core
     after deleting e: if f is not in core(C - e) then core(C - e - f) =
     core(C - e), so {e, f} works iff {e} does.  If singletons all fail, we may
     further assume e < f.  This decides opt(C) in {1, 2, >=3} exactly.

``exact_min_stash`` enumerates stash subsets of each core component in
increasing size (starting at LB_C, which is valid by F3) up to ``max_s``,
for components with at most ``max_edges`` edges, under a global budget of
``max_checks`` peelability checks.  If any component is unresolved the
result is UNKNOWN; only a *lower bound* is reported then, never an optimum.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

from .generator import Hypergraph
from .generator import from_edges
from .peeling import PeelState, PyGraph, peel, peel_graph, stash_edge


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        p = self.p
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[a] = b
            return True
        return False


def cyclomatic_number(m: int, edges) -> int:
    """h(G) = |E| - |V| + c for a (multi)graph with d = 2, V = all m vertices."""
    uf = UnionFind(m)
    c = m
    for (a, b) in edges:
        if uf.union(a, b):
            c -= 1
    return len(edges) - m + c


def core_components(edges, core_edge_ids) -> list[list[int]]:
    """Connected components (as lists of edge ids) of the sub-hypergraph
    formed by ``core_edge_ids``."""
    ids = list(core_edge_ids)
    if not ids:
        return []
    verts = {}
    for e in ids:
        for u in edges[e]:
            verts.setdefault(u, len(verts))
    uf = UnionFind(len(verts))
    for e in ids:
        vs = [verts[u] for u in edges[e]]
        for x in vs[1:]:
            uf.union(vs[0], x)
    comps = {}
    for e in ids:
        comps.setdefault(uf.find(verts[edges[e][0]]), []).append(e)
    return list(comps.values())


def component_lower_bound(edges, comp, d) -> int:
    vs = {u for e in comp for u in edges[e]}
    return max(1, len(comp) - len(vs) + d - 1)


def counting_lower_bound(edges, core_edge_ids, d) -> int:
    """Sum of LB_C over core components (F3).  0 iff the core is empty."""
    return sum(component_lower_bound(edges, c, d) for c in core_components(edges, core_edge_ids))


def small_peelable(edge_list) -> bool:
    """Peelability check for a small explicit list of edge tuples."""
    deg = {}
    inc = {}
    for i, e in enumerate(edge_list):
        for u in e:
            deg[u] = deg.get(u, 0) + 1
            inc.setdefault(u, []).append(i)
    alive = [True] * len(edge_list)
    q = [u for u, k in deg.items() if k == 1]
    left = len(edge_list)
    while q:
        v = q.pop()
        if deg[v] != 1:
            continue
        for i in inc[v]:
            if alive[i]:
                break
        alive[i] = False
        left -= 1
        for u in edge_list[i]:
            deg[u] -= 1
            if deg[u] == 1:
                q.append(u)
    return left == 0


def component_opt_upto2(edge_tuples, max_edges_single=3000, max_edges_pair=400):
    """Exact decision of opt in {1, 2, '>=3'} for one core component (F5).
    Returns (value, checks, proven_lb): value is 1, 2, 3 (meaning >= 3) or None
    if the component exceeds the size cap of the test that would be needed;
    proven_lb is a valid lower bound in every case (1, 2 or 3)."""
    from .heuristics import cascade_size
    E = len(edge_tuples)
    if E > max_edges_single:
        return None, 0, 1
    verts = {}
    for e in edge_tuples:
        for u in e:
            verts.setdefault(u, len(verts))
    pg = PyGraph(from_edges(len(verts), [[verts[u] for u in e] for e in edge_tuples]))
    st = PeelState.fresh(pg)
    peel(st)
    assert st.n_alive == E, "component must be a 2-core"
    checks = 0
    for e in range(E):
        checks += 1
        if cascade_size(st, e)[0] == E - 1:
            return 1, checks, 1
    if E > max_edges_pair:
        return None, checks, 2
    for e in range(E):
        cp = st.copy()
        peel(cp, stash_edge(cp, e))
        for f in cp.active_edges():
            if f < e:
                continue
            checks += 1
            if cascade_size(cp, f)[0] == cp.n_alive - 1:
                return 2, checks, 2
    return 3, checks, 3


@dataclass
class ExactResult:
    status: str                 # "EXACT" | "UNKNOWN" | "EMPTY_CORE"
    opt: int | None             # minimum stash size if status != UNKNOWN
    lower_bound: int            # always a valid lower bound on opt
    core_edges: int
    n_components: int
    largest_component: int
    checks: int
    reason: str = ""
    witness: list = field(default_factory=list)   # an optimal stash (edge ids) if EXACT (enumeration only)
    method: str = "enumeration"                   # "enumeration" or "enumeration+branch"


def exact_min_stash(g: Hypergraph | PyGraph, max_edges: int = 30, max_s: int = 4,
                    max_checks: int = 300_000, decompose: bool = True,
                    use_lower_bound: bool = True, branch: bool = False,
                    branch_single: int = 3000, branch_pair: int = 400) -> ExactResult:
    """See module docstring.  With ``branch=True``, components larger than
    ``max_edges`` are resolved by the exact small-budget test (F5) when their
    optimum is 1 or 2; if the test proves opt(C) >= 3 the lower bound is raised
    but the result is UNKNOWN."""
    pg = g if isinstance(g, PyGraph) else PyGraph(g)
    rep = peel_graph(pg)
    core = rep.core_edges
    d = pg.d
    if not core:
        return ExactResult("EMPTY_CORE", 0, 0, 0, 0, 0, 0)
    comps = core_components(pg.edges, core) if decompose else [core]
    lb_total = sum(component_lower_bound(pg.edges, c, d) for c in core_components(pg.edges, core))
    largest = max(len(c) for c in comps)
    checks = 0
    total = 0
    witness = []
    method = "enumeration"
    pending_unknown = None
    for comp in comps:
        start = component_lower_bound(pg.edges, comp, d) if (use_lower_bound and decompose) else 1
        if len(comp) > max_edges:
            if branch and decompose:
                val, c, plb = component_opt_upto2([pg.edges[e] for e in comp], branch_single, branch_pair)
                checks += c
                if val in (1, 2):
                    total += val
                    method = "enumeration+branch"
                    continue
                lb_total += max(0, plb - start)
                pending_unknown = (f"component with {len(comp)} edges: proven opt >= {plb}"
                                   + ("" if val == 3 else " (larger budgets not tested: size cap)"))
                continue
            return ExactResult("UNKNOWN", None, lb_total, len(core), len(comps), largest, checks,
                               reason=f"component with {len(comp)} > {max_edges} edges")
        if start > max_s:
            return ExactResult("UNKNOWN", None, lb_total, len(core), len(comps), largest, checks,
                               reason=f"component lower bound {start} > max_s={max_s}")
        found = None
        tuples = [pg.edges[e] for e in comp]
        idx = range(len(comp))
        for s in range(start, max_s + 1):
            for sub in combinations(idx, s):
                checks += 1
                if checks > max_checks:
                    return ExactResult("UNKNOWN", None, lb_total, len(core), len(comps), largest,
                                       checks, reason="check budget exhausted")
                ss = set(sub)
                if small_peelable([tuples[i] for i in idx if i not in ss]):
                    found = [comp[i] for i in sub]
                    break
            if found is not None:
                break
        if found is None:
            return ExactResult("UNKNOWN", None, lb_total, len(core), len(comps), largest, checks,
                               reason=f"no stash of size <= {max_s} in a component")
        total += len(found)
        witness.extend(found)
    if pending_unknown:
        return ExactResult("UNKNOWN", None, lb_total, len(core), len(comps), largest, checks,
                           reason=pending_unknown, method=method)
    return ExactResult("EXACT", total, lb_total, len(core), len(comps), largest, checks,
                       witness=witness, method=method)


def brute_force_min_stash(m: int, edges, max_s: int = 6) -> int | None:
    """Fully naive exact solver on the WHOLE graph (no core reduction, no
    decomposition, no lower bound), using the independent reference peeler.
    For tests on tiny instances only."""
    from .peeling import reference_is_peelable
    edges = [tuple(e) for e in edges]
    for s in range(0, max_s + 1):
        for sub in combinations(range(len(edges)), s):
            ss = set(sub)
            if reference_is_peelable(m, [edges[i] for i in range(len(edges)) if i not in ss]):
                return s
    return None
