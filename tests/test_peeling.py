import numpy as np
import pytest

from src.generator import from_edges, random_hypergraph
from src.heuristics import cascade_size
from src.peeling import (PeelState, PyGraph, core_numpy, peel, peel_graph,
                         reference_core, stash_edge)


def check_all(g):
    rep = peel_graph(g)
    ref = reference_core(g.m, g.edges.tolist())
    mask, _ = core_numpy(g)
    assert set(rep.core_edges) == ref == set(np.flatnonzero(mask).tolist())
    assert rep.n_removed + rep.core_size == g.n
    assert rep.fully_peelable == (len(ref) == 0)
    # every core vertex has core-degree >= 2 and the core vertex set is exact
    deg = {}
    for e in rep.core_edges:
        for u in g.edges[e]:
            deg[int(u)] = deg.get(int(u), 0) + 1
    assert all(k >= 2 for k in deg.values())
    assert sorted(deg) == rep.core_vertices
    return rep


def test_empty_graph():
    g = from_edges(5, [], d=2)
    rep = check_all(g)
    assert rep.fully_peelable and rep.core_size == 0
    g0 = from_edges(0, [], d=3)
    assert peel_graph(g0).fully_peelable


def test_tree_peelable():
    rng = np.random.default_rng(0)
    m = 40
    edges = [(i, int(rng.integers(0, i))) for i in range(1, m)]  # random recursive tree
    rep = check_all(from_edges(m, edges))
    assert rep.fully_peelable and rep.n_removed == m - 1


def test_simple_cycle():
    L = 10
    rep = check_all(from_edges(L, [(i, (i + 1) % L) for i in range(L)]))
    assert rep.core_size == L and rep.n_removed == 0 and len(rep.core_vertices) == L


def test_double_edge_is_core():
    rep = check_all(from_edges(2, [(0, 1), (0, 1)]))
    assert rep.core_size == 2


def test_disconnected_and_isolated():
    # cycle on 0..4, pendant path 4-5-6, separate tree 7-8-9, isolated 10..14
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (4, 5), (5, 6), (7, 8), (8, 9)]
    rep = check_all(from_edges(15, edges))
    assert set(rep.core_edges) == {0, 1, 2, 3, 4}
    assert rep.core_vertices == [0, 1, 2, 3, 4]


def test_small_3uniform():
    # two copies of the same triple: every vertex degree 2 -> 2-core
    rep = check_all(from_edges(3, [(0, 1, 2), (0, 1, 2)]))
    assert rep.core_size == 2
    # a single extra edge hanging off is peeled
    rep = check_all(from_edges(6, [(0, 1, 2), (0, 1, 2), (2, 3, 4), (4, 5, 0)]))
    assert set(rep.core_edges) == {0, 1}
    # Fano plane: 7 vertices, 7 triples, every vertex degree 3 -> whole graph is core
    fano = [(0, 1, 2), (0, 3, 4), (0, 5, 6), (1, 3, 5), (1, 4, 6), (2, 3, 6), (2, 4, 5)]
    assert check_all(from_edges(7, fano)).core_size == 7


def wheel_hypergraph(L):
    """3-uniform 'cycle' e_i = (a_i, a_{i+1}, hub): a_i have degree 2, hub degree L."""
    return from_edges(L + 1, [(i, (i + 1) % L, L) for i in range(L)])


def test_large_cascade():
    L = 50
    g = wheel_hypergraph(L)
    assert check_all(g).core_size == L
    pg = PyGraph(g)
    st = PeelState.fresh(pg)
    peel(st)
    snap = (list(st.deg), bytes(st.alive))
    c, _ = cascade_size(st, 0)
    assert c == L - 1
    assert (list(st.deg), bytes(st.alive)) == snap   # simulation did not mutate
    rem = peel(st, stash_edge(st, 0))
    assert len(rem) == L - 1 and st.n_alive == 0
    assert peel_graph(g, removed_edges=[17]).fully_peelable


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("seed", range(40))
def test_random_against_reference(d, seed):
    m = 12 + seed % 7
    n = int(m * (0.4 + 0.05 * seed))
    check_all(random_hypergraph(m, n, d, 1000 * d + seed))


def test_graph_not_mutated_across_runs():
    g = random_hypergraph(200, 180, 3, 9)
    before = g.edges.copy()
    r1 = peel_graph(g)
    r2 = peel_graph(g)
    assert np.array_equal(before, g.edges)
    assert r1.core_edges == r2.core_edges and r1.ops == r2.ops


def test_state_copy_independent():
    g = random_hypergraph(200, 180, 3, 9)
    pg = PyGraph(g)
    st = PeelState.fresh(pg)
    peel(st)
    cp = st.copy()
    if st.n_alive:
        e = st.active_edges()[0]
        peel(cp, stash_edge(cp, e))
        assert st.alive[e] == 1 and cp.alive[e] == 0


def test_peel_order_independence():
    # stashing then peeling equals peeling the graph with the edges deleted up front
    g = random_hypergraph(300, 260, 3, 21)
    pg = PyGraph(g)
    st = PeelState.fresh(pg)
    peel(st)
    rm = st.active_edges()[:5]
    for e in rm:
        peel(st, stash_edge(st, e))
    assert set(st.active_edges()) == set(peel_graph(g, removed_edges=rm).core_edges)
    sub = [tuple(r) for i, r in enumerate(g.edges.tolist()) if i not in set(rm)]
    assert len(reference_core(g.m, sub)) == len(st.active_edges())
