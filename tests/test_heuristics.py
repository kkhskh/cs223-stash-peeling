import random

import pytest

from src.exact_solver import cyclomatic_number, exact_min_stash
from src.generator import from_edges, random_hypergraph, random_hypergraph_by_load
from src.heuristics import (CascadeSelector, Degree2Selector, IndexedSet, cascade_size,
                            degree2_score, make_selector, run_stash)
from src.peeling import PeelState, PyGraph, peel, peel_graph, stash_edge

ALL = ["random", "degree2", "degree2_naive", "cascade_full", "cascade_pruned",
       "cascade_s1", "cascade_s4", "cascade_s16"]


def test_indexed_set():
    s = IndexedSet(range(10))
    for x in [3, 9, 0]:
        s.remove(x)
    assert sorted(s) == [1, 2, 4, 5, 6, 7, 8] and 3 not in s and len(s) == 7
    r = random.Random(0)
    assert all(s.choice(r) in s for _ in range(50))


@pytest.mark.parametrize("h", ALL)
@pytest.mark.parametrize("seed", range(6))
def test_valid_stash(h, seed):
    g = random_hypergraph_by_load(300, 0.86 + 0.02 * seed, 3, seed)
    pg = PyGraph(g)
    core0 = set(peel_graph(pg).core_edges)
    r = run_stash(pg, h, seed=seed)
    assert r.completed and r.verified and not r.timed_out
    assert len(set(r.stash)) == r.stash_size
    assert set(r.stash) <= core0
    assert r.initial_core_edges == len(core0)
    # stash size never exceeds the trivial bound
    assert r.stash_size <= len(core0)


def test_empty_core_zero_stash():
    g = from_edges(5, [(0, 1, 2), (2, 3, 4)])
    for h in ALL:
        r = run_stash(PyGraph(g), h, seed=0)
        assert r.stash_size == 0 and r.completed


@pytest.mark.parametrize("h", ALL)
def test_reproducible(h):
    pg = PyGraph(random_hypergraph_by_load(400, 0.9, 3, 5))
    assert run_stash(pg, h, seed=3).stash == run_stash(pg, h, seed=3).stash


def _walk(pg, seed, steps=40):
    """Yield states along a random stash trajectory."""
    st = PeelState.fresh(pg)
    peel(st)
    rnd = random.Random(seed)
    for _ in range(steps):
        act = st.active_edges()
        if not act:
            return
        yield st, act
        peel(st, stash_edge(st, rnd.choice(act)))


@pytest.mark.parametrize("seed", range(5))
def test_incremental_degree2_scores_match_naive(seed):
    pg = PyGraph(random_hypergraph_by_load(400, 0.9, 3, seed))
    st = PeelState.fresh(pg)
    peel(st)
    act = IndexedSet(st.active_edges())
    sel = Degree2Selector()
    rnd = random.Random(seed)
    sel.init(st, act, rnd)
    while len(act):
        for e in act:
            assert sel.score[e] == sum(1 for u in pg.edges[e] if st.deg[u] == 2)
        assert set(sel.score) == set(act.items)
        e = sel.choose(st, act, rnd)
        assert degree2_score(st, e) == max(degree2_score(st, f) for f in act)
        removed = peel(st, stash_edge(st, e))
        act.remove(e)
        for f in removed:
            act.remove(f)
        sel.update(st, [e] + removed)


@pytest.mark.parametrize("seed", range(4))
def test_cascade_size_matches_repeel_and_does_not_mutate(seed):
    pg = PyGraph(random_hypergraph_by_load(250, 0.9, 3, seed))
    for st, act in _walk(pg, seed, steps=5):
        snap = (list(st.deg), bytes(st.alive), st.n_alive)
        for e in act:
            c, _ = cascade_size(st, e)
            cp = st.copy()
            peel(cp, stash_edge(cp, e))
            assert c == len(act) - 1 - cp.n_alive
            # C(e) > 0 iff S(e) > 0 (used to justify pruning)
            assert (c > 0) == (degree2_score(st, e) > 0)
        assert (list(st.deg), bytes(st.alive), st.n_alive) == snap


def test_pruned_and_full_choose_same_best_value():
    pg = PyGraph(random_hypergraph_by_load(300, 0.92, 3, 2))
    for st, act in _walk(pg, 1, steps=10):
        ia = IndexedSet(act)
        a, b = CascadeSelector(None), CascadeSelector(None, prune_zero=True)
        a.choose(st, ia, random.Random(0))
        b.choose(st, ia, random.Random(0))
        assert a.last_best == b.last_best
        big = CascadeSelector(10 ** 9)
        big.choose(st, ia, random.Random(0))
        assert big.last_best == a.last_best


@pytest.mark.parametrize("seed", range(30))
def test_d2_heuristics_at_least_cyclomatic(seed):
    g = random_hypergraph(25, 25 + seed % 10, 2, seed)
    h = cyclomatic_number(g.m, g.edges.tolist())
    for name in ALL:
        assert run_stash(PyGraph(g), name, seed=seed).stash_size >= h


def test_d2_random_can_be_suboptimal_on_dumbbell():
    # two triangles joined by a 3-edge path: h = 2; stashing a path edge wastes a stash
    edges = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 5)]
    g = from_edges(8, edges)
    assert cyclomatic_number(8, edges) == 2
    sizes = {run_stash(PyGraph(g), "random", seed=s).stash_size for s in range(60)}
    assert min(sizes) == 2 and max(sizes) == 3
    # degree-2 rule: path edges score 2 (both ends deg 2) -> also can waste
    # cascade rule: removing a triangle edge peels the whole half -> optimal
    for s in range(20):
        assert run_stash(PyGraph(g), "cascade_full", seed=s).stash_size == 2


@pytest.mark.parametrize("seed", range(40))
def test_heuristics_vs_exact_tiny(seed):
    g = random_hypergraph(14, 12 + seed % 6, 3, 500 + seed)
    ex = exact_min_stash(g, max_edges=30, max_s=18, max_checks=10**7)
    assert ex.status in ("EXACT", "EMPTY_CORE")
    for name in ALL:
        r = run_stash(PyGraph(g), name, seed=seed)
        assert r.stash_size >= ex.opt
        if ex.opt == 0:
            assert r.stash_size == 0


def test_make_selector_names():
    assert make_selector("cascade_s7").budget == 7
    with pytest.raises(ValueError):
        make_selector("bogus")
