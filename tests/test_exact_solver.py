import pytest

from src.exact_solver import (brute_force_min_stash, core_components, counting_lower_bound,
                              cyclomatic_number, exact_min_stash, small_peelable)
from src.generator import from_edges, random_hypergraph
from src.peeling import peel_graph, reference_is_peelable


def test_cyclomatic_examples():
    assert cyclomatic_number(5, []) == 0
    assert cyclomatic_number(4, [(0, 1), (1, 2), (2, 3), (3, 0)]) == 1
    assert cyclomatic_number(2, [(0, 1), (0, 1), (0, 1)]) == 2
    # two disjoint triangles + isolated vertices
    e = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]
    assert cyclomatic_number(10, e) == 2


@pytest.mark.parametrize("seed", range(60))
def test_d2_exact_equals_cyclomatic(seed):
    m = 10 + seed % 8
    g = random_hypergraph(m, m + seed % 5 - 2, 2, seed)
    h = cyclomatic_number(g.m, g.edges.tolist())
    ex = exact_min_stash(g, max_s=8)
    assert ex.status in ("EXACT", "EMPTY_CORE")
    assert ex.opt == h
    core = peel_graph(g).core_edges
    assert counting_lower_bound([tuple(r) for r in g.edges.tolist()], core, 2) == h
    if m <= 12 and g.n <= 12:
        assert brute_force_min_stash(g.m, g.edges.tolist()) == h


@pytest.mark.parametrize("seed", range(60))
def test_d3_exact_equals_brute_force(seed):
    m = 9 + seed % 5
    g = random_hypergraph(m, m + seed % 4 - 1, 3, 10_000 + seed)
    ex = exact_min_stash(g, max_s=6)
    ex_nd = exact_min_stash(g, max_s=6, decompose=False, use_lower_bound=False)
    bf = brute_force_min_stash(g.m, g.edges.tolist(), max_s=6)
    assert ex.status in ("EXACT", "EMPTY_CORE")
    assert ex.opt == bf == ex_nd.opt
    assert ex.lower_bound <= ex.opt
    # the witness really is a stash
    sub = [tuple(r) for i, r in enumerate(g.edges.tolist()) if i not in set(ex.witness)]
    assert reference_is_peelable(g.m, sub)
    assert len(ex.witness) == ex.opt


def test_fano_needs_more_than_one():
    fano = [(0, 1, 2), (0, 3, 4), (0, 5, 6), (1, 3, 5), (1, 4, 6), (2, 3, 6), (2, 4, 5)]
    g = from_edges(7, fano)
    ex = exact_min_stash(g)
    assert ex.status == "EXACT"
    assert ex.opt == brute_force_min_stash(7, fano)
    assert ex.lower_bound == max(1, 7 - 7 + 2) == 2


def test_unknown_when_limits_exceeded():
    g = random_hypergraph(200, 190, 3, 1)
    ex = exact_min_stash(g, max_edges=5)
    assert ex.status == "UNKNOWN" and ex.opt is None and ex.lower_bound >= 1
    ex = exact_min_stash(g, max_edges=10 ** 6, max_s=4, max_checks=50)
    assert ex.status == "UNKNOWN" and ex.opt is None


def test_unknown_when_opt_exceeds_max_s():
    # 3 disjoint double-triples need 3 stashes but max_s applies per component -> EXACT
    e = [(0, 1, 2), (0, 1, 2), (3, 4, 5), (3, 4, 5), (6, 7, 8), (6, 7, 8)]
    g = from_edges(9, e)
    assert exact_min_stash(g, max_s=1).opt == 3
    # without decomposition the whole core is one search with max_s=2 -> UNKNOWN
    r = exact_min_stash(g, max_s=2, decompose=False, use_lower_bound=False)
    assert r.status == "UNKNOWN"


def test_components():
    e = [(0, 1, 2), (0, 1, 2), (3, 4, 5), (3, 4, 5)]
    comps = core_components(e, [0, 1, 2, 3])
    assert sorted(map(sorted, comps)) == [[0, 1], [2, 3]]


def test_small_peelable():
    assert small_peelable([])
    assert not small_peelable([(0, 1, 2), (0, 1, 2)])
    assert small_peelable([(0, 1, 2), (2, 3, 4)])


from src.exact_solver import component_opt_upto2  # noqa: E402


@pytest.mark.parametrize("seed", range(80))
def test_branch_test_matches_enumeration(seed):
    m = 10 + seed % 9
    g = random_hypergraph(m, m + seed % 5 - 1, 3, 77_000 + seed)
    edges = [tuple(r) for r in g.edges.tolist()]
    core = peel_graph(g).core_edges
    for comp in core_components(edges, core):
        val, _, plb = component_opt_upto2([edges[e] for e in comp])
        assert plb == val
        sub = from_edges(m, [edges[e] for e in comp])
        bf = exact_min_stash(sub, max_s=12, max_checks=10 ** 7)
        assert bf.status == "EXACT"
        assert val == min(bf.opt, 3)


@pytest.mark.parametrize("seed", range(30))
def test_branch_mode_agrees_with_enumeration_mode(seed):
    g = random_hypergraph(16, 15 + seed % 5, 3, 88_000 + seed)
    enum = exact_min_stash(g, max_s=10, max_checks=10 ** 7)
    br = exact_min_stash(g, max_edges=0, branch=True)   # force branch test everywhere
    assert enum.status == "EXACT"
    if br.status == "EXACT":
        assert br.opt == enum.opt
    else:
        assert enum.opt >= 3  # branch is only inconclusive when some component needs >= 3
        assert br.lower_bound <= enum.opt


def test_branch_on_larger_random_core():
    # cross-check branch verdict with heuristics: heuristics never beat opt
    from src.heuristics import run_stash
    from src.peeling import PyGraph
    for seed in range(8):
        g = random_hypergraph(400, 330, 3, 99_000 + seed)
        br = exact_min_stash(g, branch=True)
        best = min(run_stash(PyGraph(g), "cascade_full", seed=s).stash_size for s in range(3))
        if br.status == "EXACT":
            assert best >= br.opt
        assert best >= br.lower_bound
