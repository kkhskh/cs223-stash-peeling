import numpy as np
import pytest
from scipy import stats

from src.generator import from_edges, make_rng, random_hypergraph, random_hypergraph_by_load


@pytest.mark.parametrize("d", [2, 3])
def test_shape_range_distinct(d):
    g = random_hypergraph(50, 200, d, 1)
    assert g.edges.shape == (200, d)
    assert g.edges.min() >= 0 and g.edges.max() < 50
    for row in g.edges:
        assert len(set(row.tolist())) == d
    assert g.n == 200 and g.d == d and g.alpha == pytest.approx(4.0)


def test_load_rounding():
    g = random_hypergraph_by_load(1000, 0.815, 3, 0)
    assert g.n == 815


def test_reproducible_seeds():
    a = random_hypergraph(100, 80, 3, make_rng(7, 1))
    b = random_hypergraph(100, 80, 3, make_rng(7, 1))
    c = random_hypergraph(100, 80, 3, make_rng(7, 2))
    assert np.array_equal(a.edges, b.edges)
    assert not np.array_equal(a.edges, c.edges)


def test_incidence_consistent():
    g = random_hypergraph(30, 40, 3, 3)
    assert g.degrees().sum() == 40 * 3
    for v in range(30):
        inc = g.incident(v).tolist()
        assert inc == sorted(inc)
        assert all(v in g.edges[e] for e in inc)
        assert len(inc) == int((g.edges == v).sum())


def test_immutable():
    g = random_hypergraph(30, 40, 3, 3)
    with pytest.raises(ValueError):
        g.edges[0, 0] = 5


def test_vertex_marginal_uniform():
    # each vertex appears in an edge with probability d/m; chi-square on counts
    g = random_hypergraph(20, 20000, 3, 11)
    counts = np.bincount(g.edges.reshape(-1), minlength=20)
    p = stats.chisquare(counts).pvalue
    assert p > 1e-4


def test_subset_distribution_uniform():
    # m=5, d=3: 10 possible vertex sets, each should be equally likely
    g = random_hypergraph(5, 30000, 3, 12)
    keys = [tuple(sorted(r)) for r in g.edges.tolist()]
    _, counts = np.unique(np.array(keys), axis=0, return_counts=True)
    assert len(counts) == 10
    assert stats.chisquare(counts).pvalue > 1e-4


def test_multi_edges_allowed_distinct_ids():
    g = random_hypergraph(4, 500, 3, 5)  # only 4 possible sets -> many repeats
    keys = [tuple(sorted(r)) for r in g.edges.tolist()]
    assert len(set(keys)) <= 4 and g.n == 500


def test_from_edges_validation():
    with pytest.raises(ValueError):
        from_edges(3, [(0, 0)])
    with pytest.raises(ValueError):
        from_edges(3, [(0, 3)])
    g = from_edges(4, [], d=3)
    assert g.n == 0 and g.d == 3 and g.degrees().tolist() == [0, 0, 0, 0]
