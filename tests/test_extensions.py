import random

import numpy as np
import pytest

from src.exact_solver import exact_min_stash
from src.extensions import ALPHA_C, alpha_of, cascade_profile, core_state, n_of, opt_is_one, probit_fit
from src.generator import from_edges, random_hypergraph
from src.peeling import PyGraph, peel, stash_edge


def test_alpha_grid():
    assert alpha_of(10_000, 0) == ALPHA_C
    assert alpha_of(10_000, 1) == pytest.approx(ALPHA_C + 0.01)
    assert n_of(1000, 0) == round(ALPHA_C * 1000)


def test_opt_is_one_on_wheel_and_fano():
    L = 30
    wheel = from_edges(L + 1, [(i, (i + 1) % L, L) for i in range(L)])
    assert opt_is_one(core_state(PyGraph(wheel)))[0] is True
    fano = from_edges(7, [(0, 1, 2), (0, 3, 4), (0, 5, 6), (1, 3, 5), (1, 4, 6), (2, 3, 6), (2, 4, 5)])
    assert opt_is_one(core_state(PyGraph(fano)))[0] is False
    empty = from_edges(5, [(0, 1, 2)])
    assert opt_is_one(core_state(PyGraph(empty)))[0] is False


@pytest.mark.parametrize("seed", range(40))
def test_opt_is_one_matches_exact_solver(seed):
    g = random_hypergraph(14, 14 + seed % 5, 3, 31_000 + seed)
    ex = exact_min_stash(g, max_s=12, max_checks=10 ** 7)
    st = core_state(PyGraph(g))
    ans, _ = opt_is_one(st, order=random.Random(seed).sample(range(st.n_alive), st.n_alive))
    assert ans == (ex.opt == 1)


@pytest.mark.parametrize("seed", range(5))
def test_cascade_profile_is_read_only_and_correct(seed):
    g = random_hypergraph(300, 260, 3, 41_000 + seed)
    st = core_state(PyGraph(g))
    snap = (list(st.deg), bytes(st.alive))
    prof = cascade_profile(st)
    assert (list(st.deg), bytes(st.alive)) == snap
    assert len(prof) == st.n_alive
    for e, c, s in prof[:25]:
        cp = st.copy()
        peel(cp, stash_edge(cp, e))
        assert c == st.n_alive - 1 - cp.n_alive
        assert (c > 0) == (s > 0)


def test_probit_fit_recovers_parameters():
    from scipy.stats import norm
    rng = np.random.default_rng(0)
    xs = np.linspace(0.78, 0.86, 17)
    a0, s = 0.817, 0.01
    ns = np.full(xs.size, 4000)
    ks = rng.binomial(ns, norm.cdf((a0 - xs) / s))
    fa, fs = probit_fit(xs, ks, ns)
    assert fa == pytest.approx(a0, abs=1e-3)
    assert fs == pytest.approx(s, rel=0.1)
