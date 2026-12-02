"""Random d-uniform hypergraph generator.

Model (stated explicitly because the proposal and the task spec differ slightly):

* There are m vertices (buckets) labelled 0..m-1 and n hyperedges (keys)
  labelled 0..n-1.  The load is alpha = n / m.
* Each hyperedge independently chooses d *distinct* vertices uniformly at
  random (a uniformly random d-subset of [m]).  Hyperedges are sampled
  independently *with replacement*, so two different edge IDs may have the
  same vertex set (a "parallel" / multi-edge).  Edge IDs stay distinct.

  The proposal text says "each key chooses d buckets independently and
  uniformly", which would allow a key to pick the same bucket twice.  We use
  distinct buckets (as in standard d-ary cuckoo hashing with d hash tables or
  with rejection of repeats).  For m >> d the two models differ only in
  O(n/m) edges, which does not affect the 2-core threshold.

The hypergraph is stored as an (n, d) int array ``edges``.  ``Hypergraph`` also
builds a CSR-style incidence structure (vertex -> incident edge IDs).  Objects
are treated as immutable; algorithms keep their own per-run state arrays, so
the same graph can be reused across independent trials/heuristics.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Hypergraph:
    m: int                      # number of vertices
    edges: np.ndarray           # shape (n, d), dtype int64, distinct entries per row
    inc_ptr: np.ndarray = field(repr=False, default=None)   # CSR pointers, len m+1
    inc_idx: np.ndarray = field(repr=False, default=None)   # incident edge ids

    @property
    def n(self) -> int:
        return int(self.edges.shape[0])

    @property
    def d(self) -> int:
        return int(self.edges.shape[1])

    @property
    def alpha(self) -> float:
        return self.n / self.m if self.m else float("nan")

    def incident(self, v: int) -> np.ndarray:
        return self.inc_idx[self.inc_ptr[v]:self.inc_ptr[v + 1]]

    def degrees(self) -> np.ndarray:
        return np.diff(self.inc_ptr)

    def adjacency_lists(self) -> list[list[int]]:
        """Plain Python adjacency lists (vertex -> list of incident edge ids)."""
        return [self.inc_idx[self.inc_ptr[v]:self.inc_ptr[v + 1]].tolist() for v in range(self.m)]


def from_edges(m: int, edges, d: int | None = None) -> Hypergraph:
    """Build a Hypergraph from an explicit edge list (used by tests and gadgets)."""
    arr = np.asarray(edges, dtype=np.int64)
    if arr.size == 0:
        dd = d if d is not None else 2
        arr = np.zeros((0, dd), dtype=np.int64)
    if arr.ndim != 2:
        raise ValueError("edges must be a 2-D array-like of shape (n, d)")
    if arr.size and (arr.min() < 0 or arr.max() >= m):
        raise ValueError("vertex id out of range")
    for row in arr:
        if len(set(row.tolist())) != len(row):
            raise ValueError(f"edge {row.tolist()} has repeated vertices")
    n, dd = arr.shape
    flat = arr.reshape(-1)
    eid = np.repeat(np.arange(n, dtype=np.int64), dd)
    order = np.argsort(flat, kind="stable")
    inc_idx = eid[order]
    counts = np.bincount(flat, minlength=m)
    inc_ptr = np.zeros(m + 1, dtype=np.int64)
    np.cumsum(counts, out=inc_ptr[1:])
    arr.setflags(write=False)
    inc_idx.setflags(write=False)
    inc_ptr.setflags(write=False)
    return Hypergraph(m=m, edges=arr, inc_ptr=inc_ptr, inc_idx=inc_idx)


def sample_distinct_rows(rng: np.random.Generator, m: int, n: int, d: int) -> np.ndarray:
    """n independent uniformly random d-subsets of range(m) (rejection of rows
    with repeated entries; each accepted row is uniform over ordered d-tuples of
    distinct vertices, hence its vertex set is uniform over d-subsets)."""
    if d > m:
        raise ValueError("need d <= m")
    out = rng.integers(0, m, size=(n, d), dtype=np.int64)
    while True:
        s = np.sort(out, axis=1)
        bad = np.any(s[:, 1:] == s[:, :-1], axis=1) if d > 1 else np.zeros(n, bool)
        k = int(bad.sum())
        if k == 0:
            return out
        out[bad] = rng.integers(0, m, size=(k, d), dtype=np.int64)


def random_hypergraph(m: int, n: int, d: int, rng: np.random.Generator | int | None) -> Hypergraph:
    """Random d-uniform hypergraph with m vertices and n edges (model above)."""
    if not isinstance(rng, np.random.Generator):
        rng = np.random.default_rng(rng)
    return from_edges(m, sample_distinct_rows(rng, m, n, d), d=d)


def random_hypergraph_by_load(m: int, alpha: float, d: int, rng) -> Hypergraph:
    """n = round(alpha * m)."""
    return random_hypergraph(m, int(round(alpha * m)), d, rng)


def make_rng(*key: int) -> np.random.Generator:
    """Deterministic RNG from a tuple of non-negative ints (reproducible seeding)."""
    return np.random.default_rng(np.random.SeedSequence(list(int(k) for k in key)))
