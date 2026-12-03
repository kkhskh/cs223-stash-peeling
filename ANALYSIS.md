# Peeling with Stashes — Implementation, Experiments and Analysis

*Everything numerical below was produced by `python -m src.experiments --preset standard` in
this repository. Each number is copied from a CSV in `results/`, named next to it. Nothing
was estimated by hand.*

## 0. Summary

* **Implemented and tested** (477 passing tests):
  * the generator;
  * three independent peelers;
  * the three stash rules (random, degree-2, cascade), the cascade rule in full and
    sampled variants;
  * h(G) for d = 2, exact enumeration (≤ 30 edges per core component, s ≤ 4), a proven
    counting lower bound, and an exact "is opt ≤ 2?" test for large components;
  * all five experiments plus a professor-critique analysis.

  The standard run took 24 minutes. It produced 0 timeouts and 0 failed verifications, and
  discarded nothing.
* **Peeling transition (d = 3).** The 50% point moves 0.810 → 0.818 as m goes
  1000 → 64000, and the 90%→10% window shrinks 0.039 → 0.008. Nonempty cores are almost
  never small: 9 of 12,743 had ≤ 50 edges.
* **Heuristics.** Ranked in every cell: random > degree-2 ≈ cascade-4 > cascade-16 >
  cascade-64 ≈ full cascade.
  * Near the threshold, full cascade uses 59–75% fewer stashed edges than random and
    34–55% fewer than degree-2. At α = 1.0 the gaps are only ~20% and ~3–4%.
  * cascade-64 gets within 1–3% of full cascade's stash at 5–25% of its time; cascade-16
    gets within ~15% at 2–8% of its time.
* **Against the optimum** (only where the optimum is known):
  * Small d = 3 graphs: full cascade averages 1.02× the optimum (optimal in 92.5% of runs),
    random 1.35×.
  * Near-threshold cores with opt ≤ 2: full cascade is optimal in 100% of runs, random
    averages 2.86× (worst 11×).
  * 55% of small instances have an UNKNOWN optimum.
* **Budgets s ≤ 4.** Heuristic choice raises unconditional success by up to +0.30 to +0.36,
  but only in the transition window (≈ ±0.02 at m = 1000, ≈ ±0.005 at m = 16000). Below
  it (at m ≥ 4000), ≥ 98.8% of graphs succeed with ≤ 1 stashed edge, even under random
  stashing. Above it, every rule fails and stash/m is
  constant in m.
* **Extensions (§10).** The transition window has width ∝ m^(−1/2) (fitted slope −0.48),
  so the loads where heuristic choice matters shrink at that rate. Near-critical cores have
  all-or-nothing cascades: an edge either triggers a tiny cascade or destroys the whole
  core. When such "killer" edges exist, they make up a median 8–25% of core edges.
* **Verdict on the professor's criticism: largely supported.** The new nuances: (i) the
  window effect is large while it lasts; (ii) giant near-critical cores are often
  destroyed by a single edge; (iii) whether the *optimum* (not the heuristics) is linear
  for 0.83 ≲ α ≲ 0.92 is not settled.

## 1. Problem, as specified by the proposal and the paper

**Model.** Buckets are vertices and keys are hyperedges. Each of n keys picks d distinct
buckets out of m uniformly at random. The load is α = n/m. d = 2 is ordinary cuckoo
hashing (a multigraph), and d = 3 is the main case.

**k-peelability.** Peeling repeatedly deletes a vertex of degree < k along with its incident
edges. What remains is the k-core: the unique maximal subgraph with minimum degree ≥ k,
independent of the deletion order. A hypergraph is k-peelable if its k-core is empty. With
k = 2 and bucket capacity k − 1 = 1, a peeling order is directly a key → bucket assignment:
a degree-1 bucket takes its only remaining key.

**Edge stash.** A k-edge-stash is a set S of edges with G − S k-peelable. Stashed keys go to
a side structure. The optimization problem is opt(G) = min |S|.

**Easy case k = d = 2.** The 2-core of a graph is empty iff the graph is a forest, so
opt(G) = h(G) = |E| − |V| + c (the cyclomatic number; c counts isolated vertices as
components). It is computable by union–find (Mitzenmacher–Nathan §3).

**Hard case k = 2, d = 3.** Mitzenmacher and Nathan reduce Vertex Cover to vertex-stash
(gadgets C_k(u,v)), and then vertex-stash to edge-stash. For k = 2, d ≥ 3 the gadget
P_2(v) uses a (d−1)-ary tree "stable block" whose root edge, once stashed, lets the whole
gadget peel. So 2-EDGE-STASH is NP-complete for d ≥ 3. The paper closes by saying that
"non-optimal stashes based on reasonable heuristics would still prove effective in
practice". The proposal sets out to test that sentence.

**What the proposal promises.**
(i) A generator and peeling for d ∈ {2, 3}.
(ii) d = 2 validation against h(G).
(iii) Three rules: random, degree-2 S(e), cascade C(e) with full and sampled candidates.
(iv) Exact optimum by exhaustive search for ≲30 residual edges and stash ≤ 4, UNKNOWN otherwise.
(v) Measurements: stash size, runtime, approximation ratio, P(peelable with stash ≤ s) for
    s ∈ {1, 2, 3}, and the pre-stash core size.
(vi) A load sweep concentrated near the 3-uniform threshold ≈ 0.81, at several m.
All of these were implemented. s = 4 was added at the user's request.

**Limitations of stash size as the objective (known before running anything).**
* Peeling is a fast assignment method, not the most capable one. For d = 3, cuckoo hashing
  (matching/orientation) succeeds up to α ≈ 0.918, while peeling fails above α ≈ 0.818. A
  "minimum stash for peeling" between those loads measures peeling's weakness, not how many
  keys truly cannot be placed. In practice one would run a matching/insertion algorithm on
  the core instead of stashing (Mitzenmacher–Nathan's footnote 1 says the same).
* Practical stash designs fix a constant budget s and care about P(failure), not about
  E[stash]. A heuristic that saves 20% of a linear-size stash is irrelevant when the system
  could only afford s = 4 anyway.
* NP-hardness is a worst-case statement. Random instances may be easy, or may never need
  more than a few stashed edges where stashing is useful at all.

## 2. Facts used by the implementation (with proofs to check)

Notation: core(·) is the 2-core. E_C and V_C are the edge and vertex counts of a core
component C.

* **F1 (core reduction).** core(G − S) = core(core(G) − S).
  *Proof.* core(G − S) ⊆ core(G), since cores are monotone under taking subgraphs, and it
  has no edge of S. So core(G − S) is a min-degree-≥2 subgraph of core(G) − S, hence
  contained in core(core(G) − S). Conversely, core(core(G) − S) is a min-degree-≥2 subgraph
  of G − S. ∎
  Consequence: an optimal stash lies inside core(G), and every heuristic only needs to
  consider current core edges.
* **F2 (additivity).** Peeling or stashing inside one connected component of the core never
  changes a degree in another component, so opt(core) = Σ_C opt(C).
* **F3 (counting lower bound).** Let H be non-empty with an empty 2-core. Assign each edge
  to the vertex whose deletion removed it; distinct edges get distinct vertices. In each
  connected component of H, the last edge removed leaves its other d − 1 vertices
  unassigned. So |E(H)| ≤ |V(H)| − (d−1)·#comp(H). Applied to C − S_C when S_C ≠ E_C:
  |S_C| ≥ E_C − V_C + d − 1. When S_C = E_C, the same inequality holds because V_C ≥ d − 1.
  Also |S_C| ≥ 1, since C is a non-empty core. So **opt(C) ≥ max(1, E_C − V_C + d − 1)**.
  For d = 2 this is the cyclomatic number of C, which is exact. Tested in
  `test_d2_exact_equals_cyclomatic`.
* **F4 (d = 2).** opt(G) = h(G) (Mitzenmacher–Nathan §3). It is also F3 summed over core
  components, since cycle-free means peelable for d = 2.
* **F5 (exact ≤ 2 branch test).** opt(C) ≤ 1 iff some e has C(e) = E_C − 1. For pairs:
  if f ∉ core(C − e) then core(C − e − f) = core(C − e) (by the argument in F1), so only
  f ∈ core(C − e) needs testing. Once every singleton has failed, the case f < e was already
  covered when the outer loop reached f. This decides opt(C) ∈ {1, 2, ≥3} exactly, at cost
  O(E_C² × cascade).
* **Lemma (pruning).** In a 2-core, C(e) > 0 ⇔ S(e) > 0.
  *Proof.* If v ∈ e has degree 2, deleting e drops v to degree 1. v is then peeled together
  with its other edge, so C(e) ≥ 1. If every v ∈ e has degree ≥ 3, then after deleting e
  every vertex still has degree ≥ 2, so nothing peels. ∎
  Consequences:
  (a) The degree-2 rule is exactly "choose an edge with a non-empty cascade, preferring more
      degree-2 endpoints". It is a first-order proxy for C(e).
  (b) Full cascade search can skip S(e) = 0 candidates without changing the distribution of
      its choice. This is `cascade_pruned`, tested in
      `test_pruned_and_full_choose_same_best_value`.
  (c) In a core where every vertex has degree ≥ 3, all three rules choose uniformly at random.

## 3. What was implemented

| Component | File | Notes |
|---|---|---|
| Generator | `src/generator.py` | i.i.d. edges of d distinct uniform vertices, multi-edges kept, immutable arrays, CSR incidence, `make_rng(*key)` seeding |
| Queue peeler | `src/peeling.py::peel` | degrees, active-edge bytes, LIFO queue of degree-1 vertices; O(nd); returns removed edges; counts edge removals and adjacency scans |
| Reference peeler | `reference_core` | naive fixpoint, recomputes all degrees every pass (tests only) |
| Round peeler | `core_numpy` | vectorized; used for the large E1 sweep; cross-checked against both peelers above |
| A: random | `RandomSelector` | uniform over current core edges (O(1) via an indexed set) |
| B: degree-2 | `Degree2Selector` | incremental score buckets; after each step only edges touching a vertex whose degree changed are re-scored. `Degree2NaiveSelector` recomputes from scratch, and the tests check that both have the same max score at every step |
| C: cascade | `CascadeSelector` | copy-free overlay simulation of "delete e, peel". `cascade_full` evaluates every core edge, `cascade_sB` evaluates B random candidates (B ∈ {4, 16, 64}), `cascade_pruned` skips S(e) = 0 |
| Exact | `src/exact_solver.py` | h(G) for d = 2; core components; F3 lower bound; enumeration in increasing size from the F3 bound, ≤ 30 edges per component, s ≤ 4, ≤ 300k checks, otherwise UNKNOWN; optional F5 branch test for larger components |

Timing: `t_stash_phase` covers everything after the initial peel, including every
simulated cascade of every rejected candidate. Machine-independent operation counts
(`op_*`, `work_total`) are recorded next to it.

## 4. What was independently tested

`python -m pytest -q` → **525 passed** (run in this session; 477 for the original modules,
plus 48 for `src/extensions.py`). Correctness tests only; no
timing assertions.

* **Generator:** shape, distinct vertices, range, seed reproducibility, CSR incidence,
  immutability, χ² uniformity of the vertex marginal and of the 10 possible 3-subsets of
  [5], and multi-edges keeping distinct IDs.
* **Peeling:** empty graph (m = 0 and m = 5), random trees, simple cycle, double edge,
  disconnected graph with isolated vertices and a pendant path, small 3-uniform graphs
  (duplicated triple, Fano plane), a 50-edge "wheel" whose core collapses entirely after
  one stash, 80 random small graphs checked against the naive and vectorized peelers, and
  non-mutation / copy-independence / order-independence.
* **Heuristics:** every heuristic on 6 random graphs gives a stash that is independently
  verified, duplicate-free and inside the initial core. Also: reproducibility per seed;
  incremental degree-2 scores equal recomputed scores at every step; C(e) equals the
  result of actually re-peeling a copy, and the simulation leaves the state untouched;
  C(e) > 0 ⇔ S(e) > 0 on every core edge visited; full, pruned and over-budget sampled
  cascade choose the same best value; for d = 2, every heuristic is ≥ h(G); and a dumbbell
  graph on which random stashing is provably suboptimal for d = 2 (it can stash the bridge
  path) while full cascade is always optimal.
* **Exact solver:** d = 2 exact = h(G) = F3 bound = fully naive brute force; d = 3 exact =
  fully naive brute force on the whole graph using the reference peeler (60 instances),
  with and without decomposition; the witness is a valid stash; UNKNOWN when limits are
  exceeded; F5 branch test = enumeration on 80 random graphs; heuristics ≥ exact optimum
  on 40 tiny instances.
* Every one of the experiment runs re-verified its final stash with an independent fresh
  peel (`verified` column; failures are counted in `accounting.json`).

## 5. Which experiments actually ran

One run of `python -m src.experiments --preset standard`, single-threaded, in a Linux cloud
container (Python 3.13, NumPy 2.5): **1464 s wall time** (`results/run_metadata.json`). The
`smoke` preset (~30 s) was also run. The `large` preset was **not** run.
`results/accounting.json`:

| | count |
|---|---|
| E1 random graphs | 24,200 |
| E2 graphs / heuristic runs | 2,100 / 36,600 |
| E2 timeouts / incomplete runs / failed stash verifications | 0 / 0 / 0 |
| E3 graphs / heuristic runs | 2,400 / 36,000 |
| E3 graphs whose optimum is UNKNOWN (spec enumeration) | 667 |

No trial was discarded. Empty-core graphs are kept in every "unconditional" number, and
"| nonempty" numbers say so explicitly.

Design. E1 used d = 3, m ∈ {1000, 4000, 16000, 64000} with 400 / 200 / 100 / 50 graphs per
load, at 28 loads in [0.70, 1.00] (spacing 0.005 in [0.78, 0.855]), plus a d = 2 control.
E2 used d = 3, m ∈ {1000, 4000, 16000} with 100 / 50 / 25 graphs per load, at 12 loads in
[0.78, 1.00] concentrated near the threshold. Every heuristic ran on the same graphs, with
repetitions for the randomized rules (random ×5, degree-2 ×3, cascade-4/16 ×3, cascade-64
×2, full ×1). Full cascade ran only for m ≤ 4000, and the "S>0-only" variant only for
m = 1000. Each E2 graph also went through the exact solver with the ≤2 branch test (F5)
for components of up to 6000 edges (singletons) and 800 edges (pairs).

## 6. Results

### E1 — the peeling transition (`figures/peeling_transition.png`, `exp1_*.csv`)

![transition](results/figures/peeling_transition.png)

| m | α where P(peelable) = 0.5 | P = 0.9 → 0.1 window | width |
|---|---|---|---|
| 1000 | 0.8098 | 0.791 – 0.830 | 0.039 |
| 4000 | 0.8149 | 0.806 – 0.826 | 0.020 |
| 16000 | 0.8166 | 0.810 – 0.822 | 0.012 |
| 64000 | 0.8177 | 0.814 – 0.822 | 0.008 |

* The empirical midpoint moves up toward the literature value 0.8185 as m grows. The width
  shrinks by factors 1.95, 1.67 and 1.5 per quadrupling of m. **Caution:** the E1 load grid
  has spacing 0.005, while the window at m = 64000 is only ~0.008 wide, so the large-m
  widths are limited by grid resolution. E6 (§10) re-measures the window on a grid scaled
  with √m and fits it properly.
* **Nonempty cores are bimodal.** Of 12,743 nonempty 3-uniform cores in E1, only 9 had ≤ 50
  edges: eight were the 2-edge core formed by a duplicated triple, and one had 4 edges. All
  others had ≳ 170 edges. At α ≥ 0.825 the median nonempty core already holds ~40% of the
  edges. There is no regime of "moderately sized" cores. Either the core is empty
  (occasionally a 2-edge accident), or it is giant.
* The d = 2 control behaves as expected: P(acyclic) falls continuously to 0 at α = 1/2,
  and it follows the multigraph limit √(1−2α)·e^α. (An earlier version of this file and of
  the figure used the simple-graph limit √(1−2α)·e^(α+α²), which ignores double edges and
  does not fit the data; corrected 2026-12-03.) So for d = 2, cycles (and stashes)
  appear with constant probability at every load.

### E2 — heuristic quality on identical graphs (`figures/stash_comparison.png`, `summary_results.csv`, `exp2_paired_comparisons.csv`)

![stash](results/figures/stash_comparison.png)

Mean stash given a nonempty core (bootstrap CIs in the CSV):

| m | α | nonempty / graphs | core edges | random | degree-2 | casc-4 | casc-16 | casc-64 | casc-full |
|---|---|---|---|---|---|---|---|---|---|
| 1000 | 0.81 | 60/100 | 359 | 5.92 | 3.68 | 3.14 | 2.54 | 2.41 | 2.40 |
| 1000 | 0.82 | 72/100 | 371 | 7.34 | 4.89 | 4.30 | 3.42 | 3.27 | 3.24 |
| 1000 | 0.86 | 100/100 | 495 | 24.6 | 16.9 | 16.6 | 14.1 | 13.5 | 13.5 |
| 1000 | 1.00 | 100/100 | 785 | 122.8 | 101.0 | 103.6 | 98.2 | 97.3 | 97.1 |
| 4000 | 0.81 | 16/50 | 1299 | 7.41 | 3.83 | 2.71 | 1.94 | 1.75 | 1.75 |
| 4000 | 0.82 | 34/50 | 1465 | 15.6 | 9.42 | 7.91 | 5.66 | 5.07 | 4.94 |
| 4000 | 0.86 | 50/50 | 1977 | 90.8 | 61.2 | 60.9 | 52.0 | 50.2 | 49.7 |
| 4000 | 1.00 | 50/50 | 3138 | 481 | 397 | 408 | 389 | 385 | 384 |
| 16000 | 0.815 | 6/25 | 5058 | 8.70 | 5.61 | 3.67 | 2.22 | 1.75 | – |
| 16000 | 0.82 | 22/25 | 5469 | 24.6 | 13.6 | 11.0 | 7.03 | 6.05 | – |
| 16000 | 0.86 | 25/25 | 7968 | 350 | 238 | 237 | 205 | 198 | – |
| 16000 | 1.00 | 25/25 | 12553 | 1913 | 1590 | 1637 | 1563 | 1545 | – |

Observations:

* **The ordering is the same in every cell:** random > degree-2 ≈ cascade-4 > cascade-16 >
  cascade-64 ≈ full cascade. Every paired difference between random and any other rule is
  positive in ≥ 86% of graphs (usually 95–100%), with Wilcoxon p < 10⁻³, in every cell
  with n ≥ 16 nonempty-core graphs.
* **The relative advantage depends strongly on load.** Full cascade versus random (paired)
  saves 59% (m=1000, α=0.81), 68% (m=4000, α=0.82) and 75% (m=16000, α=0.82, cascade-64),
  but only 21%, 20% and 19% at α = 1.0. Full cascade versus degree-2 saves 34–55% near the
  threshold, but only 3–4% at α = 1.0.
* **Cheap sampling captures almost everything.** cascade-64 is within 1–3% of full cascade
  everywhere. cascade-16 is within ~15% near the threshold and within 1–5% for α ≥ 0.86. cascade-4 is *worse* than degree-2 for
  α ≥ 0.9 (−2 to −3%, significant). A 4-edge random sample often contains no degree-2
  endpoints, whereas degree-2 always finds one.
* **Full search vs. the S>0-only variant:** same stash distribution (as the Lemma
  predicts), and **no work saved**. Zero-score candidates are already cheap to simulate
  (O(d)), and the pruning check costs about as much (m=1000, α=1.0: 270k vs 301k
  operations). This was a proposed implementation improvement that did not pay off.

### E3 — comparison against the exact optimum (`figures/approximation_ratios.png`, `exp3_exact_summary.csv`)

![ratios](results/figures/approximation_ratios.png)

Ratios are computed per run, only on graphs whose optimum is known and positive. Every
zero-optimum graph got stash 0 from every heuristic (`zero_opt_all_zero = True`).

| Family | graphs | opt = 0 | opt > 0 known | UNKNOWN | random | degree-2 | casc-4 | casc-16 | casc-full |
|---|---|---|---|---|---|---|---|---|---|
| d=3 small (m ∈ {30,60,120}, α ∈ {0.8,0.9,1.0}), spec enumeration | 900 | 94 | 308 | **498 (55%)** | 1.35 / 5.0 / 48% | 1.15 / 3.0 / 72% | 1.08 / 2.0 / 83% | 1.025 / 1.67 / 92% | 1.023 / 1.5 / 92.5% |
| d=3 near threshold (m ∈ {1000,4000}, α ≤ 0.81), spec enumeration | 900 | 730 | **1** | 169 | – | – | – | – | – |
| same, enumeration + exact ≤2 test (F5) | 900 | 730 | 113 (76 opt=1, 37 opt=2) | 57 | 2.86 / 11 / 25% | 1.76 / 7 / 43% | 1.47 / 6 / 62% | 1.08 / 3 / 91% | **1.00 / 1.0 / 100%** |
| d=2 (m ∈ {50,500}), opt = h(G) exact | 600 | 331 | 269 | 0 | 1.027 / 1.67 / 91% | 1.024 / 1.5 / 92% | 1.007 / 1.5 / 97% | 1.000 / 1.0 / 100% | 1.000 / 1.0 / 100% |

Cells are mean ratio / worst ratio / % of runs that hit the optimum. Medians are 1.00
everywhere except random (1.25 small, 2.5 near-threshold) and degree-2 near threshold (1.5).

Caveats, which matter:
* **Selection bias.** An optimum is "known" only when it is small (≤ 4 per small
  component, ≤ 2 for big components), so these ratios describe the *easy* instances. On
  the 498 + 57 UNKNOWN graphs nothing can be said beyond the lower bound.
* The spec-level enumeration (≤ 30 edges, s ≤ 4) is useless exactly where the problem is
  interesting: near-threshold cores are single components of hundreds of edges.
* Full cascade is optimal by construction whenever opt = 1, since it tests every edge. Its
  100% near threshold is mostly that fact, plus 37/37 on opt = 2.
* d = 2 is not trivially easy for local rules either. Random and degree-2 miss h(G) on
  8–9% of runs, e.g. by stashing a bridge between two cycles; `test_d2_random_can_be_suboptimal_on_dumbbell`
  shows this on a dumbbell graph.

### E4 — fixed stash budgets s ∈ {1,2,3,4} (`figures/budget_success.png`, `summary_results.csv`, `professor_tests.csv`)

![budget](results/figures/budget_success.png)

Unconditional P(peelable with stash ≤ 4), all graphs including empty cores:

| m | α | random | degree-2 | casc-16 | best rule* | gain best − random |
|---|---|---|---|---|---|---|
| 1000 | 0.80 | 0.91 | 0.95 | 0.98 | 0.98 | +0.07 |
| 1000 | 0.82 | 0.55 | 0.69 | 0.83 | 0.85 | +0.30 |
| 1000 | 0.825 | 0.34 | 0.49 | 0.65 | 0.66 | +0.32 |
| 1000 | 0.84 | 0.07 | 0.14 | 0.26 | 0.28 | +0.21 |
| 1000 | ≥ 0.86 | 0.00 | 0.00 | 0.00 | ≤ 0.01 | ≤ 0.01 |
| 4000 | 0.80 | 0.99 | 1.00 | 1.00 | 1.00 | +0.01 |
| 4000 | 0.815 | 0.65 | 0.73 | 0.88 | 0.90 | +0.25 |
| 4000 | 0.82 | 0.40 | 0.49 | 0.67 | 0.70 | +0.30 |
| 4000 | 0.83 | 0.00 | 0.03 | 0.17 | 0.22 | +0.22 |
| 4000 | ≥ 0.84 | 0.00 | 0.00 | 0.00 | ≤ 0.02 | ≤ 0.02 |
| 16000 | ≤ 0.81 | ≥ 0.98 | 1.00 | 1.00 | 1.00 | ≤ +0.02 |
| 16000 | 0.815 | 0.83 | 0.89 | 1.00 | 1.00 | +0.17 |
| 16000 | 0.82 | 0.20 | 0.20 | 0.40 | 0.56 | +0.36 |
| 16000 | 0.825 | 0.07 | 0.09 | 0.16 | 0.16 | +0.09 |
| 16000 | ≥ 0.83 | 0.00 | 0.00 | ≤ 0.03 | ≤ 0.04 | ≤ +0.04 |

\*Full cascade for m ≤ 4000, cascade-64 for m = 16000.

The heuristic changes the success probability under a realistic budget by up to ~0.3
(absolute), but **only inside the transition window**. That window is
α ≈ 0.80–0.84 at m = 1000, 0.81–0.83 at m = 4000 and 0.815–0.825 at m = 16000. Below it,
every rule succeeds. Above it, every rule fails. The window narrows as m grows, tracking
the E1 window. With s = 1 the picture is the same, with smaller gains (≤ 0.20).

**Lower and upper bounds on what an optimal stash could achieve.** For nonempty cores,
`professor_tests.csv` brackets P(opt ≤ s) between the best stash any run found (lower) and
the proven lower bound (upper). At s = 1, 2 the bracket is often tight, because the ≤2
test decides it. Examples: m=1000, α=0.82: P(opt ≤ 2 | nonempty) ∈ [0.51, 0.53].
m=4000, α=0.82: P(opt ≤ 1 | nonempty) = 0.18 exactly. In every cell where the optimum was
decided, the best heuristic matched it in ≥ 94% of graphs (`frac_best_equals_known_opt`).
Over all E2 nonempty cores, the optimum is known for 264 graphs (176 with opt = 1, 88 with
opt = 2) and UNKNOWN for 1270.

### E5 — runtime versus stash quality (`figures/runtime_quality.png`, `exp2_paired_comparisons.csv`)

![runtime](results/figures/runtime_quality.png)

Mean stash-phase time per nonempty graph (includes all candidate simulations):

| m | α | random | degree-2 | casc-4 | casc-16 | casc-64 | casc-full |
|---|---|---|---|---|---|---|---|
| 1000 | 0.82 | 0.4 ms | 1.1 | 1.0 | 2.0 | 6.3 | 26 |
| 4000 | 0.82 | 1.7 | 4.5 | 3.6 | 6.2 | 18 | 297 |
| 4000 | 1.00 | 4.2 | 18.7 | 10.8 | 23 | 67 | 1325 |
| 16000 | 1.00 | 20 | 92 | 53 | 100 | 282 | not run |

Extra time per edge saved, relative to degree-2 (paired):
* m = 4000, α = 0.82: cascade-16 **0.43 ms/edge**, cascade-64 3.0 ms/edge, full cascade
  **65 ms/edge**.
* m = 4000, α = 1.0: 0.51, 4.0 and 98 ms/edge respectively.
Full cascade takes 20–70× the time of degree-2 and finds stashes only 1–3% smaller than
cascade-64. **cascade-16 is the clear practical sweet spot**: it takes about the same time
as degree-2 and captures most of the remaining gain.

(The incremental degree-2 rule is slower in wall-clock than cascade-4 or cascade-16 in some
cells. That comes from Python bookkeeping in the bucket structure, not from asymptotics.
`work_total` counts operations independently of the interpreter.)

## 7. Direct test of the professor's objection

The objection: (a) a stash of 1–4 is typically fine in useful regimes, (b) minimizing an
already-small stash has little value, (c) above the useful load the stash becomes linear.

**Q1. How often do small budgets already succeed?** Below the window, essentially always,
whatever the heuristic. At α ≤ 0.80 for m ≥ 4000, ≥ 98.8% of all graphs peel with ≤ 1
stashed edge under *random* stashing (P_le1_uncond). The rare nonempty cores at these loads
are mostly early *giant* cores (≈ 300 edges at m = 1000, 1158 at m = 4000), and the ≤2 test
shows most of them have opt = 1. At m = 1000 there are more of them (22% of graphs at
α = 0.80), and the rule already matters there: P(stash ≤ 1) is 0.82 under random versus
0.91 under full cascade. **Supported for m ≥ 4000. At m = 1000 the lower edge of the window
already reaches α = 0.80.**

**Q2. How often do heuristics disagree?** On nonempty cores, almost always: random,
degree-2 and the best cascade return different sizes on 75–100% of graphs in every cell
(`frac_disagree_rep0`). Disagreement on stash *size* is the norm.

**Q3. Does disagreement change whether a budget is met?** Inside the window, yes. The
fraction of nonempty-core graphs whose success probability within s = 4 differs between
random and the best rule is 0.5–1.0 near α = 0.815–0.82. The unconditional gain is up to
+0.30 to +0.36 (table above). Outside the window it is ≤ 0.04, because the budget is either
always met or never met.

**Q4. Does sophistication beat random?** In stash size, yes, always and significantly
(E2). In budget success, only inside the window. Between degree-2 and full cascade, the
budget gain is concentrated at α ≈ 0.815–0.83. From α ≈ 0.86 on, full cascade beats degree-2
by 3–20% of a stash that is already tens to hundreds of edges.

**Q5. Are improvements concentrated in tiny cores or edge cases?** No, and this contradicts
one natural expectation. The improvements are in **giant** cores (hundreds to thousands
of edges). Tiny cores essentially never occur (9 of 12,743), and when they do, every rule
is optimal (`improvement_by_core_size.csv`: the 1–10-edge bin has a single graph, with no
difference). The mechanism: a just-supercritical giant core is *fragile*. Of the nonempty
E2 cores where the optimum was decided, 176 have opt = 1. Of those, 175 are giant
cores (median 341 edges, up to 5322) that are destroyed completely by **one**
well-chosen edge. Random choice rarely finds that edge,
while the cascade search finds it whenever it exists.

**Q6. Does larger load make every rule need large stashes?** Yes. For α ≥ 0.86, stash/m is
nearly independent of m for every heuristic (best rule: ≈ 0.0124–0.0135 at α = 0.86,
≈ 0.031–0.033 at 0.90, ≈ 0.096–0.097 at 1.00; random: 0.12 at 1.00). The *optimum* is
provably linear above α ≈ 0.95: the counting lower bound F3 alone gives opt/m ≥ 0.023 at
α = 0.95 and ≥ 0.060 at α = 1.0, at every m. Between α ≈ 0.83 and ≈ 0.92 the data **do not
show** that the optimum is linear. The best certified lower bound there is O(1) (≤ 3),
while every heuristic uses Θ(m). Whether opt is linear in that range is an open question
for this study. **(c) is supported for every heuristic, and proven for opt only at
α ≳ 0.95.**

**Q7. Is there a regime where the minimum stash is genuinely consequential?** Yes, and it
is narrow: the finite-size transition window around α ≈ 0.818. It is ≈ ±0.02 wide at
m = 1000 and ≈ ±0.005 at m = 16000–64000, shrinking with m in our data. Inside it, a
better heuristic turns a 20–55% budget-4 success rate into 56–85%
(α = 0.82: m=1000 0.55→0.85, m=4000 0.40→0.70, m=16000 0.20→0.56). But the same gain is
available almost for free by lowering the load by about 1–2%. At m ≥ 4000, α = 0.80 gives
≥ 98.8% success with *random* stashing and s = 1. And above α ≈ 0.83, the realistic answer
is not a stash at all: d = 3 cuckoo hashing with a proper insertion or matching algorithm
works up to α ≈ 0.918, the orientability threshold (literature value, not measured here).

**Verdict.** The data **largely support** the professor. Small budgets suffice below the
threshold whatever the heuristic. Above it, every heuristic needs a linear stash.
Minimizing stash size changes practical outcomes only in a critical window whose width
shrinks with m and which a designer can sidestep with ~2% extra space. Two results go
beyond the professor's summary:
1. Inside the window, heuristic choice changes budget-4 success by up to ~0.3–0.36
   absolute, at realistic sizes m = 1000–16000.
2. Giant near-critical cores are often removable by a single edge. Whether the minimum
   stash is linear for 0.83 ≲ α ≲ 0.92 is not settled by these experiments.

## 8. Limitations and conclusions that cannot be drawn

* **Finite sizes.** m ≤ 64000 in E1 and m ≤ 16000 in E2. Asymptotic statements (window
  scaling, linearity of opt between 0.83 and 0.92, limiting gains) are not established.
* **Exact optima cover only easy instances.** Ratios are conditional on opt ≤ 4 (small) or
  ≤ 2 (large). 55% of the small d = 3 instances and 83% of the E2 nonempty cores are
  UNKNOWN. No approximation ratio is claimed for them.
* **Lower bounds are weak in the middle regime.** The F3 counting bound is O(1) for
  α < ~0.92, so "certified optimal" there only happens when opt ≤ 2.
* **Timing** is CPython wall-clock in a shared container, single run per configuration.
  Use the operation counts (`work_total`) for machine-independent comparison.
  Constant-factor conclusions (e.g. degree-2 slower than cascade-4) are implementation
  artifacts.
* **Model.** Only uniform i.i.d. edges with distinct vertices, d ∈ {2, 3}, k = 2. No
  adversarial or real-world key sets, no d ≥ 4, no k ≥ 3, and the dynamic setting
  (insertions/deletions) is not covered.
* **Only the proposal's heuristics were tested.** Other natural rules (highest-degree
  vertex removal, lookahead depth > 1, LP rounding) were not tried. Whether they beat
  cascade-64 is unknown.
* **Literature.** The threshold values 0.8185 (peeling, d = 3) and 0.918 (orientability,
  d = 3) are quoted, not derived. No search for prior implementation studies of stash
  heuristics was done in this session.

## 9. Why consider a different CS223 project?

The measurements sharpen the professor's concern rather than refute it. The stash
heuristics are *real*: up to 3–4× smaller stashes, and up to +0.36 budget-4 success. But
the effect lives in a load window of width ~0.01–0.04 that shrinks with m and that a
practitioner avoids by provisioning 1–2% more buckets or by running cuckoo insertion
instead of peeling. Above it, every method needs a linear stash. Below it (at m ≥ 4000), even random
stashing needs at most one stashed edge in ≥ 98.8% of graphs. The research question "how close to minimal can a
heuristic stash get?" is therefore mostly answered at the practical level by
"cascade-16 is near-optimal wherever it matters, and it rarely matters".

The scientifically open part is different from the proposal's: the fragility of
just-supercritical cores, and whether opt is linear for 0.83 ≲ α ≲ 0.92. Answering it
would need theory (lower bounds for edge stashes in random hypergraphs) more than
heuristics.

**The proposed alternative.** Kaplan, Sapir and Stemmer, "Load Balancing Under Adaptive Bin
Deletions" (APPROX/RANDOM 2026). *This paper was not provided in this session and was not
read or implemented; the description below is limited to the question as the student
stated it.* Its candidate question: does randomized 2-split redistribution keep load and
recourse under control as the number of deleted bins T approaches n, i.e.
T = (1 − o(1))n, where the paper's theoretical guarantee reportedly no longer applies?

What it might offer that the stash project lacks:
* **A gap the authors themselves leave open.** The regime is outside a recent theorem, so
  experiments would test whether the guarantee's limitation is real or an artifact of the
  proof. The stash project, by contrast, measured a regime the professor already expected
  to be narrow.
* **No obvious "just add 2% space" escape.** If load degrades as T → n, the effect is
  intrinsic to the adaptive-deletion process, not to a parameter choice the designer
  controls. *This needs checking:* it is a hypothesis, not a finding.
* **Recency and interest.** A 2026 paper fits the guide's preference for recent
  algorithms that have not yet been implemented.

What still requires investigation before switching:
* Read the paper: the exact model (adaptive adversary's power, what "recourse" counts),
  the precise statement and limits of the guarantee, and whether the authors already
  simulated this regime.
* Whether simulating an *adaptive* adversary is well-defined and feasible. Which
  adversary strategies are natural and strong enough to be informative?
* Whether the outcome could be uninteresting in the same way: e.g. load provably blows up
  trivially as T → n, or stays bounded for an easy reason.
* Whether it is implementable at meaningful n in the remaining time.

Neither project is automatically superior. The stash project now has a finished,
tested, reproducible implementation with a clear (mostly negative) answer. The alternative
has a potentially stronger motivation, which must still be verified.

## 10. Extension experiments (added after the first analysis)

Run with `python -m src.extensions --preset standard` (code `src/extensions.py`, tests
`tests/test_extensions.py`, outputs `results/ext/`). Wall time ≈ 10.5 minutes, of which
5 minutes is the m = 64000 peelability sweep. Nothing was discarded.
`e7_summary.csv` lists every generated graph that was skipped because its core was empty.

### E6 — critical-window scaling (`results/ext/figures/window_scaling.png`)

![window](results/ext/figures/window_scaling.png)

Loads were placed at α = α_c + x/√m with α_c = 0.818469. The peelability sweep used 13
values of x in [−3, 3] with 200 graphs each, at m ∈ {1000, 4000, 16000, 64000}. The
heuristic and exact sweep used 7 values of x with 120 / 60 / 30 / 12 graphs. A probit curve
P(peelable) = Φ((α₀ − α)/σ) was fitted by maximum likelihood per m, with 200 parametric
bootstrap refits for the CIs (`e6_probit_fits.csv`):

| m | centre α₀ [95% CI] | α₀ − α_c | width σ [95% CI] | σ·√m |
|---|---|---|---|---|
| 1000 | 0.8081 [0.8064, 0.8096] | −0.0104 | 0.0145 [0.0132, 0.0159] | 0.46 |
| 4000 | 0.8147 [0.8139, 0.8154] | −0.0038 | 0.0074 [0.0067, 0.0080] | 0.47 |
| 16000 | 0.8168 [0.8164, 0.8172] | −0.0017 | 0.0039 [0.0035, 0.0043] | 0.49 |
| 64000 | 0.8180 [0.8178, 0.8182] | −0.0005 | 0.0019 [0.0018, 0.0021] | 0.49 |

* **Width.** A least-squares fit of log σ against log m gives slope **−0.48**, and σ·√m is
  nearly constant (0.46–0.49). The window width is consistent with **m^(−1/2)** over a
  64× range of m. This replaces the resolution-limited E1 estimate.
* **Centre.** The centre approaches α_c from below, and faster than the width shrinks:
  log-log slope ≈ −0.73 across the four points. So in the x coordinate the curves shift
  slightly right as m grows; they do not collapse exactly. A shift decaying faster than
  m^(−1/2) is in line with published finite-size-scaling results for random-hypergraph
  cores (Dembo–Montanari). *That citation and its exact exponent need checking; they were
  not read in this session.*
* **The heuristic gain is a window phenomenon of fixed width in x.** The gain in
  P(stash ≤ 4) of cascade-64 over random peaks at x = 0 at every m: +0.29, +0.35, +0.21 and
  +0.14 for m = 1000, 4000, 16000 and 64000. It is ≤ 0.04 for |x| ≥ 1 at m ≤ 4000, and
  never exceeds 0.11 at |x| ≥ 1 at any m. Since the window in α is ∝ m^(−1/2), **the range
  of loads where the heuristic matters shrinks like m^(−1/2)**. Whether the *peak* gain
  also shrinks is not established: the m = 16000 and 64000 points rest on 30 and 12 graphs.
* **Single-edge removability persists in the scaled window.** P(opt = 1 | nonempty core)
  at x = 0 is 0.45, 0.32, 0.28 and 0.29 (91, 44, 18 and 7 nonempty cores). At x = −0.5 it
  is 0.51, 0.58 and 0.50 for m ≤ 16000. It is decided exactly for every core (0 UNKNOWN).
  So the fragile-core phenomenon does not visibly vanish as m grows, at matched x. With so
  few large-m graphs, "approaches a constant ≈ 0.3" is a hypothesis, not a finding.

### E7 — anatomy of fragile cores (`results/ext/figures/fragility.png`)

![fragility](results/ext/figures/fragility.png)

For 40 nonempty cores in each of 7 near-threshold cells, C(e) was computed for **every**
core edge, 280 cores in all (`e7_graphs.csv`, `e7_summary.csv`).

| m | α | mean core edges | P(has a killer edge) [95% CI] | median killer fraction, if any | P(killer \| max S), if any |
|---|---|---|---|---|---|
| 1000 | 0.81 | 343 | 0.53 [0.38, 0.67] | 25% | 0.47 |
| 1000 | 0.82 | 373 | 0.18 [0.09, 0.32] | 20% | 0.51 |
| 1000 | 0.83 | 408 | 0.08 [0.03, 0.20] | 22% | 0.48 |
| 4000 | 0.815 | 1343 | 0.38 [0.24, 0.53] | 18% | 0.42 |
| 4000 | 0.82 | 1372 | 0.35 [0.22, 0.50] | 13% | 0.30 |
| 4000 | 0.825 | 1488 | 0.08 [0.03, 0.20] | 18% | 0.28 |
| 16000 | 0.82 | 5428 | 0.23 [0.12, 0.38] | 8% | 0.20 |

(A *killer* is an edge with C(e) = |core| − 1, i.e. stashing it alone peels everything.)

* **All-or-nothing cascades.** Across all cells, 61–78% of core edges have C(e) ≤ 10. In
  the pooled histogram, no edge has a relative cascade size between 0.30 and 0.95 (histogram
  bins of width 0.05). An
  edge either triggers a small local cascade or dissolves the entire giant core. This is
  the mechanism behind the earlier observation that one well-chosen edge can remove a core
  of thousands of edges.
* **Killers, when they exist, are not rare.** The median is 8–25% of core edges. So random
  stashing is not doomed when a killer exists: it hits one with that per-step probability
  (absent intervening changes). Its large stashes come from the cores *without* killers,
  and from non-killer stashes that change the core.
* **The degree-2 score is a weak killer detector.** Killers average S ≈ 2.0 versus ≈ 1.3
  for non-killers. But among edges with the maximum S, only 20–51% are killers, falling as
  m grows (0.20 at m = 16000). This explains why the degree-2 rule sits between random and
  cascade search near the threshold: it enriches for killers without identifying them,
  which only an explicit cascade simulation does.
* One core (m = 4000, α = 0.82) had *every* edge as a killer.

### What the extensions change in the conclusions

1. The claim that "the window where heuristic choice matters shrinks with m" is now
   quantitative: the window width is ∝ m^(−1/2) (slope −0.48, σ√m ≈ 0.47–0.49). The E1
   wording has been corrected accordingly (§6).
2. The fragile-core observation now has a mechanism: all-or-nothing cascades with a
   sizable killer fraction. It also has a scaling picture: P(opt = 1 | nonempty) ≈ 0.3–0.5
   near x ≈ 0 at every m tested.
3. The verdict in §7 is unchanged. Heuristic choice matters only within O(m^(−1/2)) of the
   threshold, which a designer avoids with a vanishing fraction of extra space.
