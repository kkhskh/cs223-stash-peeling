# Peeling with Stashes: Experimental Heuristics for Random Hypergraphs

A reproducible implementation of Shokhruz Kakharov's CS223 project proposal: k = 2 peeling of
random d-uniform hypergraphs (d = 2 as validation, d = 3 as the main case), three
stash-selection rules, exact optima on small instances, and five experiments.

* **Results and interpretation:** [`ANALYSIS.md`](ANALYSIS.md)
* **AI-use record (required by the CS223 guide):** [`AI_USE_LOG.md`](AI_USE_LOG.md)

## Quick start

```bash
pip install -r requirements.txt
```

```bash
python -m pytest -q
```

```bash
python -m src.experiments --preset smoke
```

```bash
python -m src.experiments --preset standard
```

| Preset | Output dir | Wall time (measured in the dev container, 1 core) |
|---|---|---|
| `smoke` | `results/smoke/` | ~30 s |
| `standard` | `results/` | see `results/run_metadata.json` (`wall_seconds`) |
| `large` | `results/large/` | not run; several hours, adds m = 64000 to E2 and m = 256000 to E1 |

Extension experiments E6 (critical-window scaling) and E7 (cascade anatomy of fragile
cores), added later:

```bash
python -m src.extensions --preset standard
```

(about 10 minutes; outputs in `results/ext/`; `--preset smoke` takes a few seconds).

`python -m src.experiments --preset standard --analyze-only` rebuilds every summary table and
figure from the raw CSVs without re-running experiments. `--only e1,e2` runs a subset.
Everything is single-threaded on purpose, so the timings aren't distorted by parallel
workers.

## Layout

```
src/generator.py     random d-uniform hypergraphs (d distinct vertices per edge, edges i.i.d.)
src/peeling.py       queue-based 2-peeling, naive reference peeler, vectorised round peeler
src/heuristics.py    Algorithms A (random), B (degree-2), C (cascade: full / sampled / pruned)
src/exact_solver.py  h(G) for d=2, counting lower bound, exact enumeration, exact <=2 branch test
src/experiments.py   E1-E5 + professor-critique analysis, CSVs, figures, CLI
src/extensions.py    E6/E7 extension experiments
tests/               525 pytest cases (correctness only; no timing assertions)
results/             raw_results.csv, summary_results.csv, other summaries, figures/
```

## Model and conventions

* m vertices (buckets), n hyperedges (keys), load alpha = n/m, n = round(alpha*m).
* Each edge is a uniformly random set of d **distinct** vertices. Edges are independent, so
  two edge IDs may share a vertex set (multi-edges are kept; edge IDs stay distinct). The
  proposal says each key picks d buckets "independently", which would allow repeats inside
  one edge. The two models differ in O(n/m) edges.
* Peeling (k = 2): repeatedly delete a vertex of degree < 2 together with its incident edge.
  The 2-core is what remains. A graph is *peelable* if its 2-core is empty.
* A stash S is a set of edges such that G − S is peelable. opt(G) = min |S|.
* All heuristics share one loop: peel; while the core is non-empty, pick a core edge,
  stash it, re-peel.

## Output files

| File | Content |
|---|---|
| `results/exp1_transition_raw.csv` | one row per random graph in E1 (core size, rounds) |
| `results/exp1_summary.csv`, `exp1_transition_points.csv` | P(peelable) with Wilson CIs; empirical 50% / 90% / 10% crossing loads |
| `results/raw_results.csv` | one row per (graph, heuristic, repetition) for E2 and E3, incl. exact/LB data, timings, operation counts |
| `results/summary_results.csv` | E2/E4/E5 per (m, alpha, heuristic): mean stash (unconditional and given non-empty core) with bootstrap CIs, P(stash ≤ s) for s = 0..4, timings, work |
| `results/exp2_paired_comparisons.csv` | paired per-graph differences vs random and vs degree-2, Wilcoxon p, extra seconds per edge saved |
| `results/professor_tests.csv` | per-cell disagreement, budget flips, bracket on P(opt ≤ s) |
| `results/improvement_by_core_size.csv` | where the improvements concentrate |
| `results/exp3_exact_summary.csv` | approximation ratios vs exact optimum (two optimum definitions, labelled) |
| `results/accounting.json` | trial / run / timeout / UNKNOWN / verification-failure counts |
| `results/run_metadata.json` | preset config, seed, versions, wall time |
