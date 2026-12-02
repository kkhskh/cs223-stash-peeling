# Paper outline: CS223 final report (12–16 pages, single column)

**Working title:** *When Does Stash Selection Matter? Peeling Random 3-Uniform Hypergraphs
Near the Threshold*

This is a skeleton, not a draft. The CS223 guide says reports that look "largely taken
directly from prompt outputs may receive a (much) lower grade", and that implementation
projects are graded on (1) how well the algorithm is explained, (2) implementation
heuristics and improvements, (3) interesting test cases, and (4) interpretation.
Write every paragraph yourself. Each bullet gives the claim, the number, and where the
evidence lives, so you can check it and phrase it in your own words.

Evidence pointers: `A§n` = ANALYSIS.md section n. File paths are relative to the repo
root.

---

## Page budget

| § | Section | Pages | Figures / tables |
|---|---|---|---|
| — | Abstract | 0.25 | |
| 1 | Introduction | 1.5 | |
| 2 | Background | 2 | (optional small diagram of peeling) |
| 3 | Algorithms and exact tools | 2.5 | pseudocode boxes |
| 4 | Experimental setup and validation | 1 | Table 1 (parameters) |
| 5 | Results | 5.5 | Figs 1–6, Tables 2–4 |
| 6 | Discussion: does the stash choice matter? | 1.5 | |
| 7 | Limitations and future work | 0.75 | |
| 8 | Conclusion | 0.25 | |
| — | AI-use statement (required by the guide) | 1 | |
| — | References | 0.5 | |
| | **Total** | **≈ 16** | |

If you run long, cut §2's NP-hardness sketch to a paragraph and move Fig. 5 (runtime) to
an appendix.

---

## Abstract (write last; ~150 words)

The abstract must contain:
- **Problem:** stash selection for k = 2 peeling, NP-hard for d ≥ 3.
- **Question:** does picking a near-minimal stash ever matter in practice?
- **Method:** three rules, exact tools, 5 + 2 experiments.
- **Answer, one number per claim:**
  - Rules differ by up to 3–4× in stash size near the threshold.
  - Budget-4 success differs by up to +0.3.
  - The effect lives in a window of width ∝ m^(−1/2) (fitted slope −0.48).
  - Mechanism: all-or-nothing cascades in near-critical cores.
- **Takeaway:** supports the "1–4 or linear" intuition, with a quantified exception.

## 1. Introduction

- **Opening.** Cuckoo hashing as d-choice hashing, and peeling as a fast linear-time
  assignment (bucket = vertex, key = hyperedge). Keep it to one paragraph.
- **Why stashes.** A stash absorbs keys peeling can't place (Kirsch–Mitzenmacher–Wieder).
  The natural optimization question is the minimum stash. Mitzenmacher–Nathan show it is
  NP-complete for k = 2, d ≥ 3, and end by conjecturing that heuristics work well in
  practice.
- **The skeptical question, stated openly.** Practical stashes are 1–4, or else the stash
  is linear because the table is overloaded. So does minimizing the stash ever matter?
  Frame the whole paper around this. It turns the professor's objection into your
  research question (A§7).
- **Contributions** (a bullet list in the paper):
  1. A tested implementation of three stash rules (random, degree-2, cascade with full
     and sampled candidates), with exact tools: h(G) for d = 2, a counting lower bound,
     bounded enumeration, and an exact opt ≤ 2 test.
  2. A paired experimental comparison over m = 10³–6.4·10⁴ and against exact optima.
  3. Answer: stash choice matters only in the critical window. Its width scales as
     m^(−1/2), and outside it all rules give the same budget outcome.
  4. Mechanism: near-critical giant cores have all-or-nothing cascades. A "killer" edge
     often exists (P(opt = 1 | nonempty) ≈ 0.3–0.5 near the threshold), and cascade
     search finds it.

## 2. Background (assume only undergraduate CS + CS223)

- **Model.** m buckets, n keys, load α = n/m, each key picks d distinct buckets. Mention
  the multi-edge convention.
- **k-core and peeling.** Define both; the core is order-independent (one-line argument).
  Peeling order gives an assignment when bucket capacity is 1 (k = 2).
- **Stash.** Define opt(G). For d = 2, opt = h(G) = |E| − |V| + c, because peelable means
  acyclic (A§1).
- **Hardness for d ≥ 3,** intuition only: the reduction goes Vertex Cover → vertex stash
  → edge stash, where a gadget is peeled entirely once one internal "root" edge is
  stashed. Note the parallel to your killer edges in §5.6, an interesting connection to
  make explicitly.
- **Thresholds (quoted; verify the citations):**
  - the 2-core of random 3-uniform hypergraphs is empty w.h.p. iff α < 0.8185 (Molloy 2005);
  - cuckoo orientability holds up to ≈ 0.918 for d = 3 (Dietzfelbinger et al. 2010;
    Fountoulakis–Panagiotou; Frieze–Melsted).
  - Point out that peeling is weaker than matching. This is why "above the peeling
    threshold" is not the end of the table's capacity.

## 3. Algorithms and exact tools

Give pseudocode for each and explain it in prose. The guide stresses that the reader may
not know the algorithms.

- **Peeling** (`src/peeling.py::peel`): degree array, active-edge flags, queue. O(nd)
  because each vertex enters the queue at most once. Mention the stale-entry check.
- **Stash loop.** Peel; while the core is nonempty: choose an edge, stash it, re-peel from
  its endpoints. Fact F1 justifies restricting choices to core edges; include the proof
  (A§2).
- **A: random.** O(1) per choice with an indexed set.
- **B: degree-2.** S(e) = number of endpoints of degree 2. Implementation improvement:
  incremental score buckets that re-score only edges touching changed vertices. The tests
  confirm it agrees with naive recomputation.
- **C: cascade.** C(e) is computed by a *copy-free overlay simulation* (a local degree
  dictionary and dead-edge set), so the real state is never mutated (tested). Sampled
  variant with budget B ∈ {4, 16, 64}.
- **Lemma (state it and prove it):** in a 2-core, C(e) > 0 ⇔ S(e) > 0. Consequences:
  degree-2 is a first-order proxy for cascade, and pruning S = 0 candidates doesn't change
  the choice. Report honestly that pruning saved no work (A§6 E2): an improvement that
  didn't pay off is still a legitimate finding.
- **Exact tools.**
  - F2: additivity over core components.
  - F3: counting lower bound max(1, E_C − V_C + d − 1), with its peeling-assignment proof;
    it equals h(G) for d = 2.
  - Bounded enumeration.
  - F5: exact opt ≤ 2 test, with the pair-pruning argument.
  - Explain *why* F5 was needed: enumeration resolved only 1 near-threshold core
    (A§6 E3).

## 4. Experimental setup and validation

- **Table 1:** sizes, loads, graphs per cell, repetitions per rule, budgets s, exact-search
  limits (A§5, A§10). Seeds derived deterministically from (experiment, m, load, graph);
  paired design (every rule runs on the same graphs).
- **Statistics.** Bootstrap CIs over graphs, after averaging repetitions within a graph.
  Wilson intervals for proportions. Wilcoxon signed-rank for paired differences. Probit
  MLE with parametric bootstrap for the window.
- **Validation** (a short paragraph and one table of test categories): three independent
  peelers agree; exact = brute force on tiny graphs; exact = h(G) for d = 2; every stash in
  every experiment re-verified by an independent peel (0 failures); 525 tests.
- **Timing:** CPython wall-clock includes every simulated candidate. Machine-independent
  operation counts are also reported.

## 5. Results

### 5.1 The transition and its window (Fig. 1 = `results/figures/peeling_transition.png`, Fig. 2 = `results/ext/figures/window_scaling.png`)
- 50% points move toward 0.8185 as m grows (A§6 E1).
- Probit fit: σ = 0.0145 → 0.0019 for m = 10³ → 6.4·10⁴, slope −0.48, σ√m ≈ 0.47. The
  centre shift decays faster (A§10 E6).
- **Bimodality:** 9 of 12,743 nonempty cores have ≤ 50 edges. Either there's no core or
  there's a giant one (A§6 E1). This sets up everything that follows.

### 5.2 Heuristic quality on identical graphs (Fig. 3 = `stash_comparison.png`, Table 2 from A§6 E2)
- The ranking is the same in every cell.
- Full cascade vs random saves 59–75% near the threshold and ~20% at α = 1.
- Full cascade vs degree-2 saves 34–55% near the threshold and 3–4% at α = 1.
- cascade-4 is worse than degree-2 at high load; explain why (samples miss S > 0 edges).

### 5.3 Against the exact optimum (Fig. 4 = `approximation_ratios.png`, Table 3)
- Small graphs: full cascade 1.02×, random 1.35×. Near threshold with opt ≤ 2: full
  cascade 100% optimal, random 2.86× (worst 11×). For d = 2, local rules miss h(G) on
  8–9% of runs (the dumbbell example).
- **State the selection bias plainly:** an optimum is known only when it is small, and 55%
  of small instances are UNKNOWN.

### 5.4 Fixed budgets s ≤ 4 (Fig. 5 = `budget_success.png`, Table 4)
- Gain of up to +0.30 to +0.36 inside the window, ≈ 0 outside.
- Re-express in the scaled coordinate x using E6: the gain peaks at x ≈ 0 and is ≤ 0.11
  for |x| ≥ 1 at every m (A§10).
- Bracket on P(opt ≤ s) (A§6 E4).

### 5.5 Cost versus quality (`runtime_quality.png`; can go to an appendix)
- Full cascade takes 20–70× the time of degree-2 for ≤ 3% improvement over cascade-64.
- cascade-16 is the practical choice, at ~0.4–0.5 ms per edge saved vs degree-2 at m = 4000.

### 5.6 Why one edge can dissolve a giant core (Fig. 6 = `results/ext/figures/fragility.png`)
- All-or-nothing cascades: 61–78% of edges have C(e) ≤ 10, and no relative cascade
  falls between 0.30 and 0.95.
- Killers, when present, are a median 8–25% of the edges.
- The degree-2 score enriches for killers but doesn't pin them down: P(killer | max S) is
  0.20–0.51 and falls with m. This explains the ranking in §5.2 (A§10 E7).
- Connect this to the Mitzenmacher–Nathan stable-block gadget, whose root edge plays the
  same role. The analogy is *your* observation: check it and phrase it carefully.

## 6. Discussion: does the stash choice matter?

Condense A§7 Q1–Q7 into three paragraphs:
1. **Below the window:** a stash of ≤ 1 suffices under any rule (≥ 98.8% at m ≥ 4000).
2. **Above it:** every rule's stash is linear; stash/m is the same at every m. The
   *optimum* is proven linear only for α ≳ 0.95 (via F3).
3. **Inside the window:** the rule matters, but the window has width Θ(m^(−1/2)) in our
   data. A designer escapes it with ~1–2% more buckets, or by using cuckoo insertion
   instead of peeling.

Verdict: the skeptical view is largely right. State the quantified exception and the
fragility mechanism as what is new.

## 7. Limitations and future work

- Finite m. Peak gain at large m rests on few graphs (12 at m = 64000).
- Exact optima only for easy instances; the lower bound is O(1) for α < 0.92.
- **Open question:** is opt linear for 0.83 ≲ α ≲ 0.92? An LP or other lower bound would
  settle it. This is the most natural theory follow-up.
- Other rules untested: lookahead > 1, LP rounding. Other settings untested: d ≥ 4, k ≥ 3,
  dynamic insertions.
- Timing is CPython; operation counts are the robust measure.

## 8. Conclusion
Three sentences: question, answer with the window scaling, mechanism.

## AI-use statement (required; ~1 page)
- Source material: `AI_USE_LOG.md`. Say what was generated (all code and tests, the first
  analysis draft), what you verified yourself (list the proofs you checked and the reruns
  you did), and the corrections made during the work (the log lists them).
- Include 2–3 key prompts and responses in an appendix. The guide asks for "key prompts
  and prompt results", organized and limited.

## References to verify before citing
- Mitzenmacher & Nathan, *Hardness of Peeling with Stashes*, IPL 2016 (provided)
- Kirsch, Mitzenmacher & Wieder, *More Robust Hashing: Cuckoo Hashing with a Stash*, SICOMP 2009
- Molloy, *Cores in random hypergraphs and Boolean formulas*, RSA 2005 (threshold 0.8185)
- Dembo & Montanari, finite-size scaling for cores of random hypergraphs (check the exact
  title, venue and shift exponent)
- Dietzfelbinger et al., *Tight thresholds for cuckoo hashing via XORSAT*, ICALP 2010
- Fountoulakis & Panagiotou / Frieze & Melsted (orientability threshold ≈ 0.918 for d = 3)
- Walzer, *Insertion time of random walk cuckoo hashing below the peeling threshold*, ESA 2022 (in proposal)
- Yeo, *Cuckoo hashing in cryptography*, CRYPTO 2023 (in proposal)
- **To do:** search for prior implementation studies of stash-selection heuristics. The
  guide asks you to; none was done in these sessions.

## Suggested schedule (if the due date is Dec 10)

| Date | Task |
|---|---|
| Dec 2–3 | Clone the repo, run `pytest`, both smoke presets and (overnight) the standard presets; check that the numbers match. Re-derive F1, F3, F5 and the Lemma by hand. |
| Dec 4 | Final assignment due; no project work planned. |
| Dec 5 | Write §2–§4 (background, algorithms, setup). This is where your own understanding shows most. |
| Dec 6 | Write §5 from the tables; make figures camera-ready. |
| Dec 7 | Write §1, §6, §7, abstract; AI-use statement. |
| Dec 8 | Swap drafts with a classmate (the guide strongly recommends this). |
| Dec 9 | Revise; verify every number against `results/*.csv`. |
| Dec 10 | Submit. |
