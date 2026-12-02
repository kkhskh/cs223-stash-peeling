"""Experiment driver for "Peeling with Stashes".

Usage:
    python -m src.experiments --preset smoke      # ~1 minute, writes results/smoke/
    python -m src.experiments --preset standard   # laptop-scale, writes results/
    python -m src.experiments --preset large      # bigger sweep, writes results/large/
    python -m src.experiments --preset standard --analyze-only   # rebuild tables/figures

Experiments
    E1  peeling transition (vectorised peeler; d = 3, plus d = 2 control)
    E2  paired heuristic comparison on identical graphs (d = 3)
    E3  comparison against the exact optimum on small instances (d = 3 and d = 2)
    E4  fixed stash budgets s in {1,2,3,4}        (computed from E2 rows)
    E5  runtime versus stash quality              (computed from E2 rows)
    P   analysis of the professor's objection     (computed from E2/E3 rows)

Seeding: graph g of cell (exp, d, m, alpha-index) uses make_rng(SEED, exp, d, m,
alpha_index, g).  Heuristic run r of heuristic h on that graph uses an integer
seed derived from (graph seed key, h-index, r) only, so every heuristic sees the
same graphs (paired design) and reruns are bit-for-bit reproducible.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
import time
from collections import defaultdict

import numpy as np

from .exact_solver import core_components, counting_lower_bound, cyclomatic_number, exact_min_stash
from .generator import make_rng, random_hypergraph_by_load
from .heuristics import run_stash
from .peeling import PyGraph, core_numpy, peel_graph

SEED = 223_2026
THRESHOLD_D3 = 0.818469  # 2-core threshold c*_{2,3} for 3-uniform hypergraphs

# heuristic name -> (index used in seeding, repetitions key)
HEURISTICS = ["random", "degree2", "cascade_s4", "cascade_s16", "cascade_s64",
              "cascade_full", "cascade_pruned"]
H_INDEX = {h: i for i, h in enumerate(HEURISTICS)}

PRESETS = {
    "smoke": dict(
        out="results/smoke",
        e1=dict(ms=[500, 2000], alphas=list(np.round(np.arange(0.70, 1.001, 0.05), 4)) + [0.81, 0.82, 0.83],
                trials={500: 20, 2000: 20}, d2_ms=[500], d2_alphas=[0.2, 0.4, 0.5, 0.6], d2_trials=20),
        e2=dict(ms=[500, 1000], alphas=[0.80, 0.82, 0.85, 0.90, 1.00], graphs={500: 6, 1000: 6},
                reps=dict(random=3, degree2=2, cascade_s4=2, cascade_s16=2, cascade_s64=1,
                          cascade_full=1, cascade_pruned=1),
                full_max_m=1000, pruned_max_m=1000, time_limit=60.0,
                branch_single=6000, branch_pair=800),
        e3=dict(d3_ms=[30, 60], d3_alphas=[0.8, 1.0], d3_graphs=15,
                d3_near_ms=[1000], d3_near_alphas=[0.80], d3_near_graphs=20,
                d2_ms=[50], d2_alphas=[0.3, 0.6], d2_graphs=10,
                reps=dict(random=3, degree2=2, cascade_s4=2, cascade_s16=2, cascade_full=1),
                max_edges=30, max_s=4, max_checks=300_000),
    ),
    "standard": dict(
        out="results",
        e1=dict(ms=[1000, 4000, 16000, 64000],
                alphas=sorted(set(list(np.round(np.arange(0.70, 1.001, 0.02), 4))
                                  + list(np.round(np.arange(0.78, 0.86, 0.005), 4)))),
                trials={1000: 400, 4000: 200, 16000: 100, 64000: 50},
                d2_ms=[1000, 16000], d2_alphas=[0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6],
                d2_trials=200),
        e2=dict(ms=[1000, 4000, 16000],
                alphas=[0.78, 0.80, 0.81, 0.815, 0.82, 0.825, 0.83, 0.84, 0.86, 0.90, 0.95, 1.00],
                graphs={1000: 100, 4000: 50, 16000: 25},
                reps=dict(random=5, degree2=3, cascade_s4=3, cascade_s16=3, cascade_s64=2,
                          cascade_full=1, cascade_pruned=1),
                full_max_m=4000, pruned_max_m=1000, time_limit=120.0,
                branch_single=6000, branch_pair=800),
        e3=dict(d3_ms=[30, 60, 120], d3_alphas=[0.8, 0.9, 1.0], d3_graphs=100,
                d3_near_ms=[1000, 4000], d3_near_alphas=[0.78, 0.80, 0.81], d3_near_graphs=150,
                d2_ms=[50, 500], d2_alphas=[0.3, 0.45, 0.6], d2_graphs=100,
                reps=dict(random=5, degree2=3, cascade_s4=3, cascade_s16=3, cascade_full=1),
                max_edges=30, max_s=4, max_checks=300_000),
    ),
}
PRESETS["large"] = json.loads(json.dumps(PRESETS["standard"]))
PRESETS["large"].update(out="results/large")
PRESETS["large"]["e1"]["ms"] = [1000, 4000, 16000, 64000, 256000]
PRESETS["large"]["e1"]["trials"] = {"1000": 1000, "4000": 500, "16000": 200, "64000": 100, "256000": 40}
PRESETS["large"]["e2"]["ms"] = [1000, 4000, 16000, 64000]
PRESETS["large"]["e2"]["graphs"] = {"1000": 200, "4000": 100, "16000": 50, "64000": 20}


def _get(dct, m):
    return dct[m] if m in dct else dct[str(m)]


def alg_seed(key, h, r):
    return int(np.random.SeedSequence(list(key) + [H_INDEX.get(h, 99), r]).generate_state(1)[0])


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------
# CSV helpers
# --------------------------------------------------------------------------
def write_csv(path, rows, fields=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if v == "":
                r[k] = None
                continue
            try:
                fv = float(v)
                r[k] = int(fv) if fv.is_integer() and "." not in v and "e" not in v.lower() else fv
            except ValueError:
                if v in ("True", "False"):
                    r[k] = v == "True"
    return rows


# --------------------------------------------------------------------------
# E1: peeling transition
# --------------------------------------------------------------------------
def run_e1(cfg):
    rows = []
    for d, ms, alphas, tr in [(3, cfg["ms"], cfg["alphas"], None),
                              (2, cfg["d2_ms"], cfg["d2_alphas"], cfg["d2_trials"])]:
        for m in ms:
            T = tr if tr is not None else _get(cfg["trials"], m)
            t0 = time.perf_counter()
            for ai, a in enumerate(alphas):
                for t in range(T):
                    g = random_hypergraph_by_load(m, float(a), d, make_rng(SEED, 1, d, m, ai, t))
                    mask, rounds = core_numpy(g)
                    ce = int(mask.sum())
                    cv = int(np.unique(g.edges[mask]).size) if ce else 0
                    rows.append(dict(d=d, m=m, n=g.n, alpha=float(a), trial=t, core_edges=ce,
                                     core_vertices=cv, peelable=int(ce == 0), rounds=rounds))
            log(f"E1 d={d} m={m}: {len(alphas)} loads x {T} trials in {time.perf_counter()-t0:.1f}s")
    return rows


# --------------------------------------------------------------------------
# shared: run heuristics on one graph
# --------------------------------------------------------------------------
def heuristic_rows(pg, key, base, heuristics, reps, time_limit=None):
    rows = []
    for h in heuristics:
        for r in range(reps[h]):
            res = run_stash(pg, h, seed=alg_seed(key, h, r), time_limit=time_limit, verify=True)
            row = dict(base)
            row.update(heuristic=h, rep=r, stash_size=res.stash_size if res.completed else None,
                       stash_partial=res.stash_size, completed=int(res.completed),
                       timed_out=int(res.timed_out), verified=res.verified,
                       t_initial_peel=res.t_initial_peel, t_stash_phase=res.t_stash_phase)
            for k in ["peel_edge_removals", "peel_adj_scans", "score_evals", "candidates",
                      "sim_edge_removals", "sim_adj_scans"]:
                row["op_" + k] = res.ops.get(k, 0)
            row["work_total"] = sum(res.ops.values())
            rows.append(row)
    return rows


def graph_info(pg):
    rep = peel_graph(pg)
    comps = core_components(pg.edges, rep.core_edges)
    return dict(core_edges=rep.core_size, core_vertices=len(rep.core_vertices),
                n_components=len(comps), largest_component=max((len(c) for c in comps), default=0),
                lower_bound=counting_lower_bound(pg.edges, rep.core_edges, pg.d))


# --------------------------------------------------------------------------
# E2: paired heuristic comparison
# --------------------------------------------------------------------------
def run_e2(cfg):
    rows = []
    for m in cfg["ms"]:
        G = _get(cfg["graphs"], m)
        hs = [h for h in HEURISTICS
              if not (h == "cascade_full" and m > cfg["full_max_m"])
              and not (h == "cascade_pruned" and m > cfg["pruned_max_m"])]
        for ai, a in enumerate(cfg["alphas"]):
            t0 = time.perf_counter()
            for gi in range(G):
                key = (SEED, 2, 3, m, ai, gi)
                g = random_hypergraph_by_load(m, a, 3, make_rng(*key))
                pg = PyGraph(g)
                te = time.perf_counter()
                ex = exact_min_stash(pg, max_edges=30, max_s=4, branch=True,
                                     branch_single=cfg["branch_single"], branch_pair=cfg["branch_pair"])
                te = time.perf_counter() - te
                base = dict(experiment="E2", d=3, m=m, n=g.n, alpha=a, graph=gi,
                            graph_key="-".join(map(str, key)), **graph_info(pg),
                            exact_status=ex.status, exact_opt=ex.opt, exact_lb=ex.lower_bound,
                            exact_method=ex.method, exact_reason=ex.reason, exact_time=te)
                rows += heuristic_rows(pg, key, base, hs, cfg["reps"], cfg["time_limit"])
            log(f"E2 m={m} alpha={a}: {G} graphs in {time.perf_counter()-t0:.1f}s")
    return rows


# --------------------------------------------------------------------------
# E3: exact optimum on small instances
# --------------------------------------------------------------------------
def run_e3(cfg):
    rows = []
    hs = list(cfg["reps"].keys())
    cells = ([("small", 3, m, a, cfg["d3_graphs"]) for m in cfg["d3_ms"] for a in cfg["d3_alphas"]]
             + [("near_threshold", 3, m, a, cfg["d3_near_graphs"])
                for m in cfg["d3_near_ms"] for a in cfg["d3_near_alphas"]]
             + [("d2_validation", 2, m, a, cfg["d2_graphs"]) for m in cfg["d2_ms"] for a in cfg["d2_alphas"]])
    for ci, (family, d, m, a, G) in enumerate(cells):
        t0 = time.perf_counter()
        for gi in range(G):
            key = (SEED, 3, d, m, ci, gi)
            g = random_hypergraph_by_load(m, a, d, make_rng(*key))
            pg = PyGraph(g)
            te = time.perf_counter()
            ex = exact_min_stash(pg, max_edges=cfg["max_edges"], max_s=cfg["max_s"],
                                 max_checks=cfg["max_checks"])
            te = time.perf_counter() - te
            exact = dict(exact_status=ex.status, exact_opt=ex.opt, exact_reason=ex.reason,
                         exact_checks=ex.checks, exact_time=te, exact_lb=ex.lower_bound)
            # extended solver (enumeration + exact small-budget branch test), reported separately
            exb = exact_min_stash(pg, max_edges=cfg["max_edges"], max_s=cfg["max_s"],
                                  max_checks=cfg["max_checks"], branch=True, branch_pair=800)
            if ex.status != "UNKNOWN" and exb.status != "UNKNOWN" and ex.opt != exb.opt:
                raise AssertionError("extended exact solver disagrees with enumeration")
            exact.update(ext_status=exb.status, ext_opt=exb.opt, ext_lb=exb.lower_bound)
            if d == 2:
                h = cyclomatic_number(g.m, g.edges.tolist())
                exact["cyclomatic_h"] = h
                if ex.status != "UNKNOWN" and ex.opt != h:
                    raise AssertionError("exact solver disagrees with h(G)")
                # For d = 2 the optimum is known exactly at every size (F4)
                exact["opt_known"] = h
                exact["opt_known_ext"] = h
                exact["opt_source"] = "cyclomatic" if ex.status == "UNKNOWN" else "enumeration+cyclomatic"
            else:
                exact["opt_known"] = ex.opt if ex.status != "UNKNOWN" else None
                exact["opt_known_ext"] = exb.opt if exb.status != "UNKNOWN" else None
                exact["opt_source"] = "enumeration" if ex.status == "EXACT" else (
                    "empty_core" if ex.status == "EMPTY_CORE" else "UNKNOWN")
            base = dict(experiment="E3", family=family, d=d, m=m, n=g.n, alpha=a, graph=gi,
                        graph_key="-".join(map(str, key)), **graph_info(pg), **exact)
            rows += heuristic_rows(pg, key, base, hs, cfg["reps"])
        log(f"E3 {family} d={d} m={m} alpha={a}: {G} graphs in {time.perf_counter()-t0:.1f}s")
    return rows


# --------------------------------------------------------------------------
# statistics helpers
# --------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


_BRNG = np.random.default_rng(12345)


def boot_ci(x, B=2000, stat=np.mean):
    """Percentile bootstrap CI over independent units (graphs)."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return (float("nan"),) * 3
    if x.size == 1 or np.all(x == x[0]):
        v = float(stat(x))
        return v, v, v
    idx = _BRNG.integers(0, x.size, size=(B, x.size))
    bs = stat(x[idx], axis=1) if stat in (np.mean, np.median) else np.array([stat(x[i]) for i in idx])
    return float(stat(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def per_graph(rows, field="stash_size"):
    """{(cell..., graph): {heuristic: [values over reps]}}"""
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        out[(r["m"], r["alpha"], r["graph"])][r["heuristic"]].append(r[field])
    return out


# --------------------------------------------------------------------------
# analysis of E2 (with E4, E5 and the professor tests)
# --------------------------------------------------------------------------
def summarize_e2(rows):
    summ = []
    cells = sorted({(r["m"], r["alpha"]) for r in rows})
    by_cell = defaultdict(list)
    for r in rows:
        by_cell[(r["m"], r["alpha"])].append(r)
    for (m, a) in cells:
        cr = by_cell[(m, a)]
        graphs = sorted({r["graph"] for r in cr})
        info = {r["graph"]: r for r in cr}
        nonempty = [gi for gi in graphs if info[gi]["core_edges"] > 0]
        for h in [h for h in HEURISTICS if any(r["heuristic"] == h for r in cr)]:
            hr = [r for r in cr if r["heuristic"] == h]
            timeouts = sum(r["timed_out"] for r in hr)
            pg_vals = defaultdict(list)
            pg_time = defaultdict(list)
            pg_work = defaultdict(list)
            for r in hr:
                if r["completed"]:
                    pg_vals[r["graph"]].append(r["stash_size"])
                pg_time[r["graph"]].append(r["t_stash_phase"])
                pg_work[r["graph"]].append(r["work_total"])
            gs = [gi for gi in graphs if pg_vals[gi]]
            mean_u = [np.mean(pg_vals[gi]) for gi in gs]
            mean_c = [np.mean(pg_vals[gi]) for gi in gs if info[gi]["core_edges"] > 0]
            row = dict(experiment="E2", d=3, m=m, alpha=a, heuristic=h, n_graphs=len(graphs),
                       n_nonempty_core=len(nonempty), runs=len(hr), timeouts=timeouts,
                       graphs_with_result=len(gs))
            mu, lo, hi = boot_ci(mean_u)
            row.update(stash_mean_uncond=mu, stash_mean_uncond_lo=lo, stash_mean_uncond_hi=hi)
            mu, lo, hi = boot_ci(mean_c)
            row.update(stash_mean_nonempty=mu, stash_mean_nonempty_lo=lo, stash_mean_nonempty_hi=hi,
                       stash_median_nonempty=float(np.median(mean_c)) if mean_c else float("nan"),
                       stash_over_m_nonempty=(mu / m) if mean_c else float("nan"))
            core_c = [info[gi]["core_edges"] for gi in nonempty]
            row["core_edges_mean_nonempty"] = float(np.mean(core_c)) if core_c else float("nan")
            row["lower_bound_mean_nonempty"] = float(np.mean([info[gi]["exact_lb"] for gi in nonempty])) if nonempty else float("nan")
            cert = [np.mean([v == info[gi]["exact_lb"] for v in pg_vals[gi]]) for gi in nonempty if pg_vals[gi]]
            known = [gi for gi in nonempty if info[gi]["exact_opt"] is not None]
            row["n_opt_known_nonempty"] = len(known)
            rat = [np.mean(pg_vals[gi]) / info[gi]["exact_opt"] for gi in known if pg_vals[gi]]
            row["ratio_mean_where_opt_known"] = float(np.mean(rat)) if rat else float("nan")
            row["frac_certified_optimal_nonempty"] = float(np.mean(cert)) if cert else float("nan")
            for s in [0, 1, 2, 3, 4]:
                pu = [np.mean([v <= s for v in pg_vals[gi]]) for gi in gs]
                pc = [np.mean([v <= s for v in pg_vals[gi]]) for gi in gs if info[gi]["core_edges"] > 0]
                p, lo, hi = boot_ci(pu)
                row.update({f"P_le{s}_uncond": p, f"P_le{s}_uncond_lo": lo, f"P_le{s}_uncond_hi": hi})
                p, lo, hi = boot_ci(pc)
                row.update({f"P_le{s}_nonempty": p, f"P_le{s}_nonempty_lo": lo, f"P_le{s}_nonempty_hi": hi})
            tm = [np.mean(pg_time[gi]) for gi in nonempty]
            mu, lo, hi = boot_ci(tm)
            row.update(time_mean_nonempty=mu, time_mean_nonempty_lo=lo, time_mean_nonempty_hi=hi,
                       work_mean_nonempty=float(np.mean([np.mean(pg_work[gi]) for gi in nonempty])) if nonempty else float("nan"))
            summ.append(row)
    return summ


def paired_e2(rows, baseline="random"):
    """Paired differences (per-graph mean over reps) vs baseline and vs degree2."""
    from scipy.stats import wilcoxon
    out = []
    pg = per_graph([r for r in rows if r["completed"]])
    pt = per_graph(rows, "t_stash_phase")
    cells = sorted({(r["m"], r["alpha"]) for r in rows})
    core = {(r["m"], r["alpha"], r["graph"]): r["core_edges"] for r in rows}
    for (m, a) in cells:
        keys = [k for k in pg if k[0] == m and k[1] == a and core[k] > 0]
        for base in [baseline, "degree2"]:
            for h in HEURISTICS:
                if h == base:
                    continue
                ks = [k for k in keys if pg[k].get(h) and pg[k].get(base)]
                if not ks:
                    continue
                diff = np.array([np.mean(pg[k][base]) - np.mean(pg[k][h]) for k in ks])
                dt = np.array([np.mean(pt[k][h]) - np.mean(pt[k][base]) for k in ks])
                mu, lo, hi = boot_ci(diff)
                try:
                    p = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
                except ValueError:
                    p = float("nan")
                saved = diff.mean()
                out.append(dict(m=m, alpha=a, heuristic=h, baseline=base, n_graphs=len(ks),
                                edges_saved_mean=mu, edges_saved_lo=lo, edges_saved_hi=hi,
                                rel_saving=float(saved / np.mean([np.mean(pg[k][base]) for k in ks])),
                                frac_graphs_better=float(np.mean(diff > 0)),
                                frac_graphs_equal=float(np.mean(diff == 0)),
                                frac_graphs_worse=float(np.mean(diff < 0)),
                                wilcoxon_p=p, extra_time_mean=float(dt.mean()),
                                extra_sec_per_edge_saved=float(dt.mean() / saved) if saved > 0 else float("nan")))
    return out


def professor_tests(rows, heur_simple="random", heur_best="cascade_full"):
    """Per-cell answers to the professor-critique questions (nonempty cores)."""
    out = []
    pg = per_graph([r for r in rows if r["completed"]])
    core = {(r["m"], r["alpha"], r["graph"]): r["core_edges"] for r in rows}
    lbs = {(r["m"], r["alpha"], r["graph"]): r["exact_lb"] for r in rows}
    opts = {(r["m"], r["alpha"], r["graph"]): r["exact_opt"] for r in rows}
    cells = sorted({(r["m"], r["alpha"]) for r in rows})
    for (m, a) in cells:
        allk = [k for k in pg if k[0] == m and k[1] == a]
        keys = [k for k in allk if core[k] > 0]
        best_name = heur_best if any(heur_best in pg[k] for k in keys) else (
            "cascade_pruned" if any("cascade_pruned" in pg[k] for k in keys) else "cascade_s64")
        row = dict(m=m, alpha=a, n_graphs=len(allk), n_nonempty=len(keys),
                   P_nonempty=len(keys) / len(allk) if allk else float("nan"), best_heuristic=best_name)
        if not keys:
            out.append(row)
            continue
        # Q2 disagreement among rep-0 runs of random/degree2/best
        trio = ["random", "degree2", best_name]
        dis = [len({pg[k][h][0] for h in trio if pg[k].get(h)}) > 1 for k in keys]
        row["frac_disagree_rep0"] = float(np.mean(dis))
        # oracle = best stash found by ANY run on the graph (upper bound on opt)
        oracle = {k: min(min(v) for v in pg[k].values()) for k in keys}
        row["oracle_mean"] = float(np.mean([oracle[k] for k in keys]))
        row["frac_oracle_certified"] = float(np.mean([oracle[k] == lbs[k] for k in keys]))
        row["frac_opt_known"] = float(np.mean([opts[k] is not None for k in keys]))
        row["frac_best_equals_known_opt"] = float(np.mean([np.mean([v == opts[k] for v in pg[k][best_name]])
                                                           for k in keys if opts[k] is not None])) if any(opts[k] is not None for k in keys) else float("nan")
        for s in [1, 2, 3, 4]:
            ps = np.array([np.mean([v <= s for v in pg[k][heur_simple]]) for k in keys])
            pd = np.array([np.mean([v <= s for v in pg[k]["degree2"]]) for k in keys])
            pb = np.array([np.mean([v <= s for v in pg[k][best_name]]) for k in keys])
            po = np.array([oracle[k] <= s for k in keys], float)
            # bracket on P(opt <= s | nonempty): lower uses the best stash found, upper uses proven LB
            row[f"P_le{s}_opt_lower"] = po.mean()
            row[f"P_le{s}_opt_upper"] = float(np.mean([lbs[k] <= s for k in keys]))
            row[f"P_le{s}_random"] = ps.mean()
            row[f"P_le{s}_degree2"] = pd.mean()
            row[f"P_le{s}_best"] = pb.mean()
            row[f"P_le{s}_oracle"] = po.mean()
            # Q3: graphs where heuristic choice changes the budget outcome
            row[f"frac_budget_flip_s{s}"] = float(np.mean(np.abs(pb - ps) > 0))
            # unconditional gain in success probability (best - random), incl. empty cores
            row[f"gain_uncond_s{s}"] = float((pb.sum() - ps.sum()) / len(allk))
        dsz = np.array([np.mean(pg[k][heur_simple]) - np.mean(pg[k][best_name]) for k in keys])
        row["mean_edges_saved_best_vs_random"] = float(dsz.mean())
        row["mean_rel_saved_best_vs_random"] = float(dsz.sum() / sum(np.mean(pg[k][heur_simple]) for k in keys))
        out.append(row)
    return out


def improvement_by_core_size(rows, best="cascade_full"):
    """Q5: where are improvements concentrated?  Bins of initial core size."""
    pg = per_graph([r for r in rows if r["completed"]])
    core = {(r["m"], r["alpha"], r["graph"]): r["core_edges"] for r in rows}
    bins = [(1, 10), (11, 100), (101, 1000), (1001, 10 ** 9)]
    out = []
    for lo, hi in bins:
        ks = [k for k in pg if lo <= core[k] <= hi and best in pg[k] and "random" in pg[k]]
        if not ks:
            continue
        d = np.array([np.mean(pg[k]["random"]) - np.mean(pg[k][best]) for k in ks])
        d2 = np.array([np.mean(pg[k]["degree2"]) - np.mean(pg[k][best]) for k in ks])
        mu, l, h = boot_ci(d)
        out.append(dict(core_bin=f"{lo}-{hi if hi < 10**9 else 'inf'}", n_graphs=len(ks),
                        random_mean=float(np.mean([np.mean(pg[k]["random"]) for k in ks])),
                        degree2_mean=float(np.mean([np.mean(pg[k]["degree2"]) for k in ks])),
                        best_mean=float(np.mean([np.mean(pg[k][best]) for k in ks])),
                        saved_vs_random=mu, saved_vs_random_lo=l, saved_vs_random_hi=h,
                        saved_vs_degree2=float(d2.mean()),
                        frac_graphs_improved=float(np.mean(d > 0))))
    return out


def summarize_e3(rows, opt_field="opt_known"):
    """opt_field = "opt_known" (spec: enumeration <= 30 edges/component, s <= 4)
    or "opt_known_ext" (adds the exact small-budget branch test)."""
    out = []
    fams = sorted({(r["family"], r["d"], r["m"], r["alpha"]) for r in rows})
    groups = [(f, None) for f in fams] + [((fam, d, "all", "all"), None)
                                           for fam, d in sorted({(r["family"], r["d"]) for r in rows})]
    for (fam, d, m, a), _ in groups:
        cr = [r for r in rows if r["family"] == fam and r["d"] == d
              and (m == "all" or (r["m"] == m and r["alpha"] == a))]
        info = {}
        for r in cr:
            info[(r["m"], r["alpha"], r["graph"])] = r
        G = len(info)
        n_unknown = sum(1 for r in info.values() if r[opt_field] is None)
        n_zero = sum(1 for r in info.values() if r[opt_field] == 0)
        n_pos = sum(1 for r in info.values() if r[opt_field] is not None and r[opt_field] > 0)
        for h in sorted({r["heuristic"] for r in cr}, key=lambda x: H_INDEX.get(x, 99)):
            hr = [r for r in cr if r["heuristic"] == h]
            ratios, hit = [], []
            zero_ok = []
            for r in hr:
                o = r[opt_field]
                if o is None:
                    continue
                if o == 0:
                    zero_ok.append(r["stash_size"] == 0)
                    continue
                ratios.append(r["stash_size"] / o)
                hit.append(r["stash_size"] == o)
            ratios = np.array(ratios)
            mu, lo, hi = boot_ci(ratios) if ratios.size else (float("nan"),) * 3
            out.append(dict(opt_definition=opt_field, family=fam, d=d, m=m, alpha=a, heuristic=h, n_graphs=G,
                            n_opt_zero=n_zero, n_opt_positive=n_pos, n_opt_unknown=n_unknown,
                            pct_opt_unknown=100 * n_unknown / G if G else float("nan"),
                            runs_with_ratio=int(ratios.size),
                            ratio_mean=mu, ratio_mean_lo=lo, ratio_mean_hi=hi,
                            ratio_median=float(np.median(ratios)) if ratios.size else float("nan"),
                            ratio_worst=float(ratios.max()) if ratios.size else float("nan"),
                            pct_runs_optimal=100 * float(np.mean(hit)) if hit else float("nan"),
                            zero_opt_all_zero=bool(all(zero_ok)) if zero_ok else None))
    return out


def summarize_e1(rows):
    out = []
    for (d, m, a) in sorted({(r["d"], r["m"], r["alpha"]) for r in rows}):
        cr = [r for r in rows if r["d"] == d and r["m"] == m and r["alpha"] == a]
        k = sum(r["peelable"] for r in cr)
        p, lo, hi = wilson(k, len(cr))
        ne = [r["core_edges"] for r in cr if r["core_edges"] > 0]
        out.append(dict(d=d, m=m, alpha=a, trials=len(cr), P_peelable=p, P_lo=lo, P_hi=hi,
                        core_frac_mean=float(np.mean([r["core_edges"] / r["n"] for r in cr])),
                        core_edges_median_nonempty=float(np.median(ne)) if ne else float("nan"),
                        core_edges_min_nonempty=min(ne) if ne else None,
                        rounds_mean=float(np.mean([r["rounds"] for r in cr]))))
    return out


def transition_points(e1s):
    """Empirical alpha where P(peelable) crosses 1/2 (linear interpolation)."""
    out = []
    for (d, m) in sorted({(r["d"], r["m"]) for r in e1s}):
        cr = sorted([r for r in e1s if r["d"] == d and r["m"] == m], key=lambda r: r["alpha"])
        cross = float("nan")
        for r0, r1 in zip(cr, cr[1:]):
            if r0["P_peelable"] >= 0.5 > r1["P_peelable"]:
                t = (r0["P_peelable"] - 0.5) / (r0["P_peelable"] - r1["P_peelable"])
                cross = r0["alpha"] + t * (r1["alpha"] - r0["alpha"])
                break
        # width: alpha range between P=0.9 and P=0.1
        def cross_at(level):
            for r0, r1 in zip(cr, cr[1:]):
                if r0["P_peelable"] >= level > r1["P_peelable"]:
                    t = (r0["P_peelable"] - level) / (r0["P_peelable"] - r1["P_peelable"])
                    return r0["alpha"] + t * (r1["alpha"] - r0["alpha"])
            return float("nan")
        out.append(dict(d=d, m=m, alpha_half=cross, alpha_p90=cross_at(0.9), alpha_p10=cross_at(0.1),
                        width_90_10=cross_at(0.1) - cross_at(0.9)))
    return out


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
COLORS = {"random": "#257de0", "degree2": "#f47230", "cascade_full": "#00b894",
          "cascade_s4": "#f2a600", "cascade_s16": "#ee7fac", "cascade_s64": "#008a17",
          "cascade_pruned": "#6a4ce2", "oracle": "#191919"}
MARK = {"random": "o", "degree2": "s", "cascade_full": "^", "cascade_s4": "v",
        "cascade_s16": "D", "cascade_s64": "P", "cascade_pruned": "x", "oracle": "*"}
LABEL = {"random": "A: random", "degree2": "B: degree-2", "cascade_full": "C: cascade (full)",
         "cascade_s4": "C: cascade, 4 samples", "cascade_s16": "C: cascade, 16 samples",
         "cascade_s64": "C: cascade, 64 samples", "cascade_pruned": "C: cascade (full, S>0 only)",
         "oracle": "best of all runs"}


def _style(ax):
    ax.grid(True, color="#e6e6e6", lw=0.6)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors="#444444", labelsize=8)


def make_figures(out, e1s, e2s, e3s, prof, paired):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelcolor": "#191919"})
    fd = os.path.join(out, "figures")
    os.makedirs(fd, exist_ok=True)
    seq = ["#9ec5f4", "#5a9ee8", "#257de0", "#0f4f9a", "#082b55"]

    # 1 transition
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    d3 = [r for r in e1s if r["d"] == 3]
    ms = sorted({r["m"] for r in d3})
    for i, m in enumerate(ms):
        cr = sorted([r for r in d3 if r["m"] == m], key=lambda r: r["alpha"])
        x = [r["alpha"] for r in cr]
        c = seq[min(i + (len(seq) - len(ms)), len(seq) - 1)]
        axs[0].plot(x, [r["P_peelable"] for r in cr], "-o", ms=3, lw=1.5, color=c, label=f"m={m}")
        axs[0].fill_between(x, [r["P_lo"] for r in cr], [r["P_hi"] for r in cr], color=c, alpha=0.18, lw=0)
        axs[1].plot(x, [r["core_frac_mean"] for r in cr], "-o", ms=3, lw=1.5, color=c, label=f"m={m}")
    for ax in axs[:2]:
        ax.axvline(THRESHOLD_D3, color="#666666", ls="--", lw=1)
        ax.set_xlabel("load alpha = n/m")
        _style(ax)
    axs[0].set_ylabel("P(fully 2-peelable)")
    axs[0].set_title("d=3: probability the 2-core is empty")
    axs[0].legend(frameon=False, fontsize=8)
    axs[1].set_ylabel("mean core edges / n")
    axs[1].set_title("d=3: 2-core size (fraction of edges)")
    d2 = [r for r in e1s if r["d"] == 2]
    for i, m in enumerate(sorted({r["m"] for r in d2})):
        cr = sorted([r for r in d2 if r["m"] == m], key=lambda r: r["alpha"])
        x = [r["alpha"] for r in cr]
        axs[2].plot(x, [r["P_peelable"] for r in cr], "-o", ms=3, lw=1.5, color=seq[2 + 2 * i], label=f"m={m}")
    xx = np.linspace(0.01, 0.49, 100)
    axs[2].plot(xx, np.sqrt(1 - 2 * xx) * np.exp(xx + xx ** 2), color="#f47230", lw=1, ls=":",
                label="limit sqrt(1-2a)exp(a+a^2)")
    axs[2].set_title("d=2 control: P(acyclic)")
    axs[2].set_xlabel("load alpha = n/m")
    axs[2].legend(frameon=False, fontsize=7)
    _style(axs[2])
    fig.tight_layout()
    fig.savefig(os.path.join(fd, "peeling_transition.png"), dpi=150)
    plt.close(fig)

    # 2 stash comparison (nonempty cores)
    ms = sorted({r["m"] for r in e2s})
    fig, axs = plt.subplots(2, len(ms), figsize=(4.4 * len(ms), 7), squeeze=False)
    for j, m in enumerate(ms):
        cr = [r for r in e2s if r["m"] == m]
        for h in HEURISTICS:
            hr = sorted([r for r in cr if r["heuristic"] == h and r["n_nonempty_core"] > 0], key=lambda r: r["alpha"])
            if not hr or h == "cascade_pruned":
                continue
            x = [r["alpha"] for r in hr]
            y = [r["stash_mean_nonempty"] for r in hr]
            axs[0, j].errorbar(x, y, yerr=[np.array(y) - [r["stash_mean_nonempty_lo"] for r in hr],
                                           np.array([r["stash_mean_nonempty_hi"] for r in hr]) - y],
                               marker=MARK[h], ms=4, lw=1.3, capsize=2, color=COLORS[h], label=LABEL[h])
            ref = {r["alpha"]: r["stash_mean_nonempty"] for r in cr if r["heuristic"] == "degree2"}
            axs[1, j].plot(x, [r["stash_mean_nonempty"] / ref[r["alpha"]] for r in hr],
                           marker=MARK[h], ms=4, lw=1.3, color=COLORS[h], label=LABEL[h])
        axs[0, j].set_yscale("log")
        axs[0, j].set_title(f"m={m}: mean stash | nonempty core")
        axs[1, j].set_title(f"m={m}: stash relative to degree-2 rule")
        axs[1, j].axhline(1, color="#666666", lw=0.8)
        for ax in axs[:, j]:
            ax.axvline(THRESHOLD_D3, color="#999999", ls="--", lw=0.8)
            ax.set_xlabel("load alpha")
            _style(ax)
    axs[0, 0].set_ylabel("stashed edges (log scale)")
    axs[1, 0].set_ylabel("ratio to degree-2")
    axs[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(fd, "stash_comparison.png"), dpi=150)
    plt.close(fig)

    # 3 approximation ratios
    fams = [("small", 3, "d=3, m in {30,60,120} [enumeration]", "opt_known"),
            ("near_threshold", 3, "d=3, m in {1000,4000}, alpha<=0.81 [enum.+branch]", "opt_known_ext"),
            ("d2_validation", 2, "d=2 [opt = h(G), exact]", "opt_known")]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (fam, d, title, od) in zip(axs, fams):
        rr = [r for r in e3s if r["family"] == fam and r["m"] == "all" and r["runs_with_ratio"] > 0
              and r["opt_definition"] == od]
        _style(ax)
        if not rr:
            ax.text(0.5, 0.5, "no instances with known opt > 0", ha="center", va="center",
                    transform=ax.transAxes, color="#666666")
            ax.set_title(title, fontsize=9)
            continue
        hs = [r["heuristic"] for r in rr]
        x = np.arange(len(hs))
        mean = np.array([r["ratio_mean"] for r in rr])
        ax.bar(x, mean - 1, bottom=1, color=[COLORS[h] for h in hs], width=0.6,
               yerr=[mean - [r["ratio_mean_lo"] for r in rr], np.array([r["ratio_mean_hi"] for r in rr]) - mean],
               capsize=3, ecolor="#444444", label="mean ratio (95% CI)")
        ax.scatter(x, [r["ratio_worst"] for r in rr], marker="_", s=250, color="#191919",
                   label="worst observed", zorder=3)
        short = {"random": "random", "degree2": "degree-2", "cascade_s4": "casc. 4",
                 "cascade_s16": "casc. 16", "cascade_full": "casc. full"}
        ax.set_xticks(x)
        ax.set_xticklabels([f"{short.get(h, h)}\n{r['pct_runs_optimal']:.0f}% opt" for h, r in zip(hs, rr)],
                           fontsize=7)
        ax.set_ylim(0.95, max(1.1, max(r["ratio_worst"] for r in rr) * 1.08))
        ax.set_title(f"{title}\n{rr[0]['n_opt_positive']} graphs with opt>0, "
                     f"{rr[0]['n_opt_unknown']} UNKNOWN of {rr[0]['n_graphs']}", fontsize=9)
        ax.set_ylabel("heuristic stash / optimum")
        ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(fd, "approximation_ratios.png"), dpi=150)
    plt.close(fig)

    # 4 budget success (unconditional)
    ms = sorted({r["m"] for r in e2s})
    fig, axs = plt.subplots(2, len(ms), figsize=(4.4 * len(ms), 7), squeeze=False)
    for j, m in enumerate(ms):
        cr = [r for r in e2s if r["m"] == m]
        for i, s in enumerate([1, 4]):
            ax = axs[i, j]
            for h in ["random", "degree2", "cascade_s16", "cascade_full", "cascade_pruned"]:
                hr = sorted([r for r in cr if r["heuristic"] == h], key=lambda r: r["alpha"])
                if not hr or (h == "cascade_pruned" and any(r["heuristic"] == "cascade_full" for r in cr)):
                    continue
                x = [r["alpha"] for r in hr]
                ax.plot(x, [r[f"P_le{s}_uncond"] for r in hr], marker=MARK[h], ms=4, lw=1.3, color=COLORS[h], label=LABEL[h])
                ax.fill_between(x, [r[f"P_le{s}_uncond_lo"] for r in hr], [r[f"P_le{s}_uncond_hi"] for r in hr],
                                color=COLORS[h], alpha=0.12, lw=0)
            pr = sorted([r for r in prof if r["m"] == m and r["n_nonempty"] > 0], key=lambda r: r["alpha"])
            ax.plot([r["alpha"] for r in pr],
                    [1 - r["P_nonempty"] * (1 - r[f"P_le{s}_oracle"]) for r in pr],
                    marker="*", ms=5, lw=1, ls=":", color=COLORS["oracle"], label=LABEL["oracle"])
            ax.axvline(THRESHOLD_D3, color="#999999", ls="--", lw=0.8)
            ax.set_ylim(-0.03, 1.03)
            ax.set_title(f"m={m}: P(peelable with stash <= {s})")
            ax.set_xlabel("load alpha")
            _style(ax)
    axs[0, 0].legend(frameon=False, fontsize=7)
    axs[0, 0].set_ylabel("probability (all graphs)")
    axs[1, 0].set_ylabel("probability (all graphs)")
    fig.tight_layout()
    fig.savefig(os.path.join(fd, "budget_success.png"), dpi=150)
    plt.close(fig)

    # 5 runtime vs quality: rows = m, columns = load
    from matplotlib.ticker import LogLocator, NullFormatter
    loads = [a for a in [0.82, 0.86, 0.95] if any(r["alpha"] == a for r in e2s)]
    fig, axs = plt.subplots(len(ms), len(loads), figsize=(3.8 * len(loads), 3.0 * len(ms)), squeeze=False)
    for i, m in enumerate(ms):
        for j, a in enumerate(loads):
            ax = axs[i, j]
            cr = [r for r in e2s if r["m"] == m and r["alpha"] == a and r["n_nonempty_core"] > 0]
            ref = [r for r in cr if r["heuristic"] == "degree2"]
            _style(ax)
            if not ref:
                ax.set_visible(False)
                continue
            ref = ref[0]["stash_mean_nonempty"]
            for r in cr:
                h = r["heuristic"]
                ax.scatter(r["time_mean_nonempty"] * 1e3, r["stash_mean_nonempty"] / ref, color=COLORS[h],
                           marker=MARK[h], s=45, label=LABEL[h], zorder=3)
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(LogLocator(base=10))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.axhline(1, color="#999999", lw=0.8)
            ax.set_title(f"m={m}, alpha={a} (n_graphs={ref and cr[0]['n_nonempty_core']})", fontsize=9)
            if i == len(ms) - 1:
                ax.set_xlabel("stash-phase time per graph (ms, log)")
            if j == 0:
                ax.set_ylabel("mean stash / degree-2")
    handles = {}
    for ax in axs.flat:
        for h_, l_ in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l_, h_)
    fig.legend(list(handles.values()), list(handles.keys()), loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(fd, "runtime_quality.png"), dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def analyze(out):
    raw1 = read_csv(os.path.join(out, "exp1_transition_raw.csv"))
    raw = read_csv(os.path.join(out, "raw_results.csv"))
    e2 = [r for r in raw if r["experiment"] == "E2"]
    e3 = [r for r in raw if r["experiment"] == "E3"]
    e1s = summarize_e1(raw1)
    write_csv(os.path.join(out, "exp1_summary.csv"), e1s)
    write_csv(os.path.join(out, "exp1_transition_points.csv"), transition_points(e1s))
    e2s = summarize_e2(e2)
    write_csv(os.path.join(out, "summary_results.csv"), e2s)
    paired = paired_e2(e2)
    write_csv(os.path.join(out, "exp2_paired_comparisons.csv"), paired)
    prof = professor_tests(e2)
    write_csv(os.path.join(out, "professor_tests.csv"), prof)
    write_csv(os.path.join(out, "improvement_by_core_size.csv"), improvement_by_core_size(e2))
    e3s = summarize_e3(e3) + summarize_e3(e3, "opt_known_ext")
    write_csv(os.path.join(out, "exp3_exact_summary.csv"), e3s)
    # accounting of every trial (nothing filtered silently)
    acc = dict(e1_graphs=len(raw1), e2_runs=len(e2), e2_graphs=len({(r["m"], r["alpha"], r["graph"]) for r in e2}),
               e2_timeouts=sum(r["timed_out"] for r in e2), e2_incomplete=sum(1 - r["completed"] for r in e2),
               e2_verification_failures=sum(1 for r in e2 if r["completed"] and r["verified"] is not True),
               e3_runs=len(e3), e3_graphs=len({r["graph_key"] for r in e3}),
               e3_unknown_graphs=len({r["graph_key"] for r in e3 if r["opt_known"] is None}),
               e3_timeouts=sum(r["timed_out"] for r in e3))
    with open(os.path.join(out, "accounting.json"), "w") as f:
        json.dump(acc, f, indent=2)
    make_figures(out, e1s, e2s, e3s, prof, paired)
    log(f"analysis written to {out}: {acc}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=list(PRESETS), default="smoke")
    ap.add_argument("--out", default=None)
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--only", default="e1,e2,e3", help="comma list of experiments to run")
    args = ap.parse_args(argv)
    cfg = PRESETS[args.preset]
    out = args.out or cfg["out"]
    os.makedirs(out, exist_ok=True)
    if not args.analyze_only:
        meta = dict(preset=args.preset, seed=SEED, python=sys.version, numpy=np.__version__,
                    platform=platform.platform(), started=time.strftime("%Y-%m-%d %H:%M:%S"), config=cfg)
        T0 = time.perf_counter()
        todo = args.only.split(",")
        if "e1" in todo:
            write_csv(os.path.join(out, "exp1_transition_raw.csv"), run_e1(cfg["e1"]))
        rows = []
        if "e2" in todo:
            rows += run_e2(cfg["e2"])
        if "e3" in todo:
            rows += run_e3(cfg["e3"])
        if rows:
            write_csv(os.path.join(out, "raw_results.csv"), rows)
        meta["wall_seconds"] = time.perf_counter() - T0
        with open(os.path.join(out, "run_metadata.json"), "w") as f:
            json.dump(meta, f, indent=2, default=str)
    analyze(out)


if __name__ == "__main__":
    main()
