"""Extension experiments (added after the first analysis; see ANALYSIS.md §10).

E6  Critical-window scaling.  Loads are placed on a grid that scales with m:
        alpha = ALPHA_C + x / sqrt(m),   x in a fixed list,
    so that, if the transition window has width ~ m^(-1/2), curves for
    different m should coincide when plotted against x.  For each graph we record
    peelability, whether opt = 1 exactly (some single edge destroys the whole
    core), and the stash sizes of random / degree-2 / cascade-16 / cascade-64.
    A separate, larger peelability-only sweep (vectorised peeler) fits a probit
    curve per m to estimate the window centre and width.

E7  Fragility of near-critical cores.  For nonempty cores near the threshold we
    compute C(e) for EVERY core edge (the cascade profile): how many "killer"
    edges (C(e) = |core| - 1) exist, how C(e) is distributed, and whether the
    degree-2 score S(e) predicts killers.

Usage:
    python -m src.extensions --preset smoke
    python -m src.extensions --preset standard
    python -m src.extensions --preset standard --analyze-only
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import Counter, defaultdict

import numpy as np

from .experiments import (COLORS, LABEL, MARK, _style, boot_ci, log, read_csv, wilson, write_csv)
from .generator import make_rng, random_hypergraph
from .heuristics import cascade_size, degree2_score, run_stash
from .peeling import PeelState, PyGraph, core_numpy, peel

ALPHA_C = 0.818469   # literature 2-core threshold for d = 3 (quoted, not derived)
SEED = 223_2026

PRESETS = {
    "smoke": dict(
        out="results/ext_smoke",
        e6_peel=dict(ms=[1000, 4000], xs=[-2, -1, 0, 1, 2], trials=40),
        e6=dict(ms=[1000, 4000], xs=[-1, 0, 1], graphs={1000: 8, 4000: 4},
                reps=dict(random=2, degree2=1, cascade_s16=1, cascade_s64=1)),
        e7=dict(cells=[(1000, 0.82), (4000, 0.82)], graphs=6, max_core=20000),
    ),
    "standard": dict(
        out="results/ext",
        e6_peel=dict(ms=[1000, 4000, 16000, 64000],
                     xs=[-3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3], trials=200),
        e6=dict(ms=[1000, 4000, 16000, 64000], xs=[-2, -1, -0.5, 0, 0.5, 1, 2],
                graphs={1000: 120, 4000: 60, 16000: 30, 64000: 12},
                reps=dict(random=3, degree2=2, cascade_s16=2, cascade_s64=1)),
        e7=dict(cells=[(1000, 0.81), (1000, 0.82), (1000, 0.83), (4000, 0.815), (4000, 0.82),
                       (4000, 0.825), (16000, 0.82)], graphs=40, max_core=20000),
    ),
}

E6_HEUR = ["random", "degree2", "cascade_s16", "cascade_s64"]


def alpha_of(m, x):
    return ALPHA_C + x / math.sqrt(m)


def n_of(m, x):
    return int(round(alpha_of(m, x) * m))


# --------------------------------------------------------------------------
# cascade profile helpers (tested in tests/test_extensions.py)
# --------------------------------------------------------------------------
def core_state(pg: PyGraph) -> PeelState:
    st = PeelState.fresh(pg)
    peel(st)
    return st


def opt_is_one(st: PeelState, order=None, time_limit=None):
    """Exact test of opt = 1 for a nonempty core state: True iff some active edge e has
    C(e) = |core| - 1.  Returns (answer or None if time ran out, edges tested)."""
    act = st.active_edges()
    E = len(act)
    if E == 0:
        return False, 0
    if order is not None:
        act = [act[i] for i in order]
    t0 = time.perf_counter()
    for k, e in enumerate(act):
        if cascade_size(st, e)[0] == E - 1:
            return True, k + 1
        if time_limit is not None and (k & 63) == 0 and time.perf_counter() - t0 > time_limit:
            return None, k + 1
    return False, E


def cascade_profile(st: PeelState):
    """[(edge, C(e), S(e))] for every active edge of a core state (read-only)."""
    return [(e, cascade_size(st, e)[0], degree2_score(st, e)) for e in st.active_edges()]


# --------------------------------------------------------------------------
# E6
# --------------------------------------------------------------------------
def run_e6_peel(cfg):
    rows = []
    for m in cfg["ms"]:
        t0 = time.perf_counter()
        for xi, x in enumerate(cfg["xs"]):
            n = n_of(m, x)
            for t in range(cfg["trials"]):
                g = random_hypergraph(m, n, 3, make_rng(SEED, 6, 0, m, xi, t))
                mask, _ = core_numpy(g)
                rows.append(dict(m=m, x=x, alpha=n / m, n=n, trial=t, core_edges=int(mask.sum()),
                                 peelable=int(mask.sum() == 0)))
        log(f"E6-peel m={m}: {len(cfg['xs'])} x-values x {cfg['trials']} trials in {time.perf_counter()-t0:.1f}s")
    return rows


def run_e6(cfg):
    rows = []
    for m in cfg["ms"]:
        G = cfg["graphs"][m] if m in cfg["graphs"] else cfg["graphs"][str(m)]
        for xi, x in enumerate(cfg["xs"]):
            t0 = time.perf_counter()
            n = n_of(m, x)
            for gi in range(G):
                key = (SEED, 6, 1, m, xi, gi)
                g = random_hypergraph(m, n, 3, make_rng(*key))
                pg = PyGraph(g)
                st = core_state(pg)
                core = st.n_alive
                te = time.perf_counter()
                o1, tested = (False, 0) if core == 0 else opt_is_one(
                    st, order=random.Random(gi).sample(range(core), core), time_limit=120)
                te = time.perf_counter() - te
                base = dict(m=m, x=x, alpha=n / m, n=n, graph=gi, core_edges=core,
                            opt_is_one=None if o1 is None else int(bool(o1)),
                            opt1_edges_tested=tested, opt1_time=te)
                for h in E6_HEUR:
                    for r in range(cfg["reps"][h]):
                        seed = int(np.random.SeedSequence(list(key) + [E6_HEUR.index(h), r]).generate_state(1)[0])
                        res = run_stash(pg, h, seed=seed, verify=True)
                        rows.append(dict(base, heuristic=h, rep=r, stash_size=res.stash_size,
                                         completed=int(res.completed), verified=res.verified,
                                         t_stash_phase=res.t_stash_phase))
            log(f"E6 m={m} x={x} (alpha={n/m:.4f}): {G} graphs in {time.perf_counter()-t0:.1f}s")
    return rows


def probit_fit(xs, ks, ns, init=None):
    """Fit P(peelable) = Phi((a0 - a)/s) by maximum likelihood on a grid + refinement.
    Returns (a0, s)."""
    from scipy.optimize import minimize
    from scipy.stats import norm
    xs, ks, ns = map(np.asarray, (xs, ks, ns))

    def nll(p):
        a0, ls = p
        q = norm.cdf((a0 - xs) / math.exp(ls))
        q = np.clip(q, 1e-12, 1 - 1e-12)
        return -np.sum(ks * np.log(q) + (ns - ks) * np.log(1 - q))
    best = None
    starts = ([(init[0], init[1])] if init is not None else
              [(a0, s) for a0 in np.linspace(xs.min(), xs.max(), 15) for s in [1e-3, 3e-3, 1e-2, 3e-2]])
    for a0, s in starts:
        if True:
            r = minimize(nll, [a0, math.log(s)], method="Nelder-Mead",
                         options=dict(xatol=1e-7, fatol=1e-9, maxiter=4000))
            if best is None or r.fun < best.fun:
                best = r
    return float(best.x[0]), float(math.exp(best.x[1]))


def analyze_e6(out):
    peel_rows = read_csv(os.path.join(out, "e6_peel_raw.csv"))
    rows = read_csv(os.path.join(out, "e6_raw.csv"))
    # --- probit fits per m (alpha scale) with bootstrap over trials
    fits = []
    rng = np.random.default_rng(7)
    for m in sorted({r["m"] for r in peel_rows}):
        mr = [r for r in peel_rows if r["m"] == m]
        alphas = sorted({r["alpha"] for r in mr})
        k = [sum(r["peelable"] for r in mr if r["alpha"] == a) for a in alphas]
        nn = [sum(1 for r in mr if r["alpha"] == a) for a in alphas]
        a0, s = probit_fit(alphas, k, nn)
        bs = []
        for _ in range(200):
            kb = [rng.binomial(n_, k_ / n_) for k_, n_ in zip(k, nn)]
            bs.append(probit_fit(alphas, kb, nn, init=(a0, s)))
        bs = np.array(bs)
        fits.append(dict(m=m, alpha_centre=a0, alpha_centre_lo=float(np.percentile(bs[:, 0], 2.5)),
                         alpha_centre_hi=float(np.percentile(bs[:, 0], 97.5)), width_sigma=s,
                         width_lo=float(np.percentile(bs[:, 1], 2.5)), width_hi=float(np.percentile(bs[:, 1], 97.5)),
                         width_times_sqrt_m=s * math.sqrt(m), shift_from_alpha_c=a0 - ALPHA_C))
    # exponent: log width vs log m (least squares) with bootstrap over the per-m CIs approximated
    lm = np.log([f["m"] for f in fits])
    lw = np.log([f["width_sigma"] for f in fits])
    slope, icpt = np.polyfit(lm, lw, 1)
    write_csv(os.path.join(out, "e6_probit_fits.csv"), fits)
    # --- per (m, x) summaries
    summ = []
    for (m, x) in sorted({(r["m"], r["x"]) for r in rows}):
        cr = [r for r in rows if r["m"] == m and r["x"] == x]
        graphs = sorted({r["graph"] for r in cr})
        info = {r["graph"]: r for r in cr}
        ne = [g for g in graphs if info[g]["core_edges"] > 0]
        o1_known = [g for g in ne if info[g]["opt_is_one"] is not None]
        p_peel, lo, hi = wilson(len(graphs) - len(ne), len(graphs))
        p_o1, o1lo, o1hi = wilson(sum(info[g]["opt_is_one"] for g in o1_known), len(o1_known)) if o1_known else (float("nan"),) * 3
        row = dict(m=m, x=x, alpha=cr[0]["alpha"], n_graphs=len(graphs), n_nonempty=len(ne),
                   n_opt1_unknown=len(ne) - len(o1_known), P_peelable=p_peel,
                   P_opt1_given_nonempty=p_o1, P_opt1_lo=o1lo, P_opt1_hi=o1hi,
                   P_opt_le1_uncond=(len(graphs) - len(ne) + sum(info[g]["opt_is_one"] for g in o1_known)) / len(graphs),
                   core_edges_mean_nonempty=float(np.mean([info[g]["core_edges"] for g in ne])) if ne else float("nan"))
        for h in E6_HEUR:
            pg = defaultdict(list)
            for r in cr:
                if r["heuristic"] == h:
                    pg[r["graph"]].append(r["stash_size"])
            for s_ in [1, 4]:
                v = [np.mean([z <= s_ for z in pg[g]]) for g in graphs]
                p, l, u = boot_ci(v)
                row.update({f"P_le{s_}_{h}": p, f"P_le{s_}_{h}_lo": l, f"P_le{s_}_{h}_hi": u})
            mean_ne = [np.mean(pg[g]) for g in ne]
            row[f"stash_mean_nonempty_{h}"] = float(np.mean(mean_ne)) if mean_ne else float("nan")
        row["gain4_s64_vs_random"] = row["P_le4_cascade_s64"] - row["P_le4_random"]
        row["gain1_s64_vs_random"] = row["P_le1_cascade_s64"] - row["P_le1_random"]
        summ.append(row)
    write_csv(os.path.join(out, "e6_summary.csv"), summ)
    return fits, dict(slope=float(slope), intercept=float(icpt)), summ


def figure_e6(out, fits, slope, summ, peel_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = os.path.join(out, "figures")
    os.makedirs(fd, exist_ok=True)
    ms = sorted({r["m"] for r in summ} | {r["m"] for r in peel_rows})
    seq = ["#9ec5f4", "#5a9ee8", "#257de0", "#0f4f9a", "#082b55"][-len(ms):]
    col = {m: seq[i] for i, m in enumerate(ms)}
    fig, axs = plt.subplots(2, 3, figsize=(13.5, 7.6))
    # (0,0) P(peelable) vs x (big sweep)
    ax = axs[0, 0]
    for m in ms:
        mr = [r for r in peel_rows if r["m"] == m]
        xs = sorted({r["x"] for r in mr})
        p = [np.mean([r["peelable"] for r in mr if r["x"] == x]) for x in xs]
        ax.plot(xs, p, "-o", ms=3, lw=1.5, color=col[m], label=f"m={m}")
    ax.set_title("P(peelable) vs x = (alpha - alpha_c) sqrt(m)")
    ax.set_xlabel("x")
    ax.legend(frameon=False, fontsize=8)
    # (0,1) width vs m
    ax = axs[0, 1]
    mm = [f["m"] for f in fits]
    ax.errorbar(mm, [f["width_sigma"] for f in fits],
                yerr=[[f["width_sigma"] - f["width_lo"] for f in fits], [f["width_hi"] - f["width_sigma"] for f in fits]],
                fmt="o", color="#257de0", capsize=3, label="probit width sigma_m (95% CI)")
    xx = np.array([min(mm) * 0.8, max(mm) * 1.25])
    ax.plot(xx, np.exp(slope["intercept"]) * xx ** slope["slope"], color="#257de0", lw=1,
            label=f"fit: slope {slope['slope']:.2f}")
    ax.plot(xx, fits[0]["width_sigma"] * (xx / mm[0]) ** -0.5, color="#f47230", ls=":", lw=1.2, label="reference slope -1/2")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("m")
    ax.set_title("transition width vs m")
    ax.legend(frameon=False, fontsize=7)
    # (0,2) centre vs m
    ax = axs[0, 2]
    ax.errorbar(mm, [f["alpha_centre"] for f in fits],
                yerr=[[f["alpha_centre"] - f["alpha_centre_lo"] for f in fits], [f["alpha_centre_hi"] - f["alpha_centre"] for f in fits]],
                fmt="o", color="#257de0", capsize=3)
    ax.axhline(ALPHA_C, color="#666666", ls="--", lw=1, label="alpha_c = 0.8185 (literature)")
    ax.set_xscale("log")
    ax.set_xlabel("m")
    ax.set_title("transition centre (probit fit) vs m")
    ax.legend(frameon=False, fontsize=7)
    # (1,0) P(opt=1 | nonempty)
    ax = axs[1, 0]
    for m in ms:
        sr = sorted([r for r in summ if r["m"] == m and r["n_nonempty"] > 0], key=lambda r: r["x"])
        if not sr:
            continue
        x = [r["x"] for r in sr]
        ax.plot(x, [r["P_opt1_given_nonempty"] for r in sr], "-o", ms=3, lw=1.5, color=col[m], label=f"m={m}")
        ax.fill_between(x, [r["P_opt1_lo"] for r in sr], [r["P_opt1_hi"] for r in sr], color=col[m], alpha=0.15, lw=0)
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("P(one edge destroys the core | nonempty)")
    ax.set_xlabel("x")
    ax.legend(frameon=False, fontsize=8)
    # (1,1) P(stash<=4) random vs cascade-64
    ax = axs[1, 1]
    for m in ms:
        sr = sorted([r for r in summ if r["m"] == m], key=lambda r: r["x"])
        if not sr:
            continue
        x = [r["x"] for r in sr]
        ax.plot(x, [r["P_le4_cascade_s64"] for r in sr], "-^", ms=3, lw=1.5, color=col[m], label=f"cascade-64, m={m}")
        ax.plot(x, [r["P_le4_random"] for r in sr], "--o", ms=3, lw=1, color=col[m], label=f"random, m={m}")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("P(stash <= 4): cascade-64 (solid) vs random (dashed)")
    ax.set_xlabel("x")
    ax.legend(frameon=False, fontsize=6, ncol=2)
    # (1,2) gain
    ax = axs[1, 2]
    for m in ms:
        sr = sorted([r for r in summ if r["m"] == m], key=lambda r: r["x"])
        if not sr:
            continue
        ax.plot([r["x"] for r in sr], [r["gain4_s64_vs_random"] for r in sr], "-o", ms=3, lw=1.5, color=col[m], label=f"m={m}")
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_title("gain in P(stash <= 4): cascade-64 minus random")
    ax.set_xlabel("x")
    ax.legend(frameon=False, fontsize=8)
    for ax in axs.flat:
        _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(fd, "window_scaling.png"), dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# E7
# --------------------------------------------------------------------------
def run_e7(cfg):
    graph_rows, edge_hist = [], []
    for ci, (m, a) in enumerate(cfg["cells"]):
        t0 = time.perf_counter()
        n = int(round(a * m))
        found = 0
        gi = 0
        attempts = 0
        while found < cfg["graphs"] and attempts < 20 * cfg["graphs"]:
            attempts += 1
            key = (SEED, 7, m, ci, gi)
            gi += 1
            g = random_hypergraph(m, n, 3, make_rng(*key))
            pg = PyGraph(g)
            st = core_state(pg)
            E = st.n_alive
            if E == 0 or E > cfg["max_core"]:
                graph_rows.append(dict(m=m, alpha=a, graph=gi - 1, core_edges=E, profiled=0))
                continue
            found += 1
            prof = cascade_profile(st)
            cs = np.array([c for _, c, _ in prof])
            ss = np.array([s for _, _, s in prof])
            killer = cs == E - 1
            sdist = Counter(ss.tolist())
            graph_rows.append(dict(
                m=m, alpha=a, graph=gi - 1, core_edges=E, profiled=1,
                core_vertices=sum(1 for k in st.deg if k > 0),
                n_killer=int(killer.sum()), frac_killer=float(killer.mean()),
                frac_S0=sdist.get(0, 0) / E, frac_S1=sdist.get(1, 0) / E, frac_S2=sdist.get(2, 0) / E,
                frac_S3=sdist.get(3, 0) / E,
                frac_C_ge_half=float(np.mean(cs >= 0.5 * (E - 1))),
                frac_C_le_10=float(np.mean(cs <= 10)),
                median_C=float(np.median(cs)), max_C=int(cs.max()),
                killer_S_mean=float(ss[killer].mean()) if killer.any() else float("nan"),
                nonkiller_S_mean=float(ss[~killer].mean()) if (~killer).any() else float("nan"),
                p_killer_given_maxS=float(killer[ss == ss.max()].mean()),
                p_killer_given_S_pos=float(killer[ss > 0].mean()) if (ss > 0).any() else float("nan")))
            # pooled histogram of relative cascade sizes, stored per edge but binned
            rel = cs / max(1, E - 1)
            h, _ = np.histogram(rel, bins=np.linspace(0, 1, 21))
            for b, c in enumerate(h):
                edge_hist.append(dict(m=m, alpha=a, graph=gi - 1, bin=b, count=int(c)))
        log(f"E7 m={m} alpha={a}: profiled {found} nonempty cores ({attempts} graphs) in {time.perf_counter()-t0:.1f}s")
    return graph_rows, edge_hist


def analyze_e7(out):
    gr = read_csv(os.path.join(out, "e7_graphs.csv"))
    eh = read_csv(os.path.join(out, "e7_cascade_hist.csv"))
    summ = []
    for (m, a) in sorted({(r["m"], r["alpha"]) for r in gr}):
        cr = [r for r in gr if r["m"] == m and r["alpha"] == a]
        pr = [r for r in cr if r["profiled"]]
        if not pr:
            summ.append(dict(m=m, alpha=a, graphs_generated=len(cr), profiled=0))
            continue
        fk = [r["frac_killer"] for r in pr]
        mu, lo, hi = boot_ci(fk)
        hasK = [r["n_killer"] > 0 for r in pr]
        p, plo, phi = wilson(sum(hasK), len(hasK))
        pk = [r["p_killer_given_maxS"] for r in pr if r["n_killer"] > 0]
        summ.append(dict(
            m=m, alpha=a, graphs_generated=len(cr), profiled=len(pr),
            skipped_empty=sum(1 for r in cr if not r["profiled"] and r["core_edges"] == 0),
            skipped_too_big=sum(1 for r in cr if not r["profiled"] and r["core_edges"] > 0),
            core_edges_mean=float(np.mean([r["core_edges"] for r in pr])),
            P_has_killer=p, P_has_killer_lo=plo, P_has_killer_hi=phi,
            frac_killer_mean=mu, frac_killer_lo=lo, frac_killer_hi=hi,
            frac_killer_median_among_has=float(np.median([r["frac_killer"] for r in pr if r["n_killer"] > 0])) if any(hasK) else float("nan"),
            frac_C_le_10_mean=float(np.mean([r["frac_C_le_10"] for r in pr])),
            frac_C_ge_half_mean=float(np.mean([r["frac_C_ge_half"] for r in pr])),
            frac_S0_mean=float(np.mean([r["frac_S0"] for r in pr])),
            killer_S_mean=float(np.nanmean([r["killer_S_mean"] if r["killer_S_mean"] is not None else np.nan for r in pr])) if any(hasK) else float("nan"),
            nonkiller_S_mean=float(np.nanmean([np.nan if r["nonkiller_S_mean"] is None or r["nonkiller_S_mean"] != r["nonkiller_S_mean"] else r["nonkiller_S_mean"] for r in pr])),
            n_all_edges_killers=sum(1 for r in pr if r["frac_killer"] == 1.0),
            p_killer_given_maxS_mean_among_has=float(np.mean(pk)) if pk else float("nan")))
    write_csv(os.path.join(out, "e7_summary.csv"), summ)
    return summ, gr, eh


def figure_e7(out, summ, gr, eh):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = os.path.join(out, "figures")
    os.makedirs(fd, exist_ok=True)
    cells = [(s["m"], s["alpha"]) for s in summ if s.get("profiled")]
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.9))
    ax = axs[0]
    seq = ["#9ec5f4", "#5a9ee8", "#257de0", "#0f4f9a", "#082b55", "#f47230", "#00b894", "#ee7fac"]
    centers = (np.arange(20) + 0.5) / 20
    for i, (m, a) in enumerate(cells):
        h = np.zeros(20)
        for r in eh:
            if r["m"] == m and r["alpha"] == a:
                h[r["bin"]] += r["count"]
        ax.plot(centers, h / h.sum(), "-o", ms=3, lw=1.3, color=seq[i % len(seq)], label=f"m={m}, a={a}")
    ax.set_yscale("log")
    ax.set_xlabel("relative cascade size C(e) / (|core| - 1)")
    ax.set_ylabel("fraction of core edges (log)")
    ax.set_title("cascade-size distribution over all core edges")
    ax.legend(frameon=False, fontsize=6)
    ax = axs[1]
    x = np.arange(len(cells))
    ss = [s for s in summ if s.get("profiled")]
    ax.bar(x, [s["P_has_killer"] for s in ss], color="#257de0", width=0.6,
           yerr=[[s["P_has_killer"] - s["P_has_killer_lo"] for s in ss], [s["P_has_killer_hi"] - s["P_has_killer"] for s in ss]],
           capsize=3, ecolor="#444444")
    ax.set_xticks(x)
    ax.set_xticklabels([f"m={m}\na={a}" for m, a in cells], fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_title("P(core has a killer edge)  [= P(opt = 1)]")
    ax = axs[2]
    for i, (m, a) in enumerate(cells):
        pr = [r for r in gr if r["m"] == m and r["alpha"] == a and r["profiled"] and r["n_killer"] > 0]
        ax.scatter([i] * len(pr), [r["frac_killer"] for r in pr], s=12, color="#257de0", alpha=0.6)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"m={m}\na={a}" for m, a in cells], fontsize=7)
    ax.set_title("fraction of core edges that are killers\n(cores that have >= 1)")
    for ax in axs:
        _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(fd, "fragility.png"), dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=list(PRESETS), default="smoke")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--only", default="e6peel,e6,e7")
    args = ap.parse_args(argv)
    cfg = PRESETS[args.preset]
    out = cfg["out"]
    os.makedirs(out, exist_ok=True)
    todo = args.only.split(",")
    if not args.analyze_only:
        T0 = time.perf_counter()
        if "e6peel" in todo:
            write_csv(os.path.join(out, "e6_peel_raw.csv"), run_e6_peel(cfg["e6_peel"]))
        if "e6" in todo:
            write_csv(os.path.join(out, "e6_raw.csv"), run_e6(cfg["e6"]))
        if "e7" in todo:
            g, h = run_e7(cfg["e7"])
            write_csv(os.path.join(out, "e7_graphs.csv"), g)
            write_csv(os.path.join(out, "e7_cascade_hist.csv"), h)
        with open(os.path.join(out, f"run_metadata_{'_'.join(todo)}.json"), "w") as f:
            json.dump(dict(preset=args.preset, config=cfg, alpha_c=ALPHA_C, seed=SEED,
                           wall_seconds=time.perf_counter() - T0), f, indent=2, default=str)
    fits, slope, summ = analyze_e6(out)
    figure_e6(out, fits, slope, summ, read_csv(os.path.join(out, "e6_peel_raw.csv")))
    with open(os.path.join(out, "e6_width_exponent.json"), "w") as f:
        json.dump(slope, f, indent=2)
    s7, gr, eh = analyze_e7(out)
    figure_e7(out, s7, gr, eh)
    log(f"extensions analysis written to {out}; width exponent fit {slope['slope']:.3f}")


if __name__ == "__main__":
    main()
