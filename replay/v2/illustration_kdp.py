"""Real-data illustration of KDP on FReD (an illustration, not a confirmatory test).

Each FReD original paper is one claim. One `assert` transaction per original study (quality n/(n+100),
kappa 0.5); one `replicate` (reported success) or `weaken` (failure) per replication effect; mixed
outcomes are excluded by `load`. Dependence clusters: one per replication report; replications with
author overlap join the original's cluster (overlap unknown is treated as no overlap). Outputs:
  kdp_fred_claim_states.csv, kdp_fred_macbeth_related_work.csv, illustration_checks.json,
  kdp_fred_illustration.png (three panels; panel b uses the T3 sample with report-cluster bootstrap CIs).
Usage: python3 -I illustration_kdp.py [output_dir]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from common import load  # noqa: E402

KAPPA = dict(assert_=0.5, replicate=1.0, weaken=-1.0)
QDEN = 100.0
MACBETH = "10.1126/science.1130726"
SHORT = {"negative emotional eating": "Emotional eating", "Masculine generics": "Masculine generics",
         "Side effects of behavior": "Side-effect intentionality", "The two conditions": "Knowledge ascription",
         "After condition a message": "Acceptance message", "scarcity changes": "Scarcity and attention",
         "Generalized anxiety": "Anxiety and attention", "Prosociality is": "Prosociality and siblings"}


def q(n):
    return n / (n + QDEN)


def tx_log(D, c):
    g = D[D.claim == c]
    T = []
    for _, gs in g.groupby("study_o", dropna=False):
        y = gs.year_o.iloc[0]
        T.append(dict(op="assert", year=int(y) if pd.notna(y) else 0, q=q(gs.n_o_f.iloc[0]),
                      cluster="ORIG", report="original"))
    for _, r in g.iterrows():
        T.append(dict(op="replicate" if r.y == 1 else "weaken",
                      year=int(r.year_r) if pd.notna(r.year_r) else 9999, q=q(r.n_r_f),
                      cluster="ORIG" if r.ov else r.report, report=r.report))
    return sorted(T, key=lambda t: (t["year"], t["op"] != "assert"))


def _k(t):
    return KAPPA["assert_" if t["op"] == "assert" else t["op"]]


def bayes(T, aware=True):
    cl = {}
    for t in T:
        key = t["cluster"] if aware else (("ORIG", True) if t["op"] == "assert" else (t["report"], False))
        cl.setdefault(key, []).append(_k(t) * t["q"])
    return 1 / (1 + np.exp(-sum(np.mean(v) for v in cl.values())))


def repw(T, aware=True, n0=2.0, mu0=0.5):
    cl = {}
    for t in T:
        key = t["cluster"] if aware else (t["report"] if t["op"] != "assert" else "ORIG")
        cl.setdefault(key, []).append((_k(t), t["op"] != "assert"))
    num, den = n0 * mu0, n0
    for v in cl.values():
        w = 1.0 if any(r for _, r in v) else 0.5
        num += w * (1.0 if sum(x for x, _ in v) > 0 else 0.0)
        den += w
    return num / den


def claims():
    d = load("all")
    d = d[d.y.notna()].copy()
    d["ov"] = d.overlap.fillna(0) > 0
    d["claim"] = d.paper
    keep = d.groupby("claim").report.nunique()
    D = d[d.claim.isin(keep[keep >= 2].index)].copy()
    D["n_r_f"] = D.n_r.fillna(D.n_r.median())
    D["n_o_f"] = D.n_o.fillna(D.n_o.median())
    return d, D


def states(D):
    rows = []
    for c in D.claim.unique():
        T, g = tx_log(D, c), D[D.claim == c]
        rows.append(dict(claim=c, effect=str(g.description.iloc[0]), n_effects=len(g), n_reports=g.report.nunique(),
                         n_overlap_effects=int(g.ov.sum()), success_rate=g.y.mean(),
                         S_repw=repw(T), S_repw_blind=repw(T, False), S_bayes=bayes(T), S_bayes_blind=bayes(T, False)))
    return pd.DataFrame(rows).sort_values("n_reports", ascending=False)


def t3_rates(B=4000, seed=11):
    rng = np.random.default_rng(seed)
    out = {}
    for s in ("development", "holdout"):
        t = load(s)
        t["ov"] = (t.overlap > 0).astype(float).where(t.overlap.notna())
        t["lr"] = np.log(t.n_r / t.n_o)
        t = t[t.y.notna() & t.ov.notna() & t.lr.notna()]
        for grp, flag in (("overlap", 1.0), ("independent", 0.0)):
            g = t[t.ov == flag]
            byr = {r: x.y.values for r, x in g.groupby("report")}
            reps = list(byr)
            bs = [np.concatenate([byr[r] for r in rng.choice(reps, len(reps))]).mean() for _ in range(B)]
            out[(s, grp)] = dict(k=int(g.y.sum()), n=len(g), rate=float(g.y.mean()), reports=len(reps),
                                 lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
    return out


def sensitivity(D):
    global QDEN
    res, base = {}, (QDEN, KAPPA["assert_"])
    for qd in (50.0, 100.0, 200.0):
        for ka in (0.25, 0.5, 1.0):
            QDEN, KAPPA["assert_"] = qd, ka
            o = states(D)
            o = o[o.n_overlap_effects > 0]
            res[f"q=n/(n+{int(qd)}), kappa_assert={ka}"] = dict(
                n=len(o), bayes_lowered=int((o.S_bayes < o.S_bayes_blind).sum()),
                repw_lowered=int((o.S_repw < o.S_repw_blind - 1e-12).sum()))
    QDEN, KAPPA["assert_"] = base
    return res


def draw(D, R, T3, path):
    sel = R[R.n_reports >= 3]
    ov = R[R.n_overlap_effects > 0].sort_values("S_bayes_blind")
    fig = plt.figure(figsize=(7.2, 8.0))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 0.75, 1], hspace=0.75, left=0.2, right=0.97)
    a, b, c = (fig.add_subplot(gs[i]) for i in range(3))
    for cc in sel.claim:
        T = tx_log(D, cc)
        xs = sorted({t["year"] for t in T})
        ys = [repw([t for t in T if t["year"] <= y]) for y in xs]
        hi = cc == MACBETH
        col = "#2a78d6" if hi else "#9a9a9a"
        a.step(xs, ys, where="post", color=col, lw=1.8 if hi else 0.9, zorder=3 if hi else 2)
        a.plot([xs[-1]], [ys[-1]], "o", ms=4 if hi else 3, color=col, zorder=4 if hi else 2)
    a.axhline(0.5, color="#52514e", lw=0.6, ls=":", zorder=1)
    a.text(1995.5, 0.51, "prior", color="#52514e", fontsize=7, va="bottom")
    a.text(2006, 0.62, "Macbeth effect", color="#2a78d6", fontsize=8, va="bottom")
    a.set_xlabel("Year of transaction")
    a.set_ylabel("Lens state\n(replication-weighted)")
    a.set_title(f"All {len(sel)} claims with three or more replication reports end below the prior", loc="left")
    a.margins(x=0.04, y=0.1)
    ypos = {"development": 1, "holdout": 0}
    for s in ("development", "holdout"):
        for grp, col, dy in (("independent", "#9a9a9a", -0.13), ("overlap", "#eb6834", 0.13)):
            r = T3[(s, grp)]
            b.errorbar(r["rate"], ypos[s] + dy, xerr=[[r["rate"] - r["lo"]], [r["hi"] - r["rate"]]], fmt="o", ms=5,
                       color=col, capsize=2, lw=1)
            b.text(r["hi"] + 0.012, ypos[s] + dy, f"{r['k']}/{r['n']} ({r['reports']} reports)", va="center", fontsize=7, color=col)
    b.set_yticks([1, 0]); b.set_yticklabels(["Development half", "Holdout half"])
    b.set_xlim(0.3, 1.25); b.set_ylim(-0.5, 1.6)
    b.set_xlabel("Replication effects reported successful (share)")
    b.set_title("Replications sharing an author with the original succeed more often", loc="left")
    b.set_xticks([0.4, 0.6, 0.8, 1.0])
    b.text(0.31, 1.38, "independent", color="#9a9a9a", fontsize=8)
    b.text(0.48, 1.38, "author overlap", color="#eb6834", fontsize=8)
    yy = np.arange(len(ov))
    for i, (_, r) in enumerate(ov.iterrows()):
        c.plot([r.S_bayes_blind, r.S_bayes], [i, i], color="#c9c8c3", lw=1.2, zorder=1)
    c.axvline(0.5, color="#52514e", lw=0.6, ls=":", zorder=0)
    c.text(0.507, len(ov) - 1.5, "no evidence", color="#52514e", fontsize=7, va="center")
    c.scatter(ov.S_bayes_blind, yy, s=26, color="#9a9a9a", label="overlap counted as independent", zorder=2)
    c.scatter(ov.S_bayes, yy, s=26, color="#eb6834", label="overlap counted once (KDP)", zorder=3)
    c.set_yticks(yy)
    c.set_yticklabels([next(v for k, v in SHORT.items() if e.startswith(k)) for e in ov.effect])
    c.set_xlabel("Lens state (Bayesian)")
    n_low = int((ov.S_bayes < ov.S_bayes_blind).sum())
    c.set_title(f"Counting author-overlap replications once lowers {n_low} of {len(ov)} claim states", loc="left")
    c.legend(loc="upper center", bbox_to_anchor=(0.45, -0.25), ncol=2, frameon=False)
    c.margins(x=0.06, y=0.08)
    for ax, L in ((a, "a"), (b, "b"), (c, "c")):
        ax.text(-0.2, 1.04, L, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.savefig(path, dpi=400, bbox_inches="tight")
    return fig


def main(out="."):
    out = Path(out)
    _, D = claims()
    R = states(D)
    R.round(3).to_csv(out / "kdp_fred_claim_states.csv", index=False)
    T = tx_log(D, MACBETH)
    pd.DataFrame([dict(order=i + 1, year=t["year"], operation=t["op"], source=t["report"],
                       dependence_cluster=t["cluster"], evidence_quality=round(t["q"], 2),
                       state_repw_after=round(repw(T[:i + 1]), 3), state_bayes_after=round(bayes(T[:i + 1]), 3))
                  for i, t in enumerate(T)]).to_csv(out / "kdp_fred_macbeth_related_work.csv", index=False)
    T3 = t3_rates()
    json.dump(dict(sensitivity=sensitivity(D), t3_report_bootstrap={f"{a}|{b}": v for (a, b), v in T3.items()}),
              open(out / "illustration_checks.json", "w"), indent=1)
    fig = draw(D, R, T3, out / "kdp_fred_illustration.png")
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
