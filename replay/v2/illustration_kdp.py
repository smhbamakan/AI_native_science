"""Real-data illustration of KDP on FReD (not a test).

Each FReD original paper is one claim. One `assert` transaction per original
study (quality n/(n+100)); one `replicate` (reported success) or `weaken`
(failure) per replication effect; mixed outcomes are excluded by `load`.
Dependence clusters: one per replication report; author-overlap replications
join the original's cluster. Writes claim states, the Macbeth-effect log and
a two-panel figure to the current folder.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from common import load  # noqa: E402

KAPPA = dict(assert_=0.5, replicate=1.0, weaken=-1.0)
MACBETH = "10.1126/science.1130726"


def q(n):
    return n / (n + 100.0)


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


def _key(t, aware):
    if aware:
        return t["cluster"]
    return ("ORIG", True) if t["op"] == "assert" else (t["report"], False)


def bayes(T, aware=True):
    cl = {}
    for t in T:
        cl.setdefault(_key(t, aware), []).append(KAPPA["assert_" if t["op"] == "assert" else t["op"]] * t["q"])
    return 1 / (1 + np.exp(-sum(np.mean(v) for v in cl.values())))


def repw(T, aware=True, n0=2.0, mu0=0.5):
    cl = {}
    for t in T:
        k = t["cluster"] if aware else (t["report"] if t["op"] != "assert" else "ORIG")
        cl.setdefault(k, []).append((KAPPA["assert_" if t["op"] == "assert" else t["op"]], t["op"] != "assert"))
    num, den = n0 * mu0, n0
    for v in cl.values():
        w = 1.0 if any(r for _, r in v) else 0.5
        num += w * (1.0 if sum(x for x, _ in v) > 0 else 0.0)
        den += w
    return num / den


def main():
    d = load("all")
    d = d[d.y.notna()].copy()
    d["ov"] = d.overlap.fillna(0) > 0
    d["claim"] = d.paper
    keep = d.groupby("claim").report.nunique()
    D = d[d.claim.isin(keep[keep >= 2].index)].copy()
    D["n_r_f"] = D.n_r.fillna(D.n_r.median())
    D["n_o_f"] = D.n_o.fillna(D.n_o.median())

    rows = []
    for c in D.claim.unique():
        T, g = tx_log(D, c), D[D.claim == c]
        rows.append(dict(claim=c, effect=str(g.description.iloc[0])[:70], n_effects=len(g),
                         n_reports=g.report.nunique(), n_overlap_effects=int(g.ov.sum()),
                         success_rate=g.y.mean(), S_repw=repw(T), S_repw_blind=repw(T, False),
                         S_bayes=bayes(T), S_bayes_blind=bayes(T, False)))
    R = pd.DataFrame(rows).sort_values("n_reports", ascending=False)
    R.round(3).to_csv("kdp_fred_claim_states.csv", index=False)

    T = tx_log(D, MACBETH)
    pd.DataFrame([dict(order=i + 1, year=t["year"], operation=t["op"], source=t["report"],
                       dependence_cluster=t["cluster"], evidence_quality=round(t["q"], 2),
                       state_repw_after=round(repw(T[:i + 1]), 3), state_bayes_after=round(bayes(T[:i + 1]), 3))
                  for i, t in enumerate(T)]).to_csv("kdp_fred_macbeth_related_work.csv", index=False)

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 1, hspace=0.62, left=0.2, right=0.97)
    a, b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    for c in R[R.n_reports >= 3].claim:
        T = tx_log(D, c)
        xs = sorted({t["year"] for t in T})
        ys = [repw([t for t in T if t["year"] <= y]) for y in xs]
        hi = c == MACBETH
        a.step(xs, ys, where="post", color="#2a78d6" if hi else "#9a9a9a", lw=1.8 if hi else 0.9)
    a.axhline(0.5, color="#52514e", lw=0.6, ls=":")
    a.set_xlabel("Year of transaction")
    a.set_ylabel("Lens state\n(replication-weighted)")
    ov = R[R.n_overlap_effects > 0].sort_values("S_bayes_blind")
    yy = np.arange(len(ov))
    b.hlines(yy, ov.S_bayes_blind, ov.S_bayes, color="#c9c8c3")
    b.scatter(ov.S_bayes_blind, yy, color="#9a9a9a", label="overlap counted as independent")
    b.scatter(ov.S_bayes, yy, color="#eb6834", label="overlap counted once (KDP)")
    b.set_yticks(yy)
    b.set_yticklabels([e[:28] for e in ov.effect], fontsize=7)
    b.set_xlabel("Lens state (Bayesian)")
    b.legend(loc="upper center", bbox_to_anchor=(0.45, -0.25), ncol=2, frameon=False)
    fig.savefig("kdp_fred_illustration.png", dpi=400, bbox_inches="tight")


if __name__ == "__main__":
    main()
