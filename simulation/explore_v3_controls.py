"""Exploratory controls for v3 (not pre-registered; run after v3_results.json).

C1 (H5 admission confound): on the same final log, compare the knowledge-state error of the
agent-level and laboratory-level replication lenses over one common claim set (claims with
evidence from at least two laboratories), so that admission and the evaluated set are matched.
Done on the logs of both communities (LAB-A and LAB-L).
C2 (H6 diagnostic): within the H6 evaluation set, Spearman correlation of lens divergence with
the number of independent agents, for overstated and other claims.
Seeds 2000-2029, as in v3. Writes v3_controls.json.
"""
import json
import numpy as np
from multiprocessing import Pool
from scipy.stats import wilcoxon, spearmanr
from aepso import run, pooled_lens, replication_lens
from run_v3 import LAB, SEEDS, boot


def job(args):
    unit, seed = args
    r = run("NA2", "stationary", seed, lens_unit=unit, **LAB)
    st = r["_state"]; kS, kC, leg, p, M = st["kS"], st["kC"], st["leg"], st["p"], st["Mlab"]
    T = st["world"].T_cell
    S_ag = replication_lens(kS, kC, st["lw"], leg, p["n0"], 0)[0]
    S_lab = replication_lens(kS @ M, kC @ M, st["lw"], leg, p["n0"], 0)[0]
    n_lab = ((kC @ M) > 0).sum(1); n_ag = (kC > 0).sum(1)
    common = n_lab >= 2
    out = dict(err_ag=float(np.abs(S_ag - T)[common].mean()), err_lab=float(np.abs(S_lab - T)[common].mean()),
               n_common=int(common.sum()))
    if unit == "agent":
        Sa, ca = pooled_lens(kS, kC, leg, include_legacy=True)
        sub = (ca > 0) & (Sa >= 0.4); y = T < 0.3
        div = np.abs(S_ag - S_lab)
        out["rho_div_nag"] = float(spearmanr(div[sub], n_ag[sub]).correlation) if sub.sum() > 3 else np.nan
        out["nag_pos"] = float(np.median(n_ag[sub & y])) if (sub & y).any() else np.nan
        out["nag_neg"] = float(np.median(n_ag[sub & ~y])) if (sub & ~y).any() else np.nan
    return unit, seed, out


if __name__ == "__main__":
    with Pool() as pool:
        R = {(u, s): o for u, s, o in pool.map(job, [(u, s) for u in ("agent", "lab") for s in SEEDS])}
    res = {}
    for u in ("agent", "lab"):
        a = np.array([R[(u, s)]["err_ag"] for s in SEEDS]); b = np.array([R[(u, s)]["err_lab"] for s in SEEDS])
        d = b - a
        res[f"C1_log_{u}"] = dict(err_agent_lens=float(a.mean()), err_lab_lens=float(b.mean()), diff=float(d.mean()), ci=boot(d),
                                 p_two_sided=float(wilcoxon(b, a).pvalue), lab_better=int((d < 0).sum()),
                                 n_common_median=float(np.median([R[(u, s)]["n_common"] for s in SEEDS])))
    rho = np.array([R[("agent", s)]["rho_div_nag"] for s in SEEDS])
    res["C2"] = dict(rho_div_nagents_median=float(np.nanmedian(rho)),
                     nagents_overstated_median=float(np.nanmedian([R[("agent", s)]["nag_pos"] for s in SEEDS])),
                     nagents_other_median=float(np.nanmedian([R[("agent", s)]["nag_neg"] for s in SEEDS])))
    json.dump(res, open("v3_controls.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
