"""Pre-registered v3 tests H5-H7 (see prereg_v3/PREREG_V3.md). Seeds 2000-2029. Writes v3_results.json and v3_per_seed.csv."""
import json
import numpy as np
from multiprocessing import Pool
from scipy.stats import wilcoxon, spearmanr
from aepso import run, pooled_lens, replication_lens, credit_validity, MU0

SEEDS = list(range(2000, 2030))
LAB = dict(n_labs=10, lab_size=4, n_flawed_labs=3, rho_lab=0.3)


def auc(score, lab):
    lab = np.asarray(lab, bool); score = np.asarray(score, float)
    P, N = lab.sum(), (~lab).sum()
    if P == 0 or N == 0:
        return np.nan
    from scipy.stats import rankdata
    r = rankdata(score)
    return (r[lab].sum() - P * (P + 1) / 2) / (P * N)


def lab_run(job):
    unit, seed = job
    r = run("NA2", "stationary", seed, lens_unit=unit, **LAB)
    st = r["_state"]; kS, kC, leg, p, M = st["kS"], st["kC"], st["leg"], st["p"], st["Mlab"]
    T = st["world"].T_cell
    out = dict(error=float(r["error"][-1]), regret=float(r["final_regret"]), false_canon=float(r["false_canon"]),
               canon_art=float(r["canon_art"][-1]))
    if unit == "agent":                       # H6 on the dependence-blind community's log
        Sa, ca = pooled_lens(kS, kC, leg, include_legacy=True)
        S_ag = replication_lens(kS, kC, st["lw"], leg, p["n0"], st["m"])[0]
        S_lab = replication_lens(kS @ M, kC @ M, st["lw"], leg, p["n0"], st["m"])[0]
        ev = ca > 0
        sub = ev & (Sa >= 0.4); y = T < 0.3
        n_ag = (kC > 0).sum(1) + leg["nag"]; n_lab = ((kC @ M) > 0).sum(1) + leg["nag"]
        out.update(auc_div=auc(np.abs(S_ag - S_lab)[sub], y[sub]), auc_count=auc(-n_ag[sub].astype(float), y[sub]),
                   auc_labcount=auc(-n_lab[sub].astype(float), y[sub]), n_pos=int(y[sub].sum()), n_sub=int(sub.sum()))
    return unit, seed, out


def credit_run(job):
    tau, seed = job
    r = run("NA2", "shift", seed, tau_mem=tau)
    cv = credit_validity(r, n_perm=100, seed=seed)
    return tau, seed, float(cv["rho_kdp"])


def boot(d, B=10000, seed=1):
    rng = np.random.default_rng(seed); d = np.asarray(d)
    m = rng.choice(d, size=(B, len(d))).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run_max = 0
    for k, i in enumerate(order):
        run_max = max(run_max, (len(ps) - k) * ps[i]); adj[i] = min(1.0, run_max)
    return adj


if __name__ == "__main__":
    with Pool() as pool:
        L = pool.map(lab_run, [(u, s) for u in ("agent", "lab") for s in SEEDS])
        C = pool.map(credit_run, [(t, s) for t in (25.0, np.inf) for s in SEEDS])
    R = {(u, s): o for u, s, o in L}
    A = {k: np.array([R[("agent", s)][k] for s in SEEDS]) for k in ("error", "regret", "false_canon", "canon_art")}
    B = {k: np.array([R[("lab", s)][k] for s in SEEDS]) for k in A}
    res = {}
    d5 = B["error"] - A["error"]
    res["H5"] = dict(error_agent=float(A["error"].mean()), error_lab=float(B["error"].mean()), diff=float(d5.mean()), ci=boot(d5),
                     p=float(wilcoxon(B["error"], A["error"], alternative="less").pvalue),
                     false_canon_agent=int(A["false_canon"].sum()), false_canon_lab=int(B["false_canon"].sum()),
                     regret_agent=float(A["regret"].mean()), regret_lab=float(B["regret"].mean()),
                     artifact_canon_agent=int(A["canon_art"].sum()), artifact_canon_lab=int(B["canon_art"].sum()))
    a_div = np.array([R[("agent", s)]["auc_div"] for s in SEEDS]); a_cnt = np.array([R[("agent", s)]["auc_count"] for s in SEEDS])
    a_lc = np.array([R[("agent", s)]["auc_labcount"] for s in SEEDS])
    ok = np.isfinite(a_div) & np.isfinite(a_cnt)
    d6 = a_div[ok] - a_cnt[ok]
    res["H6"] = dict(n_runs=int(ok.sum()), auc_div_median=float(np.median(a_div[ok])), auc_count_median=float(np.median(a_cnt[ok])),
                     auc_labcount_median=float(np.nanmedian(a_lc[ok])), diff=float(d6.mean()), ci=boot(d6),
                     p=float(wilcoxon(a_div[ok], a_cnt[ok], alternative="greater").pvalue),
                     positives_median=float(np.median([R[("agent", s)]["n_pos"] for s in SEEDS])))
    rc = {(t, s): v for t, s, v in C}
    r25 = np.array([rc[(25.0, s)] for s in SEEDS]); rinf = np.array([rc[(np.inf, s)] for s in SEEDS])
    d7 = r25 - rinf
    res["H7"] = dict(rho_decay_median=float(np.median(r25)), rho_nodecay_median=float(np.median(rinf)), diff=float(d7.mean()), ci=boot(d7),
                     p=float(wilcoxon(r25, rinf, alternative="greater").pvalue))
    adj = holm(np.array([res[h]["p"] for h in ("H5", "H6", "H7")]))
    for h, a in zip(("H5", "H6", "H7"), adj):
        res[h]["p_holm"] = float(a)
    json.dump(res, open("v3_results.json", "w"), indent=1)
    import csv
    with open("v3_per_seed.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["seed", "err_agent", "err_lab", "auc_div", "auc_count", "auc_labcount", "rho_decay", "rho_nodecay"])
        for k, s in enumerate(SEEDS):
            w.writerow([s, A["error"][k], B["error"][k], a_div[k], a_cnt[k], a_lc[k], r25[k], rinf[k]])
    print(json.dumps(res, indent=1))
