"""Round 4 at lower sampling density: same 0-30% region, fewer points.

Only the number of points per 5% band changes (every 1st / 2nd / 4th / 8th
point of the band).  Everything else is identical to h1_round4.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import qmc, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h1_common as r1
import h1_round4 as m

A_TARGET = r1.A_TARGET


def build(step):
    X, eps, dr, a, valid, pred0, pct, w0 = m.load()
    _, _, stop = m.walk(pct, valid)
    region = np.zeros(len(pct), bool)
    for k in range(stop + 1):
        idx = np.where((pct >= 0.05 * k) & (pct < 0.05 * (k + 1)))[0][::step]
        region[idx] = True
    return X[region], eps[region], a[region], valid[region]


def evaluate(step, verbose=True):
    XR, eR, aR, vR = build(step)
    ZR = r1.norm_z(XR)
    hol = np.zeros(len(XR), bool)
    hol[::5] = True
    tr = ~hol
    mtr = tr & vR
    w1 = r1.fit_quadratic_logeps(ZR[mtr], eR[mtr])
    hv = hol & vR
    ph = np.exp(r1.pred_quadratic_logeps(w1, ZR[hv]))
    ah = eR[hv]
    rel = np.abs(ph / ah - 1)
    tail = ah <= 0.15
    centers, sigma = m.make_rbf(ZR[tr])
    (alpha, cv_ll), _ = m.select_alpha(ZR[tr], vR[tr], centers, sigma)
    ex = m.fit_existence(ZR[tr], vR[tr].astype(float), alpha, centers, sigma)
    p = m.predict_existence(ex, ZR)
    y = vR[hol].astype(int)
    o = np.argsort(-p[hol])
    out = dict(step=step, n=len(XR), u=int(vR.sum()), alpha=alpha,
               med=100 * np.median(rel), p90=100 * np.percentile(rel, 90),
               tail=100 * np.median(rel[tail]) if tail.sum() > 3 else float("nan"),
               ll=m.logloss(y.astype(float), p[hol]),
               auc=r1.auc_score(y, p[hol]),
               ece=m.ece(y.astype(float), p[hol]),
               top100=100 * y[o[:100]].mean() if len(y) >= 100 else float("nan"))
    if verbose:
        print("%-6s %6d %5d %6.1f%% | eps %4.1f%% / p90 %5.1f%% | tail %5.1f%% | "
              "exist ll %.3f auc %.3f ece %.3f top100 %3.0f%% | alpha %.2f" % (
                  "1/%d" % step, out["n"], out["u"], 100 * out["u"] / out["n"],
                  out["med"], out["p90"], out["tail"], out["ll"], out["auc"],
                  out["ece"], out["top100"], out["alpha"]))
    return out, (XR, eR, aR, vR, ex, w1)


def propose_and_save(step, XR, eR, aR, vR, ex, w1):
    lo = np.quantile(XR[vR], 0.01, axis=0)
    hi = np.quantile(XR[vR], 0.99, axis=0)
    u = qmc.Sobol(d=4, scramble=True, seed=m.SEED + 5).random(1 << 16)
    Xc = lo + u * (hi - lo)
    ec = np.exp(r1.pred_quadratic_logeps(w1, r1.norm_z(Xc)))
    pc = m.predict_existence(ex, r1.norm_z(Xc))
    keep = pc >= m.P_FLOOR
    order = np.where(keep)[0][np.argsort(ec[keep])]
    picked = []
    for i in order:
        if any(np.hypot(*(Xc[i, :2] - Xc[j, :2])) < 0.15 for j in picked):
            continue
        picked.append(int(i))
        if len(picked) >= 8:
            break
    rows = [[r1.TF_A] + (1e3 * Xc[i]).tolist() for i in picked]
    np.savetxt(m.OUT / "round4_low_candidates.csv", np.array(rows), delimiter=",", fmt="%.6f")
    print("\n1/%d density candidates:" % step)
    for n, i in enumerate(picked):
        print("  #%d PF %.2f HW %.2f IVF %.0f OVF %.0f | pred eps %.4f | pred p %.3f" % (
            n + 1, Xc[i, 0], Xc[i, 1], Xc[i, 2], Xc[i, 3], ec[i], pc[i]))
    np.savez(m.OUT / "round4_low_models.npz", prop_eps=ec[picked], prop_p=pc[picked],
             prop_X=Xc[picked])


if __name__ == "__main__":
    print("%-6s %6s %5s %7s | %s" % ("step", "N", "usable", "rate", "models"))
    best = None
    for step in (1, 2, 4, 8):
        out, data = evaluate(step)
        if step == 8:
            propose_and_save(step, *data)
