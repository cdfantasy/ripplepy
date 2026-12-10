"""Round 3, offline: run the whole 5%-band protocol on the existing 65k database.

Why offline is legitimate: the 65k scan already sampled the engineering box at
0.2048 points/kA^4, which is exactly the training-set density (1024 points in
5,000 kA^4).  Each 5% band therefore already holds ~3,277 points, i.e. the
"density-matched" band sample is simply a subset of the database.  No new field
computation is needed except for the handful of model-proposed candidates.

Two runs, identical protocol, only the density differs:
  full : every band member        (3,277 per band)
  low  : every 8th band member    (  410 per band)

Stages:
  analyze   (writes both reports + comparison + candidate csv)
  verify    (computes the candidates, appends the checked values)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import active_learning_round1 as r1  # noqa: E402

OUT = r1.OUTDIR
CAND_CSV = OUT / "round3offline_candidates.csv"
VERIFY_H5 = OUT / "round3offline_verify.h5"
N_BANDS_MAX = 8
USABLE_TARGET = 300
A_TARGET = r1.A_TARGET
SEED = 20261208


# ---------------------------------------------------------------------------
def _load():
    f = r1.load_scan(r1.REF_H5)
    X, eps, dr, a, _, valid = f
    return X, eps, dr, a, valid


def _bands(X, valid):
    """Predicted eps and its percentile over the supplied points."""
    X0, eps0, _, _, _, v0 = r1.load_scan(r1.REF_H5)
    m = np.all((X0 >= r1.D0_LO) & (X0 <= r1.D0_HI), axis=1) & v0
    w = r1.fit_quadratic_logeps(r1.norm_z(X0[m]), eps0[m])
    pred = np.exp(r1.pred_quadratic_logeps(w, r1.norm_z(X)))
    pct = np.argsort(np.argsort(pred)) / len(pred)
    return pred, pct


def _walk(pct, valid, step=1):
    """Accumulate 5% bands until USABLE_TARGET usable points; return the mask."""
    region = np.zeros(len(pct), bool)
    rows = []
    cum = 0
    stop = None
    for k in range(N_BANDS_MAX):
        m = (pct >= 0.05 * k) & (pct < 0.05 * (k + 1))
        idx = np.where(m)[0][::step]
        band_mask = np.zeros(len(pct), bool)
        band_mask[idx] = True
        u = int((band_mask & valid).sum())
        cum += u
        rows.append((k, len(idx), u, cum))
        region |= band_mask
        if stop is None and cum >= USABLE_TARGET:
            stop = k
    if stop is None:
        stop = N_BANDS_MAX - 1
    region = np.zeros(len(pct), bool)
    for k in range(stop + 1):
        m = (pct >= 0.05 * k) & (pct < 0.05 * (k + 1))
        idx = np.where(m)[0][::step]
        region[idx] = True
    return region, rows, stop


def _local_rate(X, valid, region):
    P = X[region][:, :2]
    tree = cKDTree(P)
    _, nn = tree.query(P, k=min(41, len(P)))
    return valid[region][nn[:, 1:]].mean(axis=1)


def _models(X, eps, a, valid, region, tag):
    XR, eR, vR, aR = X[region], eps[region], valid[region], a[region]
    ZR = r1.norm_z(XR)
    F = r1.basis(ZR)
    hol = np.zeros(len(XR), bool)
    hol[::5] = True
    tr = ~hol
    beta, cov = r1.fit_logistic(F[tr], vR[tr].astype(float), alpha=1.0)
    p_hol, _ = r1.pred_logistic(beta, cov, F[hol])
    auc = r1.auc_score(vR[hol].astype(int), p_hol) if 0 < vR[hol].sum() < hol.sum() else float("nan")
    order = np.argsort(-p_hol)[:200]
    yield200 = int(vR[hol][order].sum())

    m = tr & vR
    w1 = r1.fit_quadratic_logeps(ZR[m], eR[m])
    pred = np.exp(r1.pred_quadratic_logeps(w1, ZR[hol & vR]))
    acc = r1._err_block(pred, eR[hol & vR])
    # nominal-box model on the same holdout
    X0, eps0, _, _, _, v0 = r1.load_scan(r1.REF_H5)
    m0 = np.all((X0 >= r1.D0_LO) & (X0 <= r1.D0_HI), axis=1) & v0
    w0 = r1.fit_quadratic_logeps(r1.norm_z(X0[m0]), eps0[m0])
    pred0 = np.exp(r1.pred_quadratic_logeps(w0, ZR[hol & vR]))
    acc0 = r1._err_block(pred0, eR[hol & vR])
    return dict(beta=beta, cov=cov, w1=w1, w0=w0, auc=auc, yield200=yield200,
                acc=acc, acc0=acc0, hol=hol, p_hol=p_hol, vR=vR, eR=eR, aR=aR,
                XR=XR, rateR=_local_rate(X, valid, region))


def _report(path, title, rows, stop, mdl, tag):
    L = []
    A = L.append
    A(f"# {title}\n")
    A("Source: the existing 65,536-point database (no new field computation).\n")
    A("## The 5% walk\n")
    A("| band | points | usable | cumulative |")
    A("|---|---:|---:|---:|")
    for k, n, u, c in rows:
        star = " **stop**" if k == stop else ""
        A(f"| {5*k}-{5*(k+1)}% | {n} | {u} | {c}{star} |")
    A(f"\nRegion = bands 0-{5*(stop+1)}%: {len(mdl['vR'])} points, "
      f"{int(mdl['vR'].sum())} usable ({100*mdl['vR'].mean():.1f}%).\n")
    A("## Models (20% held out)\n")
    A("| model | median rel err | p90 | R2(log) | Spearman |")
    A("|---|---:|---:|---:|---:|")
    for nm, acc in (("nominal-box model", mdl["acc0"]), ("region model", mdl["acc"])):
        A(f"| {nm} | {100*acc['med']:.1f}% | {100*acc['p90']:.1f}% | {acc['r2']:.3f} | {acc['rho']:.3f} |")
    A(f"\nexistence model: ranking {mdl['auc']:.3f}; of the 200 holdout points it "
      f"likes most, {mdl['yield200']} really work "
      f"({100*mdl['yield200']/200:.0f}%).\n")
    ok = mdl["vR"] & (mdl["aR"] >= A_TARGET + 0.010)
    A("## What robustness costs\n")
    A("| local usable rate floor | N | best eps | PF | HW | IVF | OVF | target radius |")
    A("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for q in (0.0, 0.4, 0.5, 0.6, 0.7, 0.8):
        s = ok & (mdl["rateR"] >= q)
        if not s.any():
            continue
        cand = np.where(s)[0]
        i = int(cand[np.argmin(mdl["eR"][cand])])
        A(f"| {q:.1f} | {int(s.sum())} | {mdl['eR'][i]:.4f} | {mdl['XR'][i,0]:.2f} | "
          f"{mdl['XR'][i,1]:.2f} | {mdl['XR'][i,2]:.0f} | {mdl['XR'][i,3]:.0f} | {mdl['aR'][i]:.4f} |")
    Path(path).write_text("\n".join(L) + "\n")


def _propose(mdl, X, valid, region, n=8, radius=0.25):
    """Candidates are only drawn near measured usable points.

    A quadratic fitted inside the region must not be evaluated far outside it:
    both models extrapolate to nonsense at the box faces (the first attempt put
    every candidate at HW ~ 10 kA).  Restricting the pool to the neighbourhood
    of the measured usable set is the only defensible support.
    """
    ref = r1.norm_z(X[region & valid])
    tree = cKDTree(ref)
    u = qmc.Sobol(d=4, scramble=True, seed=SEED + 3).random(1 << 16)
    Xc = r1.BOX_LO + u * (r1.BOX_HI - r1.BOX_LO)
    Zc = r1.norm_z(Xc)
    Fc = r1.basis(Zc)
    pc, _ = r1.pred_logistic(mdl["beta"], mdl["cov"], Fc)
    ec = np.exp(r1.pred_quadratic_logeps(mdl["w1"], Zc))
    dist, _ = tree.query(Zc)
    keep = dist < radius
    pfloor = np.quantile(pc[keep], 0.70)
    sel = np.where(keep & (pc >= pfloor))[0]
    order = sel[np.argsort(ec[sel])]
    picked = []
    for i in order:
        if any(np.hypot(*(Xc[i, :2] - Xc[j, :2])) < 0.15 for j in picked):
            continue
        picked.append(int(i))
        if len(picked) >= n:
            break
    return Xc[picked], ec[picked], pc[picked], dist[picked]


def stage_analyze():
    X, eps, dr, a, valid = _load()
    pred, pct = _bands(X, valid)
    full = _walk(pct, valid, step=1)
    low = _walk(pct, valid, step=8)
    mf = _models(X, eps, a, valid, full[0], "full")
    ml = _models(X, eps, a, valid, low[0], "low")
    _report(OUT / "round3offline_report.md",
            "Round 3 offline, full density (every band member)", full[1], full[2], mf, "full")
    _report(OUT / "round3offline_low_report.md",
            "Round 3 offline, 1/8 density (every 8th band member)", low[1], low[2], ml, "low")

    Xc, ec, pc, dist = _propose(mf, X, valid, full[0])
    rows = []
    L = ["# Model-proposed candidates\n",
         "| # | PF | HW | IVF | OVF | pred eps | pred usable | nearest measured (kA) |",
         "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for i in range(len(Xc)):
        L.append(f"| {i+1} | {Xc[i,0]:.2f} | {Xc[i,1]:.2f} | {Xc[i,2]:.0f} | {Xc[i,3]:.0f} | "
                 f"{ec[i]:.4f} | {pc[i]:.2f} | {dist[i]:.3f} |")
        rows.append([r1.TF_A, 1e3 * Xc[i, 0], 1e3 * Xc[i, 1], 1e3 * Xc[i, 2], 1e3 * Xc[i, 3]])
    np.savetxt(CAND_CSV, np.array(rows), delimiter=",", fmt="%.6f")
    with open(OUT / "round3offline_report.md", "a") as f:
        f.write("\n" + "\n".join(L) + "\n")
    np.savez(OUT / "round3offline_models.npz",
             Xc=Xc, ec=ec, pc=pc, dist=dist,
             **{f"f_{k}": v for k, v in mf.items() if isinstance(v, np.ndarray)})
    print("full :", full[2], "bands,", int(full[0].sum()), "points,",
          int((full[0] & valid).sum()), "usable")
    print("low  :", low[2], "bands,", int(low[0].sum()), "points,",
          int((low[0] & valid).sum()), "usable")
    print("candidates ->", CAND_CSV)


def stage_verify(processes):
    from ripplepy.radial_scan import scan_all_box
    samples = np.loadtxt(CAND_CSV, delimiter=",")
    bounds = np.array([[r1.TF_A, r1.TF_A]] + [[lo, hi] for lo, hi in
                                             zip(r1.BOX_LO, r1.BOX_HI)])
    scan_all_box(r1._scan_cfg(), bounds, n_samples=len(samples), samples=samples,
                 processes=min(processes, len(samples)), output_h5=VERIFY_H5,
                 progress_interval=1)
    print("saved", VERIFY_H5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["analyze", "verify"])
    ap.add_argument("--processes", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    stage_analyze() if a.stage == "analyze" else stage_verify(a.processes)
    print(f"[{a.stage}] {time.time()-t0:.1f} s")


if __name__ == "__main__":
    main()
