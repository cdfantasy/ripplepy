"""Round 3: 5%-share Sobol walk at training density, cumulative until enough
usable points, then model-proposed candidates verified by direct computation.

Design agreed with the user:
  * bands = 5% shares of the predicted-eps ranking over the engineering box;
  * every band is sampled with Sobol at the training-set density
    (1024 points / 5000 kA^4 = 0.2048 / kA^4  ->  3277 points per 5% band);
  * bands are accumulated low -> high until the usable count reaches 300;
  * existence model and eps model are trained on the accumulated region only;
  * 8 candidates are then proposed by the models (low predicted eps +
    high predicted usability, spaced out) and computed directly; candidates
    that happen to be already-measured points are kept, not dropped.

Stages:
  design | compute | analyze | verify
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import active_learning_round1 as r1  # noqa: E402

OUT = r1.OUTDIR
DESIGN_CSV = OUT / "round3_design.csv"
DESIGN_NPZ = OUT / "round3_design.npz"
DESIGN_JSON = OUT / "round3_design.json"
SCAN_H5 = OUT / "round3_scan.h5"
CAND_CSV = OUT / "round3_candidates.csv"
VERIFY_H5 = OUT / "round3_verify.h5"
REPORT = OUT / "round3_report.md"
ANALYSIS_NPZ = OUT / "round3_analysis.npz"

N_BANDS = 4                 # 0-5, 5-10, 10-15, 15-20 %
N_PER_BAND = 3277           # 0.2048 points/kA^4 * 16000 kA^4
USABLE_TARGET = 300
POOL = 1 << 18
SEED = 20261208
TF_A = r1.TF_A
A_TARGET = r1.A_TARGET


def _fit_eps0():
    X, eps, _, _, _, valid = r1.load_scan(r1.REF_H5)
    in_d0 = np.all((X >= r1.D0_LO) & (X <= r1.D0_HI), axis=1)
    m = in_d0 & valid
    w = r1.fit_quadratic_logeps(r1.norm_z(X[m]), eps[m])
    return w


def stage_design():
    w = _fit_eps0()
    u = qmc.Sobol(d=4, scramble=True, seed=SEED).random(POOL)
    Xp = r1.BOX_LO + u * (r1.BOX_HI - r1.BOX_LO)
    pred = np.exp(r1.pred_quadratic_logeps(w, r1.norm_z(Xp)))
    pct = np.argsort(np.argsort(pred)) / len(pred)

    rows, bands = [], []
    for k in range(N_BANDS):
        idx = np.where((pct >= 0.05 * k) & (pct < 0.05 * (k + 1)))[0][:N_PER_BAND]
        rows.append(Xp[idx])
        bands.append(np.full(len(idx), k))
        print(f"band {5*k}-{5*(k+1)}%: {len(idx)} points "
              f"(PF {Xp[idx,0].min():.2f}-{Xp[idx,0].max():.2f}, "
              f"pred {pred[idx].min():.3f}-{pred[idx].max():.3f})")
    X = np.vstack(rows)
    band = np.concatenate(bands)
    samples = np.column_stack([np.full(len(X), TF_A), X * 1e3])  # kA -> A
    np.savetxt(DESIGN_CSV, samples, delimiter=",", fmt="%.6f")
    np.savez(DESIGN_NPZ, X=X, band=band, pred=pred)
    DESIGN_JSON.write_text(json.dumps(dict(
        n=len(X), n_bands=N_BANDS, n_per_band=N_PER_BAND, seed=SEED,
        density=0.2048, box=[r1.BOX_LO.tolist(), r1.BOX_HI.tolist()],
        per_band=[int((band == k).sum()) for k in range(N_BANDS)]), indent=1))
    print(f"design: {len(X)} points -> {DESIGN_CSV}")


def stage_compute(processes):
    from ripplepy.radial_scan import scan_all_box
    samples = np.loadtxt(DESIGN_CSV, delimiter=",")
    bounds = np.array([[TF_A, TF_A]] + [[lo, hi] for lo, hi in zip(r1.BOX_LO, r1.BOX_HI)])
    scan_all_box(r1._scan_cfg(), bounds, n_samples=len(samples), samples=samples,
                 processes=processes, output_h5=SCAN_H5, progress_interval=500)
    print(f"saved {SCAN_H5}")


def stage_analyze():
    d = np.load(DESIGN_NPZ)
    band, pred0 = d["band"], d["pred"]
    X, eps, dr, a, _, valid = r1.load_scan(SCAN_H5)
    if len(X) != len(band):
        raise SystemExit(f"scan has {len(X)} rows, design {len(band)}")

    lines = []
    A = lines.append
    A("# Round 3: 5% Sobol walk at training density\n")
    A("## The walk\n")
    A("| band | points | usable | rate | cumulative usable | lowest eps |")
    A("|---|---:|---:|---:|---:|---:|")
    cum, stop_band = 0, None
    for k in range(N_BANDS):
        m = band == k
        cum += int((m & valid).sum())
        lo = np.nanmin(eps[m & valid]) if (m & valid).any() else np.nan
        A(f"| {5*k}-{5*(k+1)}% | {int(m.sum())} | {int((m & valid).sum())} | "
          f"{100*valid[m].mean():.2f}% | {cum} | {lo:.4f} |")
        if stop_band is None and cum >= USABLE_TARGET:
            stop_band = k
    if stop_band is None:
        stop_band = N_BANDS - 1
    Region = band <= stop_band
    print(f"stop band: 0-{5*(stop_band+1)}% ; region {Region.sum()} points, "
          f"{int((Region & valid).sum())} usable")
    A(f"\nStop rule: first cumulative usable >= {USABLE_TARGET} -> region = bands 0-{5*(stop_band+1)}% "
      f"({int(Region.sum())} points, {int((Region&valid).sum())} usable).\n")

    # ---- local usable rate: fraction of the 40 nearest measured points (PF,HW) that work
    P = X[Region][:, :2]
    vR = valid[Region]
    eR = eps[Region]
    aR = a[Region]
    XR = X[Region]
    from scipy.spatial import cKDTree
    tree = cKDTree(P)
    _, nn = tree.query(P, k=min(41, len(P)))
    rateR = vR[nn[:, 1:]].mean(axis=1)

    # ---- models
    ZR = r1.norm_z(XR)
    FR = r1.basis(ZR)
    beta, cov = r1.fit_logistic(FR, vR.astype(float), alpha=1.0)
    p_all, _ = r1.pred_logistic(beta, cov, FR)

    m = vR
    w1 = r1.fit_quadratic_logeps(ZR[m], eR[m])
    rng = np.random.default_rng(5)
    idx = rng.permutation(m.sum())
    folds = np.array_split(idx, 5)
    cv = np.full(m.sum(), np.nan)
    for k in range(5):
        te = folds[k]
        tr = np.concatenate([folds[j] for j in range(5) if j != k])
        wk = r1.fit_quadratic_logeps(ZR[m][tr], eR[m][tr])
        cv[te] = np.exp(r1.pred_quadratic_logeps(wk, ZR[m][te]))
    acc = r1._err_block(cv, eR[m])
    acc0 = r1._err_block(pred0[Region][m], eR[m])
    # existence holdout: every 5th point in Sobol order
    hol = np.zeros(len(XR), bool)
    hol[::5] = True
    yh = vR[hol].astype(int)
    auc = r1.auc_score(yh, p_all[hol]) if 0 < yh.sum() < hol.sum() else float("nan")

    A("## Models trained on the region only\n")
    A("| model | median rel err | p90 | R2(log) | Spearman |")
    A("|---|---:|---:|---:|---:|")
    A(f"| eps0 (nominal box only) | {100*acc0['med']:.1f}% | {100*acc0['p90']:.1f}% | "
      f"{acc0['r2']:.3f} | {acc0['rho']:.3f} |")
    A(f"| eps1 (region only, 5-fold) | {100*acc['med']:.1f}% | {100*acc['p90']:.1f}% | "
      f"{acc['r2']:.3f} | {acc['rho']:.3f} |")
    A(f"\nexistence model ranking on the holdout: **{auc:.3f}** "
      f"({int(yh.sum())} usable of {len(yh)} holdout points)\n")

    # ---- trade-off
    ok = vR & (aR >= A_TARGET + 0.010)
    A("## What robustness costs\n")
    A("| local usable rate floor | N | best eps | PF | HW | IVF | OVF | target radius |")
    A("|---:|---:|---:|---:|---:|---:|---:|---:|")
    pareto = []
    for q in (0.0, 0.4, 0.5, 0.6, 0.7):
        s = ok & (rateR >= q)
        if not s.any():
            continue
        i = int(np.where(s)[0][np.argmin(eR[s])])
        pareto.append((q, i))
        A(f"| {q:.1f} | {int(s.sum())} | {eR[i]:.4f} | {XR[i,0]:.2f} | {XR[i,1]:.2f} | "
          f"{XR[i,2]:.0f} | {XR[i,3]:.0f} | {aR[i]:.4f} |")
    A("")

    # ---- model proposals: inside the region, low predicted eps, high predicted
    #      usability, spread out enough to be distinct candidates
    u = qmc.Sobol(d=4, scramble=True, seed=SEED + 7).random(1 << 16)
    Xc = r1.BOX_LO + u * (r1.BOX_HI - r1.BOX_LO)
    Zc = r1.norm_z(Xc)
    Fc = r1.basis(Zc)
    pc, _ = r1.pred_logistic(beta, cov, Fc)
    ec = np.exp(r1.pred_quadratic_logeps(w1, Zc))
    pct_c = np.argsort(np.argsort(ec)) / len(ec)      # ranking by the local model
    in_reg = pct_c <= 0.20                            # same share that defined the region
    pfloor = np.quantile(pc[in_reg], 0.70)
    sel = np.where(in_reg & (pc >= pfloor))[0]
    order = sel[np.argsort(ec[sel])]
    picked = []
    for i in order:
        if any(np.hypot(*(Xc[i, :2] - Xc[j, :2])) < 0.25 for j in picked):
            continue
        picked.append(int(i))
        if len(picked) >= 8:
            break
    treeR = cKDTree(XR)
    dist, _ = treeR.query(Xc[picked])
    rows = []
    A("## Model-proposed candidates\n")
    A(f"pool: Sobol in the box, kept to the lowest 20% of the local model's ranking "
      f"({int(in_reg.sum())} points), predicted usable rate >= {pfloor:.2f} "
      f"(70th percentile of that pool), min separation 0.25 kA.\n")
    A("| # | PF | HW | IVF | OVF | pred eps | pred usable | nearest measured (kA) | status |")
    A("|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for n, i in enumerate(picked):
        st = "already measured" if dist[n] < 1e-6 else f"new (d={dist[n]:.3f})"
        A(f"| {n+1} | {Xc[i,0]:.2f} | {Xc[i,1]:.2f} | {Xc[i,2]:.0f} | {Xc[i,3]:.0f} | "
          f"{ec[i]:.4f} | {pc[i]:.2f} | {dist[n]:.3f} | {st} |")
        rows.append([TF_A, Xc[i, 0], Xc[i, 1], Xc[i, 2], Xc[i, 3]])
    np.savetxt(CAND_CSV, np.array(rows), delimiter=",", fmt="%.6f")
    A(f"\ncandidate file: {CAND_CSV} ({len(rows)} points)\n")

    np.savez(ANALYSIS_NPZ, XR=XR, eR=eR, vR=vR, aR=aR,
             rateR=rateR, p_all=p_all, cv=cv, band=band[Region], pred0=pred0[Region],
             auc=auc, prop_X=Xc[picked], prop_eps=ec[picked], prop_p=pc[picked],
             pareto=np.array([[q, i] for q, i in pareto], float))
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"wrote {REPORT}")
    print("\n".join(lines[-14:]))


def stage_verify(processes):
    from ripplepy.radial_scan import scan_all_box
    samples = np.loadtxt(CAND_CSV, delimiter=",")
    bounds = np.array([[TF_A, TF_A]] + [[lo, hi] for lo, hi in zip(r1.BOX_LO, r1.BOX_HI)])
    scan_all_box(r1._scan_cfg(), bounds, n_samples=len(samples), samples=samples,
                 processes=min(processes, len(samples)), output_h5=VERIFY_H5,
                 progress_interval=1)
    print(f"saved {VERIFY_H5}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["design", "compute", "analyze", "verify"])
    ap.add_argument("--processes", type=int, default=120)
    a = ap.parse_args()
    t0 = time.time()
    {"design": stage_design,
     "compute": lambda: stage_compute(a.processes),
     "analyze": stage_analyze,
     "verify": lambda: stage_verify(a.processes)}[a.stage]()
    print(f"[{a.stage}] {time.time()-t0:.1f} s")


if __name__ == "__main__":
    main()
