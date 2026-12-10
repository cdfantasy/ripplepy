"""The pipeline as told in the story, on the existing 65k database.

  * 5%-share bands of the predicted-eps ranking;
  * walk upward until a band's usable fraction reaches 25%  -> that band's top
    defines the retraining region;
  * ripple model: log-quadratic in the four currents, usable points only;
  * existence model: Bayesian logistic (Laplace) with RBF features; the prior
    strength is chosen by 5-fold cross-validated log-loss;
  * candidates: inside the box spanned by the measured usable points, ranked by
    predicted ripple only; the existence probability is reported alongside.

Stages: analyze | verify
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import qmc, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h1_common as r1  # noqa: E402

OUT = r1.OUTDIR
CAND_CSV = OUT / "round4_candidates.csv"
VERIFY_H5 = OUT / "round4_verify.h5"
REPORT = OUT / "round4_report.md"
A_TARGET = r1.A_TARGET
MIN_BAND_RATE = 0.25
MIN_BAND_N = 500
MAX_BANDS = 8
P_FLOOR = 0.10        # absolute usability-probability floor for a candidate
N_CENTERS = 80
SEED = 20261209


# ---------------------------------------------------------------------------
def load():
    X, eps, dr, a, _, valid = r1.load_scan(r1.REF_H5)
    m = np.all((X >= r1.D0_LO) & (X <= r1.D0_HI), axis=1) & valid
    w0 = r1.fit_quadratic_logeps(r1.norm_z(X[m]), eps[m])
    pred = np.exp(r1.pred_quadratic_logeps(w0, r1.norm_z(X)))
    pct = np.argsort(np.argsort(pred)) / len(pred)
    return X, eps, dr, a, valid, pred, pct, w0


def walk(pct, valid):
    """Accumulate 5% bands until one band's usable fraction reaches 25%."""
    rows, region, stop = [], np.zeros(len(pct), bool), None
    for k in range(MAX_BANDS):
        idx = np.where((pct >= 0.05 * k) & (pct < 0.05 * (k + 1)))[0]
        band = np.zeros(len(pct), bool)
        band[idx] = True
        region |= band
        n, u = len(idx), int((band & valid).sum())
        rate = u / max(n, 1)
        rows.append((5 * k, 5 * (k + 1), n, u, rate))
        if stop is None and n >= MIN_BAND_N and rate >= MIN_BAND_RATE:
            stop = k
    if stop is None:
        stop = MAX_BANDS - 1
    region = np.zeros(len(pct), bool)
    for k in range(stop + 1):
        idx = np.where((pct >= 0.05 * k) & (pct < 0.05 * (k + 1)))[0]
        region[idx] = True
    return region, rows, stop


# ---------------------------------------------------------------------------
def rbf(Z, centers, sigma):
    d2 = ((Z[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    return np.column_stack([np.ones(len(Z)), np.exp(-d2 / (2.0 * sigma * sigma))])


def make_rbf(Z, n_centers=N_CENTERS, seed=SEED):
    rng = np.random.default_rng(seed)
    centers = Z[rng.choice(len(Z), min(n_centers, len(Z)), replace=False)]
    D = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
    sigma = float(np.median(D[D > 0]) / 2.0)
    return centers, sigma


def logloss(y, p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def ece(y, p, nbin=10):
    idx = np.clip(np.digitize(p, np.linspace(0, 1, nbin + 1)) - 1, 0, nbin - 1)
    return float(sum((idx == b).sum() / len(p) * abs(p[idx == b].mean() - y[idx == b].mean())
                     for b in range(nbin) if (idx == b).sum() >= 20))


def fit_existence(Z, y, alpha, centers, sigma):
    F = rbf(Z, centers, sigma)
    beta, cov = r1.fit_logistic(F, y, alpha=alpha)
    return dict(beta=beta, cov=cov, centers=centers, sigma=sigma, alpha=alpha)


def predict_existence(model, Z):
    return r1.pred_logistic(model["beta"], model["cov"],
                            rbf(Z, model["centers"], model["sigma"]))[0]


def select_alpha(Z, y, centers, sigma, grid=(0.03, 0.1, 0.3, 1.0), k=5, seed=3):
    idx = np.random.default_rng(seed).permutation(len(y))
    folds = np.array_split(idx, k)
    out = []
    for a in grid:
        ll = []
        for i in range(k):
            te = folds[i]
            tr = np.concatenate([folds[j] for j in range(k) if j != i])
            m = fit_existence(Z[tr], y[tr].astype(float), a, centers, sigma)
            ll.append(logloss(y[te].astype(float), predict_existence(m, Z[te])))
        out.append((a, float(np.mean(ll))))
    return min(out, key=lambda t: t[1]), out


# ---------------------------------------------------------------------------
def analyze():
    X, eps, dr, a, valid, pred0, pct, w0 = load()
    region, rows, stop = walk(pct, valid)
    XR, eR, vR, aR = X[region], eps[region], valid[region], a[region]
    ZR = r1.norm_z(XR)
    hol = np.zeros(len(XR), bool)
    hol[::5] = True
    tr = ~hol

    # ripple model
    m = tr & vR
    w1 = r1.fit_quadratic_logeps(ZR[m], eR[m])
    hv = hol & vR
    ph = np.exp(r1.pred_quadratic_logeps(w1, ZR[hv]))
    ah = eR[hv]
    rel = np.abs(ph / ah - 1)
    r2 = 1 - np.var(np.log(ph) - np.log(ah)) / np.var(np.log(ah))
    rho = spearmanr(ph, ah).statistic
    tail = ah <= 0.15

    # existence model: RBF features, alpha by CV log-loss
    centers, sigma = make_rbf(ZR[tr])
    (alpha, cv_ll), grid = select_alpha(ZR[tr], vR[tr], centers, sigma)
    ex = fit_existence(ZR[tr], vR[tr].astype(float), alpha, centers, sigma)
    p_hol = predict_existence(ex, ZR[hol])
    y = vR[hol].astype(int)
    o = np.argsort(-p_hol)
    # the old quadratic basis, for the record
    Fq = r1.basis(ZR)
    bq, cq = r1.fit_logistic(Fq[tr], vR[tr].astype(float), alpha=1.0)
    pq, _ = r1.pred_logistic(bq, cq, Fq[hol])

    L = []
    A = L.append
    A("# Pipeline on the 65k database\n")
    A(f"Source: the existing 65,536-point scan (training-set density 0.2048 points/kA^4).\n")
    A("## 5% walk (stop when a band's usable fraction reaches 25%)\n")
    A("| band | points | usable | rate |")
    A("|---|---:|---:|---:|")
    for lo, hi, n, u, rate in rows:
        star = " **stop**" if (hi // 5 - 1) == stop else ""
        A(f"| {lo}-{hi}% | {n} | {u} | {100*rate:.1f}%{star} |")
    A(f"\nRegion = bands 0-{5*(stop+1)}%: {len(XR)} points, {int(vR.sum())} usable "
      f"({100*vR.mean():.1f}%).\n")
    A("## Ripple model (usable points only, 20% held out)\n")
    A(f"- median relative error **{100*np.median(rel):.1f}%**, p90 {100*np.percentile(rel,90):.1f}%")
    A(f"- R2(log) {r2:.3f}, Spearman {rho:.3f}, bias (median pred/act) {np.median(ph/ah):.3f}")
    if tail.sum() > 3:
        A(f"- low tail (eps<=0.15, N={int(tail.sum())}): median {100*np.median(rel[tail]):.1f}%, "
          f"bias {np.median(ph[tail]/ah[tail]):.2f}")
    A(f"\n## Existence model\n")
    A(f"Bayesian logistic with {N_CENTERS} RBF centres, sigma={sigma:.3f}; "
      f"alpha chosen by 5-fold log-loss: **{alpha}** (CV log-loss {cv_ll:.4f}).\n")
    A("| features | log-loss | Brier | AUC | ECE | top-100 | top-400 |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for nm, p in (("quadratic (old)", pq), ("RBF (new)", p_hol)):
        A(f"| {nm} | {logloss(y.astype(float), p):.4f} | {np.mean((p-y)**2):.4f} | "
          f"{r1.auc_score(y, p):.3f} | {ece(y.astype(float), p):.3f} | "
          f"{100*y[o[:100]].mean() if nm.startswith('RBF') else 100*y[np.argsort(-pq)[:100]].mean():.0f}% | "
          f"{100*y[o[:400]].mean() if nm.startswith('RBF') else 100*y[np.argsort(-pq)[:400]].mean():.0f}% |")
    A("\nalpha grid (CV log-loss): " + ", ".join(f"{a}:{v:.4f}" for a, v in grid) + "\n")

    # trade-off, measured local usable rate in the (PF, HW) plane
    tree = cKDTree(XR[:, :2])
    _, nn = tree.query(XR[:, :2], k=41)
    rateR = vR[nn[:, 1:]].mean(axis=1)
    ok = vR & (aR >= A_TARGET + 0.010)
    A("## What robustness costs (measured, (PF,HW) neighbourhood)\n")
    A("| local usable rate floor | N | best eps | PF | HW | IVF | OVF | target radius |")
    A("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for q in (0.2, 0.4, 0.5, 0.6, 0.7, 0.8):
        s = ok & (rateR >= q)
        if not s.any():
            continue
        cand = np.where(s)[0]
        i = int(cand[np.argmin(eR[cand])])
        A(f"| {q:.1f} | {int(s.sum())} | {eR[i]:.4f} | {XR[i,0]:.2f} | {XR[i,1]:.2f} | "
          f"{XR[i,2]:.0f} | {XR[i,3]:.0f} | {aR[i]:.4f} |")

    # candidates: support = box of the measured usable points, rank by predicted eps
    lo = np.quantile(XR[vR], 0.01, axis=0)
    hi = np.quantile(XR[vR], 0.99, axis=0)
    u = qmc.Sobol(d=4, scramble=True, seed=SEED + 5).random(1 << 16)
    Xc = lo + u * (hi - lo)
    Zc = r1.norm_z(Xc)
    ec = np.exp(r1.pred_quadratic_logeps(w1, Zc))
    pc = predict_existence(ex, Zc)
    keep = pc >= P_FLOOR
    order = np.where(keep)[0][np.argsort(ec[keep])]
    picked = []
    for i in order:
        if any(np.hypot(*(Xc[i, :2] - Xc[j, :2])) < 0.15 for j in picked):
            continue
        picked.append(int(i))
        if len(picked) >= 8:
            break
    A("\n## Model-proposed candidates (ranked by predicted ripple only)\n")
    A(f"Support box (1-99% of the measured usable points): "
      f"PF {lo[0]:.2f}-{hi[0]:.2f}, HW {lo[1]:.2f}-{hi[1]:.2f}, "
      f"IVF {lo[2]:.0f}-{hi[2]:.0f}, OVF {lo[3]:.0f}-{hi[3]:.0f}.\n")
    A(f"Candidates must also pass an absolute usability-probability floor p >= {P_FLOOR}.\n")
    A("| # | PF | HW | IVF | OVF | pred eps | pred usable |")
    A("|---:|---:|---:|---:|---:|---:|---:|")
    rows_csv = []
    for n, i in enumerate(picked):
        A(f"| {n+1} | {Xc[i,0]:.2f} | {Xc[i,1]:.2f} | {Xc[i,2]:.0f} | {Xc[i,3]:.0f} | "
          f"{ec[i]:.4f} | {pc[i]:.3f} |")
        rows_csv.append([r1.TF_A] + (1e3 * Xc[i]).tolist())
    np.savetxt(CAND_CSV, np.array(rows_csv), delimiter=",", fmt="%.6f")
    REPORT.write_text("\n".join(L) + "\n")
    np.savez(OUT / "round4_models.npz", centers=centers, sigma=sigma, alpha=alpha,
             beta=ex["beta"], cov=ex["cov"], w1=w1, lo=lo, hi=hi,
             prop_X=Xc[picked], prop_eps=ec[picked], prop_p=pc[picked])
    print("\n".join(L[-14:]))
    print(f"\nwrote {REPORT}")


def verify(processes):
    from ripplepy.radial_scan import scan_all_box
    samples = np.loadtxt(CAND_CSV, delimiter=",")
    bounds = np.array([[r1.TF_A, r1.TF_A]] + [[l, h] for l, h in zip(r1.BOX_LO, r1.BOX_HI)])
    scan_all_box(r1.scan_cfg(), bounds, n_samples=len(samples), samples=samples,
                 processes=min(processes, len(samples)), output_h5=VERIFY_H5,
                 progress_interval=1)
    X, e, _, a, _, v = r1.load_scan(VERIFY_H5)
    d = np.load(OUT / "round4_models.npz")
    print("%-30s %9s %9s %8s %8s" % ("currents", "pred", "measured", "lcfs_a", "p_pred"))
    for i in range(len(X)):
        print("PF %5.2f HW %5.2f IVF %5.0f OVF %5.0f  %9.4f %9s %8.3f %8.3f" % (
            X[i, 0], X[i, 1], X[i, 2], X[i, 3], d["prop_eps"][i],
            ("%.4f" % e[i]) if v[i] else "none",
            a[i] if np.isfinite(a[i]) else float("nan"), d["prop_p"][i]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["analyze", "verify"])
    ap.add_argument("--processes", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    analyze() if a.stage == "analyze" else verify(a.processes)
    print(f"[{a.stage}] {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
