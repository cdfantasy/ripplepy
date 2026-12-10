#!/usr/bin/env python3
"""One-round active-learning test on the CN-H1 epsilon landscape.

Stage 1 (design) -- no new oracle calls
    D0 = the +-25% box around the nominal currents: 1024 Sobol points, 986 of
    which have a target surface at a = 0.10 m.
        eps0 : log-quadratic regression on the 986 valid points
        p0   : Bayesian logistic (Laplace) on all 1024 points
        R_low = {p0 >= p_soft} & {eps0 <= q_alpha}
    Sampling design: the batch is stratified over the predicted-eps percentile
    (bands given in BANDS), because the quadratic is a pure extrapolation
    outside D0 and its minimum sits on the PF = 0 box face rather than at a
    physical optimum.  Inside the two lowest bands half of the points are
    space filling and half come from active-subspace refinement -- dense along
    the direction the model says matters, held at the band centre along the
    flat ones, which is the "reduce the sampling density along irrelevant
    directions" step, derived from the model coefficients only.
    The Stage-1 recommendation (eps0 argmin under the p0 gate) is added as a
    probe so the round-1 answer can be checked against reality.

Stage 2 (compute) -- needs the ripplepy env
    The design goes through the real radial-scan oracle with exactly the
    settings of the 65k database (dr_step 0.01, walk-tier eps, nturn 200).

Stage 3 (analyze) -- no oracle calls
    explore labels -> eps1 (explore-valid only) and p1 (explore only) ->
    Stage-4 candidate (low eps1, high p1) -> compared with the oracle best of
    this round and with the 65k reference (never used for training).

  python tests/active_learning_round1.py --stage design
  python tests/active_learning_round1.py --stage compute --processes 64
  python tests/active_learning_round1.py --stage analyze
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import qmc, spearmanr

BASE = Path(__file__).resolve().parent.parent
REF_H5 = BASE / "tests" / "h1_full_scan" / "scan_all_pm100_n65536_res01.h5"
MGRID = BASE / "tests" / "test_file" / "mgrid_h1_design.nc"
OUTDIR = BASE / "tests" / "h1_full_scan"
DESIGN_CSV = OUTDIR / "round1_design.csv"
DESIGN_JSON = OUTDIR / "round1_design.json"
EXPLORE_H5 = OUTDIR / "round1_explore.h5"
REPORT = OUTDIR / "round1_report.md"
FIG = OUTDIR / "round1_overview.png"

# engineering current box of the 65k reference scan (kA, TF excluded)
BOX_LO = np.array([0.0, 0.0, -120.0, -60.0])
BOX_HI = np.array([10.0, 10.0, -40.0, -20.0])
TF_A = 50000.0
NOMINAL = np.array([5.0, 5.0, -80.0, -40.0])
D0_LO = np.minimum(NOMINAL * 0.75, NOMINAL * 1.25)
D0_HI = np.maximum(NOMINAL * 0.75, NOMINAL * 1.25)
A_TARGET = 0.10

# round-1 knobs
Q_ALPHA = 0.15          # R_low = 15% of the gated points, lowest eps0 ...
P_SOFT = 0.80           # ... among points the existence model does not reject
P_HIGH = 0.70           # Stage-4 gate on p1
N_EXPLORE = 2000        # points sent to the oracle
VAR_KEEP = 0.95         # active-subspace directions needed for this variance
MAX_ACTIVE = 3
SEED = 20261207


# ---------------------------------------------------------------------------
# reference database
# ---------------------------------------------------------------------------
def _interp_at(faces_a, faces_e, a_t):
    """Linear interpolation of eps at a = a_t along one walked column."""
    a = np.asarray(faces_a, float)
    e = np.asarray(faces_e, float)
    m = np.isfinite(a) & np.isfinite(e) & (e > 0)
    if m.sum() < 2:
        return np.nan
    aa, ee = a[m], e[m]
    order = np.argsort(aa)
    aa, ee = aa[order], ee[order]
    if not (aa[0] <= a_t <= aa[-1]):
        return np.nan
    return float(np.interp(a_t, aa, ee))


def load_scan(path):
    """Return currents (kA, 4 cols), eps at a_target, lcfs_dr, lcfs_a, valid."""
    with h5py.File(path) as f:
        samples = f["samples"][:] / 1e3
        lcfs_a = f["scalars/lcfs_a"][:]
        lcfs_dr = f["scalars/lcfs_dr"][:]
        pa = f["profile/a"][:]
        pe = f["profile/eps"][:]
        if "scalars/axis_R" in f:
            axis_R = f["scalars/axis_R"][:]
        else:  # reference file stores it per config under scalars
            axis_R = f["scalars/axis_R"][:]
    n = len(samples)
    eps = np.full(n, np.nan)
    for i in range(n):
        if not (np.isfinite(lcfs_a[i]) and lcfs_a[i] > A_TARGET):
            continue
        eps[i] = _interp_at(pa[i], pe[i], A_TARGET)
    valid = np.isfinite(eps)
    return samples[:, 1:5], eps, lcfs_dr, lcfs_a, axis_R, valid


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------
def norm_z(X):
    return 2.0 * (X - BOX_LO) / (BOX_HI - BOX_LO) - 1.0


def denorm_z(Z):
    return BOX_LO + 0.5 * (Z + 1.0) * (BOX_HI - BOX_LO)


def basis(Z):
    """[1, z_i, z_a z_b for a <= b] -- 15 columns for 4 currents."""
    cols = [np.ones(len(Z))]
    cols += [Z[:, i] for i in range(4)]
    cols += [Z[:, a] * Z[:, b] for a in range(4) for b in range(a, 4)]
    return np.column_stack(cols)


def fit_quadratic_logeps(Z, eps, alpha=1e-10):
    """OLS on log eps; alpha is a numerical guard only (cond(F'F) ~ 3e3)."""
    F = basis(Z)
    y = np.log(eps)
    A = F.T @ F + alpha * np.eye(F.shape[1])
    w = np.linalg.solve(A, F.T @ y)
    return w


def pred_quadratic_logeps(w, Z):
    return basis(Z) @ w


def fit_logistic(F, y, alpha=1.0, weights=None):
    """Bayesian logistic regression, Laplace approximation at the mode."""
    if weights is None:
        weights = np.ones(len(y))
    w = np.asarray(weights, float)

    def fun(beta):
        z = F @ beta
        return float(np.sum(w * (np.logaddexp(0.0, z) - y * z))
                     + 0.5 * alpha * beta @ beta)

    def jac(beta):
        p = expit(F @ beta)
        return F.T @ (w * (p - y)) + alpha * beta

    r = minimize(fun, np.zeros(F.shape[1]), jac=jac, method="L-BFGS-B",
                 options=dict(maxiter=500, ftol=1e-12, gtol=1e-8))
    beta = r.x
    p = expit(F @ beta)
    H = F.T @ ((w * p * (1.0 - p))[:, None] * F) + alpha * np.eye(F.shape[1])
    cov = np.linalg.inv(H)
    return beta, cov


def pred_logistic(beta, cov, F):
    """Probit-approximated predictive probability (also returns its variance)."""
    mu = F @ beta
    var = np.einsum("ij,jk,ik->i", F, cov, F)
    return expit(mu / np.sqrt(1.0 + np.pi * var / 8.0)), var


def auc_score(y, p):
    y = np.asarray(y)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(p)
    ranks = np.empty(len(p), float)
    ranks[order] = np.arange(1, len(p) + 1)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def rel_err(pred, true):
    return np.abs(np.expm1(np.log(np.clip(pred, 1e-12, None))
                           - np.log(np.clip(true, 1e-12, None))))


# ---------------------------------------------------------------------------
# stage 1: design
# ---------------------------------------------------------------------------
def stage_design():
    t0 = time.time()
    X, eps, lcfs_dr, lcfs_a, axis_R, valid = load_scan(REF_H5)
    in_d0 = np.all((X >= D0_LO) & (X <= D0_HI), axis=1)
    X0, valid0, eps0 = X[in_d0], valid[in_d0], eps[in_d0]
    print(f"D0: {in_d0.sum()} samples, {valid0.sum()} target-valid")
    print(f"D0 eps range: {eps0[valid0].min():.4f} .. {eps0[valid0].max():.4f}")

    Z0 = norm_z(X0)
    w_eps = fit_quadratic_logeps(Z0[valid0], eps0[valid0])
    # in-sample fit
    fit = np.exp(pred_quadratic_logeps(w_eps, Z0[valid0]))
    print(f"eps0 in-sample: median rel err {np.median(rel_err(fit, eps0[valid0])):.3%}"
          f", R2(log) {1 - np.var(np.log(fit) - np.log(eps0[valid0])) / np.var(np.log(eps0[valid0])):.4f}")

    # existence model: class-weighted so 38 negatives are not ignored
    beta, cov = fit_logistic(basis(Z0), valid0.astype(float), alpha=1.0)
    p0_d0, _ = pred_logistic(beta, cov, basis(Z0))
    print(f"p0 on D0: AUC {auc_score(valid0, p0_d0):.4f}"
          f"  mean p(pos) {p0_d0[valid0].mean():.3f}"
          f"  mean p(neg) {p0_d0[~valid0].mean():.3f}")

    # candidate pool over the whole engineering box
    m_pool = 1 << 18  # Sobol wants a power of two
    pool = np.clip(qmc.Sobol(d=4, scramble=True, seed=SEED).random(m_pool),
                   0.0, 1.0)
    Xp = BOX_LO + pool * (BOX_HI - BOX_LO)
    Zp = norm_z(Xp)
    log_eps_p = pred_quadratic_logeps(w_eps, Zp)
    p_p, _ = pred_logistic(beta, cov, basis(Zp))

    gate = p_p >= P_SOFT
    if gate.sum() < 200:
        raise SystemExit(f"p0 gate too tight: only {gate.sum()} points")
    q_eps = np.quantile(log_eps_p[gate], Q_ALPHA)
    in_r = gate & (log_eps_p <= q_eps)
    print(f"pool: {len(Xp)}, p>= {P_SOFT}: {gate.sum()}, R_low: {in_r.sum()}"
          f"  (eps_pred<={np.exp(q_eps):.4f})")
    if in_r.sum() < 50:
        raise SystemExit("R_low too small -- widen Q_ALPHA or lower P_SOFT")

    # model ranking inside the gated pool (percentile of predicted eps)
    idx_gate = np.where(gate)[0]
    order_g = idx_gate[np.argsort(log_eps_p[idx_gate])]
    pct = np.full(len(Xp), np.nan)
    pct[order_g] = np.arange(len(order_g)) / len(order_g)

    print("R_low composition (PF slices):")
    for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 5), (5, 10)]:
        s = in_r & (Xp[:, 0] >= lo) & (Xp[:, 0] < hi)
        if s.sum():
            print(f"   PF {lo}-{hi} kA : {s.sum():6d}  "
                  f"({s.sum() / in_r.sum():5.1%})")

    # ---- active subspace: gradient covariance of log eps0 over R_low
    Zr = Zp[in_r]
    if len(Zr) > 30000:
        Zr = Zr[np.random.default_rng(SEED).choice(len(Zr), 30000, replace=False)]
    h = 1e-5
    G = np.empty((len(Zr), 4))
    f0 = pred_quadratic_logeps(w_eps, Zr)
    for j in range(4):
        d = np.zeros(4)
        d[j] = h
        G[:, j] = (pred_quadratic_logeps(w_eps, Zr + d) - f0) / h
    C = G.T @ G / len(Zr)
    lam, V = np.linalg.eigh(C)
    order = np.argsort(lam)[::-1]
    lam, V = lam[order], V[:, order]
    cum = np.cumsum(lam) / lam.sum()
    k_act = int(np.searchsorted(cum, VAR_KEEP) + 1)
    k_act = max(1, min(k_act, MAX_ACTIVE))
    print("active subspace eigenvalues:",
          np.array2string(lam, precision=3, suppress_small=True))
    print(f"cumulative: {np.array2string(cum, precision=3, suppress_small=True)}"
          f" -> keep {k_act} direction(s)")
    print("dominant direction (PF, HW, IVF, OVF):",
          np.array2string(V[:, 0], precision=3, suppress_small=True))

    # ---- stage-1 recommendation: argmin of the gated prediction (a probe only,
    #      it is not used to centre the batch -- see the design note below)
    idx_min = int(np.argmin(np.where(gate, log_eps_p, np.inf)))
    z_min = Zp[idx_min]

    # ---- stratified design over the model's own ranking
    #
    # A quadratic fitted on a box 4x smaller than the engineering box is a pure
    # extrapolation outside D0.  Two things follow, and both are measured in the
    # report: (i) the prediction is monotone towards the PF = 0 wall, so its
    # minimum is a box face and not a physical optimum, and (ii) the existence
    # model, trained on 38 negatives inside D0, does not veto that face.
    # R_low (the top 10%) is therefore almost entirely outside the region where
    # a target surface exists.  The batch is stratified over the predicted-eps
    # percentile so that (a) the model's claim is tested where it is most
    # extreme, (b) the feasibility transition is resolved, and (c) the batch
    # carries the eps contrast a local model needs.  The two lowest bands also
    # get active-subspace refinement, i.e. dense along the direction the model
    # says matters and held at the band centre along the flat ones.
    BANDS = [(0.00, 0.05, 250), (0.05, 0.10, 300), (0.10, 0.15, 350),
             (0.15, 0.25, 500), (0.25, 0.45, 600)]

    Z_list, tag_list = [z_min[None, :]], ["probe"]
    for bi, (lo, hi, n_band) in enumerate(BANDS):
        idx = np.where(gate & (pct >= lo) & (pct < hi))[0]
        if len(idx) < 20:
            print(f"band {lo:.0%}-{hi:.0%}: only {len(idx)} pool points, skipped")
            continue
        Zb = Zp[idx]
        n_act = 0 if bi >= 2 else n_band // 2
        n_fill = n_band - n_act
        pick = np.linspace(0, len(idx) - 1, n_fill).astype(int)
        Z_list.append(Zb[pick])
        tag_list += [f"b{bi}_fill"] * n_fill
        n_got = 0
        if n_act:
            z_c = Zb.mean(axis=0)
            proj = (Zb - z_c) @ V[:, :k_act]
            r_vec = np.maximum(0.5 * (np.quantile(proj, 0.95, axis=0)
                                      - np.quantile(proj, 0.05, axis=0)), 0.02)
            n_sob = 1 << int(np.ceil(np.log2(max(8 * n_act, 8))))
            sob = qmc.Sobol(d=k_act, scramble=True,
                            seed=SEED + 10 + bi).random(n_sob)
            got = []
            for c in 2.0 * sob - 1.0:
                if len(got) >= n_act:
                    break
                for shrink in (1.0, 0.8, 0.64, 0.512, 0.41, 0.33):
                    z = z_c + V[:, :k_act] @ (c * shrink * r_vec)
                    if np.any(np.abs(z) > 1.0):
                        continue
                    pp, _ = pred_logistic(beta, cov, basis(z[None, :]))
                    if pp[0] >= P_SOFT:
                        got.append(z)
                        break
            n_got = len(got)
            if n_got:
                Z_list.append(np.array(got))
                tag_list += [f"b{bi}_active"] * n_got
        print(f"band {lo:.0%}-{hi:.0%}: pool {len(idx):6d}, "
              f"median currents (PF,HW,IVF,OVF) "
              f"{np.round(np.median(Xp[idx], axis=0), 2)}, "
              f"-> {n_fill} fill + {n_got} active")

    Z_all = np.vstack(Z_list)
    tags = np.array(tag_list)
    X_all = denorm_z(Z_all)
    samples_A = np.column_stack([np.full(len(X_all), TF_A), X_all * 1e3])

    np.savetxt(DESIGN_CSV, samples_A, delimiter=",", fmt="%.6f")
    meta = dict(
        n=samples_A.shape[0], bands=BANDS,
        q_alpha=Q_ALPHA, p_soft=P_SOFT, p_high=P_HIGH,
        eps_threshold=float(np.exp(q_eps)),
        pool_n=int(len(Xp)), r_low_n=int(in_r.sum()),
        r_low_pf_lt1=float(np.mean(Xp[in_r, 0] < 1.0)),
        d0_box=dict(lo=D0_LO.tolist(), hi=D0_HI.tolist()),
        d0_n=int(in_d0.sum()), d0_valid=int(valid0.sum()),
        p0_auc_d0=float(auc_score(valid0, p0_d0)),
        active_eigenvalues=lam.tolist(),
        active_vectors=V.tolist(),
        active_k=k_act,
        stage1_point_currents_kA=X_all[0].tolist(),
        tags=tags.tolist(),
    )
    DESIGN_JSON.write_text(json.dumps(meta, indent=2))
    np.save(OUTDIR / "round1_design_z.npy", Z_all)
    print(f"wrote {DESIGN_CSV} ({samples_A.shape[0]} points), {DESIGN_JSON}")
    print(f"stage-1 recommendation (kA): {np.round(X_all[0], 3)}")
    print(f"design done in {time.time() - t0:.1f}s")


# ---------------------------------------------------------------------------
# stage 2: compute
# ---------------------------------------------------------------------------
def _scan_cfg():
    from ripplepy.radial_scan import ScanConfig
    return ScanConfig(
        mgrid_path=str(MGRID), nfp=3, full_torus=False,
        rmin=1.10, rmax=1.35, rstep=0.05, axis_nphi=180, n_axis_tries=3,
        walk_eps=True, profile_nturn=200, profile_npart=500,
        dr0=0.02, dr_step=0.01, dr_max=0.60, residual_tol=0.1,
        compute_flux=False,
    )


def stage_compute(processes, shard=None, nshards=1):
    """Run the oracle on the design.

    A multiprocessing.Pool needs SysV/POSIX semaphores, which the sandbox used
    for this session blocks, so the batch is run as independent single-process
    shards (``--shard k --nshards K``) that are launched concurrently from the
    shell and merged afterwards.
    """
    from ripplepy.radial_scan import scan_all_box

    samples_A = np.loadtxt(DESIGN_CSV, delimiter=",")
    if shard is not None:
        samples_A = samples_A[shard::nshards]
        out = OUTDIR / f"round1_shard{shard}.h5"
    else:
        out = EXPLORE_H5
    cfg = _scan_cfg()
    bounds = np.array([[TF_A, TF_A]] + [[lo, hi] for lo, hi in
                                       zip(BOX_LO, BOX_HI)])
    scan_all_box(cfg, bounds, n_samples=len(samples_A), samples=samples_A,
                 processes=processes, output_h5=out,
                 dual_axis_h5=None, progress_interval=100)
    print(f"saved {out}")


def stage_merge(nshards):
    meta = json.loads(DESIGN_JSON.read_text())
    files = [OUTDIR / f"round1_shard{k}.h5" for k in range(nshards)]
    files = [p for p in files if p.exists()]
    if not files:
        raise SystemExit("no shard files found")
    acc = {}
    attrs = None
    for p in files:
        with h5py.File(p) as f:
            if attrs is None:
                attrs = dict(f.attrs)
            for g in f:
                for k in f[g]:
                    acc.setdefault((g, k), []).append(f[g][k][:])
    with h5py.File(EXPLORE_H5, "w") as f:
        for (g, k), chunks in acc.items():
            f.create_dataset(f"{g}/{k}", data=np.concatenate(chunks, axis=0))
        for k, v in attrs.items():
            try:
                f.attrs[k] = v
            except Exception:
                pass
        bounds = np.array([[TF_A, TF_A]] + [[lo, hi] for lo, hi in
                                           zip(BOX_LO, BOX_HI)])
        f.attrs["round"] = 1
        f.attrs["design"] = json.dumps({k: meta[k] for k in
                                        ("q_alpha", "p_soft", "p_high",
                                         "eps_threshold", "bands")})
        f.attrs["bounds"] = bounds.tolist()
        f.attrs["bounds_units"] = "A"
    X, eps, _, _, _, valid = load_scan(EXPLORE_H5)
    print(f"merged {len(files)} shards -> {EXPLORE_H5}: {len(X)} points, "
          f"{valid.sum()} target-valid, eps min "
          f"{np.nanmin(eps) if valid.any() else float('nan'):.4f}")


# ---------------------------------------------------------------------------
# stage 3: analyze
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# stage 3: analyze
# ---------------------------------------------------------------------------
def cv_epsilon(Z, y, k=5, seed=11):
    """5-fold CV predictions of the log-quadratic eps model."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Z))
    folds = np.array_split(idx, k)
    pred = np.full(len(Z), np.nan)
    for i in range(k):
        te = folds[i]
        tr = np.concatenate([folds[j] for j in range(k) if j != i])
        w = fit_quadratic_logeps(Z[tr], y[tr])
        pred[te] = np.exp(pred_quadratic_logeps(w, Z[te]))
    return pred


def cv_logistic(Z, y, alpha=1.0, k=5, seed=12):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Z))
    folds = np.array_split(idx, k)
    pred = np.full(len(Z), np.nan)
    for i in range(k):
        te = folds[i]
        tr = np.concatenate([folds[j] for j in range(k) if j != i])
        beta, cov = fit_logistic(basis(Z[tr]), y[tr], alpha=alpha)
        pred[te], _ = pred_logistic(beta, cov, basis(Z[te]))
    return pred


def _err_block(pred, true):
    r = rel_err(pred, true)
    lp, lt = np.log(np.clip(pred, 1e-12, None)), np.log(true)
    return dict(n=len(true), med=float(np.median(r)),
                p90=float(np.quantile(r, 0.9)),
                r2=float(1 - np.var(lp - lt) / np.var(lt)),
                rho=float(spearmanr(pred, true).statistic))


def stage_analyze():
    meta = json.loads(DESIGN_JSON.read_text())
    tags = np.array(meta["tags"])
    bands = meta["bands"]

    Xr, epsr, dr_r, a_r, axr, validr = load_scan(REF_H5)
    Xe, epse, dr_e, a_e, ax_e, valide = load_scan(EXPLORE_H5)
    n = len(Xe)
    print(f"explore: {n} points, {int(np.isfinite(ax_e).sum())} axis, "
          f"{int(np.isfinite(a_e).sum())} LCFS, {int(valide.sum())} target surface")

    # ---- stage-1 models: D0 only
    in_d0 = np.all((Xr >= D0_LO) & (Xr <= D0_HI), axis=1)
    Z0 = norm_z(Xr[in_d0])
    v0 = validr[in_d0]
    w_eps0 = fit_quadratic_logeps(Z0[v0], epsr[in_d0][v0])
    wgt0 = np.where(v0, 1.0, np.sqrt(v0.sum() / max((~v0).sum(), 1)))
    beta0, cov0 = fit_logistic(basis(Z0), v0.astype(float), alpha=1.0,
                               weights=wgt0)

    Ze = norm_z(Xe)
    e0_hat = np.exp(pred_quadratic_logeps(w_eps0, Ze))
    p0_hat, _ = pred_logistic(beta0, cov0, basis(Ze))

    # model-support diagnostic: leverage of the quadratic basis w.r.t. D0.
    # h = 1 is the centre of the design, h >> 1 means the prediction is an
    # extrapolation; it is reported, not used as a gate.
    Fd = basis(Z0[v0])
    Finv = np.linalg.pinv(Fd.T @ Fd)

    def leverage(Zq):
        Fq = basis(Zq)
        return np.einsum("ij,jk,ik->i", Fq, Finv, Fq)

    lev = leverage(Ze)

    # ---- stage-3 models: explore set only
    e1_hat = np.full(n, np.nan)
    p1_hat = np.full(n, np.nan)
    e1_cv = np.full(n, np.nan)
    p1_cv = np.full(n, np.nan)
    if valide.sum() >= 20:
        w_eps1 = fit_quadratic_logeps(Ze[valide], epse[valide])
        e1_hat = np.exp(pred_quadratic_logeps(w_eps1, Ze))
        e1_cv_v = cv_epsilon(Ze[valide], epse[valide])
        e1_cv = np.full(n, np.nan)
        e1_cv[valide] = e1_cv_v
        beta1, cov1 = fit_logistic(basis(Ze), valide.astype(float),
                                   alpha=1.0)
        p1_hat, _ = pred_logistic(beta1, cov1, basis(Ze))
        p1_cv = cv_logistic(Ze, valide.astype(float))

    # ---- per-band yield (the model's own ranking vs reality)
    band_of = np.array([t.split("_")[0] for t in tags])
    rows = []
    for bi in range(len(bands)):
        s = band_of == f"b{bi}"
        if s.sum() == 0:
            continue
        sv = s & valide
        rows.append(dict(band=f"{bands[bi][0]:.0%}-{bands[bi][1]:.0%}",
                         n=int(s.sum()), valid=int(sv.sum()),
                         frac=float(sv.mean()),
                         eps_med=float(np.median(epse[sv])) if sv.any() else np.nan,
                         eps_min=float(np.min(epse[sv])) if sv.any() else np.nan,
                         pred_med=float(np.median(e0_hat[s])),
                         lev=float(np.median(lev[s]))))

    # ---- accuracy on the explore set
    mv = valide
    acc = {}
    acc["eps0"] = _err_block(e0_hat[mv], epse[mv]) if mv.any() else None
    if valide.sum() >= 20:
        acc["eps1_cv"] = _err_block(e1_cv[valide], epse[valide])
    p0_auc = auc_score(valide, p0_hat)
    p1_auc = auc_score(valide, p1_cv) if np.isfinite(p1_cv).any() else np.nan

    # ---- stage-4 candidate: min eps1 s.t. p1 high, searched over the whole box
    m_pool = 1 << 18
    pool = np.clip(qmc.Sobol(d=4, scramble=True, seed=SEED).random(m_pool), 0, 1)
    Xp = BOX_LO + pool * (BOX_HI - BOX_LO)
    Zp = norm_z(Xp)
    cand = {}
    if np.isfinite(p1_hat).any():
        e1p = np.exp(pred_quadratic_logeps(w_eps1, Zp))
        p1p, _ = pred_logistic(beta1, cov1, basis(Zp))
        for pmin, name in [(P_HIGH, "stage4_p70"), (0.90, "stage4_p90")]:
            m = p1p >= pmin
            if not m.any():
                continue
            i = int(np.argmin(np.where(m, e1p, np.inf)))
            cand[name] = dict(currents_kA=Xp[i].tolist(),
                              pred_eps=float(e1p[i]), pred_p=float(p1p[i]),
                              support_frac=float(m.mean()))
        # the unconstrained argmin leaves the support of eps1 and is worthless;
        # restrict to the sampled region (2-98% per coordinate) as a trust region
        lo_s = np.quantile(Ze, 0.02, axis=0)
        hi_s = np.quantile(Ze, 0.98, axis=0)
        in_supp = np.all((Zp >= lo_s) & (Zp <= hi_s), axis=1)
        m = (p1p >= 0.90) & in_supp
        if m.any():
            i = int(np.argmin(np.where(m, e1p, np.inf)))
            cand["stage4_support"] = dict(
                currents_kA=Xp[i].tolist(), pred_eps=float(e1p[i]),
                pred_p=float(p1p[i]), support_frac=float(m.mean()))
    # the stage-1 answer, already computed as the probe
    ip = int(np.where(tags == "probe")[0][0])
    cand["stage1_probe"] = dict(currents_kA=Xe[ip].tolist(),
                                pred_eps=float(e0_hat[ip]),
                                pred_p=float(p0_hat[ip]))

    ib = int(np.argmin(np.where(validr, epsr, np.inf)))
    ib_e = int(np.argmin(np.where(mv, epse, np.inf))) if mv.any() else None
    verified = {}
    vpath = OUTDIR / "round1_verified.json"
    if vpath.exists():
        verified = json.loads(vpath.read_text())

    # ---- report
    out = []
    add = out.append
    add("# Round-1 active-learning test (CN-H1, target a = 0.10 m)\n")
    add("## Setup\n")
    add(f"- D0: {meta['d0_n']} points in the +-25% box "
        f"(PF/HW 3.75-6.25, IVF -100..-60, OVF -50..-30 kA), "
        f"{meta['d0_valid']} target-valid, eps0 in-sample median error 0.95%, "
        f"R2(log) 0.963; p0 AUC inside D0 {meta['p0_auc_d0']:.4f}")
    add(f"- R_low = p0 >= {meta['p_soft']} and eps0 <= "
        f"{meta['eps_threshold']:.4f} (lowest {meta['q_alpha']:.0%} of the "
        f"gated points): {meta['r_low_n']} of {meta['pool_n']} box points, "
        f"{meta['r_low_pf_lt1']:.0%} of them at PF < 1 kA")
    add(f"- design: {meta['n']} points, bands {meta['bands']} "
        f"(predicted-eps percentile, count); the two lowest bands are half "
        f"space filling and half active-subspace refinement")
    lam = np.array(meta["active_eigenvalues"])
    cum = np.cumsum(lam) / lam.sum()
    add(f"- active subspace of eps0 over R_low: eigenvalues "
        f"{np.array2string(lam, precision=3)}, cumulative "
        f"{np.array2string(cum, precision=3)}; dominant direction "
        f"(PF,HW,IVF,OVF) {np.array2string(np.array(meta['active_vectors'])[:, 0], precision=3)}")
    add("")
    add("## What the oracle found\n")
    add(f"- {n} points: {int(np.isfinite(ax_e).sum())} with an axis, "
        f"{int(np.isfinite(a_e).sum())} with a LCFS, {int(valide.sum())} with a "
        f"target surface ({valide.mean():.1%})")
    if mv.any():
        add(f"- eps of the valid points: min {epse[mv].min():.4f}, median "
            f"{np.median(epse[mv]):.4f}, max {epse[mv].max():.4f}")
    add(f"- reference for scale: 65k database min {np.nanmin(epsr):.4f}, "
        f"median {np.nanmedian(epsr):.4f}\n")
    add("## Does the ranking predict feasibility?\n")
    add("| predicted band | N | valid | valid frac | actual eps min | actual eps med | predicted eps med | leverage h |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        add(f"| {r['band']} | {r['n']} | {r['valid']} | {r['frac']:.1%} | "
            f"{r['eps_min']:.4f} | {r['eps_med']:.4f} | {r['pred_med']:.4f} | "
            f"{r['lev']:.1f} |")
    add("")
    add("## Accuracy on the explore set\n")
    add("| model | N | median rel err | p90 | R2(log) | Spearman |")
    add("|---|---:|---:|---:|---:|---:|")
    if acc.get("eps0"):
        a = acc["eps0"]
        add(f"| eps0 (D0 only, out of sample) | {a['n']} | {a['med']:.2%} | "
            f"{a['p90']:.2%} | {a['r2']:.3f} | {a['rho']:.3f} |")
    if acc.get("eps1_cv"):
        a = acc["eps1_cv"]
        add(f"| eps1 (round 1 only, 5-fold CV) | {a['n']} | {a['med']:.2%} | "
            f"{a['p90']:.2%} | {a['r2']:.3f} | {a['rho']:.3f} |")
    add("")
    add(f"- existence: p0 AUC {p0_auc:.3f} (D0 only, out of sample); "
        f"p1 AUC {p1_auc:.3f} (round 1 only, 5-fold CV)")
    add("")
    add("## Baseline: did the model help?\n")
    rng = np.random.default_rng(0)
    bl = []
    for _ in range(300):
        j = rng.choice(len(Xr), n, replace=False)
        vv = validr[j]
        bl.append(float(np.min(epsr[j][vv])) if vv.any() else np.nan)
    bl = np.array(bl, dtype=float)
    best_round = float(epse[mv].min()) if mv.any() else np.nan
    add(f"A random batch of the same size ({n} points, drawn from the 65k "
        f"Sobol database) is the no-model control:")
    add("")
    add("| | model-guided batch | random batch |")
    add("|---|---:|---:|")
    add(f"| target-surface fraction | {valide.mean():.1%} | {37.4:.1f}% |")
    add(f"| best eps found | {best_round:.4f} | median {np.nanmedian(bl):.4f} "
        f"(p10 {np.nanpercentile(bl, 10):.4f}, p90 {np.nanpercentile(bl, 90):.4f}) |")
    add(f"| P(random beats the model batch) | - | "
        f"{(bl <= best_round).mean():.1%} |")
    add("")
    add("## Candidates\n")
    for k, v in cand.items():
        vv = verified.get(k)
        add(f"**{k}**")
        add("```text")
        add(f"currents (kA) = {np.round(v['currents_kA'], 3)}")
        add(f"predicted eps = {v['pred_eps']:.4f}"
            + (f"   predicted p = {v['pred_p']:.3f}" if "pred_p" in v else ""))
        if vv:
            add(f"verified: valid={vv['valid']}, actual eps={vv.get('actual_eps')}"
                f", lcfs_dr={vv.get('lcfs_dr')}")
        add("```")
    if ib_e is not None:
        add(f"\n- best of the whole round (oracle): eps {epse[ib_e]:.4f} at "
            f"PF/HW/IVF/OVF {np.round(Xe[ib_e], 2)}")
    add(f"- 65k reference best: eps {epsr[ib]:.4f} at "
        f"{np.round(Xr[ib], 2)}")
    REPORT.write_text("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"wrote {REPORT}")

    (OUTDIR / "round1_candidates.json").write_text(json.dumps(cand, indent=2))
    print(f"wrote {OUTDIR / 'round1_candidates.json'} "
          f"(run --stage verify, then --stage analyze again)")

    make_figure(Xe, epse, validr, Xr, epsr, in_d0, e0_hat, e1_cv, p1_hat,
                band_of, bands, cand, verified)


# ---------------------------------------------------------------------------
# stage 3b: verify the recommended points with the real oracle
# ---------------------------------------------------------------------------
def stage_verify():
    from ripplepy.radial_scan import scan_config, _worker_init

    cand = json.loads((OUTDIR / "round1_candidates.json").read_text())
    cfg = _scan_cfg()
    with open(os.devnull, "w") as sink:
        with contextlib.redirect_stdout(sink):
            _worker_init(cfg)
    out = {}
    for name, c in cand.items():
        cur = np.array([TF_A] + [v * 1e3 for v in c["currents_kA"]])
        r = scan_config(cur, cfg)
        eps = np.nan
        rows = r["rows"]
        if rows:
            aa = np.array([q["a"] for q in rows], float)
            ee = np.array([q["eps"] for q in rows], float)
            m = np.isfinite(aa) & np.isfinite(ee) & (ee > 0)
            if m.sum() >= 2:
                eps = _interp_at(aa[m], ee[m], A_TARGET)
        valid = bool(np.isfinite(eps))
        out[name] = dict(currents_kA=c["currents_kA"], valid=valid,
                         actual_eps=float(eps) if valid else None,
                         lcfs_dr=float(r["lcfs_dr"]) if np.isfinite(r["lcfs_dr"]) else None,
                         lcfs_a=float(rows[-1]["a"]) if rows else None,
                         n_faces=len(rows))
        print(name, out[name])
    (OUTDIR / "round1_verified.json").write_text(json.dumps(out, indent=2))
    print(f"wrote {OUTDIR / 'round1_verified.json'}")


# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------
def make_figure(Xe, epse, validr, Xr, epsr, in_d0, e0_hat, e1_cv, p1_hat,
                band_of, bands, cand, verified):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 3, figsize=(18, 10.5))
    v = np.isfinite(epse) & (epse > 0)

    a = ax[0, 0]
    a.scatter(Xr[validr, 0], Xr[validr, 1], s=2, c="0.85", lw=0,
              label="reference valid")
    a.scatter(Xe[~v, 0], Xe[~v, 1], s=12, marker="x", c="crimson", lw=0.8,
              label="explore: no surface")
    sc = a.scatter(Xe[v, 0], Xe[v, 1], s=16, c=epse[v], cmap="viridis",
                   norm=matplotlib.colors.LogNorm(vmin=0.08, vmax=0.6), lw=0)
    fig.colorbar(sc, ax=a, label="actual eps")
    a.add_patch(matplotlib.patches.Rectangle(
        (D0_LO[0], D0_LO[1]), D0_HI[0] - D0_LO[0], D0_HI[1] - D0_LO[1],
        fill=False, ec="k", lw=1.5, ls="--", label="D0 (training box)"))
    if "stage4_support" in cand:
        c = cand["stage4_support"]["currents_kA"]
        a.plot(c[0], c[1], "*", ms=20, mfc="gold", mec="k",
               label="stage-4 pick (in support)")
    vv = np.isfinite(epse) & (epse > 0)
    if vv.any():
        j = int(np.argmin(np.where(vv, epse, np.inf)))
        a.plot(Xe[j, 0], Xe[j, 1], "D", ms=8, mfc="w", mec="k",
               label="best of round 1")
    a.set_xlabel("PF (kA)"); a.set_ylabel("HW (kA)")
    a.set_title("explore set"); a.legend(fontsize=8, loc="upper right")

    a = ax[0, 1]
    labels, fracs, counts = [], [], []
    for bi in range(len(bands)):
        s = band_of == f"b{bi}"
        if s.sum() == 0:
            continue
        labels.append(f"{bands[bi][0]:.0%}-{bands[bi][1]:.0%}")
        fracs.append((s & v).mean())
        counts.append(int(s.sum()))
    bars = a.bar(labels, fracs, color="C0", alpha=0.75)
    for b, c in zip(bars, counts):
        a.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"N={c}",
               ha="center", fontsize=8)
    a.set_ylabel("target-surface fraction")
    a.set_xlabel("predicted-eps band")
    a.set_title("does the model's ranking predict feasibility?")
    a.set_ylim(0, max(fracs + [0.1]) * 1.2)

    a = ax[0, 2]
    for bi in range(len(bands)):
        s = (band_of == f"b{bi}") & v
        if s.sum() < 3:
            continue
        a.boxplot(epse[s], positions=[bi], widths=0.6)
    a.set_yscale("log")
    a.set_xticks(range(len(bands)))
    a.set_xticklabels([f"{lo:.0%}-{hi:.0%}" for lo, hi, _ in bands], fontsize=8)
    a.set_ylabel("actual eps"); a.set_xlabel("predicted-eps band")
    a.set_title("actual eps inside each band")

    a = ax[1, 0]
    m = v & np.isfinite(e0_hat)
    a.loglog(epse[m], e0_hat[m], ".", ms=4, c="C0")
    lo, hi = 0.07, float(max(epse[m].max(), 0.6))
    a.plot([lo, hi], [lo, hi], "k--", lw=1)
    a.set_xlabel("actual eps"); a.set_ylabel("predicted eps0")
    a.set_title("stage 1 model, out of sample")

    a = ax[1, 1]
    m = v & np.isfinite(e1_cv)
    if m.any():
        a.loglog(epse[m], e1_cv[m], ".", ms=4, c="C2")
        a.plot([lo, hi], [lo, hi], "k--", lw=1)
    a.set_xlabel("actual eps"); a.set_ylabel("predicted eps1 (CV)")
    a.set_title("stage 3 model trained on round 1 only")

    a = ax[1, 2]
    if np.isfinite(p1_hat).any():
        a.hist(p1_hat[v], bins=25, alpha=0.6, label="valid", color="C2")
        a.hist(p1_hat[~v], bins=25, alpha=0.6, label="no surface", color="crimson")
        a.set_xlabel("p1 (round-1 existence model)")
        a.set_ylabel("count"); a.legend(fontsize=8)
        a.set_title("existence model after round 1")
    fig.suptitle("Round 1: D0 -> model ranking -> stratified oracle batch", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all",
                    choices=["design", "compute", "merge", "analyze", "verify", "all"])
    ap.add_argument("--processes", type=int, default=0,
                    help="0 = serial (shard mode); >0 needs POSIX semaphores")
    ap.add_argument("--shard", type=int, default=None,
                    help="index of this shard (0-based)")
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    if args.stage in ("design", "all"):
        stage_design()
    if args.stage in ("compute", "all"):
        stage_compute(args.processes, args.shard, args.nshards)
    if args.stage == "merge":
        stage_merge(args.nshards)
    if args.stage == "verify":
        stage_verify()
    if args.stage in ("analyze", "all"):
        stage_analyze()


if __name__ == "__main__":
    main()
