"""Shared helpers for the H1 current-space study.

This module is the only thing the current pipeline (h1_round4.py) needs from the
earlier rounds: file paths, the reference database loader, the box definitions,
the quadratic ripple model, the Bayesian-logistic fitter and the scan config.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr

BASE = Path(__file__).resolve().parent.parent
REF_H5 = BASE / "tests" / "h1_full_scan" / "scan_all_pm100_n65536_res01.h5"
MGRID = BASE / "tests" / "test_file" / "mgrid_h1_design.nc"
OUTDIR = BASE / "tests" / "h1_full_scan"

# engineering box of the 65k reference scan (kA, TF excluded)
BOX_LO = np.array([0.0, 0.0, -120.0, -60.0])
BOX_HI = np.array([10.0, 10.0, -40.0, -20.0])
TF_A = 50000.0
NOMINAL = np.array([5.0, 5.0, -80.0, -40.0])
# initial training box: nominal +-25%
D0_LO = np.minimum(NOMINAL * 0.75, NOMINAL * 1.25)
D0_HI = np.maximum(NOMINAL * 0.75, NOMINAL * 1.25)
A_TARGET = 0.10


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
    """Return currents (kA, 4 cols), eps at a_target, lcfs_dr, lcfs_a, axis_R, valid."""
    with h5py.File(path) as f:
        samples = f["samples"][:] / 1e3
        lcfs_a = f["scalars/lcfs_a"][:]
        lcfs_dr = f["scalars/lcfs_dr"][:]
        pa = f["profile/a"][:]
        pe = f["profile/eps"][:]
        axis_R = f["scalars/axis_R"][:]
    n = len(samples)
    eps = np.full(n, np.nan)
    for i in range(n):
        if not (np.isfinite(lcfs_a[i]) and lcfs_a[i] > A_TARGET):
            continue
        eps[i] = _interp_at(pa[i], pe[i], A_TARGET)
    valid = np.isfinite(eps)
    return samples[:, 1:5], eps, lcfs_dr, lcfs_a, axis_R, valid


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
    return np.linalg.solve(A, F.T @ y)


def pred_quadratic_logeps(w, Z):
    return basis(Z) @ w


def fit_logistic(F, y, alpha=1.0, weights=None):
    """Bayesian logistic regression, Laplace approximation at the mode."""
    if weights is None:
        weights = np.ones(len(y))
    w = np.asarray(weights, float)

    def fun(beta):
        z = F @ beta
        return float(np.sum(w * (np.logaddexp(0.0, z) - y * z)) + 0.5 * alpha * beta @ beta)

    def jac(beta):
        p = expit(F @ beta)
        return F.T @ (w * (p - y)) + alpha * beta

    r = minimize(fun, np.zeros(F.shape[1]), jac=jac, method="L-BFGS-B",
                 options=dict(maxiter=500, ftol=1e-12, gtol=1e-8))
    beta = r.x
    p = expit(F @ beta)
    H = F.T @ ((w * p * (1.0 - p))[:, None] * F) + alpha * np.eye(F.shape[1])
    return beta, np.linalg.inv(H)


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
    return np.abs(np.expm1(np.log(np.clip(pred, 1e-12, None)) - np.log(np.clip(true, 1e-12, None))))


def err_block(pred, true):
    r = rel_err(pred, true)
    lp, lt = np.log(np.clip(pred, 1e-12, None)), np.log(true)
    return dict(n=len(true), med=float(np.median(r)), p90=float(np.quantile(r, 0.9)),
                r2=float(1 - np.var(lp - lt) / np.var(lt)),
                rho=float(spearmanr(pred, true).statistic))


def scan_cfg():
    """Scan configuration matching the 65k reference database."""
    from ripplepy.radial_scan import ScanConfig
    return ScanConfig(
        mgrid_path=str(MGRID), nfp=3, full_torus=False,
        rmin=1.10, rmax=1.35, rstep=0.05, axis_nphi=180, n_axis_tries=3,
        walk_eps=True, profile_nturn=200, profile_npart=500,
        dr0=0.02, dr_step=0.01, dr_max=0.60, residual_tol=0.1,
        compute_flux=False,
    )
