#!/usr/bin/env python3
"""Standalone prototype: invariant-torus equation on the CN-H1 vacuum field.

NOT production code.  This file is deliberately independent of ripplepy's
radial-scan / ripple.py code paths.

What it does
------------
1. finds the magnetic axis and traces one field line at a target dr with the
   existing oracle;
2. represents the surface in the poloidal plane around the (helical) axis,
       X(theta,phi) = C(phi) + r(theta,phi) (cos theta, sin theta),
   and fits r from the traced line;
3. evaluates the invariant-torus equation in these geometric angles,
       dX/dphi + theta_dot dX/dtheta = V(X),
       V = (R B_R/B_phi, R B_Z/B_phi),
   with theta_dot obtained from the field-line direction;
4. refines the non-constant Fourier coefficients of r with
   scipy.optimize.least_squares.

The constant part of r is held fixed (a gauge/scale choice), otherwise the
equation has the trivial collapsing solution r -> 0.  A future version should
replace this by a flux/volume closure, as torux does.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from ripplepy import initialize_mgrid_field, set_extcur, get_bfield_matrix
from ripplepy.radial_scan import (
    ScanConfig, TIER_PROFILE, find_axis_multi_guess, _pick_axis,
    measure_surface,
)

BASE = Path(__file__).resolve().parent.parent
MGRID = str(BASE / "tests" / "test_file" / "mgrid_h1_design.nc")
NFP = 3
EXTCUR = np.array([50000.0, 5000.0, 0.0, -80000.0, -40000.0])
DEFAULT_DR = 0.073
M_MAX = 4
N_MAX = 3


def _axis_interp(axis_data, phi, nphi=360):
    phi = np.asarray(phi, dtype=float)
    t = np.mod(phi, 2.0 * np.pi) / (2.0 * np.pi) * nphi
    i = np.floor(t).astype(int) % nphi
    j = (i + 1) % nphi
    w = t - np.floor(t)
    R = axis_data[i, 0] * (1 - w) + axis_data[j, 0] * w
    Z = axis_data[i, 1] * (1 - w) + axis_data[j, 1] * w
    return R, Z


def _axis_derivative(axis_data, phi, nphi=360):
    dR = (np.roll(axis_data[:, 0], -1) - np.roll(axis_data[:, 0], 1)) / (2 * 2 * np.pi / nphi)
    dZ = (np.roll(axis_data[:, 1], -1) - np.roll(axis_data[:, 1], 1)) / (2 * 2 * np.pi / nphi)
    phi = np.asarray(phi, dtype=float)
    t = np.mod(phi, 2.0 * np.pi) / (2.0 * np.pi) * nphi
    i = np.floor(t).astype(int) % nphi
    j = (i + 1) % nphi
    w = t - np.floor(t)
    return dR[i] * (1 - w) + dR[j] * w, dZ[i] * (1 - w) + dZ[j] * w


def _basis(theta, phi):
    """Cos/sin Fourier basis for r(theta,phi); returns N x (2*(M+1)*(2N+1))."""
    th = np.ravel(theta)
    ph = np.ravel(phi)
    cols = []
    for m in range(M_MAX + 1):
        for n in range(-N_MAX, N_MAX + 1):
            ang = m * th - n * NFP * ph
            cols.append(np.cos(ang))
            cols.append(np.sin(ang))
    return np.column_stack(cols)


def _r_at(coef, theta, phi):
    return _basis(theta, phi) @ coef


def _surface(coef, theta, phi, axis_data):
    r = _r_at(coef, theta, phi)
    Rc, Zc = _axis_interp(axis_data, phi)
    R = Rc + r * np.cos(theta)
    Z = Zc + r * np.sin(theta)
    return R, Z, r


def _residual(coef, theta, phi, axis_data, h=1e-5):
    r = _r_at(coef, theta, phi)
    Rc, Zc = _axis_interp(axis_data, phi)
    Rcphi, Zcphi = _axis_derivative(axis_data, phi)
    R = Rc + r * np.cos(theta)
    Z = Zc + r * np.sin(theta)

    rth = (_r_at(coef, theta + h, phi) - _r_at(coef, theta - h, phi)) / (2 * h)
    rphi = (_r_at(coef, theta, phi + h) - _r_at(coef, theta, phi - h)) / (2 * h)
    cth, sth = np.cos(theta), np.sin(theta)
    Rth = -r * sth + rth * cth
    Zth = r * cth + rth * sth
    Rphi = Rcphi + rphi * cth
    Zphi = Zcphi + rphi * sth

    B = np.asarray(get_bfield_matrix(EXTCUR, R, Z, phi), dtype=float)
    br, bz, bp = B[:, 0], B[:, 1], B[:, 2]
    ok = (B[:, 12] == 0) & np.isfinite(br) & np.isfinite(bz) & (np.abs(bp) > 1e-12)
    if not np.all(ok):
        return np.full(2 * len(theta), 1e6)

    VR = R * br / bp
    VZ = R * bz / bp
    # geometric-angle advance along the field line
    dR = VR - Rcphi
    dZ = VZ - Zcphi
    theta_dot = (-(Z - Zc) * dR + (R - Rc) * dZ) / r**2
    return np.concatenate([Rphi + theta_dot * Rth - VR,
                           Zphi + theta_dot * Zth - VZ])


def _grid(n_theta=12, n_phi=12):
    th = 2 * np.pi * np.arange(n_theta) / n_theta
    ph = 2 * np.pi * np.arange(n_phi) / n_phi
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    return TH.ravel(), PH.ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dr", type=float, default=DEFAULT_DR)
    ap.add_argument("--max-nfev", type=int, default=60)
    args = ap.parse_args()

    print("=" * 72)
    print("invariant-torus prototype (geometric poloidal angle)")
    print("=" * 72)
    initialize_mgrid_field(MGRID, NFP, full_torus=True)
    set_extcur(EXTCUR)
    cfg = ScanConfig(
        mgrid_path=MGRID, nfp=NFP, full_torus=True,
        dr0=0.02, dr_step=0.01, dr_max=1.0,
        profile_nturn=200, profile_npart=500,
        walk_eps=True, residual_tol=0.1, smooth_n_harmonics=8,
        compute_flux=False,
    )
    axes = find_axis_multi_guess(
        rmin=cfg.rmin, rmax=cfg.rmax, rstep=cfg.rstep, z0=0.0,
        xtol=1e-6, max_iter=100, delta_r=0.01,
        axis_z_tol=cfg.axis_z_tol, nphi=cfg.axis_nphi)
    ax, reach, axis_rz, _ = _pick_axis(EXTCUR, axes, cfg)
    if ax is None:
        raise SystemExit("no magnetic axis")
    print("axis R/Z:", axis_rz, "reach:", reach)

    row = measure_surface(
        EXTCUR, ax, args.dr, 200, 360, 500, TIER_PROFILE, cfg,
        compute_eps=False, keep_fieldline=True)
    fld = row.get("_fieldline")
    print("trace: istate", row.get("istate"), "a", row.get("a"),
          "iota", row.get("iota"), "fieldline", None if fld is None else fld.shape)
    if fld is None:
        raise SystemExit("no fieldline")

    axis_data = ax.axis_data()
    phi = fld[:, 2]
    R0, Z0 = fld[:, 0], fld[:, 1]
    phim = np.mod(phi, 2 * np.pi)
    Rc, Zc = _axis_interp(axis_data, phim)
    theta_line = np.arctan2(Z0 - Zc, R0 - Rc)
    r_line = np.hypot(Z0 - Zc, R0 - Rc)

    B = _basis(theta_line, phim)
    coef, *_ = np.linalg.lstsq(B, r_line, rcond=None)
    fit_rms = float(np.sqrt(np.mean((B @ coef - r_line) ** 2)))
    print("initial fit: rms=%.4e, r=%.4f..%.4f, r00=%.4f" %
          (fit_rms, r_line.min(), r_line.max(), coef[2 * N_MAX]))

    # Hold the constant mode fixed; otherwise the equation has the trivial
    # r -> 0 solution.  This is a prototype gauge, not a flux closure.
    free = np.ones_like(coef, dtype=bool)
    free[2 * N_MAX] = False
    free[2 * N_MAX + 1] = False

    def fun(v):
        c = coef.copy()
        c[free] = v
        return _residual(c, *_grid(), axis_data)

    t0 = time.time()
    r0 = fun(coef[free])
    print("initial residual: rms=%.4e max=%.4e" %
          (np.sqrt(np.mean(r0 ** 2)), np.max(np.abs(r0))))
    if args.max_nfev <= 0:
        print("diagnostic only (--max-nfev 0): skipping refinement")
        return
    res = least_squares(fun, coef[free], max_nfev=args.max_nfev,
                        verbose=2, x_scale="jac")
    cfin = coef.copy()
    cfin[free] = res.x
    thg, phg = _grid()
    ff = _residual(cfin, thg, phg, axis_data)
    rr = _r_at(cfin, thg, phg)
    print("refine: success=%s nfev=%d time=%.1fs" %
          (res.success, res.nfev, time.time() - t0))
    print("final residual: rms=%.4e max=%.4e" %
          (np.sqrt(np.mean(ff ** 2)), np.max(np.abs(ff))))
    print("final r range: %.4f .. %.4f (fixed r00=%.4f)" %
          (rr.min(), rr.max(), cfin[2 * N_MAX]))
    np.savez(BASE / "tests" / "invariant_torus_prototype.npz",
             coef=cfin, axis_data=axis_data, theta=thg, phi=phg,
             fieldline=fld, dr=args.dr)
    print("saved tests/invariant_torus_prototype.npz")


if __name__ == "__main__":
    main()
