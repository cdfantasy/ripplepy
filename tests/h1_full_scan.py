#!/usr/bin/env python3
"""One-pass current scan for H1 (dr_step=0.01, corrected gates).

Everything happens in a single loop over the samples:

    Sobol sample -> find the magnetic axis (rank every candidate branch)
                 -> walk outward to the LCFS
                 -> eps on EVERY surface that passes the gates

The per-sample axis position is stored with the results, so a later re-walk
(different eps resolution, radial step or gates) can skip the axis search,
which dominates the total cost.

The whole run is a single job: the results are collected in memory and written
once, at the end, to OUT_H5.  There is no resume -- an interrupted run starts
from scratch.

Modes:
  default              walk 200/500, eps on every face -> scan_all.h5
  --nturn 400 --no-eps  feasibility labels only       -> scan_all_dr01_nt400.h5

  nohup python -u tests/h1_full_scan.py > tests/h1_full_scan.log 2>&1 &
  python -u tests/h1_full_scan.py --nturn 400 --no-eps
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import h5py

import numpy as np

from ripplepy.radial_scan import ScanConfig, fmt_duration, scan_all_box

BASE = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
MGRID_PATH = BASE / "tests" / "test_file" / "mgrid_h1_design.nc"
NFP = 3
FULL_TORUS = False

# The box is NOT the full engineering box any more.  The 65k scan showed that
# every measured configuration with I1 > 5.5 kA, and every one with I2 > 5 kA,
# has eps >= 0.23 (the global best is 0.098), while the region that contains the
# top 10% in eps spans I1 = 1.0-5.2 kA and I2 = 0-4.8 kA; I3 and I4 stay broad
# (the best solutions cover almost their whole range).  Shrinking only I1 and I2
# cuts the volume to 23.5% -> 4.3x the density of useful configurations.
BOUNDS = np.array([
    [50000.0, 50000.0],      # TF: fixed
    [0.0, 10000.0],          # I1: nominal 5000  -> +/-100%
    [0.0, 10000.0],          # I2: nominal 5000  -> +/-100%
    [-120000.0, -40000.0],   # I3: nominal -80000 -> +/-50%
    [-60000.0, -20000.0],    # I4: nominal -40000 -> +/-50%
])

N_SAMPLES = 65536
SEED = 11
SAMPLES = None            # optional explicit (N, 5) array of absolute currents

# axis search
RMIN, RMAX, RSTEP = 1.10, 1.35, 0.05
AXIS_NPHI = 180
N_AXIS_TRIES = 3

# radial walk (eps is measured on every walked surface at this tier; the
# official numbers come from h1_refine_measure.py at nturn=400)
WALK_EPS = True
PROFILE_NTURN = 200       # walk-tier trace resolution
PROFILE_NPART = 500       # eps quadrature at the walk tier
DR0, DR_STEP, DR_MAX = 0.02, 0.01, 0.60

# gates
RESIDUAL_TOL = 0.1

# dual-axis side product
RECORD_DUAL_AXIS = True

PROCESSES = 64
PROGRESS_INTERVAL = 500     # samples between progress lines

OUT_DIR = BASE / "tests" / "h1_full_scan"
OUT_H5 = OUT_DIR / "scan_all_pm100.h5"
DUAL_H5 = OUT_DIR / "dual_axis_pm100.h5"


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=N_SAMPLES, help="number of Sobol points")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--nturn", type=int, default=PROFILE_NTURN,
                    help="walk-tier nturn (use 400 for NT400 labels)")
    ap.add_argument("--npart", type=int, default=PROFILE_NPART)
    ap.add_argument("--no-eps", action="store_true",
                    help="do not measure eps (feasibility-label mode)")
    ap.add_argument("--processes", type=int, default=PROCESSES)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dual-out", default=None)
    ap.add_argument("--no-dual", action="store_true")
    ap.add_argument("--no-flux", action="store_true",
                    help="disable Phi_tor/psi_N/well/shear (on by default)")
    ap.add_argument("--flux-grid", type=int, default=90,
                    help="R-Z grid for the toroidal-flux integral")
    ap.add_argument("--flux-phi-deg", type=float, default=0.0,
                    help="toroidal angle of the flux section")
    args = ap.parse_args()
    walk_eps = not args.no_eps
    out = Path(args.out) if args.out else (
        OUT_H5 if walk_eps else OUT_DIR / "scan_all_dr01_nt400.h5")
    dual = None if args.no_dual else Path(
        args.dual_out if args.dual_out else
        (DUAL_H5 if walk_eps else OUT_DIR / "dual_axis_dr01_nt400.h5"))
    cfg = ScanConfig(
        mgrid_path=str(MGRID_PATH), nfp=NFP, full_torus=FULL_TORUS,
        rmin=RMIN, rmax=RMAX, rstep=RSTEP, axis_nphi=AXIS_NPHI,
        n_axis_tries=N_AXIS_TRIES, axis_record_branches=bool(dual),
        walk_eps=walk_eps, profile_nturn=args.nturn,
        profile_npart=args.npart, dr0=DR0, dr_step=DR_STEP,
        dr_max=DR_MAX, residual_tol=RESIDUAL_TOL,
        compute_flux=not bool(args.no_flux),
        flux_grid=int(args.flux_grid), flux_phi_deg=float(args.flux_phi_deg),
    )
    width = 26
    print("=" * width + " one-pass H1 scan " + "=" * width)
    print(f"  mgrid    {MGRID_PATH}")
    print(f"  box      " + ", ".join(f"[{lo:.0f},{hi:.0f}]" for lo, hi in BOUNDS))
    print(f"  samples  Sobol {args.n}, seed {args.seed}")
    print(f"  axis     R {RMIN}..{RMAX} step {RSTEP}, up to {N_AXIS_TRIES}"
          f" branches, dual-axis {'recorded' if dual else 'off'}")
    print(f"  walk     dr {DR0}..{DR_MAX} step {DR_STEP};"
          f" eps on every surface = {walk_eps}"
          f" (nturn={args.nturn}, npart={args.npart})")
    print(f"  flux     {'on' if not args.no_flux else 'off'}"
          + (f" (phi={args.flux_phi_deg:g} deg, grid={args.flux_grid})"
             if not args.no_flux else ""))
    print(f"  output   {out}")
    print("=" * (2 * width + 24), flush=True)

    t0 = time.perf_counter()
    scan_all_box(cfg, BOUNDS, n_samples=args.n, seed=args.seed,
                 samples=SAMPLES, processes=args.processes,
                 output_h5=out,
                 dual_axis_h5=dual,
                 progress_interval=PROGRESS_INTERVAL)
    # record the scan box explicitly; ScanConfig itself does not carry it
    for path in (out, dual):
        if path is None or not Path(path).exists():
            continue
        with h5py.File(path, "a") as f:
            f.attrs["bounds"] = BOUNDS.tolist()
            f.attrs["bounds_units"] = "A"
            f.attrs["bounds_note"] = (
                "TF fixed at 50000; I1,I2 nominal +/-100%; "
                "I3,I4 nominal +/-50%")
            f.attrs["n_samples"] = int(args.n)
            f.attrs["seed"] = int(args.seed)
    print(f"  total {fmt_duration(time.perf_counter() - t0)}")


if __name__ == "__main__":
    main()
