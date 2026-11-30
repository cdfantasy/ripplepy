#!/usr/bin/env python3
"""Interactive single-configuration test for ripplepy.

No LCFS criterion is applied here.  The radial walk continues until the
field-line integration itself fails, and every surface is recorded with all
diagnostic values.  Poincaré sections of all traced surfaces are labelled with
dr / residual so the user can choose the LCFS visually.

Run:  python tests/simple_test.py
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np

from ripplepy import initialize_mgrid_field, set_extcur, trace_fieldline
from ripplepy.radial_scan import (
    ST_TRACE,
    STATUS_NAMES,
    TIER_PROFILE,
    ScanConfig,
    _add_flux_well_shear,
    _axis_ref,
    _pick_axis,
    find_axis_multi_guess,
    measure_surface,
)

# ---------------------------------------------------------------------------
# Configuration (H1)
# ---------------------------------------------------------------------------
DEVICE = "H1"
BASE = Path(__file__).resolve().parent.parent
MGRID_PATH = str(BASE / "tests" / "test_file" / "mgrid_h1_design.nc")
NFP = 3
FULL_TORUS = False
EXTCUR = np.array([50000.0, 5000.0, 5000.0, -80000.0, -40000.0])

NTURN = 200
NPHI = 360
NPART = 500
DR0 = 0.02
DR_STEP = 0.01

PLOT = True
CSV_PATH = BASE / "tests" / "simple_test_faces.csv"


def _v(x, spec=".6g"):
    try:
        if x is None or not np.isfinite(float(x)):
            return "NaN"
        return format(float(x), spec)
    except Exception:
        return "NaN"


def _print_profile(rows):
    cols = (
        "idx  dr     a      iota   vol        eps        Phi_tor     psi_N"
        "   well     wf  shear    sf  Bmean  Bmax   Bmin   ripple  mirror  trap"
        "   res    status"
    )
    print("eps* = eps_defect (face rejected by residual gate, value still computed)")
    print(cols)
    print("-" * len(cols))
    for i, r in enumerate(rows):
        eps_ok = r.get("eps", np.nan)
        eps_any = eps_ok if np.isfinite(eps_ok) else r.get("eps_defect", np.nan)
        eps_mark = "" if np.isfinite(eps_ok) else "*"
        print(
            f"{i:2d}  {_v(r.get('dr'), '.3f'):>5}  {_v(r.get('a'), '.4f'):>6}  "
            f"{_v(r.get('iota'), '.4f'):>6}  {_v(r.get('volume'), '.3e'):>9}  "
            f"{_v(eps_any, '.4e') + eps_mark:>11}  {_v(r.get('Phi_tor'), '.4e'):>10}  "
            f"{_v(r.get('psi_N'), '.4f'):>6}  {_v(r.get('well'), '.4e'):>9}  "
            f"{_v(r.get('well_flag'), '.0f'):>2}  {_v(r.get('shear'), '.3e'):>8}  "
            f"{_v(r.get('shear_flag'), '.0f'):>2}  {_v(r.get('Bmean'), '.3f'):>5}  "
            f"{_v(r.get('Bmax'), '.3f'):>5}  {_v(r.get('Bmin'), '.3f'):>5}  "
            f"{_v(r.get('ripple'), '.3f'):>6}  {_v(r.get('mirror_ratio'), '.3f'):>6}  "
            f"{_v(r.get('trap_depth'), '.3f'):>5}  {_v(r.get('residual'), '.3f'):>5}  "
            f"{STATUS_NAMES.get(int(r.get('status', -1)), '?'):>9}"
        )


def _print_outer(row, axis_rz, axis_count, axis_reach, rows):
    print("\n" + "=" * 72)
    print("outermost traced surface (NOT an automatic LCFS decision)")
    print("=" * 72)
    print(f"  currents (kA)       : {np.round(EXTCUR / 1e3, 5).tolist()}")
    print(f"  axis R / Z         : {_v(axis_rz[0], '.5f')}  /  {_v(axis_rz[1], '.5f')}")
    print(f"  axis_count / reach : {axis_count}  /  {_v(axis_reach, '.4f')} m")
    print(f"  traced surfaces    : {len(rows)}")
    print(f"  dr                 : {_v(row.get('dr'), '.4f')} m")
    print(f"  a (volume-equiv.)  : {_v(row.get('a'), '.5f')} m")
    print(f"  volume             : {_v(row.get('volume'), '.5e')} m^3")
    print(f"  iota               : {_v(row.get('iota'), '.5f')}")
    print(f"  aspect / elongation: {_v(row.get('aspect'), '.3f')}  /  {_v(row.get('elongation'), '.3f')}")
    print(f"  residual           : {_v(row.get('residual'), '.4f')}")
    print(f"  Bmean/Bmax/Bmin    : {_v(row.get('Bmean'), '.4f')} / "
          f"{_v(row.get('Bmax'), '.4f')} / {_v(row.get('Bmin'), '.4f')} T")
    print(f"  ripple             : {_v(row.get('ripple'), '.4f')}")
    print(f"  mirror_ratio       : {_v(row.get('mirror_ratio'), '.4f')}")
    print(f"  trap_depth         : {_v(row.get('trap_depth'), '.4f')}")
    print(f"  eps_eff^(3/2)      : {_v(row.get('eps'), '.6e')}")
    print(f"  eps_defect         : {_v(row.get('eps_defect'), '.6e')}")
    print(f"  Phi_tor            : {_v(row.get('Phi_tor'), '.6e')} Wb")
    print(f"  psi_N              : {_v(row.get('psi_N'), '.6f')}  (normalised to last successful trace with finite flux)")
    print(f"  well / flag        : {_v(row.get('well'), '.6e')}  /  {_v(row.get('well_flag'), '.0f')}")
    print(f"  shear / flag       : {_v(row.get('shear'), '.6e')}  /  {_v(row.get('shear_flag'), '.0f')}")
    print(f"  r_loc mean/min/max : {_v(row.get('r_loc_mean'), '.4f')} / "
          f"{_v(row.get('r_loc_min'), '.4f')} / {_v(row.get('r_loc_max'), '.4f')} m")
    print(f"  drift              : {_v(row.get('drift'), '.4e')} m")
    print(f"  rational_dist      : {_v(row.get('rational_dist'), '.4f')}")
    print(f"  gradpsi_drift      : {_v(row.get('gradpsi_drift'), '.4f')}")
    print(f"  geom_ok / status   : {_v(row.get('geom_ok'), '.0f')} / "
          f"{STATUS_NAMES.get(int(row.get('status', -1)), '?')}")
    print("  flags: 0=not computed, 1=usable, 2=extreme/unreliable")


def _write_csv(rows):
    keys = ("dr", "a", "iota", "volume", "eps", "eps_defect", "Phi_tor",
            "psi_N", "well", "well_flag", "shear", "shear_flag",
            "Bmean", "Bmax", "Bmin", "ripple", "mirror_ratio", "trap_depth",
            "residual", "status", "istate", "geom_ok")
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, np.nan) for k in keys})
    print(f"  all faces csv: {CSV_PATH}")


def _plot_poincare(axis_rz, entries, outpath):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib unavailable; skip poincare plot)")
        return
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    n = len(entries)
    cmap = plt.get_cmap("viridis")
    for k, (row, fld) in enumerate(entries):
        dr = float(row["dr"])
        idx = np.arange(0, fld.shape[0], NPHI)
        res = row.get("residual", np.nan)
        ax.scatter(fld[idx, 0], fld[idx, 1], s=4, alpha=0.8,
                   color=cmap(k / max(n - 1, 1)),
                   label=f"dr={dr:.3f}  res={res:.3f}")
    ax.scatter([axis_rz[0]], [axis_rz[1]], c="red", marker="x", s=110,
               label="axis", zorder=10)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("R (m)")
    ax.set_ylabel("Z (m)")
    ax.set_title(f"{DEVICE} Poincaré section (phi=0): choose LCFS visually")
    ax.legend(fontsize=6.5, loc="center left", bbox_to_anchor=(1.01, .5))
    fig.tight_layout()
    fig.savefig(outpath, dpi=180)
    plt.close(fig)
    print(f"  ✓ Poincaré: {outpath}")


def _plot_3d(fld, axis_rz, outpath):
    """Plot the traced field line itself (no equilibrium/surface reconstruction).

    A field line on an irrational surface does not close after a finite number
    of turns, so showing only two turns looks like an open curve.  Here the
    complete traced line is drawn over all turns and coloured by |B|.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Line3DCollection
        from matplotlib import cm, colors as mcolors
    except ImportError:
        print("  (matplotlib unavailable; skip 3D plot)")
        return
    R = fld[:, 0]; Z = fld[:, 1]; ph = fld[:, 2]; B = fld[:, 6]
    X = R * np.cos(ph); Y = R * np.sin(ph)
    pts = np.column_stack([X, Y, Z])
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    norm = mcolors.Normalize(vmin=float(np.nanpercentile(B, 2)),
                             vmax=float(np.nanpercentile(B, 98)))
    lc = Line3DCollection(segs, cmap="viridis", norm=norm, lw=.9)
    lc.set_array(B[:-1])
    fig = plt.figure(figsize=(7.0, 6.0))
    ax = fig.add_subplot(111, projection="3d")
    ax.add_collection3d(lc)
    th = np.linspace(0, 2*np.pi, 360)
    ax.plot(axis_rz[0] * np.cos(th), axis_rz[0] * np.sin(th),
            np.full_like(th, axis_rz[1]), color="0.35", lw=.8, ls="--",
            alpha=.8)
    ax.set_box_aspect((1, 1, .35))
    ax.view_init(elev=26, azim=-60)
    ax.set_axis_off()
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap="viridis"), ax=ax,
                 shrink=.62, pad=.04, label="|B| (T)")
    nturn = len(fld) // NPHI
    fig.suptitle(f"{DEVICE} LCFS field line (3-D), {nturn} turns", fontsize=11)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ 3-D field line: {outpath}")


def main():
    print("=" * 72)
    print(f"ripplepy simple test — {DEVICE}")
    print("=" * 72)
    print(f"  extcur (kA): {np.round(EXTCUR / 1e3, 5).tolist()}")
    print(f"  rule: trace dr={DR0:.3f}.. step {DR_STEP:.3f} until trace failure;")
    print("        no LCFS/residual cut; trace until failure, choose LCFS visually")

    print("\n[1] Loading mgrid + initialising field ...")
    initialize_mgrid_field(MGRID_PATH, NFP, full_torus=FULL_TORUS)
    set_extcur(EXTCUR)

    cfg = ScanConfig(
        mgrid_path=MGRID_PATH, nfp=NFP, full_torus=FULL_TORUS,
        dr0=DR0, dr_step=DR_STEP, dr_max=1e3,  # not a stopping criterion
        profile_nturn=NTURN, profile_npart=NPART,
        walk_eps=True,
        residual_tol=0.1,
        smooth_n_harmonics=8,
        compute_flux=True,
        flux_grid=90,
    )

    print("\n[2] Axis search ...")
    axes = find_axis_multi_guess(
        rmin=cfg.rmin, rmax=cfg.rmax, rstep=cfg.rstep, z0=0.0,
        xtol=1e-6, max_iter=100, delta_r=0.01,
        axis_z_tol=cfg.axis_z_tol, nphi=cfg.axis_nphi)
    if not axes:
        print("  ✗ No magnetic axis found. Check mgrid / extcur.")
        sys.exit(1)
    ax, reach, axis_rz, ranked = _pick_axis(EXTCUR, axes, cfg)
    if ax is None:
        print("  ✗ No usable axis branch.")
        sys.exit(1)
    print(f"  ✓ axis R/Z = {axis_rz[0]:.6f} / {axis_rz[1]:.3e}  "
          f"(reach={reach:.4f} m, branches={len(axes)})")

    print("\n[3] Radial walk until trace failure ...")
    t0 = time.perf_counter()
    rows = []
    dr = float(DR0)
    while True:
        row = measure_surface(EXTCUR, ax, dr, NTURN, NPHI, NPART,
                              TIER_PROFILE, cfg, compute_eps=True,
                              keep_fieldline=True)
        rows.append(row)
        if int(row.get("istate", -9999)) != 0 or row.get("status") == ST_TRACE:
            print(f"  trace failed at dr={dr:.4f} (istate={row.get('istate')})")
            break
        dr += float(DR_STEP)
    print(f"  walked {len(rows)} surfaces in {time.perf_counter() - t0:.2f}s")

    ok_rows = [r for r in rows if int(r.get("istate", -9999)) == 0]
    if not ok_rows:
        print("  ✗ no successful trace; nothing to print.")
        _print_profile(rows)
        sys.exit(1)

    # normalize psi/well/shear to the last successfully traced geometry face
    norm_rows = [r for r in ok_rows
                 if int(r.get("geom_ok", 0)) == 1
                 and np.isfinite(r.get("Phi_tor", np.nan))]
    if norm_rows:
        _add_flux_well_shear(rows, float(norm_rows[-1]["dr"]),
                              include_non_ok=True)

    rows = sorted(rows, key=lambda r: float(r.get("dr", np.nan)))
    print("\n[4] Per-surface diagnostics (LCFS is for you to choose)")
    _print_profile(rows)

    last_ok = [r for r in rows if int(r.get("istate", -9999)) == 0][-1]
    print("\n[5] Outermost traced face (not an LCFS decision)")
    _print_outer(last_ok, np.asarray(axis_rz), len(axes), reach, rows)
    _write_csv(rows)


    if PLOT:
        print("\n[6] Plotting every traced face ...")
        entries = []
        for r in ok_rows:
            fld = r.get("_fieldline")
            if fld is not None and fld.shape[0] >= NPHI:
                entries.append((r, fld))
        if entries:
            _plot_poincare(np.asarray(axis_rz), entries,
                           BASE / "tests" / "poincare_lcfs.png")
            _plot_3d(entries[-1][1], np.asarray(axis_rz),
                     BASE / "tests" / "lcfs_3d.png")
        else:
            print("  ✗ no stored field lines available for plotting")


if __name__ == "__main__":
    main()
