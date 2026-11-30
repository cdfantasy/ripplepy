"""Radial scan: walk outward from the magnetic axis to the LCFS.

One configuration = one radial column of flux surfaces.  Every surface is
traced once and everything (iota, volume, minor radius a, <B>, ripple, section
smoothness) is derived from that same line.

The oracle has two cost tiers, because eps is the one expensive and fragile
part:

  profile / screening  trace only, no eps.  Gives the DEPTH of the column
                       (how far out nested surfaces survive) and its geometry,
                       at ~0.7 s per face (nturn=100) to ~1.0 s (nturn=150).
  full                 same trace + eps + the grad-psi QC column, measured on
                       ONE surface only (a = ``eps_at_a``), because eps is
                       reproducible in the inner 80% of the column (1e-5
                       relative jitter 0.2%) and not near the edge (up to 66%).

Pipeline per configuration (``scan_config``)
  1. axis search (find_axis_multi_guess) + branch ranking: a one-turn fixed
     point is not necessarily the main axis -- an island centre has one too --
     so candidate branches are probed to ``axis_probe_dr`` and the branch whose
     column survives furthest wins
  2. dr = dr0, dr0+step, ... outward: one screening measurement per face; stop
     at the first face that fails (trace / residual)
  3. one bisection inside the last bracket -> LCFS located to dr_step/2
  4. optional: one full-tier eps measurement on the face whose a is closest to
     ``eps_at_a`` (the reference surface used for ranking)

Gate metric (evaluated on the same traced line as eps)
  residual : normalised FFT residual of the phi=0 section.  Measured to be
             resolution independent (0.0445 -> 0.0450 over 5x nturn), so one
             threshold is valid at every tier.  Gap/angular-hole metrics were
             removed: they are not used as a gate or an LCFS criterion.
"""

from __future__ import annotations

import contextlib
import json
import multiprocessing
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
from scipy.stats.qmc import Sobol

from .ripple import (
    calculate_plasma_params,
    compute_epstot,
    compute_initial_gradpsi_nemov,
    fieldline_smoothness_poincare,
    find_axis_multi_guess,
    initialize_mgrid_field,
    set_extcur,
    set_trace_parameters,
    trace_fieldline,
)

# ---------------------------------------------------------------------------
# face status codes (per traced surface)
# ---------------------------------------------------------------------------
ST_OK = 0          # traces, smooth section, no large hole
ST_TRACE = 1       # field-line integration failed (negative LSODE istate)
ST_RESIDUAL = 2    # section is not a smooth closed curve
ST_GEOM = 4        # section does not wind monotonically in theta (geometry
                   # from calculate_plasma_params would be garbage: measured
                   # iota=28 and a=0.34 on such faces)
STATUS_NAMES = {ST_OK: "ok", ST_TRACE: "trace_fail",
                ST_RESIDUAL: "residual", ST_GEOM: "bad_geom"}

# configuration status codes (whole radial column)
CFG_OK = 0
CFG_NO_AXIS = 1
CFG_NO_SURFACE = 2     # no face passed, not even the innermost one
CFG_HIT_DRMAX = 3      # nested column still healthy at dr_max
STATUS_CFG_NAMES = {CFG_OK: "ok", CFG_NO_AXIS: "no_axis",
                    CFG_NO_SURFACE: "no_surface",
                    CFG_HIT_DRMAX: "hit_drmax"}

# tier tags stored per profile row
TIER_PROFILE = 0
TIER_FULL = 1

# Fields recorded for every traced face, in HDF5 column order.  ``eps`` is
# only filled for faces that passed every gate; eps of a rejected face goes to
# ``eps_defect`` so the two never mix in a distribution.
PROFILE_FIELDS = (
    "dr", "R_start", "Z_start", "tier", "nturn", "nphi", "npart",
    "status", "istate", "residual",
    "a", "volume", "iota", "aspect", "elongation",
    "Bmean", "Bmax", "Bmin", "ripple",
    "mirror_ratio", "trap_depth",
    "r_loc_mean", "r_loc_min", "r_loc_max", "drift", "rational_dist",
    "eps", "eps_defect", "gradpsi_drift", "geom_ok",
    # optional flux-space quantities (filled when cfg.compute_flux=True)
    "Phi_tor", "psi_N", "well", "shear",
    # 0 = not computed, 1 = usable, 2 = extreme/unreliable
    "well_flag", "shear_flag",
)


def fmt_duration(seconds: float) -> str:
    """Human-readable duration, e.g. ``2h 05m``, ``12m 30s``, ``8.4s``."""
    sec = float(max(seconds, 0.0))
    hours = int(sec // 3600)
    minutes = int((sec % 3600) // 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {sec % 60:04.1f}s"
    return f"{sec:.1f}s"


@dataclass
class ScanConfig:
    """All knobs of the radial scan oracle."""
    mgrid_path: str
    nfp: int = 3
    full_torus: bool = False
    # L1 axis scan
    rmin: float = 1.10
    rmax: float = 1.35
    rstep: float = 0.05
    axis_nphi: int = 180
    axis_z_tol: float = 1e-6
    n_axis_tries: int = 3      # candidate axes probed before committing
    axis_probe_dr: float = 0.06  # prober radius used to rank axis branches
    axis_probe_nturn: int = 40
    axis_probe_npart: int = 200
    # tiers: nphi is full for both (the ODE cost is independent of nphi, only
    # the eps quadrature pays for it)
    nphi: int = 360
    profile_nturn: int = 150
    profile_npart: int = 500
    full_nturn: int = 400
    full_npart: int = 2000
    # radial walk
    walk_eps: bool = False     # True = measure eps on EVERY walked surface
    dr0: float = 0.02
    dr_step: float = 0.01  # corrected main-DB resolution
    dr_max: float = 0.60
    # gates
    residual_tol: float = 0.1
    smooth_n_harmonics: int = 8  # corrected gate: 4 falsely rejects shaped surfaces
    # low-order rational bookkeeping (diagnostic only, no filtering yet)
    rational_qmax: int = 8
    # diagnostic: when a sample has several candidate axes, probe ALL of them
    # (instead of stopping at the first one that reaches the probe radius) and
    # keep their individual reaches.  Off by default: it only costs time.
    axis_record_branches: bool = False
    # Optional flux-space data.  Off by default: each face then needs B_phi
    # interpolation + a 2-D area integral, which is much more expensive than
    # the trace itself but still cheap compared with a full eps measurement.
    compute_flux: bool = False
    flux_phi_deg: float = 0.0
    flux_grid: int = 90

    @property
    def max_faces(self) -> int:
        """Worst-case number of faces stored per configuration."""
        return int(round(self.dr_max / self.dr_step)) + 4


# Worker globals (set once per process by _worker_init)
_worker_cfg: Optional[ScanConfig] = None
_worker_eps_at_a: Optional[float] = None


# ---------------------------------------------------------------------------
# per-surface measurement
# ---------------------------------------------------------------------------

class _AxisRef:
    """Magnetic axis reference used to build start points and polar angles."""

    __slots__ = ("rz", "R0", "Ra", "Za")

    def __init__(self, rz, R0, Ra, Za):
        self.rz = rz
        self.R0 = R0
        self.Ra = Ra
        self.Za = Za

    def axis_data(self):
        """(nphi, 2) axis (R, Z) per toroidal angle, for calculate_plasma_params."""
        return np.column_stack([self.Ra, self.Za])


def _axis_ref(axis_rz, nphi: int) -> Optional[_AxisRef]:
    nphi = int(nphi)
    rz = np.asarray(axis_rz, dtype=np.float64, order="F")
    fld, ist = trace_fieldline(initial_rz=rz, nturn=2, nphi=nphi, verbose=False)
    if ist != 0 or fld.shape[0] < 2 * nphi:
        return None
    Ra = np.asarray(fld[:nphi, 0], dtype=np.float64)
    Za = np.asarray(fld[:nphi, 1], dtype=np.float64)
    R0 = float(np.mean(np.sqrt(Ra ** 2 + Za ** 2)))
    return _AxisRef(rz, R0, Ra, Za)


def _nearest_rational_dist(iota: float, qmax: int) -> float:
    if not np.isfinite(iota):
        return np.nan
    qs = np.arange(1, int(qmax) + 1)
    cands = np.unique(np.concatenate(
        [np.arange(0, int(3 * q) + 1) / float(q) for q in qs]))
    return float(np.min(np.abs(iota - cands)))


def _probe_reach(extcur, ax: _AxisRef, cfg: "ScanConfig") -> float:
    """Deepest dr (<= axis_probe_dr) whose column still passes at probe tier."""
    reach = 0.0
    dr = float(cfg.dr0)
    while dr <= min(cfg.axis_probe_dr, cfg.dr_max) + 1e-12:
        row = measure_surface(extcur, ax, dr, cfg.axis_probe_nturn, cfg.nphi,
                              cfg.axis_probe_npart, TIER_PROFILE, cfg,
                              compute_eps=False)
        if row["status"] != ST_OK:
            break
        reach = dr
        dr += float(cfg.dr_step)
    return reach


def _pick_axis(extcur, axes, cfg: "ScanConfig", all_branches: bool = False):
    """Rank axis branches by how far their nested column survives.

    With ``all_branches`` every candidate is probed (no early exit) and the
    per-branch reaches are returned as well, so a configuration with two
    usable axes can be identified.  Default behaviour is unchanged.
    """
    best = None
    ranked = []
    for cand in axes[: int(cfg.n_axis_tries)]:
        axis_rz = np.asarray(cand, dtype=np.float64)
        ax = _axis_ref(axis_rz, cfg.nphi)
        if ax is None:
            continue
        reach = _probe_reach(extcur, ax, cfg)
        ranked.append({"reach": float(reach),
                       "axis_R": float(axis_rz[0]),
                       "axis_Z": float(axis_rz[1])})
        if best is None or reach > best[1]:
            best = (ax, reach, axis_rz)
        if not all_branches and reach >= min(cfg.axis_probe_dr, cfg.dr_max) - 1e-12:
            break          # this branch already reaches the probe radius
    if best is None:
        return None, np.nan, np.array([np.nan, np.nan]), ranked
    return best[0], best[1], best[2], ranked


def measure_surface(extcur: np.ndarray, ax: _AxisRef, dr: float,
                    nturn: int, nphi: int, npart: int, tier: int,
                    cfg: ScanConfig, compute_eps: bool = True,
                    keep_fieldline: bool = False) -> dict:
    """Trace one surface and measure everything on that single trace.

    ``compute_eps=False`` is the cheap screening tier: the same trace, gates and
    1D quantities, but no eps.  eps needs the gradient transport, which is the
    single expensive and fragile part of the oracle, so it is only evaluated
    where it is actually wanted (``tier=TIER_FULL``).
    """
    row = {k: np.nan for k in PROFILE_FIELDS}
    row.update(dr=float(dr), tier=int(tier), nturn=int(nturn),
               nphi=int(nphi), npart=int(npart), status=ST_TRACE,
               istate=-9999)

    start = np.array([ax.rz[0] + float(dr), ax.rz[1]],
                     dtype=np.float64, order="F")
    row["R_start"] = float(start[0])
    row["Z_start"] = float(start[1])
    if keep_fieldline:
        row["_fieldline"] = None

    if compute_eps:
        gradpsi = compute_initial_gradpsi_nemov(extcur, start[0], start[1],
                                                verbose=False)
        # compute_epstot inherits the resolution of the last
        # set_trace_parameters call, and any trace_fieldline(nturn=2, ...) in
        # between silently changes it.  Always (re)set it immediately before.
        set_trace_parameters(int(nturn), int(nphi), npart=int(npart),
                             verbose=False)
        eps, _, fld, ist = compute_epstot(start, initial_gradpsi=gradpsi,
                                          return_fieldline=True,
                                          verbose=False)
        eps_val = np.nan if eps is None else float(eps)
    else:
        set_trace_parameters(int(nturn), int(nphi), npart=int(npart),
                             verbose=False)
        fld, ist = trace_fieldline(initial_rz=start, nturn=int(nturn),
                                   nphi=int(nphi), verbose=False)
        eps_val = np.nan
    row["istate"] = int(ist)
    if ist != 0 or fld is None or fld.shape[0] < int(nturn) * int(nphi):
        return row
    fld = fld[: int(nturn) * int(nphi)]
    if keep_fieldline:
        row["_fieldline"] = np.array(fld, copy=True)

    # --- section smoothness (same points as eps) ---
    _, metrics = fieldline_smoothness_poincare(
        fld, nturn, nphi, axis_rz=ax.rz,
        n_harmonics=cfg.smooth_n_harmonics, residual_rms_frac_tol=1e9,
        min_points=16)
    resid = float(metrics.get("residual_rms_frac", np.nan))
    row["residual"] = resid

    # --- 0D geometry: volume, volume-equivalent minor radius a, iota ---
    # calculate_plasma_params validates the winding itself and returns NaN plus
    # info["ok"]=False when the section is not a simple closed curve about the
    # axis, so there is no second check to keep in sync here.
    row["geom_ok"] = 0.0
    try:
        flux_kwargs = {}
        if bool(getattr(cfg, "compute_flux", False)):
            flux_kwargs = dict(extcur=extcur,
                               flux_phi_deg=float(cfg.flux_phi_deg),
                               flux_grid=int(cfg.flux_grid))
        vol, aminor, iota, info = calculate_plasma_params(
            fld, ax.axis_data(), nturn, nphi, ax.R0, return_status=True,
            **flux_kwargs)
        if info["ok"] and np.isfinite(aminor):
            row["geom_ok"] = 1.0
            row["volume"] = float(vol)
            row["a"] = float(aminor)
            row["iota"] = float(iota)
            if aminor > 0:
                row["aspect"] = float(ax.R0 / aminor)
            row["elongation"] = float(info["elongation"])
            row["rational_dist"] = _nearest_rational_dist(row["iota"],
                                                          cfg.rational_qmax)
            if bool(getattr(cfg, "compute_flux", False)):
                row["Phi_tor"] = float(info.get("Phi_tor", np.nan))
    except Exception:
        pass

    # --- field strength along the surface, and the real poloidal radius ---
    B = np.asarray(fld[:, 6], dtype=np.float64)
    if B.size == int(nturn) * int(nphi) and np.isfinite(B).all():
        bmax, bmin = float(B.max()), float(B.min())
        row["Bmean"] = float(B.mean())
        row["Bmax"] = bmax
        row["Bmin"] = bmin
        if bmax + bmin > 0:
            row["ripple"] = (bmax - bmin) / (bmax + bmin)
        if bmin > 0:
            row["mirror_ratio"] = bmax / bmin
            row["trap_depth"] = 1.0 - bmin / bmax
    R = np.asarray(fld[:, 0], dtype=np.float64).reshape(nturn, nphi)
    Z = np.asarray(fld[:, 1], dtype=np.float64).reshape(nturn, nphi)
    r_loc = np.sqrt((R - ax.Ra[None, :]) ** 2 + (Z - ax.Za[None, :]) ** 2)
    row["r_loc_mean"] = float(r_loc.mean())
    row["r_loc_min"] = float(r_loc.min())
    row["r_loc_max"] = float(r_loc.max())
    k = max(1, int(nturn) // 10)
    row["drift"] = float(r_loc[-k:].mean() - r_loc[:k].mean())


    # --- QC probe for the gradient transport (only where eps was computed) ---
    # The transported |grad psi| must stay a BOUNDED function on the surface, so
    # its ratio to a bounded geometric quantity (R*B_pol, flat along the line to
    # 0.3%) may vary geometrically but must not drift secularly.  When the
    # non-physical mode of the transport takes over, the ratio climbs (or falls)
    # monotonically along the line.  Anchors measured on H1: 0.87 clean,
    # 0.73 borderline, 5.44 corrupted.
    gmag = np.asarray(fld[:, 10], dtype=np.float64)
    if np.any(gmag > 0):
        bpol = np.hypot(np.asarray(fld[:, 3], float),
                        np.asarray(fld[:, 4], float))
        ref = np.asarray(fld[:, 0], float) * bpol
        good = np.isfinite(ref) & (ref > 1e-12) & np.isfinite(gmag)
        if good.sum() > 100:
            q = np.full(gmag.size, np.nan)
            q[good] = gmag[good] / ref[good]
            qt = q.reshape(int(nturn), int(nphi)).mean(axis=1)
            kq = max(1, int(nturn) // 10)
            a_, b_ = qt[:kq].mean(), qt[-kq:].mean()
            if np.isfinite(a_) and np.isfinite(b_) and abs(a_) > 0:
                row["gradpsi_drift"] = float(b_ / a_)

    # --- gate + eps split ---
    if not np.isfinite(resid) or resid > cfg.residual_tol:
        row["status"] = ST_RESIDUAL
    elif row["geom_ok"] == 0.0:
        row["status"] = ST_GEOM
    else:
        row["status"] = ST_OK

    if compute_eps:
        if row["status"] == ST_OK:
            row["eps"] = eps_val
        else:
            # kept apart from eps on purpose: never mix into a distribution
            row["eps_defect"] = eps_val
    return row


# ---------------------------------------------------------------------------
# one configuration: axis -> walk -> bisection -> full LCFS run
# ---------------------------------------------------------------------------

def _new_cfg_result() -> dict:
    return {
        "status": CFG_NO_AXIS,
        "rows": [],
        "axis_RZ": np.array([np.nan, np.nan]),
        "axis_count": 0,
        "axis_reach": np.nan,
        "lcfs_dr": np.nan,
        "dr_ref": np.nan,
        "a_ref": np.nan,
        "eps_at_a": np.nan,
        "eps_status": -1,
        "t_total": 0.0,
    }


def _dr_for_a(rows: list[dict], a_target: float):
    """dr whose measured minor radius equals a_target (linear in a), or None."""
    pts = [(r["dr"], r["a"]) for r in rows
           if r["tier"] == TIER_PROFILE and r["status"] == ST_OK
           and np.isfinite(r["a"]) and r["a"] > 0]
    if len(pts) < 2:
        return None
    dr = np.array([q[0] for q in pts])
    a = np.array([q[1] for q in pts])
    order = np.argsort(a)
    a, dr = a[order], dr[order]
    if not (a[0] <= a_target <= a[-1]):
        return None
    return float(np.interp(a_target, a, dr))


def _passes_lcfs(row: dict, cfg: "ScanConfig") -> bool:
    """LCFS acceptance: Poincaré residual + valid geometry."""
    return (row.get("status") == ST_OK
            and np.isfinite(row.get("residual", np.nan))
            and float(row["residual"]) <= float(cfg.residual_tol)
            and int(row.get("geom_ok", 0)) == 1)


_WELL_EXTREME_ABS = 10.0
_SHEAR_EXTREME_ABS = 1.0
_MIN_PSI_STEP = 1e-2
_MIN_A_FOR_DERIV = 0.03


def _add_flux_well_shear(rows: list[dict], norm_dr: float,
                          include_non_ok: bool = False) -> None:
    """Add psi_N, well=d2V/dpsi_N2 and shear=d(iota)/dpsi_N in place.

    Only profile-tier faces with a valid geometry and a finite toroidal flux
    participate.  By default only ST_OK faces are used (production scans);
    ``include_non_ok=True`` also includes faces rejected by the residual
    gate, which is what the interactive simple test needs to inspect every
    traced surface up to trace failure.  Every derivative needs at least three
    such faces; otherwise the fields are left NaN.  The flux is normalised to
    the face nearest ``norm_dr`` so that psi_N is ~0..1 at the outer end.
    """
    for r in rows:
        r["well_flag"] = 0.0
        r["shear_flag"] = 0.0
    if not np.isfinite(norm_dr):
        return
    valid = [r for r in rows
             if r.get("tier") == TIER_PROFILE
             and (r.get("status") == ST_OK or include_non_ok)
             and int(r.get("istate", -9999)) == 0
             and int(r.get("geom_ok", 0)) == 1
             and np.isfinite(r.get("Phi_tor", np.nan))
             and np.isfinite(r.get("volume", np.nan))
             and np.isfinite(r.get("iota", np.nan))]
    if len(valid) < 3:
        return
    lcfs_candidates = [r for r in valid
                       if abs(float(r["dr"]) - float(norm_dr)) < 1e-9]
    if not lcfs_candidates:
        lcfs_candidates = [min(valid, key=lambda r: abs(float(r["dr"]) - float(norm_dr)))]
    phi_lcfs = float(lcfs_candidates[0]["Phi_tor"])
    if not np.isfinite(phi_lcfs) or abs(phi_lcfs) < 1e-30:
        return
    for r in valid:
        r["psi_N"] = float(r["Phi_tor"]) / phi_lcfs
    # sort by the flux coordinate; drop exact duplicates so gradients stay defined
    ordered = sorted(valid, key=lambda r: float(r["psi_N"]))
    psi, vol, iot = [], [], []
    keep = []
    for r in ordered:
        p = float(r["psi_N"])
        if psi and p <= psi[-1] + 1e-12:
            continue
        psi.append(p); vol.append(float(r["volume"]))
        iot.append(float(r["iota"])); keep.append(r)
    if len(keep) < 3:
        return
    psi_a = np.asarray(psi, dtype=np.float64)
    vol_a = np.asarray(vol, dtype=np.float64)
    iot_a = np.asarray(iot, dtype=np.float64)
    dV = np.gradient(vol_a, psi_a)
    well = np.gradient(dV, psi_a)
    shear = np.gradient(iot_a, psi_a)
    for k, r in enumerate(keep):
        r["well"] = float(well[k])
        r["shear"] = float(shear[k])
        # local psi spacing: a small step amplifies second-difference noise
        left = psi_a[k] - psi_a[k - 1] if k > 0 else np.inf
        right = psi_a[k + 1] - psi_a[k] if k + 1 < len(psi_a) else np.inf
        spacing = min(left, right)
        a_ok = np.isfinite(r.get("a", np.nan)) and float(r["a"]) >= _MIN_A_FOR_DERIV
        quality = (spacing >= _MIN_PSI_STEP) and a_ok
        r["well_flag"] = 1.0 if (quality and abs(float(well[k])) <= _WELL_EXTREME_ABS) else 2.0
        r["shear_flag"] = 1.0 if (quality and abs(float(shear[k])) <= _SHEAR_EXTREME_ABS) else 2.0


def scan_config(extcur: np.ndarray, cfg: ScanConfig,
                eps_at_a: Optional[float] = None) -> dict:
    """Radial scan for one coil-current vector.

    The walk always runs at the cheap ``profile`` tier WITHOUT eps: depth and
    geometry come from the trace itself, and eps is the one expensive (and, in
    the outer 20% of the column, fragile) step.  Passing ``eps_at_a`` adds a
    single ``full``-tier measurement on the surface whose minor radius is
    closest to that value -- the only place eps is ever computed.
    """
    extcur = np.asarray(extcur, dtype=np.float64)
    out = _new_cfg_result()
    t0 = time.perf_counter()
    set_extcur(extcur)

    axes = find_axis_multi_guess(
        rmin=cfg.rmin, rmax=cfg.rmax, rstep=cfg.rstep, z0=0.0,
        xtol=1e-6, max_iter=100, delta_r=0.01,
        axis_z_tol=cfg.axis_z_tol, nphi=cfg.axis_nphi)
    out["axis_count"] = len(axes)
    if not axes:
        out["t_total"] = time.perf_counter() - t0
        return out

    # A one-turn fixed point is not necessarily the main axis: an island-centre
    # fixed point also has a nested neighbourhood, and it breaks a few
    # centimetres out.  Both pass |Z| <= tol, so the branch must be chosen by
    # how far its column survives, not by scan order.  This matters: the
    # early-exit axis search returned the first R-scan hit, and for a
    # measured sample that was the wrong branch (R=1.267 instead of the healthy
    # R=1.125), which silently rejected a good current configuration.
    want_all = bool(getattr(cfg, "axis_record_branches", False)) and len(axes) > 1
    ax, reach, axis_rz, ranked = _pick_axis(extcur, axes, cfg,
                                            all_branches=want_all)
    if ax is None:
        out["t_total"] = time.perf_counter() - t0
        return out
    out["axis_RZ"] = axis_rz
    out["axis_reach"] = reach
    if want_all:
        out["branches"] = ranked

    rows = out["rows"]
    dr = float(cfg.dr0)
    last_ok = 0.0
    bracket = None
    while dr <= float(cfg.dr_max) + 1e-12:
        row = measure_surface(extcur, ax, dr, cfg.profile_nturn, cfg.nphi,
                              cfg.profile_npart, TIER_PROFILE, cfg,
                              compute_eps=bool(cfg.walk_eps))
        rows.append(row)
        if not _passes_lcfs(row, cfg):
            bracket = (last_ok, dr)
            break
        last_ok = dr
        dr += float(cfg.dr_step)

    if bracket is None:
        # healthy all the way to dr_max; the outermost measured face is the LCFS
        out["status"] = CFG_HIT_DRMAX
        lcfs_dr = last_ok
    elif bracket[0] <= 0.0:
        # not even the innermost face passed
        out["status"] = CFG_NO_SURFACE
        out["lcfs_dr"] = np.nan
        out["t_total"] = time.perf_counter() - t0
        return out
    else:
        # exactly one bisection: dr_step -> dr_step/2
        lo, hi = bracket
        mid = 0.5 * (lo + hi)
        row = measure_surface(extcur, ax, mid, cfg.profile_nturn, cfg.nphi,
                              cfg.profile_npart, TIER_PROFILE, cfg,
                              compute_eps=bool(cfg.walk_eps))
        rows.append(row)
        if _passes_lcfs(row, cfg):
            lo = mid
        else:
            hi = mid
        lcfs_dr = lo
        out["status"] = CFG_OK

    out["lcfs_dr"] = float(lcfs_dr)
    accepted = [float(r["a"]) for r in rows
                if _passes_lcfs(r, cfg) and np.isfinite(r.get("a", np.nan))]
    out["lcfs_a"] = max(accepted, default=0.0)

    # --- optional: the single full-tier eps measurement, at a = eps_at_a ---
    if eps_at_a is not None:
        dr_ref = _dr_for_a(rows, float(eps_at_a))
        if dr_ref is not None:
            row = measure_surface(extcur, ax, dr_ref, cfg.full_nturn, cfg.nphi,
                                  cfg.full_npart, TIER_FULL, cfg,
                                  compute_eps=True)
            rows.append(row)
            out["dr_ref"] = dr_ref
            out["a_ref"] = row["a"]
            # the MEASURED eps at that surface (not the requested a0!), plus the
            # face status so a failed measurement is not mistaken for a value
            out["eps_at_a"] = float(row["eps"]) if np.isfinite(row["eps"]) else np.nan
            out["eps_status"] = int(row["status"])
    if bool(getattr(cfg, "compute_flux", False)):
        _add_flux_well_shear(rows, lcfs_dr)
    out["t_total"] = time.perf_counter() - t0
    return out




def _map_config_indexed(args):
    idx, point = args
    return idx, scan_config(point, _worker_cfg, _worker_eps_at_a)


def _worker_init(cfg: ScanConfig, eps_at_a: Optional[float] = None):
    global _worker_cfg, _worker_eps_at_a
    _worker_cfg = cfg
    _worker_eps_at_a = eps_at_a
    with open(os.devnull, "w") as sink:
        with contextlib.redirect_stdout(sink):
            initialize_mgrid_field(str(cfg.mgrid_path), nfp=cfg.nfp,
                                   full_torus=cfg.full_torus)


# ---------------------------------------------------------------------------
# sampling + batch scan
# ---------------------------------------------------------------------------

def sample_bounds(bounds: np.ndarray, n_samples: int, seed: int = 0) -> np.ndarray:
    """Sobol-sample absolute bounds; locked coils (lo == hi) stay fixed."""
    bounds = np.asarray(bounds, dtype=np.float64)
    lo, hi = bounds[:, 0], bounds[:, 1]
    u = Sobol(d=len(lo), scramble=True, seed=seed).random(n_samples)
    return lo + u * (hi - lo)


def _flat_results(samples: np.ndarray, results: list[dict], cfg: ScanConfig):
    """Pack per-config results into flat arrays (+ ragged profiles, NaN padded).

    Two groups of scalar columns:
      lcfs_* : geometry of the outermost face accepted by the LCFS criterion
               (Poincaré residual + valid geometry)
      ref_*  : the single full-tier measurement where eps lives (a = eps_at_a);
               all NaN in the default one-pass scan, which has no eps_at_a
    """
    n = len(results)
    nf = cfg.max_faces
    prof = {k: np.full((n, nf), np.nan) for k in PROFILE_FIELDS}
    keys = ("axis_R", "axis_Z", "axis_count", "axis_reach", "status",
            "n_faces", "lcfs_dr",
            "lcfs_a", "lcfs_volume", "lcfs_iota", "lcfs_aspect",
            "lcfs_elongation",
            "lcfs_residual", "lcfs_ripple",
            "ref_dr", "ref_a", "ref_eps", "ref_eps_defect", "ref_iota",
            "ref_volume", "ref_ripple", "ref_gradpsi_drift",
            "ref_residual",
            "ref_nturn", "ref_nphi", "ref_npart", "t_total",
            "Phi_tor_LCFS", "psi_N_faces",
            "well_min", "well_max", "shear_mean",
            "well_ok_faces", "well_extreme_faces",
            "shear_ok_faces", "shear_extreme_faces",
            "mirror_ratio_mean", "trap_depth_mean")
    scal = {k: np.full(n, np.nan) for k in keys}
    for k in ("axis_count", "status", "n_faces", "ref_nturn", "ref_nphi",
              "ref_npart", "psi_N_faces", "well_ok_faces",
              "well_extreme_faces", "shear_ok_faces", "shear_extreme_faces"):
        scal[k] = np.zeros(n, dtype=np.int32)
    scal["status"] = np.full(n, -1, dtype=np.int8)

    for i, r in enumerate(results):
        scal["axis_R"][i] = r["axis_RZ"][0]
        scal["axis_Z"][i] = r["axis_RZ"][1]
        scal["axis_count"][i] = r["axis_count"]
        scal["axis_reach"][i] = r["axis_reach"]
        scal["status"][i] = r["status"]
        scal["lcfs_dr"][i] = r["lcfs_dr"]
        scal["t_total"][i] = r["t_total"]
        rows = r["rows"]
        scal["n_faces"][i] = len(rows)
        for j, row in enumerate(rows[:nf]):
            for k in PROFILE_FIELDS:
                prof[k][i, j] = row[k]
        # geometry of the outermost LCFS-accepted face (residual + geometry)
        for row in reversed(rows):
            if row["tier"] == TIER_PROFILE and _passes_lcfs(row, cfg):
                scal["lcfs_a"][i] = row["a"]
                scal["lcfs_volume"][i] = row["volume"]
                scal["lcfs_iota"][i] = row["iota"]
                scal["lcfs_aspect"][i] = row["aspect"]
                scal["lcfs_elongation"][i] = row["elongation"]
                scal["lcfs_residual"][i] = row["residual"]
                scal["lcfs_ripple"][i] = row["ripple"]
                break
        # the one full-tier eps measurement
        for row in reversed(rows):
            if row["tier"] == TIER_FULL:
                scal["ref_dr"][i] = row["dr"]
                scal["ref_a"][i] = row["a"]
                scal["ref_iota"][i] = row["iota"]
                scal["ref_volume"][i] = row["volume"]
                scal["ref_ripple"][i] = row["ripple"]
                scal["ref_gradpsi_drift"][i] = row["gradpsi_drift"]
                scal["ref_residual"][i] = row["residual"]
                scal["ref_eps"][i] = row["eps"]
                scal["ref_eps_defect"][i] = row["eps_defect"]
                scal["ref_nturn"][i] = row["nturn"]
                scal["ref_nphi"][i] = row["nphi"]
                scal["ref_npart"][i] = row["npart"]
                break
        # optional flux-space summary (NaN unless compute_flux=True)
        mr = [float(r["mirror_ratio"]) for r in rows
              if r.get("tier") == TIER_PROFILE
              and np.isfinite(r.get("mirror_ratio", np.nan))]
        td = [float(r["trap_depth"]) for r in rows
              if r.get("tier") == TIER_PROFILE
              and np.isfinite(r.get("trap_depth", np.nan))]
        if mr:
            scal["mirror_ratio_mean"][i] = float(np.mean(mr))
        if td:
            scal["trap_depth_mean"][i] = float(np.mean(td))
        lcfs_row = None
        if np.isfinite(r.get("lcfs_dr", np.nan)):
            cand = [row for row in rows
                    if row.get("tier") == TIER_PROFILE
                    and abs(float(row["dr"]) - float(r["lcfs_dr"])) < 1e-9]
            lcfs_row = cand[0] if cand else None
        if lcfs_row is not None:
            scal["Phi_tor_LCFS"][i] = float(lcfs_row.get("Phi_tor", np.nan))
        psi_rows = [row for row in rows
                    if np.isfinite(row.get("psi_N", np.nan))]
        scal["psi_N_faces"][i] = len(psi_rows)
        wells = [float(row["well"]) for row in psi_rows
                 if np.isfinite(row.get("well", np.nan))]
        shears = [float(row["shear"]) for row in psi_rows
                  if np.isfinite(row.get("shear", np.nan))]
        if wells:
            scal["well_min"][i] = float(np.min(wells))
            scal["well_max"][i] = float(np.max(wells))
        if shears:
            scal["shear_mean"][i] = float(np.mean(shears))
        wf = [float(row.get("well_flag", 0.0)) for row in psi_rows]
        sf = [float(row.get("shear_flag", 0.0)) for row in psi_rows]
        scal["well_ok_faces"][i] = sum(1 for x in wf if x == 1.0)
        scal["well_extreme_faces"][i] = sum(1 for x in wf if x == 2.0)
        scal["shear_ok_faces"][i] = sum(1 for x in sf if x == 1.0)
        scal["shear_extreme_faces"][i] = sum(1 for x in sf if x == 2.0)
    return {"samples": samples, "profile": prof, "scalars": scal,
            "config": asdict(cfg)}


def save_scan_h5(path: Path, flat: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        g = f.create_group("profile")
        for k, v in flat["profile"].items():
            g.create_dataset(k, data=v, compression="gzip")
        s = f.create_group("scalars")
        for k, v in flat["scalars"].items():
            s.create_dataset(k, data=v, compression="gzip")
        f.create_dataset("samples", data=flat["samples"], compression="gzip")
        f.attrs["config"] = json.dumps(flat["config"], indent=1)
        f.attrs["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
        try:
            import subprocess
            f.attrs["git_sha"] = subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                cwd=str(Path(__file__).resolve().parent)).stdout.strip()
        except Exception:
            pass






def _report(flat: dict, elapsed: float):
    s = flat["scalars"]
    n = len(s["status"])
    codes = s["status"]
    n_axis = int(np.sum(s["axis_count"] > 0))
    n_ok = int(np.sum(codes == CFG_OK))
    n_max = int(np.sum(codes == CFG_HIT_DRMAX))
    has_eps = np.isfinite(s["ref_eps"])
    prof_eps = flat["profile"]["eps"]
    n_surf_eps = int(np.isfinite(prof_eps).sum())
    n_surf = int((flat["profile"]["status"] == 0).sum())
    print(f"  {n} samples in {fmt_duration(elapsed)}"
          f" ({elapsed / max(n, 1):.2f} s/sample)"
          f": axis {n_axis}, LCFS {n_ok}, hit_drmax {n_max},"
          f" surfaces {n_surf}, of which with eps {n_surf_eps}"
          + (f", reference eps {int(has_eps.sum())}" if has_eps.any() else ""),
          flush=True)
    good = np.isfinite(s["lcfs_dr"]) & (s["lcfs_dr"] > 0)
    if good.any():
        for name in ("lcfs_dr", "lcfs_a", "lcfs_volume", "lcfs_iota"):
            v = s[name][good]
            q = np.percentile(v, [0, 5, 50, 95, 100])
            print(f"    {name:16s} min {q[0]:.4f} p5 {q[1]:.4f}"
                  f" med {q[2]:.4f} p95 {q[3]:.4f} max {q[4]:.4f}", flush=True)
    if has_eps.any():
        for name in ("ref_a", "ref_eps", "ref_gradpsi_drift"):
            v = s[name][has_eps]
            v = v[np.isfinite(v)]
            if v.size == 0:
                continue
            q = np.percentile(v, [0, 5, 50, 95, 100])
            print(f"    {name:16s} min {q[0]:.4f} p5 {q[1]:.4f}"
                  f" med {q[2]:.4f} p95 {q[3]:.4f} max {q[4]:.4f}", flush=True)


# ---------------------------------------------------------------------------
# stage 1: cheap "does a REAL axis exist here" probe
# ---------------------------------------------------------------------------





def _save_dual_axis(samples: np.ndarray, res: list, cfg: "ScanConfig", path: Path):
    """Record configurations with at least two usable axis branches.

    A branch is usable when it completes at least the first dr step
    (``reach >= dr0``).  Branches that fail immediately are not relevant for
    the secondary-axis search and are not written.  The main axis map still
    keeps one row per current vector (the best-reach branch).
    """
    first = float(cfg.dr0) - 1e-9
    rows = []
    for i, r in enumerate(res):
        br = r.get("branches") or []
        good = [b for b in br if b["reach"] >= first]
        if len(good) >= 2:
            rows.append((i, good))
    if not rows:
        print(f"  dual-axis: none found (wrote nothing to {path})", flush=True)
        return
    maxb = max(len(g) for _, g in rows)
    m = len(rows)
    samples = np.asarray(samples)[[i for i, _ in rows]]
    reach = np.full((m, maxb), np.nan)
    bR = np.full((m, maxb), np.nan)
    bZ = np.full((m, maxb), np.nan)
    for k, (_, g) in enumerate(rows):
        for j, b in enumerate(sorted(g, key=lambda q: -q["reach"])):
            reach[k, j] = b["reach"]
            bR[k, j] = b["axis_R"]
            bZ[k, j] = b["axis_Z"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("samples", data=samples)
        f.create_dataset("branch_reach", data=reach)
        f.create_dataset("branch_R", data=bR)
        f.create_dataset("branch_Z", data=bZ)
        f.create_dataset("n_branches", data=np.sum(np.isfinite(reach), axis=1))
        f.attrs["probe_dr"] = float(cfg.axis_probe_dr)
        f.attrs["first_step"] = float(cfg.dr0)
        f.attrs["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"  dual-axis: {m} configurations with >=2 usable axes -> {path}",
          flush=True)


def scan_all_box(cfg: ScanConfig, bounds: np.ndarray, n_samples: int = 5000,
                 seed: int = 0, samples: Optional[np.ndarray] = None,
                 processes: int = 0, output_h5: Optional[Path] = None,
                 dual_axis_h5: Optional[Path] = None,
                 progress_interval: int = 500) -> dict:
    """One-pass scan: axis + outward walk (+ per-surface eps) for every sample.

    Everything happens in a single loop over the samples: the axis is found and
    ranked, then the column is walked outward to its LCFS and, when
    ``cfg.walk_eps`` is on, eps is measured on every surface on the way.  The
    per-sample axis position is stored with the results, so a later re-walk
    (different eps resolution, dr step or gates) can skip the axis search,
    which dominates the cost of the whole scan.

    The results are written once, at the end, to ``output_h5``.
    """
    bounds = np.asarray(bounds, dtype=np.float64)
    if samples is None:
        samples = sample_bounds(bounds, n_samples, seed=seed)
    samples = np.asarray(samples, dtype=np.float64)
    n = int(samples.shape[0])
    print(f"  one-pass scan: {n} samples; walk_eps={bool(cfg.walk_eps)};"
          f" -> {output_h5}", flush=True)

    t0 = time.perf_counter()
    res: list = [None] * n
    pool = None
    if processes > 0:
        pool = multiprocessing.Pool(processes=processes,
                                    initializer=_worker_init,
                                    initargs=(cfg, None))
    try:
        if pool is None:
            _worker_init(cfg, None)
            for k, point in enumerate(samples):
                res[k] = scan_config(point, cfg)
                if progress_interval and (k + 1) % progress_interval == 0:
                    el = time.perf_counter() - t0
                    rate = (k + 1) / max(el, 1e-9)
                    print(f"    {k + 1}/{n}  {rate:.2f}/s"
                          f"  elapsed {fmt_duration(el)}"
                          f"  ETA {fmt_duration((n - k - 1) / max(rate, 1e-9))}",
                          flush=True)
        else:
            tasks = [(k, samples[k]) for k in range(n)]
            for done, (idx, r) in enumerate(
                    pool.imap_unordered(_map_config_indexed, tasks,
                                        chunksize=4), start=1):
                res[idx] = r
                if progress_interval and done % progress_interval == 0:
                    el = time.perf_counter() - t0
                    rate = done / max(el, 1e-9)
                    print(f"    {done}/{n}  {rate:.2f}/s"
                          f"  elapsed {fmt_duration(el)}"
                          f"  ETA {fmt_duration((n - done) / max(rate, 1e-9))}",
                          flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    flat = _flat_results(samples, res, cfg)
    if dual_axis_h5 is not None and cfg.axis_record_branches:
        _save_dual_axis(samples, res, cfg, Path(dual_axis_h5))
    if output_h5 is not None:
        save_scan_h5(Path(output_h5), flat)
        print(f"  saved -> {output_h5}", flush=True)
    print(f"  scan finished in {fmt_duration(time.perf_counter() - t0)}",
          flush=True)
    _report(flat, time.perf_counter() - t0)
    return flat
