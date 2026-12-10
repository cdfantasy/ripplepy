"""Round 3, low-density variant: identical protocol, 1/8 of the sampling density.

Everything (5% bands, Sobol generator and seed, stop rule, models, proposal rule)
is the same as h1_round3.py; only the number of points per band changes
(410 instead of 3277, i.e. 1/8 of the training-set density).  Because 300 usable
points then need more bands, the walk is allowed to run to 40%.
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
import h1_round3 as r3  # noqa: E402

OUT = r1.OUTDIR
N_BANDS = 8
N_PER_BAND = 410            # 3277 / 8, rounded
DESIGN_CSV = OUT / "round3low_design.csv"
DESIGN_NPZ = OUT / "round3low_design.npz"
DESIGN_JSON = OUT / "round3low_design.json"
SCAN_H5 = OUT / "round3low_scan.h5"
CAND_CSV = OUT / "round3low_candidates.csv"
VERIFY_H5 = OUT / "round3low_verify.h5"
REPORT = OUT / "round3low_report.md"
ANALYSIS_NPZ = OUT / "round3low_analysis.npz"


def stage_design():
    w = r3._fit_eps0()
    u = qmc.Sobol(d=4, scramble=True, seed=r3.SEED).random(r3.POOL)
    Xp = r1.BOX_LO + u * (r1.BOX_HI - r1.BOX_LO)
    pred = np.exp(r1.pred_quadratic_logeps(w, r1.norm_z(Xp)))
    pct = np.argsort(np.argsort(pred)) / len(pred)
    rows, bands = [], []
    for k in range(N_BANDS):
        idx = np.where((pct >= 0.05 * k) & (pct < 0.05 * (k + 1)))[0][:N_PER_BAND]
        rows.append(Xp[idx])
        bands.append(np.full(len(idx), k))
    X = np.vstack(rows)
    band = np.concatenate(bands)
    samples_A = np.column_stack([np.full(len(X), r1.TF_A), X * 1e3])   # kA -> A
    np.savetxt(DESIGN_CSV, samples_A, delimiter=",", fmt="%.6f")
    np.savez(DESIGN_NPZ, X=X, band=band, pred=pred)
    DESIGN_JSON.write_text(json.dumps(dict(
        n=len(X), n_bands=N_BANDS, n_per_band=N_PER_BAND, seed=r3.SEED,
        density=0.2048 / 8,
        per_band=[int((band == k).sum()) for k in range(N_BANDS)]), indent=1))
    print(f"low-density design: {len(X)} points -> {DESIGN_CSV}")


def stage_compute(processes):
    from ripplepy.radial_scan import scan_all_box
    samples = np.loadtxt(DESIGN_CSV, delimiter=",")
    bounds = np.array([[r1.TF_A, r1.TF_A]] + [[lo, hi] for lo, hi in
                                             zip(r1.BOX_LO, r1.BOX_HI)])
    scan_all_box(r1._scan_cfg(), bounds, n_samples=len(samples), samples=samples,
                 processes=processes, output_h5=SCAN_H5, progress_interval=400)
    print(f"saved {SCAN_H5}")


def stage_analyze():
    r3.N_BANDS = N_BANDS
    r3.DESIGN_NPZ = DESIGN_NPZ
    r3.SCAN_H5 = SCAN_H5
    r3.CAND_CSV = CAND_CSV
    r3.REPORT = REPORT
    r3.ANALYSIS_NPZ = ANALYSIS_NPZ
    r3.stage_analyze()


def stage_verify(processes):
    from ripplepy.radial_scan import scan_all_box
    samples = np.loadtxt(CAND_CSV, delimiter=",")
    bounds = np.array([[r1.TF_A, r1.TF_A]] + [[lo, hi] for lo, hi in
                                             zip(r1.BOX_LO, r1.BOX_HI)])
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
