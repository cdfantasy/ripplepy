#!/usr/bin/env python3
"""Build a 3-periodic torux Source for CN-H1 from coils.h1_design.

- PF / IVF / OVF: exact axisymmetric Rings (not 100-gon polylines).
- TF: take the 12 coils in one 120-degree sector and make the other two
  sectors by exact rotations -> exact 3-fold rotational symmetry.
- HW: the four helical coils are kept as polylines (zero current in the
  standard configuration used for the symmetry test).

Usage:
  python tests/torux_h1_source.py --extcur 50000,5000,0,-80000,-40000 --mr 0.05 --budget 120
"""
from __future__ import annotations
import argparse, time
import numpy as np
import torux
from torux.io.makegrid import load_makegrid
from torux.io._stellcommon import verify_symmetry
from torux.source import Source, PolylineCurves, Rings

COIL_FILE = "/home/usc/zkg/1_work/1_H1_design/coils/coils.h1_design"
DEFAULT_EXTCUR = [50000.0, 5000.0, 0.0, -80000.0, -40000.0]


def _rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def build_source(extcur=None, coil_file=COIL_FILE):
    extcur = list(DEFAULT_EXTCUR if extcur is None else extcur)
    src = load_makegrid(coil_file, extcur=extcur, check_symmetry=False)
    part = src.parts[0]
    groups = src.meta["loop_groups"]

    # Collect plain loops; axisymmetric groups become Rings below.
    tf_loops = []
    hw_loops = []
    ring_R, ring_Z, ring_I = [], [], []
    for i, g in enumerate(groups):
        L = part.loop(i)
        I = float(part.current[i])
        if g == 1:
            tf_loops.append((L, I))
        elif g == 2:
            ring_R.append(float(np.hypot(L[:, 0], L[:, 1]).mean()))
            ring_Z.append(float(L[:, 2].mean()))
            ring_I.append(I)
        elif g == 3:
            hw_loops.append((L, I))
        elif g in (4, 5):
            ring_R.append(float(np.hypot(L[:, 0], L[:, 1]).mean()))
            ring_Z.append(float(L[:, 2].mean()))
            ring_I.append(I)
        else:
            raise RuntimeError(f"unknown group {g}")

    # --- TF: choose 12 coils in one 120-degree sector, then rotate exactly.
    tf_centers = np.array([L.mean(axis=0) for L, _ in tf_loops])
    tf_angles = np.arctan2(tf_centers[:, 1], tf_centers[:, 0])
    sector = np.mod(tf_angles, 2*np.pi)
    # 36 coils are at ~10 deg spacing; 0..120 deg contains 12.
    keep = (sector >= 0.0) & (sector < 2*np.pi/3)
    if keep.sum() != 12:
        # fallback: choose 12 nearest the first sector
        order = np.argsort(sector)
        keep = np.zeros(len(tf_loops), dtype=bool)
        keep[order[:12]] = True
    base = [tf_loops[i] for i in np.where(keep)[0]]
    if len(base) != 12:
        raise RuntimeError(f"expected 12 TF coils in sector, got {len(base)}")
    Rot = _rot_z(2*np.pi/3)
    tf_points, tf_curr = [], []
    for L, I in base:
        for k in range(3):
            M = np.linalg.matrix_power(Rot, k)
            tf_points.append(L @ M.T)
            tf_curr.append(I)
    tf_part = PolylineCurves(np.concatenate(tf_points),
                             np.cumsum([0] + [len(x) for x in tf_points]).astype(np.int64),
                             np.array(tf_curr))
    # --- HW: keep four helical polylines.
    hw_points = [L for L, _ in hw_loops]
    hw_curr = [I for _, I in hw_loops]
    hw_part = PolylineCurves(np.concatenate(hw_points),
                             np.cumsum([0] + [len(x) for x in hw_points]).astype(np.int64),
                             np.array(hw_curr))
    rings = Rings(np.array(ring_R), np.array(ring_Z), np.array(ring_I))
    parts = [tf_part, hw_part, rings]
    src2 = Source(id="h1_torux_rings", parts=parts, nfp=3, stellsym=True)
    return src2, extcur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extcur", default=",".join(str(x) for x in DEFAULT_EXTCUR))
    ap.add_argument("--mr", type=float, default=0.05)
    ap.add_argument("--budget", type=float, default=120.0)
    ap.add_argument("--verify", action="store_true", default=True)
    args = ap.parse_args()
    extcur = [float(x) for x in args.extcur.split(",")]
    src, extcur = build_source(extcur)
    print("source:", src)
    print("parts:", [(type(p).__name__, p.n) for p in src.parts], "nfp", src.nfp,
          "stellsym", src.stellsym, flush=True)
    t = time.time()
    nfp, ss, rec = verify_symmetry(src.parts, [3], True, tol=1e-9)
    print("symmetry:", nfp, ss, rec, f"({time.time()-t:.2f}s)", flush=True)
    src.nfp, src.stellsym = int(nfp), bool(ss)
    t = time.time()
    try:
        ans = torux.solve(src, minor_radius=args.mr, budget_s=args.budget, verify=args.verify)
        print("solve:", ans)
        print("status:", ans.status, "wall_s:", ans.wall_s, "iota:", ans.iota, flush=True)
        print("solve_time:", time.time()-t, flush=True)
    except Exception as e:
        print("solve exception:", type(e).__name__, e, flush=True)
        print("solve_time:", time.time()-t, flush=True)


if __name__ == "__main__":
    main()
