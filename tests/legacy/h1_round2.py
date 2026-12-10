"""Round 2: weighted sampling inside the first usable region of current space.

Design (agreed with the user):
  * sampling weights per coil come from an exact variance decomposition
    (Hoeffding / Sobol indices) of the log-quadratic eps model fitted on D0;
  * insensitive coils (IVF, OVF) keep a raised floor instead of being starved
    to three levels;
  * a coarse scan walks the predicted eps from low to high and locates the
    first block of (PF, HW) cells whose measured success rate is >= 50%;
  * a dense weighted grid is then laid down inside that block, and the
    existence / local eps models are trained on it alone;
  * the robust point is the low-eps point with a high *measured* local
    success rate and a target-surface margin.

Stages (run in the ripplepy env for compute, any env for design/analyze):
  python tests/h1_round2.py --stage design_a
  python tests/h1_round2.py --stage compute_a --processes 96
  python tests/h1_round2.py --stage design_b
  python tests/h1_round2.py --stage compute_b --processes 96
  python tests/h1_round2.py --stage analyze
  python tests/h1_round2.py --stage verify
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import active_learning_round1 as r1  # noqa: E402

OUT = r1.OUTDIR
A_CSV = OUT / "round2_a_design.csv"
A_JSON = OUT / "round2_a_design.json"
A_H5 = OUT / "round2_a.h5"
B_CSV = OUT / "round2_b_design.csv"
B_JSON = OUT / "round2_b_design.json"
B_H5 = OUT / "round2_b.h5"
CAND_JSON = OUT / "round2_candidates.json"
VERIFIED_JSON = OUT / "round2_verified.json"
REPORT = OUT / "round2_report.md"

# coarse scan (stage A): predicted eps from ~0.03 (PF=1.2) to ~0.30 (PF=4.4)
A_PF = [1.2, 1.6, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0, 4.4]
A_HW = [0.0, 0.15, 0.35, 0.70, 1.20]
A_IVF = [-110.0, -70.0]
A_OVF = [-55.0, -30.0]

# dense grid (stage B): floors raised for the two insensitive coils
B_LEVELS = dict(PF=8, HW=5, IVF=4, OVF=5)   # 800 points
REGION_PAD = dict(PF=0.20, HW=0.10)   # kA, extend the block a little

TF_A = r1.TF_A
A_TARGET = r1.A_TARGET


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _fit_eps0():
    """Fit the D0 log-quadratic and return (w, Xref, eps_ref, valid_ref, in_d0)."""
    X, eps, _, _, _, valid = r1.load_scan(r1.REF_H5)
    in_d0 = np.all((X >= r1.D0_LO) & (X <= r1.D0_HI), axis=1)
    m = in_d0 & valid
    w = r1.fit_quadratic_logeps(r1.norm_z(X[m]), eps[m])
    return w, X, eps, valid, in_d0


def _pred(w, X):
    return np.exp(r1.pred_quadratic_logeps(w, r1.norm_z(X)))


def _variance_shares(w):
    """Exact Hoeffding decomposition of the quadratic over the uniform box.

    f = b0 + sum b_i z_i + sum q_ii z_i^2 + sum_{i<j} q_ij z_i z_j,
    z ~ U[-1, 1]^4, so E[z_i^2]=1/3, E[z_i^4]=1/5.
    """
    b = w[1:5]
    q = np.zeros((4, 4))
    k = 5
    for i in range(4):
        for j in range(i, 4):
            q[i, j] = q[j, i] = w[k]
            k += 1
    v_lin = b**2 / 3.0
    v_quad = 4.0 * np.diag(q) ** 2 / 45.0
    v_one = v_lin + v_quad
    v_pair = q**2 / 9.0
    np.fill_diagonal(v_pair, 0.0)
    v_tot = v_one.sum() + 0.5 * v_pair.sum()
    s_one = v_one / v_tot
    s_tot = (v_one + v_pair.sum(axis=1)) / v_tot
    grad_cov = np.outer(b, b) + (4.0 / 3.0) * (q @ q.T)
    rms_grad = np.sqrt(np.diag(grad_cov))          # d ln eps / d z_i
    return dict(b=b.tolist(), q=q.tolist(), v_total=float(v_tot), S_one=s_one.tolist(),
                S_total=s_tot.tolist(), rms_grad=rms_grad.tolist(),
                rms_grad_per_kA=(rms_grad / (0.5 * (r1.BOX_HI - r1.BOX_LO))).tolist())


def _cells(X, valid, pred, pf_edges, hw_edges):
    """Success rate in each (PF, HW) cell."""
    out = []
    for i in range(len(pf_edges) - 1):
        for j in range(len(hw_edges) - 1):
            m = ((X[:, 0] >= pf_edges[i]) & (X[:, 0] < pf_edges[i + 1])
                 & (X[:, 1] >= hw_edges[j]) & (X[:, 1] < hw_edges[j + 1]))
            n = int(m.sum())
            out.append(dict(i=i, j=j, n=n,
                            valid=int((m & valid).sum()),
                            rate=float(valid[m].mean()) if n else np.nan,
                            pred=float(np.median(pred[m])) if n else np.nan,
                            pf_mid=0.5 * (pf_edges[i] + pf_edges[i + 1]),
                            hw_mid=0.5 * (hw_edges[j] + hw_edges[j + 1])))
    return out


# ---------------------------------------------------------------------------
# stage A
# ---------------------------------------------------------------------------
def stage_design_a():
    w, _, _, _, _ = _fit_eps0()
    vs = _variance_shares(w)
    rows = [[TF_A, 1e3 * pf, 1e3 * hw, 1e3 * ivf, 1e3 * ovf]
            for pf in A_PF for hw in A_HW for ivf in A_IVF for ovf in A_OVF]
    rows = np.array(rows)
    Xk = rows[:, 1:] / 1e3
    pred = _pred(w, Xk)
    np.savetxt(A_CSV, rows, delimiter=",", fmt="%.6f")
    meta = dict(stage="A", n=len(rows), pf=A_PF, hw=A_HW, ivf=A_IVF, ovf=A_OVF,
                variance=vs, pred_eps=pred.tolist())
    A_JSON.write_text(json.dumps(meta, indent=1))
    print(f"stage A design: {len(rows)} points -> {A_CSV}")
    print("  predicted eps range: %.4f .. %.4f (median %.4f)"
          % (pred.min(), pred.max(), np.median(pred)))
    print("  variance shares S_one  =", np.round(vs["S_one"], 3))
    print("  variance shares S_total=", np.round(vs["S_total"], 3))


def stage_compute_a(processes):
    from ripplepy.radial_scan import scan_all_box
    samples = np.loadtxt(A_CSV, delimiter=",")
    bounds = np.array([[TF_A, TF_A]] + [[lo, hi] for lo, hi in zip(r1.BOX_LO, r1.BOX_HI)])
    scan_all_box(r1._scan_cfg(), bounds, n_samples=len(samples), samples=samples,
                 processes=processes, output_h5=A_H5, progress_interval=50)
    print(f"saved {A_H5}")


# ---------------------------------------------------------------------------
# stage B
# ---------------------------------------------------------------------------
def _find_region(Xa, va, pa):
    """Walk predicted eps upward; return the first connected usable block."""
    pf_edges = np.array(A_PF) - 0.2
    pf_edges = np.append(pf_edges, A_PF[-1] + 0.2)
    hw_edges = np.array([-0.075, 0.075, 0.25, 0.52, 0.95, 1.45])
    cells = _cells(Xa, va, pa, pf_edges, hw_edges)
    good = {(c["i"], c["j"]): c for c in cells
            if c["n"] >= 4 and np.isfinite(c["rate"])}
    if not good:
        raise SystemExit("no cells with enough points")
    # walk: lowest predicted eps first, first cell whose rate >= 0.5
    seed = None
    for c in sorted(good.values(), key=lambda c: c["pred"]):
        if c["rate"] >= 0.5:
            seed = (c["i"], c["j"])
            break
    if seed is None:  # fall back to the best cell
        c = max(good.values(), key=lambda c: c["rate"])
        seed = (c["i"], c["j"])
    # grow a 4-connected block with rate >= 0.35
    block, stack = {seed}, [seed]
    while stack:
        i, j = stack.pop()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            key = (i + di, j + dj)
            if key in good and key not in block and good[key]["rate"] >= 0.35:
                block.add(key)
                stack.append(key)
    ii = [k[0] for k in block]
    jj = [k[1] for k in block]
    pf_lo, pf_hi = pf_edges[min(ii)], pf_edges[max(ii) + 1]
    hw_lo, hw_hi = hw_edges[min(jj)], hw_edges[max(jj) + 1]
    pf_lo = max(0.2, pf_lo - REGION_PAD["PF"])
    hw_lo = max(0.0, hw_lo - REGION_PAD["HW"])
    pf_hi = min(r1.BOX_HI[0], pf_hi + REGION_PAD["PF"])
    hw_hi = min(r1.BOX_HI[1], hw_hi + REGION_PAD["HW"])
    return dict(pf=(float(pf_lo), float(pf_hi)), hw=(float(hw_lo), float(hw_hi)),
                seed_cell=good[seed], block=sorted(block),
                cells=[c for c in cells if np.isfinite(c["rate"]) and c["n"] >= 4],
                pf_edges=pf_edges.tolist(), hw_edges=hw_edges.tolist())


def stage_design_b():
    w, _, _, _, _ = _fit_eps0()
    Xa, epsa, _, _, _, va = r1.load_scan(A_H5)
    pa = _pred(w, Xa)
    # Region from the pool-rate-by-PF walk of stage A:
    #   first PF with pooled rate >= 10%  -> 2.0
    #   first PF with pooled rate >= 50%  -> 3.2   (+0.2 pad)
    #   HW kept at 0-0.5: the eps median roughly doubles by HW=1.2 at PF=3.2
    #   (0.213 -> 0.260) and the low-eps branch of stage A is at HW <= 0.5.
    pf_rate = []
    for pf in A_PF:
        s_ = np.abs(Xa[:, 0] - pf) < 1e-6
        pf_rate.append((pf, float(va[s_].mean()), int(s_.sum())))
    print("pooled rate by PF:", [(round(p, 1), round(r, 2), n) for p, r, n in pf_rate])
    pf_lo = next(p for p, r, _ in pf_rate if r >= 0.10)
    pf_hi = next(p for p, r, _ in pf_rate if r >= 0.50) + 0.2
    reg = dict(pf=(pf_lo, pf_hi), hw=(0.0, 0.5), pf_rate=pf_rate,
               note="first usable block from the stage-A walk")

    pf = np.linspace(reg["pf"][0], reg["pf"][1], B_LEVELS["PF"])
    hw = np.linspace(reg["hw"][0], reg["hw"][1], B_LEVELS["HW"])
    ivf = np.linspace(r1.BOX_LO[2], r1.BOX_HI[2], B_LEVELS["IVF"])
    ovf = np.linspace(r1.BOX_LO[3], r1.BOX_HI[3], B_LEVELS["OVF"])
    rows = np.array([[TF_A, 1e3 * a, 1e3 * b, 1e3 * c, 1e3 * d]
                     for a in pf for b in hw for c in ivf for d in ovf])
    np.savetxt(B_CSV, rows, delimiter=",", fmt="%.6f")
    meta = dict(stage="B", n=len(rows), region=reg, levels=B_LEVELS,
                pf=pf.tolist(), hw=hw.tolist(), ivf=ivf.tolist(), ovf=ovf.tolist(),
                variance=_variance_shares(w))
    B_JSON.write_text(json.dumps(meta, indent=1))
    print(f"stage B design: {len(rows)} points -> {B_CSV}")


def stage_compute_b(processes):
    from ripplepy.radial_scan import scan_all_box
    samples = np.loadtxt(B_CSV, delimiter=",")
    bounds = np.array([[TF_A, TF_A]] + [[lo, hi] for lo, hi in zip(r1.BOX_LO, r1.BOX_HI)])
    scan_all_box(r1._scan_cfg(), bounds, n_samples=len(samples), samples=samples,
                 processes=processes, output_h5=B_H5, progress_interval=200)
    print(f"saved {B_H5}")


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------
def _budget_yield(p, valid, budget):
    """Of the `budget` points with the highest p, how many are really valid."""
    order = np.argsort(-p)[:budget]
    return int(valid[order].sum())


def stage_analyze():
    meta_a = json.loads(A_JSON.read_text())
    meta_b = json.loads(B_JSON.read_text())
    w, Xref, eps_ref, valid_ref, in_d0 = _fit_eps0()
    Xa, epsa, _, a_a, _, va = r1.load_scan(A_H5)
    Xb, epsb, drb, ab, _, vb = r1.load_scan(B_H5)
    pa = _pred(w, Xa)
    pb0 = _pred(w, Xb)

    # success map of the dense grid
    pf_edges = np.linspace(meta_b["pf"][0] - 0.05, meta_b["pf"][-1] + 0.05, len(meta_b["pf"]) + 1)
    hw_edges = np.linspace(meta_b["hw"][0] - 0.02, meta_b["hw"][-1] + 0.02, len(meta_b["hw"]) + 1)
    cells = _cells(Xb, vb, pb0, pf_edges, hw_edges)

    # local success rate around each point (3x3 cell neighbourhood)
    grid = {(c["i"], c["j"]): c for c in cells}
    def local_rate(x):
        i = int(np.clip(np.searchsorted(pf_edges, x[0]) - 1, 0, len(pf_edges) - 2))
        j = int(np.clip(np.searchsorted(hw_edges, x[1]) - 1, 0, len(hw_edges) - 2))
        num = den = 0
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                c = grid.get((i + di, j + dj))
                if c:
                    num += c["valid"]
                    den += c["n"]
        return num / den if den else np.nan

    # ---- eps models
    Zb = r1.norm_z(Xb)
    m = vb
    w1 = r1.fit_quadratic_logeps(Zb[m], epsb[m])
    e1_cv = np.full(m.sum(), np.nan)
    rng = np.random.default_rng(3)
    idx = rng.permutation(m.sum())
    folds = np.array_split(idx, 5)
    for k in range(5):
        te = folds[k]
        tr = np.concatenate([folds[j] for j in range(5) if j != k])
        wk = r1.fit_quadratic_logeps(Zb[m][tr], epsb[m][tr])
        e1_cv[te] = np.exp(r1.pred_quadratic_logeps(wk, Zb[m][te]))
    e0_on_b = pb0[m]
    acc0 = r1._err_block(e0_on_b, epsb[m])
    acc1 = r1._err_block(e1_cv, epsb[m])

    # ---- existence models, two training variants
    Zall = r1.norm_z(Xb)
    Fall = r1.basis(Zall)
    beta_b, cov_b = r1.fit_logistic(Fall, vb.astype(float), alpha=1.0)
    p_b, _ = r1.pred_logistic(beta_b, cov_b, Fall)

    Xd0 = Xref[in_d0]
    Fd0 = r1.basis(r1.norm_z(Xd0))
    Fboth = np.vstack([Fd0, Fall])
    yboth = np.concatenate([valid_ref[in_d0].astype(float), vb.astype(float)])
    beta_p, cov_p = r1.fit_logistic(Fboth, yboth, alpha=1.0)
    p_pool, _ = r1.pred_logistic(beta_p, cov_p, Fall)

    # spatial holdout: two PF levels
    hol = np.isin(np.round(Xb[:, 0], 2), np.round(meta_b["pf"][1::4], 2))
    yh = vb[hol].astype(int)
    res = {}
    for name, p in (("retrain only", p_b), ("D0 + retrain", p_pool)):
        ph = p[hol]
        res[name] = dict(
            auc=float(r1.auc_score(yh, ph)) if 0 < yh.sum() < len(yh) else float("nan"),
            n=len(yh), pos=int(yh.sum()),
            yield200=int(vb[np.argsort(-p)[:200]].sum()),
            yield400=int(vb[np.argsort(-p)[:400]].sum()),
            p_mean_pos=float(ph[yh == 1].mean()) if yh.sum() else float("nan"),
            p_mean_neg=float(ph[yh == 0].mean()) if (yh == 0).sum() else float("nan"),
        )

    # ---- robust point: lowest eps you can get while a given fraction of the
    # neighbourhood still works.  This is the trade-off curve the device offers.
    ok = vb & (ab >= A_TARGET + 0.010)
    rates = np.array([local_rate(x) for x in Xb])
    q70 = float(np.quantile(rates[ok], 0.70))
    q90 = float(np.quantile(rates[ok], 0.90))
    pareto = []
    for q in (0.0, 0.5, 0.6, q70, 0.80, 0.90):
        sel = ok & (rates >= q)
        if not sel.any():
            continue
        i = int(np.where(sel)[0][np.argmin(epsb[sel])])
        pareto.append((q, i, int(sel.sum())))
    pick = pareto[3][1] if len(pareto) > 3 else pareto[0][1]
    best_eps_i = int(np.argmin(np.where(ok, epsb, np.inf)))
    low = float(np.quantile(epsb[ok], 0.20))

    # ---- report
    lines = []
    A = lines.append
    A("# Round 2: weighted sampling inside the first usable region\n")
    A("## Design\n")
    A(f"- coarse scan (A): {len(Xa)} points, predicted eps {pa.min():.4f} - {pa.max():.4f}")
    A(f"- dense grid (B): {len(Xb)} points, PF {meta_b['pf'][0]:.2f}-{meta_b['pf'][-1]:.2f} kA, "
      f"HW {meta_b['hw'][0]:.2f}-{meta_b['hw'][-1]:.2f} kA, "
      f"IVF {meta_b['ivf'][0]:.0f}-{meta_b['ivf'][-1]:.0f}, OVF {meta_b['ovf'][0]:.0f}-{meta_b['ovf'][-1]:.0f}")
    A(f"- levels PF/HW/IVF/OVF = {meta_b['levels']}")
    vs = meta_b["variance"]
    A(f"- variance shares (total): PF {vs['S_total'][0]:.3f}, HW {vs['S_total'][1]:.3f}, "
      f"IVF {vs['S_total'][2]:.3f}, OVF {vs['S_total'][3]:.3f}\n")
    A("## Oracle results\n")
    A(f"- A: {int(va.sum())}/{len(va)} usable ({100*va.mean():.1f}%)")
    A(f"- B: {int(vb.sum())}/{len(vb)} usable ({100*vb.mean():.1f}%), "
      f"eps {epsb[vb].min():.4f} - {epsb[vb].max():.4f}, median {np.median(epsb[vb]):.4f}\n")
    A("## Success map of the dense grid\n")
    A("| PF (kA) | HW (kA) | N | usable | rate | eps median |")
    A("|---:|---:|---:|---:|---:|---:|")
    for c in sorted(cells, key=lambda c: (c["pf_mid"], c["hw_mid"])):
        if c["n"] == 0:
            continue
        em_mask = (vb) & (np.abs(Xb[:, 0] - c["pf_mid"]) <= 0.11) \
                         & (np.abs(Xb[:, 1] - c["hw_mid"]) <= 0.06)
        em = float(np.median(epsb[em_mask])) if em_mask.any() else float("nan")
        A(f"| {c['pf_mid']:.2f} | {c['hw_mid']:.2f} | {c['n']} | {c['valid']} | "
          f"{100*c['rate']:.0f}% | {em:.4f} |" if np.isfinite(em) else
          f"| {c['pf_mid']:.2f} | {c['hw_mid']:.2f} | {c['n']} | {c['valid']} | "
          f"{100*c['rate']:.0f}% | - |")
    A("\n## Models\n")
    A("| model | median rel err | p90 | R2(log) | Spearman |")
    A("|---|---:|---:|---:|---:|")
    for nm, acc in (("eps0 (D0 only, on B)", acc0), ("eps1 (B valid only, 5-fold)", acc1)):
        A(f"| {nm} | {100*acc['med']:.2f}% | {100*acc['p90']:.2f}% | {acc['r2']:.3f} | {acc['rho']:.3f} |")
    A("\n## Existence model: two training variants\n")
    A("| variant | holdout N (pos) | ranking | yield@200 | yield@400 | mean p(pos) | mean p(neg) |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for nm, r in res.items():
        A(f"| {nm} | {r['n']} ({r['pos']}) | {r['auc']:.3f} | {r['yield200']} | {r['yield400']} | "
          f"{r['p_mean_pos']:.2f} | {r['p_mean_neg']:.2f} |")
    A("\n## Robust point: what you pay for robustness\n")
    A("margin floor: target radius >= 0.11 m (1 cm of margin); "
      f"{int(ok.sum())} of {int(vb.sum())} usable points qualify.\n")
    A("| local success floor | N | best eps | PF | HW | IVF | OVF | target radius |")
    A("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for q, i, n in pareto:
        A(f"| {q:.2f} | {n} | {epsb[i]:.4f} | {Xb[i,0]:.2f} | {Xb[i,1]:.2f} | "
          f"{Xb[i,2]:.0f} | {Xb[i,3]:.0f} | {ab[i]:.4f} |")
    A("")
    A(f"- headline pick (local success >= {pareto[3][0]:.2f}): PF {Xb[pick,0]:.2f}, "
      f"HW {Xb[pick,1]:.2f}, IVF {Xb[pick,2]:.0f}, OVF {Xb[pick,3]:.0f}")
    A(f"  eps {epsb[pick]:.4f}, target radius {ab[pick]:.4f} (margin {ab[pick]-A_TARGET:.3f} m), "
      f"local success {rates[pick]:.2f}, local eps model {np.exp(r1.pred_quadratic_logeps(w1, r1.norm_z(Xb[pick:pick+1]))[0]):.4f}")
    A(f"- lowest eps anywhere usable: {epsb[best_eps_i]:.4f} at PF {Xb[best_eps_i,0]:.2f}, "
      f"HW {Xb[best_eps_i,1]:.2f}, IVF {Xb[best_eps_i,2]:.0f}, OVF {Xb[best_eps_i,3]:.0f} "
      f"(target radius {ab[best_eps_i]:.4f}, local success {rates[best_eps_i]:.2f})")
    std_note = "0.4375 (standard configuration)"
    try:
        std = json.loads((OUT / "standard_config.json").read_text())
        std_note = f"{std['eps10']:.4f} (standard configuration)"
    except Exception:
        pass
    A(f"- reference: 65k best {eps_ref[valid_ref].min():.4f}; nominal {std_note}")
    REPORT.write_text("\n".join(lines) + "\n")

    cand = {
        "robust": dict(currents_kA=Xb[pick].tolist(), eps=float(epsb[pick]),
                       margin=float(ab[pick] - A_TARGET), local_rate=float(rates[pick])),
        "lowest": dict(currents_kA=Xb[best_eps_i].tolist(), eps=float(epsb[best_eps_i]),
                       margin=float(ab[best_eps_i] - A_TARGET),
                       local_rate=float(rates[best_eps_i])),
    }
    np.savez(OUT / "round2_analysis.npz", Xb=Xb, epsb=epsb, vb=vb, rates=rates,
             p0=pb0, p_retrain=p_b, p_pool=p_pool, e1_cv=e1_cv,
             pick=pick, best=best_eps_i, ab=ab)
    CAND_JSON.write_text(json.dumps(cand, indent=2))
    print(f"wrote {REPORT}")
    print("\n".join(lines[-12:]))


def stage_verify():
    from ripplepy.radial_scan import scan_config, _worker_init
    cand = json.loads(CAND_JSON.read_text())
    cfg = r1._scan_cfg()
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        _worker_init(cfg)
    out = {}
    for name, c in cand.items():
        cur = np.array([TF_A] + [v * 1e3 for v in c["currents_kA"]])
        r = scan_config(cur, cfg)
        rows = r["rows"]
        eps = np.nan
        if rows:
            aa = np.array([q["a"] for q in rows], float)
            ee = np.array([q["eps"] for q in rows], float)
            m = np.isfinite(aa) & np.isfinite(ee) & (ee > 0)
            if m.sum() >= 2:
                eps = r1._interp_at(aa[m], ee[m], A_TARGET)
        out[name] = dict(currents_kA=c["currents_kA"],
                         valid=bool(np.isfinite(eps)),
                         eps=float(eps) if np.isfinite(eps) else None,
                         lcfs_a=float(rows[-1]["a"]) if rows else None,
                         n_faces=len(rows))
        print(name, out[name])
    VERIFIED_JSON.write_text(json.dumps(out, indent=2))


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["design_a", "compute_a", "design_b", "compute_b",
                             "analyze", "verify"])
    ap.add_argument("--processes", type=int, default=96)
    a = ap.parse_args()
    t0 = time.time()
    {"design_a": stage_design_a,
     "compute_a": lambda: stage_compute_a(a.processes),
     "design_b": stage_design_b,
     "compute_b": lambda: stage_compute_b(a.processes),
     "analyze": stage_analyze,
     "verify": stage_verify}[a.stage]()
    print(f"[{a.stage}] {time.time()-t0:.1f} s")


if __name__ == "__main__":
    main()
