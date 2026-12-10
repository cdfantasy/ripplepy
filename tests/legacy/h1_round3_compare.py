"""Compare the full-density and 1/8-density round-3 runs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import active_learning_round1 as r1  # noqa: E402

OUT = r1.OUTDIR
A_TARGET = r1.A_TARGET


def _load(npz, verify):
    d = np.load(OUT / npz, allow_pickle=True)
    out = dict(
        n=len(d["vR"]), usable=int(d["vR"].sum()),
        rate=float(d["vR"].mean()),
        eps_model=None, existence=float(d["auc"]) if "auc" in d else float("nan"),
        best=[], prop_eps=d["prop_eps"], prop_p=d["prop_p"], prop_X=d["prop_X"],
    )
    m = d["vR"]
    cv, eR, p0 = d["cv"], d["eR"][m], d["pred0"][m]
    out["eps_model"] = r1._err_block(cv, eR)
    out["eps0"] = r1._err_block(p0, eR)
    ok = m & (d["aR"] >= A_TARGET + 0.010)
    rates = d["rateR"]
    for q in (0.0, 0.5, 0.7):
        s = ok & (rates >= q)
        if s.any():
            i = int(np.where(s)[0][np.argmin(np.where(s, d["eR"], np.inf))])
            out["best"].append((q, float(d["eR"][i]), d["XR"][i].tolist(), float(d["aR"][i])))
    # measured results of the proposals
    try:
        Xv, ev, _, av, _, vv = r1.load_scan(OUT / verify)
        out["verify"] = [(float(ev[i]) if vv[i] else None,
                          float(av[i]) if np.isfinite(av[i]) else None) for i in range(len(Xv))]
    except Exception:
        out["verify"] = [None] * len(out["prop_eps"])
    return out


def main():
    full = _load("round3_analysis.npz", "round3_verify.h5")
    low = _load("round3low_analysis.npz", "round3low_verify.h5")
    L = []
    A = L.append
    A("# Round 3: does sampling density matter?\n")
    A("Identical protocol (5% bands of the predicted ranking, Sobol with the same")
    A("seed, same stop rule of 300 usable points, same models, same proposal rule);")
    A("only the number of points per band changes.\n")
    A("| | full density | 1/8 density |")
    A("|---|---:|---:|")
    A(f"| points per band | 3,277 | 410 |")
    A(f"| region points | {full['n']} | {low['n']} |")
    A(f"| usable in region | {full['usable']} | {low['usable']} |")
    A(f"| usable rate | {100*full['rate']:.1f}% | {100*low['rate']:.1f}% |")
    A(f"| eps model median err | {100*full['eps_model']['med']:.1f}% | {100*low['eps_model']['med']:.1f}% |")
    A(f"| eps model p90 | {100*full['eps_model']['p90']:.1f}% | {100*low['eps_model']['p90']:.1f}% |")
    A(f"| eps0 baseline median | {100*full['eps0']['med']:.1f}% | {100*low['eps0']['med']:.1f}% |")
    A(f"| existence ranking | {full['existence']:.3f} | {low['existence']:.3f} |")
    A("")
    A("## Best eps at a given local-usability floor\n")
    A("| floor | full: eps | full: PF/HW | 1/8: eps | 1/8: PF/HW |")
    A("|---:|---:|---|---:|---|")
    for k in range(3):
        a = full["best"][k] if k < len(full["best"]) else None
        b = low["best"][k] if k < len(low["best"]) else None
        A(f"| {a[0]:.1f} | {a[1]:.4f} | {a[2][0]:.2f} / {a[2][1]:.2f} | "
          f"{b[1]:.4f} | {b[2][0]:.2f} / {b[2][1]:.2f} |"
          if a and b else f"| - | - | - | - | - |")
    A("")
    A("## Model proposals\n")
    A("| # | full: pred | full: measured | err | 1/8: pred | 1/8: measured | err |")
    A("|---:|---:|---:|---:|---:|---:|---:|")
    for i in range(min(8, len(full["prop_eps"]), len(low["prop_eps"]))):
        def cell(pr, v):
            if v is None:
                return "no surface"
            err = abs(v / pr - 1) * 100
            return f"{v:.4f}"
        fv = full["verify"][i] if i < len(full["verify"]) else None
        lv = low["verify"][i] if i < len(low["verify"]) else None
        fe = abs(fv[0] / full["prop_eps"][i] - 1) * 100 if fv and fv[0] else float("nan")
        le = abs(lv[0] / low["prop_eps"][i] - 1) * 100 if lv and lv[0] else float("nan")
        A(f"| {i+1} | {full['prop_eps'][i]:.4f} | {cell(full['prop_eps'][i], fv[0] if fv else None)} | "
          f"{fe:.1f}% | {low['prop_eps'][i]:.4f} | {cell(low['prop_eps'][i], lv[0] if lv else None)} | {le:.1f}% |")
    (OUT / "round3_density_comparison.md").write_text("\n".join(L) + "\n")
    print("wrote", OUT / "round3_density_comparison.md")


if __name__ == "__main__":
    main()
