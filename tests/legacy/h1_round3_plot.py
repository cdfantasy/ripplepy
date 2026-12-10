"""Figure for round 3 (run with the simsopt env)."""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import active_learning_round1 as r1

OUT = Path(__file__).resolve().parent / "h1_full_scan"
d = np.load(OUT / "round3_analysis.npz", allow_pickle=True)
low = np.load(OUT / "round3low_analysis.npz", allow_pickle=True) \
    if (OUT / "round3low_analysis.npz").exists() else None

band = d["band"]
eR, vR, rateR, aR, XR = d["eR"], d["vR"], d["rateR"], d["aR"], d["XR"]
cv, pred0 = d["cv"], d["pred0"]

fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.5))

# (a) the walk: usable rate per band and cumulative count
counts = [int(((band == k)).sum()) for k in range(int(band.max()) + 1)]
usable = [int(((band == k) & vR).sum()) for k in range(int(band.max()) + 1)]
ks = np.arange(len(counts))
ax[0, 0].bar(ks, [100 * u / max(c, 1) for u, c in zip(usable, counts)],
             color="tab:green", alpha=0.75)
ax[0, 0].set_xticks(ks, [f"{5*k}-{5*(k+1)}" for k in ks], rotation=45, fontsize=8)
ax[0, 0].set_ylabel("usable rate of the band (%)")
ax2 = ax[0, 0].twinx()
ax2.plot(ks, np.cumsum(usable), "o-", color="k")
ax2.axhline(300, color="tab:red", ls="--", lw=1)
ax2.set_ylabel("cumulative usable points")
ax[0, 0].set_title("(a) 5% walk: where surfaces start to appear")

# (b) trade-off
ok = vR & (aR >= 0.11)
sc = ax[0, 1].scatter(rateR[ok], eR[ok], c=XR[ok, 0], cmap="plasma", s=10,
                      edgecolors="none")
fig.colorbar(sc, ax=ax[0, 1], pad=0.02).set_label("PF (kA)")
ax[0, 1].axhline(0.0815, color="0.35", ls="--", lw=1)
ax[0, 1].set_xlabel("local usable fraction")
ax[0, 1].set_ylabel("eps at a = 0.10 m")
ax[0, 1].set_title("(b) the price of robustness")

# (c) parity
ax[1, 0].scatter(eR[vR], pred0[vR], s=12, alpha=0.6, color="tab:red",
                 label="nominal-box model")
ax[1, 0].scatter(eR[vR], cv, s=12, alpha=0.6, color="tab:blue", label="region model")
lim = [eR[vR].min() * 0.9, eR[vR].max() * 1.1]
ax[1, 0].plot(lim, lim, "k--", lw=1)
ax[1, 0].set_xscale("log"); ax[1, 0].set_yscale("log")
ax[1, 0].set_xlim(lim); ax[1, 0].set_ylim(lim)
ax[1, 0].set_xlabel("measured eps"); ax[1, 0].set_ylabel("predicted eps")
ax[1, 0].set_title("(c) accuracy inside the region")
ax[1, 0].legend(fontsize=8)

# (d) proposals: predicted vs measured
try:
    Xv, ev, _, av, _, vv = r1.load_scan(OUT / "round3_verify.h5")
    pe = d["prop_eps"]
    n = min(len(pe), len(ev))
    for i in range(n):
        if vv[i]:
            ax[1, 1].plot(pe[i], ev[i], "o", color="tab:blue")
            ax[1, 1].annotate(f"{i+1}", (pe[i], ev[i]), fontsize=8)
        else:
            ax[1, 1].plot(pe[i], 0.06, "x", color="tab:red")
            ax[1, 1].annotate(f"{i+1}\nno surface", (pe[i], 0.06), fontsize=7)
    lo, hi = 0.05, max(pe.max(), np.nanmax(ev[vv]) if vv.any() else 0.3) * 1.2
    ax[1, 1].plot([lo, hi], [lo, hi], "k--", lw=1)
    ax[1, 1].set_xlim(lo, hi); ax[1, 1].set_ylim(0.05, hi)
    ax[1, 1].set_xlabel("predicted eps"); ax[1, 1].set_ylabel("measured eps")
    ax[1, 1].set_title("(d) model-proposed candidates, computed")
except Exception as exc:
    ax[1, 1].text(0.5, 0.5, f"no verification yet\n{exc}", ha="center")

fig.tight_layout()
fig.savefig(OUT / "round3_overview.png", dpi=150)
print("wrote", OUT / "round3_overview.png")
