"""Figure for round 2 (run with the simsopt env, which has matplotlib)."""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "h1_full_scan"
d = np.load(OUT / "round2_analysis.npz")
Xb, epsb, vb, rates = d["Xb"], d["epsb"], d["vb"], d["rates"]
p0, p_ret, p_pool, e1 = d["p0"], d["p_retrain"], d["p_pool"], d["e1_cv"]
pick, best, ab = int(d["pick"]), int(d["best"]), d["ab"]

fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.5))

# (a) success-rate map in the PF-HW plane
pf = np.unique(np.round(Xb[:, 0], 3))
hw = np.unique(np.round(Xb[:, 1], 3))
rate = np.full((len(hw), len(pf)), np.nan)
for a_, p_ in enumerate(pf):
    for b_, h_ in enumerate(hw):
        m = (np.abs(Xb[:, 0] - p_) < 1e-3) & (np.abs(Xb[:, 1] - h_) < 1e-3)
        if m.sum():
            rate[b_, a_] = vb[m].mean()
im = ax[0, 0].pcolormesh(pf, hw, rate, cmap="viridis", vmin=0, vmax=1,
                         shading="nearest", edgecolors="0.85", linewidth=0.5)
cb = fig.colorbar(im, ax=ax[0, 0], pad=0.02)
cb.set_label("fraction of the cell that works")
for a_, p_ in enumerate(pf):
    for b_, h_ in enumerate(hw):
        m = (np.abs(Xb[:, 0] - p_) < 1e-3) & (np.abs(Xb[:, 1] - h_) < 1e-3)
        if m.sum():
            ax[0, 0].text(p_, h_, f"{100*rate[b_, a_]:.0f}", ha="center", va="center",
                          fontsize=7, color="w" if rate[b_, a_] < 0.6 else "k")
ax[0, 0].set_xlabel("PF (kA)")
ax[0, 0].set_ylabel("HW (kA)")
ax[0, 0].set_title("(a) where surfaces exist, 20 points per cell")

# (b) the trade-off: low eps costs robustness
sc = ax[0, 1].scatter(rates[vb], epsb[vb], c=Xb[vb, 0], cmap="plasma", s=22,
                      edgecolors="k", linewidths=0.3)
fig.colorbar(sc, ax=ax[0, 1], pad=0.02).set_label("PF (kA)")
ax[0, 1].axhline(0.0815, color="0.35", ls="--", lw=1)
ax[0, 1].text(0.05, 0.084, "65k best 0.0815", color="0.35", fontsize=8, va="bottom")
ax[0, 1].plot(rates[best], epsb[best], "b*", ms=15, label="lowest (marginal)")
ax[0, 1].plot(rates[pick], epsb[pick], "rD", ms=9, label="robust pick")
ax[0, 1].set_xlabel("local usable fraction (3x3 cells)")
ax[0, 1].set_ylabel("eps at a = 0.10 m")
ax[0, 1].set_title("(b) the price of robustness")
ax[0, 1].legend(loc="lower left", fontsize=8)

# (c) parity
for name, pred, colour in (("eps0 (D0 only)", p0[vb], "tab:red"),
                           ("eps1 (this region, 5-fold)", e1, "tab:blue")):
    ax[1, 0].scatter(epsb[vb], pred, s=14, alpha=0.7, label=name, color=colour)
lim = [0.08, max(epsb[vb].max(), p0[vb].max()) * 1.05]
ax[1, 0].plot(lim, lim, "k--", lw=1)
ax[1, 0].set_xscale("log"); ax[1, 0].set_yscale("log")
ax[1, 0].set_xlim(lim); ax[1, 0].set_ylim(lim)
ax[1, 0].set_xlabel("measured eps")
ax[1, 0].set_ylabel("predicted eps")
ax[1, 0].set_title("(c) accuracy inside the region")
ax[1, 0].legend(fontsize=8)

# (d) yield: how many usable points per computed point
n = len(vb)
for name, p, colour in (("existence (retrain only)", p_ret, "tab:green"),
                        ("existence (D0 + retrain)", p_pool, "tab:orange"),
                        ("random order", np.random.default_rng(0).random(n), "0.5")):
    order = np.argsort(-p)
    ax[1, 1].plot(np.arange(1, n + 1), np.cumsum(vb[order]) / np.arange(1, n + 1),
                  lw=1.8, color=colour, label=name)
ax[1, 1].set_xlabel("points computed (ranked by model)")
ax[1, 1].set_ylabel("usable fraction so far")
ax[1, 1].set_title("(d) does the existence model beat random?")
ax[1, 1].legend(fontsize=8)
ax[1, 1].grid(alpha=0.3)

fig.tight_layout()
fig.savefig(OUT / "round2_overview.png", dpi=150)
print("wrote", OUT / "round2_overview.png")
