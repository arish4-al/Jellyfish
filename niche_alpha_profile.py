"""Held-out loss vs alpha_N at fixed other parameters (best 2D niche fits, homeostasis1-4), paired seed blocks.

Round-1 ORCD fits (outputs/birth_fan_adr/fit_2d_niche_h1234) stopped with alpha_N at its start; this checks
whether the loss depends on alpha_N at all. 24 held-out blocks of 32 replicates, same seeds for every alpha_N,
so differences vs alpha_N = 0 are paired. Writes outputs/homeostasis34/alpha_profile.{csv,png}.

  python3 niche_alpha_profile.py
"""
import os, json; os.environ.setdefault("MPLCONFIGDIR", ".mplconfig")
from dataclasses import replace
from pathlib import Path
import numpy as np, pandas as pd
import fit_birth_fan_adr as F, agent2d_fast
F.SIM2D = True; F.NICHE = True; F.N_WORKERS = 8
agent2d_fast.NEURON_DIR = Path("outputs/birth_fan_adr/neuron_params_h1234")
tgt = F.load_targets(("homeostasis1", "homeostasis2", "homeostasis3", "homeostasis4"), ("regen1", "regen2"))
root = Path("outputs/birth_fan_adr/fit_2d_niche_h1234")
rows = []
for m in ("pooled_curv_delayk_k1_niche_2d", "pooled_curv_immediate_niche_2d"):
    p = F.params_from_csv(root / m / "fit_best_params.csv", tgt.R_um, tgt.r_mouth_um)
    p.R_disk, p.r_mouth = tgt.R_um, tgt.r_mouth_um
    base = None
    for a in (0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, float(p.alpha_n)):
        h = np.asarray(F.heldout_losses(replace(p, alpha_n=a), tgt, dt=0.08, curvature=True, n_rep=32,
                                        pre_image_h=F.DEFAULT_PRE_IMAGE_H, n_blocks=24))
        if base is None: base = h
        d = h - base
        rows.append(dict(model=m, alpha_n=a, heldout=h.mean(), se=h.std(ddof=1) / np.sqrt(h.size),
                         diff_vs_alpha0=d.mean(), se_diff=d.std(ddof=1) / np.sqrt(d.size)))
        print(rows[-1], flush=True)
out = Path("outputs/homeostasis34"); out.mkdir(parents=True, exist_ok=True)
d = pd.DataFrame(rows); d.to_csv(out / "alpha_profile.csv", index=False)

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for i, (m, g) in enumerate(d.groupby("model", sort=False)):
    fit = g.iloc[-1]; g = g.iloc[:-1]
    x = np.where(g.alpha_n == 0, 0.03, g.alpha_n)
    ax[i].errorbar(x, g.diff_vs_alpha0, g.se_diff, fmt="o-", color="k", ms=4, label="fixed other parameters")
    ax[i].plot(fit.alpha_n, fit.diff_vs_alpha0, "r*", ms=12, label=f"fitted $\\alpha_N$ = {fit.alpha_n:.2g}")
    ax[i].axhline(0, color="0.6", lw=0.8); ax[i].set_xscale("log")
    ax[i].set_xticks([0.03, 0.1, 0.3, 1, 3, 10, 30]); ax[i].set_xticklabels(["0", "0.1", "0.3", "1", "3", "10", "30"])
    ax[i].set_xlabel(r"$\alpha_N$"); ax[i].set_ylabel("held-out loss − loss at $\\alpha_N$=0"); ax[i].set_title(m, fontsize=9); ax[i].legend(fontsize=8)
ax[1].set_yscale("symlog", linthresh=20)
fig.tight_layout(); fig.savefig(out / "alpha_profile.png", dpi=130); print("wrote", out)
