"""Held-out loss of existing 1D fits re-scored with the 1D sim and with the 2D agent twin (--sim2d).

Same parameters, same loss (fit_birth_fan_adr defaults: full NLL + front term), 8 blocks x 32
replicates of held-out seeds. Shows whether the 2D model (12 rim bulbs, x-y motion, post-ablation
gap wipe) changes the score at fixed parameters before any 2D refit.

  python3 agent2d_rescore.py --out outputs/agent2d/rescore_1d_fits.csv
  python3 agent2d_rescore.py --grid   # 2D grid fits vs 1D counterparts, 24 held-out blocks
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("MPLCONFIGDIR", ".mplconfig")

import numpy as np
import pandas as pd

import fit_birth_fan_adr as F

V2 = "outputs/birth_fan_adr/fit_v2_full"
FITS = {  # 2D grid cell -> 1D counterpart (fit_v2_full, f_surv = 1, n_st = 1)
    "immediate": f"{V2}/pooled_curv_immediate_from_v2",
    "immediate, c_diff,1 free": f"{V2}/pooled_curv_immediate_k1",
    "immediate, S1=S0": f"{V2}/pooled_curv_immediate_ties",
    "immediate, S1=S0, c_diff,1 free": f"{V2}/pooled_curv_immediate_ties_k1",
    "delayed": f"{V2}/pooled_curv_delayk_mi",
    "delayed, c_diff,1 free": f"{V2}/pooled_curv_delayk_k1",
    "delayed, S1=S0": f"{V2}/pooled_curv_delayk_ties",
}
F2D = "outputs/birth_fan_adr/fit_2d"
GRID = {  # 2D grid cell -> (1D counterpart, 2D fit folder)
    "immediate": (FITS["immediate"], f"{F2D}/pooled_curv_immediate_2d"),
    "immediate, c_diff,1 free": (FITS["immediate, c_diff,1 free"], f"{F2D}/pooled_curv_immediate_k1_2d"),
    "immediate, S1=S0": (FITS["immediate, S1=S0"], f"{F2D}/pooled_curv_immediate_ties_2d"),
    "immediate, S1=S0, c_diff,1 free": (FITS["immediate, S1=S0, c_diff,1 free"], f"{F2D}/pooled_curv_immediate_ties_k1_2d"),
    "delayed": (FITS["delayed"], f"{F2D}/pooled_curv_delayk_2d"),
    "delayed, c_diff,1 free": (FITS["delayed, c_diff,1 free"], f"{F2D}/pooled_curv_delayk_k1_2d"),
    "delayed, S1=S0": (FITS["delayed, S1=S0"], f"{F2D}/pooled_curv_delayk_ties_2d"),
    "delayed, S1=S0, c_diff,1 free": (None, f"{F2D}/pooled_curv_delayk_ties_k1_2d"),
}


def _params(d, tgt):
    p = F.params_from_csv(f"{d}/fit_best_params.csv", tgt.R_um, tgt.r_mouth_um)
    p.R_disk, p.r_mouth = tgt.R_um, tgt.r_mouth_um
    return p


def _score(p, tgt, sim2d, dt, n_blocks):
    F.SIM2D = sim2d
    h = F.heldout_losses(p, tgt, dt=dt, curvature=True, n_rep=32, pre_image_h=F.DEFAULT_PRE_IMAGE_H, n_blocks=n_blocks)
    return h.mean(), h.std(ddof=1) / np.sqrt(len(h))


def compare_grid(tgt, dt, n_blocks, out):
    """1D fit under the 1D sim vs 2D fit under the 2D sim (and the 2D fit under the 1D sim), same seed blocks."""
    rows = []
    for name, (d1, d2) in GRID.items():
        row = {"model": name, "fit_1d": d1, "fit_2d": d2}
        if d1 is not None:
            row["1D fit, 1D sim"], row["se_a"] = _score(_params(d1, tgt), tgt, False, dt, n_blocks)
        p2 = _params(d2, tgt)
        row["2D fit, 2D sim"], row["se_b"] = _score(p2, tgt, True, dt, n_blocks)
        row["2D fit, 1D sim"], row["se_c"] = _score(p2, tgt, False, dt, n_blocks)
        rows.append(row)
        print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items() if not k.startswith("fit_")}, flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dt", type=float, default=0.08)
    ap.add_argument("--out", default="outputs/agent2d/rescore_1d_fits.csv")
    ap.add_argument("--grid", action="store_true", help="compare the 2D grid fits with their 1D counterparts")
    ap.add_argument("--n-blocks", type=int, default=24, help="held-out blocks for --grid")
    a = ap.parse_args()
    tgt = F.load_targets(("homeostasis1", "homeostasis2"), ("regen1", "regen2"))
    if a.grid:
        compare_grid(tgt, a.dt, a.n_blocks, "outputs/agent2d/grid_vs_1d.csv")
        return
    rows = []
    for name, d in FITS.items():
        p = F.params_from_csv(f"{d}/fit_best_params.csv", tgt.R_um, tgt.r_mouth_um)
        p.R_disk, p.r_mouth = tgt.R_um, tgt.r_mouth_um
        row = {"model": name, "folder": d}
        for sim2d in (False, True):
            F.SIM2D = sim2d
            h = F.heldout_losses(p, tgt, dt=a.dt, curvature=True, n_rep=32, pre_image_h=F.DEFAULT_PRE_IMAGE_H)
            tag = "2D" if sim2d else "1D"
            row[f"heldout_{tag}"] = h.mean()
            row[f"se_{tag}"] = h.std(ddof=1) / np.sqrt(len(h))
        row["2D - 1D"] = row["heldout_2D"] - row["heldout_1D"]
        rows.append(row)
        print(f"{name:34s} 1D {row['heldout_1D']:7.1f} ± {row['se_1D']:.1f}   2D {row['heldout_2D']:7.1f} ± {row['se_2D']:.1f}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
