#!/usr/bin/env python3
"""Re-score saved birth-fan fits with neuron agents at fixed exclusion radii (no refitting).

For each fit folder and each setting (``none`` = progenitor-only model, else ``--neurons`` with
exclusion radius sigma in µm) this computes the held-out loss of ``fit_birth_fan_adr.py``
(``HELDOUT_BLOCKS`` seed blocks x ``--n-rep`` replicates, current default loss) and, pooled over
those blocks, birth diagnostics: histogram half-deviances, the regen front term, the homeostasis
rim bin (births per animal at r/R >= RIM_RR), the spread (sd of homeostasis birth r/R), the regen
fan speed v_birth,r, births per animal and the simulated neuron counts.

Usage: python3 neuron_rescore.py <fit_dir>... --sigma none 0 15 35   (or fit = the fit's own sigma)
Output: outputs/birth_fan_adr/neuron_rescore/neuron_rescore.csv (appends/overwrites rows by fit, sigma)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import fit_birth_fan_adr as F

OUT_DIR = Path("outputs/birth_fan_adr/neuron_rescore")
HELDOUT_BLOCKS = 8
RIM_RR = 0.93


def score(p, tgt, *, n_rep: int, dt: float, pre_image_h: float) -> dict:
    losses, parts, sims = [], [], []
    for b in range(HELDOUT_BLOCKS):
        sim = F.summarize_sim(
            p, tgt, seed=F.HELDOUT_SEED + 7_919_311 * b, dt=dt, curvature=True, n_rep=n_rep,
            pre_image_h=pre_image_h,
        )
        part = F.loss_from_summary(sim, tgt)
        loss = part["loss"] + (0.5 if p.c1 < 1.05 * p.c else 0.0)  # as heldout_losses
        losses.append(loss)
        parts.append(part)
        sims.append(sim)
    reps = float(sum(s.n_rep for s in sims))
    r_h = np.concatenate([s.r_h for s in sims])
    out = {
        "heldout": float(np.mean(losses)),
        "heldout_se": float(np.std(losses, ddof=1) / np.sqrt(len(losses))),
        "hist_h": float(np.mean([q["nll_h"] for q in parts])),
        "hist_r": float(np.mean([q["nll_r"] for q in parts])),
        "front_r": float(np.mean([q["front_r"] for q in parts])),
        # per-animal values: each replicate simulates one animal
        "rim_bin": float(np.sum(r_h >= RIM_RR) / reps),
        "spread_h": float(np.std(r_h, ddof=1)),
        "mean_h": float(np.mean(r_h)),
        "v_r": float(np.mean([s.v_r for s in sims])),
        "births_h": float(sum(s.n_h for s in sims) / reps),
        "births_r": float(sum(s.n_r for s in sims) / reps),
    }
    if sims[0].neurons:
        for k in sims[0].neurons:
            out[k] = float(np.mean([s.neurons[k] for s in sims]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("fit_dirs", nargs="+", type=Path)
    ap.add_argument("--sigma", nargs="+", default=["none", "0", "15", "35"])
    ap.add_argument("--n-rep", type=int, default=32)
    ap.add_argument("--dt", type=float, default=0.08)
    args = ap.parse_args()

    tgt = F.load_targets(("homeostasis1", "homeostasis2"), ("regen1", "regen2"))
    spec = F.load_neuron_spec()
    rows = []
    data = {
        "fit": "data", "sigma": "", "rim_bin": float(np.sum(tgt.r_h >= RIM_RR) / len(tgt.frames_h)),
        "spread_h": float(np.std(tgt.r_h, ddof=1)), "mean_h": float(np.mean(tgt.r_h)), "v_r": tgt.v_r,
        "births_h": tgt.n_h, "births_r": tgt.n_r, "n_target": spec.n_target,
    }
    rows.append(data)
    print("data:", data, flush=True)
    for d in args.fit_dirs:
        row0 = pd.read_csv(d / "fit_best_params.csv").iloc[0]
        p = F.params_from_csv(d / "fit_best_params.csv", tgt.R_um, tgt.r_mouth_um)
        p.R_disk, p.r_mouth = tgt.R_um, tgt.r_mouth_um
        pre = float(row0.get("pre_image_h", F.DEFAULT_PRE_IMAGE_H))
        for sig in args.sigma:
            F.NEURON_SPEC = None if sig == "none" else spec
            # "fit": the fit's own sigma from its CSV
            p.sigma = 0.0 if sig == "none" else float(row0["sigma"]) if sig == "fit" else float(sig)
            res = score(p, tgt, n_rep=args.n_rep, dt=args.dt, pre_image_h=pre)
            res = {"fit": str(d), "sigma": sig, "burn_h": F.burn_hours(p), **res}
            rows.append(res)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "neuron_rescore.csv"
    new = pd.DataFrame(rows)
    if out.exists():
        old = pd.read_csv(out, dtype={"sigma": str})
        key = set(zip(new.fit.astype(str), new.sigma.astype(str)))
        old = old[[(f, s) not in key for f, s in zip(old.fit.astype(str), old.sigma.fillna("").astype(str))]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(out, index=False)
    print("Wrote", out)


if __name__ == "__main__":
    main()
