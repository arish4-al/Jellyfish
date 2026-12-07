#!/usr/bin/env python3
"""
Birth r/R at the end of homeostasis vs the beginning of regeneration, data vs a fitted model.

For each window W (h): homeostasis births in the last W h before each animal's last birth, and
regeneration births in the first W h of imaging. The model is simulated pooled (replicate
``rep`` on animal ``rep % 2``) and observed on the animals' frames, as in
``fit_birth_fan_adr.summarize_sim``. Neurons present at the first regen frame (matured in the
unobserved post-ablation gap) are not births and are not included.

Inner births (r/R < ``--inner``) are also counted per animal, with the homeostasis rate over the whole
window as a baseline (the end windows are short and swing with the overnight gaps), and, for the
model, the share of regen inner births that come from progenitors alive at ablation (legacy).

Usage: python3 regen_start_vs_homeo_end.py <fit_dir> [--windows 25] [--n-rep 64] [--counts] [--inner 0.8]
Outputs (outputs/birth_fan_adr/regen_start_vs_homeo_end/<fit>/): r_dist_<W>h.{pdf,png} (density) or
r_counts_<W>h.{pdf,png} (births per animal per bin, ``--counts``), stats.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import fit_birth_fan_adr as F
from birth_fan_adr_particle_sim import simulate_births_fast
from real_data_birth_front_plots import finalize_birth_plot_figure, style_birth_plot_axes

HOMEO = ["homeostasis1", "homeostasis2"]
REGEN = ["regen1", "regen2"]
R_EDGES = np.linspace(0.0, 1.0, 21)


def model_births(p, tgt, n_rep: int, seed: int, dt: float, pre: float):
    """Observed (t, r/R) births per replicate, tagged with the animal index; regen also flags legacy cells."""
    burn = F.burn_hours(p)
    out = []
    for rep in range(n_rep):
        a = rep % 2
        ss, reg = simulate_births_fast(
            p, seed + 10007 * rep, T1=burn + tgt.end_h[a], T_regen=pre + tgt.end_r[a], dt=dt, curvature=True
        )
        th, kh = F.observe_on_frames(ss[0] - burn, tgt.frames_h[a], tgt.end_h[a])
        tr, kr = F.observe_on_frames(reg[0] - pre, tgt.frames_r[a], tgt.end_r[a])
        out.append((
            a, th[kh], np.clip(ss[1][kh] / p.R_disk, 0, 1),
            tr[kr], np.clip(reg[1][kr] / p.R_disk, 0, 1), reg[2][kr] < 0.0,
        ))
    return out


def windows(h_list, r_list, end_h, W):
    """Pooled r/R of homeostasis-end and regen-start births (plus regen legacy flags), and the unit count."""
    h = [r[t > end_h[a] - W] for a, t, r in h_list]
    g = [r[t <= W] for t, r, *_ in r_list]
    leg = [x[2][x[0] <= W] for x in r_list if len(x) > 2]
    return np.concatenate(h), np.concatenate(g), (np.concatenate(leg) if leg else None), len(h)


def homeo_inner_rate(h_list, end_h, inner, W):
    """Homeostasis inner births per animal per W h, over each animal's whole scored window."""
    return float(np.mean([np.sum(r < inner) / end_h[a] * W for a, t, r in h_list]))


def panel(ax, h, g, n_units, title, counts):
    w = (lambda x: np.full(x.size, 1.0 / n_units)) if counts else (lambda x: None)
    for x, lab, col in ((h, "homeostasis end", "C0"), (g, "regen beginning", "C1")):
        ax.hist(x, bins=R_EDGES, weights=w(x), density=not counts, histtype="stepfilled", alpha=0.25, color=col)
        ax.hist(
            x, bins=R_EDGES, weights=w(x), density=not counts, histtype="step", lw=2, color=col,
            label=f"{lab}: n={x.size / n_units:.1f}/animal, mean={x.mean():.3f}, var={x.var():.4f}",
        )
        ax.axvline(x.mean(), color=col, lw=1.5, ls="--")
    ax.set_title(title)
    ax.set_xlabel(r"$r/R$")
    ax.set_ylabel(f"births / animal / {R_EDGES[1]:.2f} $r/R$" if counts else "density")
    ax.set_xlim(0.2, 1.0)
    style_birth_plot_axes(ax)
    leg = ax.legend(loc="upper left", fontsize=12, frameon=False)
    for text, col in zip(leg.get_texts(), ("C0", "C1")):
        text.set_color(col)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fit_dir", type=Path)
    ap.add_argument("--windows", type=float, nargs="+", default=[25.0])
    ap.add_argument("--n-rep", type=int, default=64)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--dt", type=float, default=0.08)
    ap.add_argument("--counts", action="store_true", help="Plot births per animal per bin instead of densities.")
    ap.add_argument("--inner", type=float, default=0.8, help="Inner births are r/R below this.")
    args = ap.parse_args()

    tgt = F.load_targets(HOMEO, REGEN)
    p = F.params_from_csv(args.fit_dir / "fit_best_params.csv", tgt.R_um, tgt.r_mouth_um)
    pre = float(pd.read_csv(args.fit_dir / "fit_best_params.csv").get("pre_image_h", [F.DEFAULT_PRE_IMAGE_H])[0])
    sims = model_births(p, tgt, args.n_rep, args.seed, args.dt, pre)
    data_h = [(i, *F._animal_births(k)[:2]) for i, k in enumerate(HOMEO)]
    data_r = [F._animal_births(k)[:2] for k in REGEN]

    out = Path("outputs/birth_fan_adr/regen_start_vs_homeo_end") / args.fit_dir.name
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    stem = "r_counts" if args.counts else "r_dist"
    m_h = [s[:3] for s in sims]
    for W in args.windows:
        dh, dg, _, nd = windows(data_h, data_r, tgt.end_h, W)
        mh, mg, leg, nm = windows(m_h, [s[3:] for s in sims], tgt.end_h, W)
        fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), sharey=True)
        panel(axes[0], dh, dg, nd, f"data, {W:g} h windows", args.counts)
        panel(axes[1], mh, mg, nm, rf"model ($n_{{\rm st}}={p.n_stages}$, "
              rf"$f_{{\rm surv}}={p.f_surv:.2f}$), {W:g} h windows", args.counts)
        finalize_birth_plot_figure(fig)
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{stem}_{W:g}h.{ext}", dpi=150)
        plt.close(fig)
        for src, h, g, lg, n, hl in (("data", dh, dg, None, nd, data_h), ("model", mh, mg, leg, nm, m_h)):
            base = homeo_inner_rate(hl, tgt.end_h, args.inner, W)
            for lab, x in (("homeostasis_end", h), ("regen_beginning", g)):
                inner = x < args.inner
                rows.append(dict(
                    window_h=W, source=src, window=lab, n_per_animal=x.size / n, mean=x.mean(), var=x.var(),
                    n_inner_per_animal=inner.sum() / n, homeo_inner_whole_window_per_animal=base,
                    legacy_share_inner=float(lg[inner].mean()) if (lg is not None and lab == "regen_beginning" and inner.any()) else np.nan,
                ))
    pd.DataFrame(rows).to_csv(out / "stats.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
