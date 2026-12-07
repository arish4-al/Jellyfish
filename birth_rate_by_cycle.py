#!/usr/bin/env python3
"""
Birth rate over time in gap-aligned bins, homeostasis and regeneration overlaid, data vs a fitted model.

Bins are cut at the last frame before each overnight gap, so every bin holds one whole gap (whose
maturations appear at the first frame after it) plus the imaged stretch that follows, and no bin
starts or ends inside a gap. The first bin runs from the first frame to the first gap; the last ends
at the animal's last birth (late-birth censoring, as in the fitter). Rate = births / bin length (h),
so each bin counts exactly its own hours of maturations. Bins are per animal (each animal has its
own gap times); the model uses the frames of the animal each replicate is matched to.

Usage: python3 birth_rate_by_cycle.py <fit_dir> [--n-rep 64]
Outputs (outputs/birth_fan_adr/birth_rate_by_cycle/<fit>/): birth_rate_by_cycle.{pdf,png}, birth_rate_by_cycle.csv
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
from real_data_birth_front_plots import finalize_birth_plot_figure, style_birth_plot_axes
from regen_start_vs_homeo_end import HOMEO, REGEN, model_births

GAP_MIN_H = 2.0  # a frame spacing above this is an overnight gap


def cycle_edges(frames: np.ndarray, end: float) -> np.ndarray:
    """Bin edges: first frame, the last frame before each gap that starts before ``end``, then ``end``."""
    gap_start = frames[:-1][np.diff(frames) > GAP_MIN_H]
    return np.r_[frames[0], gap_start[gap_start < end], end]


def rates(t: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Births per hour in each (edge_i, edge_i+1] bin."""
    n, _ = np.histogram(t, bins=edges)
    return n / np.diff(edges)


def condition_table(t_list, frames, ends, source: str, cond: str) -> pd.DataFrame:
    """Per animal and cycle: bin edges, center and births/h. ``t_list[a]`` is a list of birth-time arrays
    (one per replicate) for animal ``a``; the rate is their mean."""
    rows = []
    for a, (ts, fr, end) in enumerate(zip(t_list, frames, ends)):
        e = cycle_edges(fr, end)
        r = np.mean([rates(t, e) for t in ts], axis=0)
        for i in range(e.size - 1):
            rows.append(dict(source=source, condition=cond, animal=a, cycle=i, t_lo=e[i], t_hi=e[i + 1],
                             t_mid=0.5 * (e[i] + e[i + 1]), births_per_h=r[i], n_rep=len(ts)))
    return pd.DataFrame(rows)


def panel(ax, df: pd.DataFrame, title: str) -> None:
    for cond, col, lab in (("homeostasis", "C0", "homeostasis"), ("regen", "C1", "regeneration")):
        d = df[df.condition == cond]
        for _, g in d.groupby("animal"):
            ax.plot(g.t_mid, g.births_per_h, "o", color=col, ms=5, alpha=0.35)
        m = d.groupby("cycle").agg(t_mid=("t_mid", "mean"), r=("births_per_h", "mean"))
        ax.plot(m.t_mid, m.r, "-o", color=col, lw=2, ms=8, label=f"{lab} (mean of 2 animals)")
    ax.set_title(title)
    ax.set_xlabel("time since first frame (h)")
    ax.set_ylabel("births / h / animal")
    ax.set_ylim(bottom=0)
    style_birth_plot_axes(ax)
    leg = ax.legend(loc="lower right", fontsize=12, frameon=False)
    for text, col in zip(leg.get_texts(), ("C0", "C1")):
        text.set_color(col)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fit_dir", type=Path)
    ap.add_argument("--n-rep", type=int, default=64)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--dt", type=float, default=0.08)
    args = ap.parse_args()

    tgt = F.load_targets(HOMEO, REGEN)
    p = F.params_from_csv(args.fit_dir / "fit_best_params.csv", tgt.R_um, tgt.r_mouth_um)
    pre = float(pd.read_csv(args.fit_dir / "fit_best_params.csv").get("pre_image_h", [F.DEFAULT_PRE_IMAGE_H])[0])
    sims = model_births(p, tgt, args.n_rep, args.seed, args.dt, pre)

    df = pd.concat([
        condition_table([[t] for t in tgt.t_h_parts], tgt.frames_h, tgt.end_h, "data", "homeostasis"),
        condition_table([[t] for t in tgt.t_r_parts], tgt.frames_r, tgt.end_r, "data", "regen"),
        condition_table([[s[1] for s in sims if s[0] == a] for a in range(2)], tgt.frames_h, tgt.end_h, "model", "homeostasis"),
        condition_table([[s[3] for s in sims if s[0] == a] for a in range(2)], tgt.frames_r, tgt.end_r, "model", "regen"),
    ], ignore_index=True)

    out = Path("outputs/birth_fan_adr/birth_rate_by_cycle") / args.fit_dir.name
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), sharey=True)
    panel(axes[0], df[df.source == "data"], "data")
    tag = rf"$n_{{\rm st}}={p.n_stages}$, $f_{{\rm surv}}={p.f_surv:.2f}$"
    if float(getattr(p, "alpha_n", 0.0) or 0.0) > 0.0:
        tag += rf", $\alpha_N={p.alpha_n:.2f}$"
    panel(axes[1], df[df.source == "model"], f"model ({tag})")
    finalize_birth_plot_figure(fig)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"birth_rate_by_cycle.{ext}", dpi=150)
    plt.close(fig)
    df.to_csv(out / "birth_rate_by_cycle.csv", index=False)
    print(df.pivot_table(index=["condition", "cycle"], columns="source", values="births_per_h").round(2).to_string())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
