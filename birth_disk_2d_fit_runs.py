#!/usr/bin/env python3
"""
2×2 unit-disk birth scatter for saved fits: data (row 0) vs fitted simulation (row 1),
homeostasis (col 0) vs regeneration (col 1). Same layout as ``birth_disk_2d_comparison.py``
(which uses default ``Params`` and the old SS/regen timeline), but here the simulation is the
fitter's own: ``summarize_sim`` with the run's ``fit_best_params.csv``, one replicate per
animal, observed on that animal's imaging frames (overnight and post-ablation gaps included).

Time is on the imaging clock (h after each animal's first frame); the color range is shared
within each column so data and simulation are directly comparable. Simulated azimuth is
uniform, as in the particle model. Writes ``<run_dir>/birth_disk_2d_data_vs_sim.pdf``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fit_birth_fan_adr import (
    DEFAULT_PRE_IMAGE_H,
    load_targets,
    params_from_csv,
    summarize_sim,
)
from real_data_birth_front_plots import (
    SCATTER_SIZE_DISK,
    infer_disk_radius_px_from_bulbs,
    load_birth_events_disk,
    load_processed_tracks,
)

CMAP = "plasma"
OUT_NAME = "birth_disk_2d_data_vs_sim.pdf"


def fit_label(run_dir: Path) -> str:
    """Run folder relative to ``outputs/birth_fan_adr`` (e.g. ``fit_v2_fsurv_s1/w1/<model>``)."""
    parts = Path(run_dir).resolve().parts
    if "birth_fan_adr" in parts:
        return "/".join(parts[len(parts) - parts[::-1].index("birth_fan_adr"):])
    return f"{Path(run_dir).parent.name}/{Path(run_dir).name}"


def data_births_disk(animals: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Births on the imaging clock with unit-disk (x, y); same filter as ``_animal_births``."""
    ts, xs, ys = [], [], []
    for a in animals:
        t, x, y, _ = load_birth_events_disk(a, infer_disk_radius_px_from_bulbs(a))
        frame0 = float(np.min(load_processed_tracks(a)["real_time"].to_numpy(float)))
        t = t - frame0
        keep = t > 1e-9
        ts.append(t[keep]); xs.append(x[keep]); ys.append(y[keep])
    return np.concatenate(ts), np.concatenate(xs), np.concatenate(ys)


def _draw_disk_outline(ax) -> None:
    th = np.linspace(0.0, 2.0 * np.pi, 256)
    ax.plot(np.cos(th), np.sin(th), color="0.35", lw=0.8, zorder=0)
    ax.plot(0.0, 0.0, "+", color="0.25", ms=8, mew=1.0, zorder=1)


def plot_panel(ax, x, y, t, *, title: str, vmin: float, vmax: float) -> None:
    sc = ax.scatter(
        x, y, c=t, s=SCATTER_SIZE_DISK, alpha=0.75, cmap=CMAP, vmin=vmin, vmax=vmax,
        edgecolors="none",
    )
    _draw_disk_outline(ax)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$x/R_{\rm disk}$")
    ax.set_ylabel(r"$y/R_{\rm disk}$")
    ax.set_title(f"{title} (n={x.size})", fontsize=10)
    cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("time since first frame (h)", fontsize=8)


def plot_run(run_dir: Path, *, seed: int, dt: float, n_rep: int | None) -> Path:
    csv = run_dir / "fit_best_params.csv"
    row = pd.read_csv(csv).iloc[0]
    homeo = tuple(f"homeostasis{h}" for h in str(row["homeo"]).replace("homeostasis", "").split("+"))
    regen = tuple(f"regen{r}" for r in str(row["regen"]).replace("regen", "").split("+"))
    tgt = load_targets(homeo, regen)
    R_um = float(row["R_disk"]) if "R_disk" in row.index else tgt.R_um
    p = params_from_csv(csv, R_um, tgt.r_mouth_um)
    curvature = bool(row["curvature"]) if "curvature" in row.index else "curv" in run_dir.name
    pre = float(row["pre_image_h"]) if pd.notna(row.get("pre_image_h")) else DEFAULT_PRE_IMAGE_H
    sim = summarize_sim(
        p, tgt, seed=seed, dt=dt, curvature=curvature,
        n_rep=n_rep if n_rep is not None else tgt.n_rep, pre_image_h=pre,
    )
    return plot_birth_disk_from_sim(
        tgt, sim, run_dir / OUT_NAME, curvature=curvature,
        label=fit_label(run_dir), seed=seed,
    )


def plot_birth_disk_from_sim(tgt, sim, out: Path, *, curvature: bool, label: str, seed: int = 0) -> Path:
    """Draw the 2×2 disk from an existing ``SimSummary`` (the fitter calls this after each fit)."""
    rng = np.random.default_rng(seed)
    th_h = rng.uniform(0.0, 2.0 * np.pi, sim.r_h.size)
    th_r = rng.uniform(0.0, 2.0 * np.pi, sim.r_r.size)
    t_dh, x_dh, y_dh = data_births_disk(tgt.homeo_ids)
    t_dr, x_dr, y_dr = data_births_disk(tgt.regen_ids)

    rep_note = f"{sim.n_rep} rep" if sim.n_rep == 1 else f"{sim.n_rep} reps"
    panels = (
        (x_dh, y_dh, t_dh, tgt.homeo_key, 0),
        (x_dr, y_dr, t_dr, tgt.regen_key, 1),
        (sim.r_h * np.cos(th_h), sim.r_h * np.sin(th_h), sim.t_h, f"simulation, homeostasis\n({rep_note})", 0),
        (sim.r_r * np.cos(th_r), sim.r_r * np.sin(th_r), sim.t_r, f"simulation, regeneration\n({rep_note})", 1),
    )
    vmax = (max(tgt.span_h, 1.0), max(tgt.span_r, 1.0))

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 12.5))
    for ax, (xx, yy, tt, title, col) in zip(axes.ravel(), panels):
        plot_panel(ax, xx, yy, tt, title=title, vmin=0.0, vmax=vmax[col])
    for i, lab in enumerate(("data", "simulation")):
        axes[i, 0].text(
            -0.3, 0.5, lab, transform=axes[i, 0].transAxes, ha="center", va="center",
            rotation=90, fontsize=11, fontweight="bold",
        )
    fig.tight_layout(rect=(0.06, 0.03, 0.98, 0.86), h_pad=2.0, w_pad=3.0)
    col_title_y = max(axes[0, j].get_position().y1 for j in range(2)) + 0.06
    for j, lab in enumerate(("homeostasis", "regeneration")):
        pos = axes[0, j].get_position()
        fig.text(
            0.5 * (pos.x0 + pos.x1), col_title_y, lab, ha="center", va="bottom",
            fontsize=11, fontweight="bold",
        )
    fig.suptitle(
        rf"Birth positions on unit disk ($r/R_{{\rm disk}}$); fit {label}; "
        rf"{'curv' if curvature else 'flat'}; color = imaging time",
        y=col_title_y + 0.055,
        fontsize=12,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="2×2 birth disk: data vs fitted simulation, per fit run.")
    ap.add_argument("run_dirs", type=Path, nargs="+", help="fit folders containing fit_best_params.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dt", type=float, default=0.08)
    ap.add_argument("--n-rep", type=int, default=None, help="default: one replicate per animal")
    args = ap.parse_args()
    for d in args.run_dirs:
        if not (d / "fit_best_params.csv").exists():
            print(f"Skip {d}: no fit_best_params.csv")
            continue
        print(f"Wrote: {plot_run(d, seed=args.seed, dt=args.dt, n_rep=args.n_rep)}")


if __name__ == "__main__":
    main()
