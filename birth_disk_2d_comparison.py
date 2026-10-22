#!/usr/bin/env python3
"""
2×2 disk scatter (4 panels): real data (row 0) vs particle simulation (row 1);
late homeostasis / SS (col 0) vs regeneration (col 1).

Each panel plots birth position on the unit disk ($r/R_{\rm disk}$ from center to rim).
Color = maturation / birth time within the panel (continuous colormap).

Simulation is axisymmetric in radius; azimuth $\theta$ is drawn uniformly at injection
(see ``birth_fan_adr_particle_sim.TrackedParticle.theta``).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from birth_fan_adr_particle_sim import (
    T_HOMEOSTASIS_END,
    T_REGEN_POST_SS,
    T_SS_LATE_START,
    FlatSsRegenSim,
    Params,
    maturation_events_disk,
    run_ss_regen_sim,
)
from real_data_birth_front_plots import (
    ANIMAL_CONFIG,
    finalize_birth_plot_figure,
    infer_disk_radius_px_from_bulbs,
    load_birth_events_disk,
    SCATTER_SIZE_DISK,
    style_birth_plot_axes,
)

DEFAULT_HOMEOSTASIS = "homeostasis1"
DEFAULT_REGEN = "regen1"
BIRTH_DISK_2D_OUT_DIR = Path("outputs/birth")


def birth_disk_2d_out_path(*, curvature: bool = False) -> Path:
    """Default PDF path for 2×2 unit-disk birth scatters (flat vs curvature simulation)."""
    tag = "curv" if curvature else "flat"
    return BIRTH_DISK_2D_OUT_DIR / f"birth_disk_2d_real_vs_sim_{tag}.pdf"


def late_ss_t_min(t: np.ndarray, *, t_homeo_end: float, t_ss_late_start: float) -> float:
    """Match particle sim late-SS window: absolute cutoff mapped to data time axis (hours)."""
    t = np.asarray(t, dtype=float)
    if t.size == 0:
        return float("nan")
    t0, t1 = float(np.min(t)), float(np.max(t))
    span = max(t1 - t0, 1e-9)
    frac = float(np.clip(t_ss_late_start / t_homeo_end, 0.0, 1.0))
    return t0 + frac * span


def filter_time_window(
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    t_lo: float,
    t_hi: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = np.isfinite(t) & (t > t_lo) & (t <= t_hi)
    return t[m], x[m], y[m]


def _draw_disk_outline(ax: Axes) -> None:
    th = np.linspace(0.0, 2.0 * np.pi, 256)
    ax.plot(np.cos(th), np.sin(th), color="0.35", lw=0.8, zorder=0)
    ax.plot(0.0, 0.0, "+", color="0.25", ms=8, mew=1.0, zorder=1)


def plot_birth_disk_panel(
    ax: Axes,
    x_disk: np.ndarray,
    y_disk: np.ndarray,
    t_color: np.ndarray,
    *,
    title: str,
    cbar_label: str = "time",
) -> None:
    x_disk = np.asarray(x_disk, dtype=float)
    y_disk = np.asarray(y_disk, dtype=float)
    t_color = np.asarray(t_color, dtype=float)
    if x_disk.size == 0:
        ax.text(0.5, 0.5, "no events", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-1.05, 1.05)
        ax.set_aspect("equal", adjustable="box")
        _draw_disk_outline(ax)
        style_birth_plot_axes(ax)
        return

    t0, t1 = float(np.min(t_color)), float(np.max(t_color))
    if t1 <= t0:
        t1 = t0 + 1.0
    sc = ax.scatter(
        x_disk,
        y_disk,
        c=t_color,
        s=SCATTER_SIZE_DISK,
        alpha=0.75,
        cmap="viridis",
        vmin=t0,
        vmax=t1,
        edgecolors="none",
    )
    _draw_disk_outline(ax)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$x/R_{\rm disk}$")
    ax.set_ylabel(r"$y/R_{\rm disk}$")
    ax.set_title(f"{title} (n={x_disk.size})")
    cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(cbar_label)
    style_birth_plot_axes(ax, colorbar=cb)


def plot_birth_disk_2x2_real_vs_sim(
    *,
    homeo_key: str,
    reg_key: str,
    sim: FlatSsRegenSim,
    p: Params,
    out_path: Path,
    disk_radius_px: Optional[float] = None,
    curvature: bool = False,
) -> None:
    r_disk_h = (
        float(disk_radius_px)
        if disk_radius_px is not None
        else infer_disk_radius_px_from_bulbs(homeo_key)
    )
    r_disk_r = (
        float(disk_radius_px)
        if disk_radius_px is not None
        else infer_disk_radius_px_from_bulbs(reg_key)
    )

    t_h, x_h, y_h, _ = load_birth_events_disk(homeo_key, r_disk_h)
    t_r, x_r, y_r, _ = load_birth_events_disk(reg_key, r_disk_r)

    t_ss_lo_data = late_ss_t_min(t_h, t_homeo_end=T_HOMEOSTASIS_END, t_ss_late_start=T_SS_LATE_START)
    t_h_late, x_h_late, y_h_late = filter_time_window(
        t_h, x_h, y_h, t_lo=t_ss_lo_data, t_hi=float(np.max(t_h))
    )
    t_r_all, x_r_all, y_r_all = filter_time_window(
        t_r, x_r, y_r, t_lo=float(np.min(t_r)) - 1e-6, t_hi=float(np.max(t_r))
    )

    R_disk = float(p.R_disk)
    t_sh, x_sh, y_sh, _ = maturation_events_disk(
        sim.mat_ss, R_disk, t_start=T_SS_LATE_START, t_end=T_HOMEOSTASIS_END
    )
    t_sr, x_sr, y_sr, _ = maturation_events_disk(
        sim.mat_reg, R_disk, t_start=0.0, t_end=T_REGEN_POST_SS
    )

    mode = "curv" if curvature else "flat"
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 12.5))
    row_labels = ("data", "simulation")
    col_labels = ("homeostasis", "regeneration")

    panels = (
        (t_h_late, x_h_late, y_h_late, f"{homeo_key}"),
        (t_r_all, x_r_all, y_r_all, f"{reg_key}"),
        (t_sh, x_sh, y_sh, f"simulation ({mode})\nSS"),
        (t_sr, x_sr, y_sr, f"simulation ({mode})\nregen"),
    )
    unit_labels = ("h", "h", "h", "h")

    for ax, (tt, xx, yy, title), ylab in zip(axes.ravel(), panels, unit_labels):
        plot_birth_disk_panel(ax, xx, yy, tt, title=title, cbar_label=f"time ({ylab})")

    for i, row in enumerate(row_labels):
        axes[i, 0].text(
            -0.28,
            0.5,
            row,
            transform=axes[i, 0].transAxes,
            ha="center",
            va="center",
            rotation=90,
            fontsize=11,
            fontweight="bold",
        )

    finalize_birth_plot_figure(fig, rect=(0.10, 0.03, 0.98, 0.76), h_pad=5.0, w_pad=5.0)
    col_title_y = max(axes[0, j].get_position().y1 for j in range(2)) + 0.06
    for j, col in enumerate(col_labels):
        pos = axes[0, j].get_position()
        fig.text(
            0.5 * (pos.x0 + pos.x1),
            col_title_y,
            col,
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    fig.suptitle(
        rf"Birth positions on unit disk ($r/R_{{\rm disk}}$); "
        rf"simulation: {mode}; color = time within panel",
        y=col_title_y + 0.055,
        fontsize=12,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="2×2 birth disk: real data vs particle sim.")
    ap.add_argument("--homeo", type=str, default=DEFAULT_HOMEOSTASIS, choices=sorted(ANIMAL_CONFIG))
    ap.add_argument("--regen", type=str, default=DEFAULT_REGEN, choices=sorted(ANIMAL_CONFIG))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--curvature", action="store_true")
    ap.add_argument("--disk-radius-px", type=float, default=None)
    ap.add_argument("--k", type=float, default=None)
    ap.add_argument("--S1", type=float, default=None)
    ap.add_argument("--c", type=float, default=None)
    ap.add_argument("--c1", type=float, default=None)
    args = ap.parse_args()

    p0 = Params()
    p = Params(
        k=float(args.k) if args.k is not None else p0.k,
        S1=float(args.S1) if args.S1 is not None else p0.S1,
        c=float(args.c) if args.c is not None else p0.c,
        c1=float(args.c1) if args.c1 is not None else p0.c1,
        D=p0.D,
        R_disk=p0.R_disk,
    )
    sim = run_ss_regen_sim(p, seed=int(args.seed), curvature=bool(args.curvature))
    curv = bool(args.curvature)
    out = birth_disk_2d_out_path(curvature=curv)
    plot_birth_disk_2x2_real_vs_sim(
        homeo_key=str(args.homeo),
        reg_key=str(args.regen),
        sim=sim,
        p=p,
        out_path=out,
        disk_radius_px=args.disk_radius_px,
        curvature=curv,
    )
    print(f"Wrote: {out}")


if __name__ == "__main__":
    main()
