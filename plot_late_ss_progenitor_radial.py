#!/usr/bin/env python3
"""Late-SS mean progenitor radial density from a saved birth-fan fit."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from birth_fan_adr_particle_sim import Params, simulate_adr, y_inner_cap
from fit_birth_fan_adr import BURN_H, params_from_csv
from real_data_birth_front_plots import (
    finalize_birth_plot_figure,
    style_birth_plot_axes,
    style_birth_plot_legend,
)

FIT_CSV = Path("outputs/birth_fan_adr/fit/pooled_curv_delayk_mouth/fit_best_params.csv")


def late_ss_window(p: Params, span_h: float) -> tuple[float, float]:
    a0 = float(getattr(p, "a0", 0.0) or 0.0)
    burn = BURN_H
    if a0 > 0.5:
        burn = float(min(max(BURN_H, a0 + 3.0 / max(float(p.k), 0.005)), 250.0))
    return burn, burn + float(span_h)


def mean_late_u(
    p: Params,
    *,
    t_lo: float,
    t_hi: float,
    dt: float,
    seed: int,
    n_rep: int,
    n_snap: int,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Rd = float(p.R_disk)
    y_cap, _ = y_inner_cap(Rd, p.r_mouth)
    y_max = 0.999 * y_cap
    snap = np.linspace(t_lo, t_hi, n_snap)
    acc = []

    def source(_t: float) -> float:
        return p.S0

    for rep in range(n_rep):
        rng = np.random.default_rng(int(seed) + 10007 * rep)
        _, y_cent, H = simulate_adr(
            p,
            0.0,
            t_hi,
            dt,
            rng,
            source,
            snap,
            y_max=y_max,
            n_bins=n_bins,
            traj_birth_after=t_hi + 1.0,
            curvature=True,
            R_disk=Rd,
        )
        acc.append(H)
    H_all = np.concatenate(acc, axis=0)
    return y_cent, np.mean(H_all, axis=0), np.std(H_all, axis=0, ddof=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-csv", type=Path, default=FIT_CSV)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dt", type=float, default=0.08)
    ap.add_argument("--n-rep", type=int, default=2)
    ap.add_argument("--n-snap", type=int, default=31)
    ap.add_argument("--n-bins", type=int, default=80)
    args = ap.parse_args()

    row = pd.read_csv(args.fit_csv).iloc[0]
    p = params_from_csv(args.fit_csv, float(row["R_disk"]), float(row.get("r_mouth", 220.0)))
    if "a0" in row.index and pd.notna(row["a0"]):
        p.a0 = float(row["a0"])
    span_h = float(row["span_h"]) if "span_h" in row.index else 101.34
    t_lo, t_hi = late_ss_window(p, span_h)

    y_cent, u_mean, u_std = mean_late_u(
        p,
        t_lo=t_lo,
        t_hi=t_hi,
        dt=args.dt,
        seed=args.seed,
        n_rep=args.n_rep,
        n_snap=args.n_snap,
        n_bins=args.n_bins,
    )
    r = p.R_disk - y_cent
    dy = float(y_cent[1] - y_cent[0]) if y_cent.size > 1 else 1.0
    n_alive = float(np.sum(u_mean) * dy)
    r_bar = float(np.sum(u_mean * r) * dy / max(n_alive, 1e-12))

    out_dir = args.fit_csv.parent
    csv_path = out_dir / "homeostasis_late_progenitor_radial.csv"
    pdf_path = out_dir / "homeostasis_late_progenitor_radial.pdf"
    pd.DataFrame(
        {
            "r_um": r,
            "y_um": y_cent,
            "r_over_R": r / p.R_disk,
            "u_mean": u_mean,
            "u_std": u_std,
        }
    ).sort_values("r_um").to_csv(csv_path, index=False)

    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    order = np.argsort(r)
    ax.fill_between(
        r[order],
        np.maximum(u_mean[order] - u_std[order], 0.0),
        u_mean[order] + u_std[order],
        color="0.75",
        lw=0,
        label="snapshot SD",
    )
    ax.plot(r[order], u_mean[order], color="k", lw=2.2, label="late-SS mean")
    ax.axvline(p.r_mouth, color="C3", ls="--", lw=1.4, label=rf"$r_{{\rm mouth}}={p.r_mouth:.0f}$ µm")
    ax.axvline(p.R_disk, color="0.4", ls=":", lw=1.2, label=rf"$R={p.R_disk:.0f}$ µm")
    ax.set_xlim(0.0, p.R_disk * 1.02)
    ax.set_ylim(0.0, None)
    ax.set_xlabel(r"radius $r$ (µm)")
    ax.set_ylabel(r"progenitor density $u(r)$ (cells/µm)")
    ax.set_title(
        rf"Homeostasis late-SS $\langle u(r)\rangle$, $t\in[{t_lo:.0f},\,{t_hi:.0f}]$ h"
        rf"  ($\bar N={n_alive:.0f}$, $\langle r\rangle={r_bar:.0f}$ µm)"
    )
    style_birth_plot_legend(ax, loc="upper left")
    style_birth_plot_axes(ax)
    finalize_birth_plot_figure(fig)
    fig.savefig(pdf_path, dpi=160)
    plt.close(fig)
    print(f"window [{t_lo:.2f}, {t_hi:.2f}] h  N={n_alive:.1f}  <r>={r_bar:.1f} µm")
    print(f"wrote {pdf_path}")
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
