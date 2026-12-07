#!/usr/bin/env python3
"""
Progenitor tracks of saved fits during the imaged windows: one simulated replicate per run,
on the homeostasis1 and regen1 imaging clocks (h after each animal's first frame).

The simulation is the readable reference pair (``simulate_adr`` then ``simulate_regen_from_ss``)
at the run's ``fit_best_params.csv``, with the fitter's burn and the 8 h unimaged gap after
ablation. Two figures per run:

- ``progenitor_tracks.png/.pdf``: r/R against time, tracks and maturations (births), with the
  overnight imaging gaps shaded.
- ``progenitor_tracks_disk.png/.pdf``: the same tracks and births in the unit disk, colored by
  time (plasma). The model is radial: r(t) is simulated and the angle is fixed at injection. The
  angle path is filled in with the angular part of the isotropic 2D process (``eq:ito-2d``),
  d(theta) = sqrt(2 D_P) / r dW, on a separate random stream, so r(t) and the births are unchanged.

Births are drawn at their true maturation times (the scoring would see one inside an imaging gap
at the next frame). Usage: ``python3 progenitor_tracks_fit_runs.py <run_dir>... [--seed N]``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import birth_fan_adr_particle_sim as P
from fit_birth_fan_adr import DEFAULT_PRE_IMAGE_H, burn_hours, load_targets, params_from_csv

DT = 0.08
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
CMAP = ListedColormap(plt.get_cmap("plasma")(np.linspace(0.0, 0.9, 256)))  # plasma without its palest yellow


def simulate(p: P.Params, tgt, seed: int):
    """One replicate: homeostasis burn + homeostasis1 window, ablation, unimaged gap + regen1 window."""
    R = float(p.R_disk)
    burn = burn_hours(p)
    T1 = burn + tgt.end_h[0]
    T_reg = DEFAULT_PRE_IMAGE_H + tgt.end_r[0]
    rng = np.random.default_rng(seed)
    ymax = P.hist_y_max(R, p.r_mouth)
    log_h, log_r = [], []
    tracked, _, _ = P.simulate_adr(
        p, 0.0, T1, DT, rng, lambda t: p.S0, np.array([T1]), y_max=ymax, n_bins=130,
        traj_birth_after=None, curvature=True, R_disk=R, maturation_log=log_h,
    )
    alive = [tr for tr in tracked if tr.alive]
    parts, _, _ = P.simulate_regen_from_ss(
        p, [tr.y for tr in alive], T_reg, DT, rng, np.array([0.0]), y_max=ymax, n_bins=130,
        curvature=True, R_disk=R, S1=p.S1, max_traj_particles=10**6, maturation_log=log_r,
        initial_births=[tr.birth - T1 for tr in alive], initial_stages=[tr.stage for tr in alive],
    )
    pre = DEFAULT_PRE_IMAGE_H
    return [
        dict(trs=tracked, log=log_h, shift=burn, lo=0.0, hi=tgt.end_h[0], frames=tgt.frames_h[0],
             title="Homeostasis (homeostasis1 imaging clock)"),
        dict(trs=parts, log=log_r, shift=pre, lo=-pre, hi=tgt.end_r[0], frames=tgt.frames_r[0],
             title="Regeneration (regen1 imaging clock; 0 = first frame)"),
    ]


def param_title(p: P.Params, label: str) -> str:
    txt = label + "\n" + rf"$v_P={p.c:.2f}$, $v_{{P,1}}={p.c1:.2f}$ µm/h, $c_{{\rm diff}}={p.k:.4f}$"
    k1 = float(getattr(p, "k1", 0.0) or 0.0)
    if k1 > 0.0 and abs(k1 / p.k - 1.0) > 1e-3:
        txt += rf", $c_{{{{\rm diff}},1}}={k1:.4f}$"
    txt += r" h$^{-1}$"
    if float(p.a0 or 0.0) > 0.0:
        txt += rf", $a_0={p.a0:.2f}$ h"
    txt += rf", $D_P={p.D:.0f}$ µm$^2$/h, $S_0={p.S0:.2f}$, $S_1={p.S1:.2f}$ h$^{{-1}}$"
    if float(p.f_surv) < 0.999:
        txt += rf", $f_{{\rm surv}}={p.f_surv:.2f}$"
    if int(p.n_stages) > 1:
        txt += rf", $n_{{\rm st}}={int(p.n_stages)}$"
    return txt + " — one replicate"


def imaging_gaps(frames: np.ndarray, lo: float, hi: float) -> list:
    f = np.asarray(frames)
    idx = np.where(np.diff(f) > 1.0)[0]
    return [(max(f[i], lo), min(f[i + 1], hi)) for i in idx if f[i + 1] > lo and f[i] < hi]


def plot_rt(panels, p: P.Params, title: str, out: Path) -> None:
    R = float(p.R_disk)
    fig, axes = plt.subplots(
        1, 2, figsize=(13, 5.2), sharey=True,
        gridspec_kw=dict(width_ratios=[pa["hi"] - pa["lo"] for pa in panels]),
    )
    for ax, pa in zip(axes, panels):
        lo, hi = pa["lo"], pa["hi"]
        n_tr = 0
        for tr in pa["trs"]:
            t = np.asarray(tr.traj_t) - pa["shift"]
            m = (t >= lo) & (t <= hi)
            if m.sum() < 2:
                continue
            n_tr += 1
            ax.plot(t[m], 1.0 - np.asarray(tr.traj_y)[m] / R, color=BLUE, lw=0.5, alpha=0.35, zorder=2)
        L = np.asarray(pa["log"])
        tb = L[:, 0] - pa["shift"]
        m = (tb >= lo) & (tb <= hi)
        ax.scatter(tb[m], L[m, 1] / R, s=10, color=ORANGE, edgecolor="white", linewidth=0.4, zorder=3)
        for a, b in imaging_gaps(pa["frames"], lo, hi):
            ax.axvspan(a, b, color="0.92", zorder=0, lw=0)
        if lo < 0:
            ax.axvspan(lo, 0, color="0.85", zorder=0, lw=0)
            ax.text(lo / 2, 0.24, "unimaged\nafter\nablation", ha="center", va="bottom", fontsize=7, color=MUTED)
        ax.axhline(p.r_mouth / R, color=MUTED, ls="--", lw=0.8)
        ax.set_xlim(lo, hi)
        n_b = int(np.sum(m & (tb > 0)))
        ax.set_title(f"{pa['title']}\n{n_tr} progenitor tracks, {n_b} births in the imaged window",
                     fontsize=10, color=INK, loc="left")
        ax.set_xlabel("time (h)", color=INK)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED)
    axes[0].set_ylabel("r / R  (1 = rim)", color=INK)
    axes[0].set_ylim(0.15, 1.04)
    axes[0].text(1, p.r_mouth / R + 0.01, "mouth edge", fontsize=7, color=MUTED)
    fig.legend(
        handles=[Line2D([], [], color=BLUE, lw=1.2, label="progenitor track"),
                 Line2D([], [], marker="o", ls="", color=ORANGE, label="maturation (birth)"),
                 Patch(color="0.92", label="overnight imaging gap")],
        loc="upper left", bbox_to_anchor=(0.005, 0.925), ncol=3, frameon=False, fontsize=8,
    )
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(out.with_suffix(".png"), dpi=150)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


def tracks_2d(pa, p: P.Params, ang: np.random.Generator):
    """Per track: (t, x/R, y/R) inside the window; births (t, x/R, y/R) in (0, hi]."""
    R = float(p.R_disk)
    lo, hi, shift = pa["lo"], pa["hi"], pa["shift"]
    mat = {(round(b, 6), round(th, 6)): (t, r) for t, r, b, th in pa["log"]}
    step = np.sqrt(2.0 * p.D * DT)
    segs, births = [], []
    for tr in pa["trs"]:
        t = np.asarray(tr.traj_t, float)
        r = R - np.asarray(tr.traj_y, float)
        th = tr.theta + np.concatenate(
            [[0.0], np.cumsum(step / np.maximum(r[:-1], p.r_mouth) * ang.standard_normal(max(t.size - 1, 0)))]
        )[: max(t.size, 1)]  # a progenitor that matures in its first step has no track but keeps its birth
        tc = t - shift
        m = (tc >= lo) & (tc <= hi)
        if m.sum() >= 2:
            segs.append((tc[m], r[m] * np.cos(th[m]) / R, r[m] * np.sin(th[m]) / R))
        key = (round(tr.birth, 6), round(tr.theta, 6))
        if not tr.alive and key in mat:
            tb, rb = mat[key]
            tb -= shift
            if 0.0 < tb <= hi:
                thb = th[-1] + step / max(rb, p.r_mouth) * ang.standard_normal()
                births.append((tb, rb * np.cos(thb) / R, rb * np.sin(thb) / R))
    return segs, np.array(births).reshape(-1, 3)


def plot_disk(panels, p: P.Params, title: str, out: Path, seed: int) -> None:
    ang = np.random.default_rng([seed, 99])  # angle noise only; does not touch the simulation
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.5))
    th = np.linspace(0.0, 2.0 * np.pi, 361)
    for ax, pa in zip(axes, panels):
        segs, births = tracks_2d(pa, p, ang)
        norm = plt.Normalize(pa["lo"], pa["hi"])
        for tc, x, y in segs:
            pts = np.c_[x, y][:, None, :]
            lc = LineCollection(np.concatenate([pts[:-1], pts[1:]], axis=1), cmap=CMAP, norm=norm,
                                lw=0.45, alpha=0.55, zorder=2)
            lc.set_array(0.5 * (tc[:-1] + tc[1:]))
            ax.add_collection(lc)
        sc = ax.scatter(births[:, 1], births[:, 2], c=births[:, 0], cmap=CMAP, norm=norm, s=16,
                        edgecolor="white", linewidth=0.5, zorder=3)
        ax.plot(np.cos(th), np.sin(th), color="0.35", lw=0.8, zorder=1)
        rm = p.r_mouth / p.R_disk
        ax.plot(rm * np.cos(th), rm * np.sin(th), color="0.55", lw=0.8, ls="--", zorder=1)
        ax.set_aspect("equal")
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-1.05, 1.05)
        ax.set_xlabel(r"$x/R$", color=INK)
        ax.set_ylabel(r"$y/R$", color=INK)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED)
        ax.set_title(f"{pa['title']}\n{len(segs)} progenitor tracks (lines), {len(births)} births (dots)",
                     fontsize=10, color=INK, loc="left")
        cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label("time (h)" + (" — negative = unimaged after ablation" if pa["lo"] < 0 else ""),
                     fontsize=8, color=INK)
    fig.suptitle(title + "; dashed circle = mouth edge", x=0.01, ha="left", fontsize=9.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out.with_suffix(".png"), dpi=160)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


def run_label(run_dir: Path) -> str:
    """Run folder relative to ``outputs/birth_fan_adr`` (e.g. ``fit_v6_stages/fs05/<model>``)."""
    parts = run_dir.resolve().parts
    if "birth_fan_adr" in parts:
        return "/".join(parts[len(parts) - parts[::-1].index("birth_fan_adr"):])
    return run_dir.name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+", type=Path, help="fit folders holding fit_best_params.csv")
    ap.add_argument("--seed", type=int, default=0, help="replicate seed")
    args = ap.parse_args()
    tgt = load_targets(("homeostasis1", "homeostasis2"), ("regen1", "regen2"))
    for run_dir in args.run_dirs:
        p = params_from_csv(run_dir / "fit_best_params.csv", tgt.R_um, tgt.r_mouth_um)
        p.R_disk = tgt.R_um
        panels = simulate(p, tgt, args.seed)
        title = param_title(p, run_label(run_dir))
        plot_rt(panels, p, title, run_dir / "progenitor_tracks")
        plot_disk(panels, p, title, run_dir / "progenitor_tracks_disk", args.seed)
        print(f"wrote {run_dir}/progenitor_tracks{{,_disk}}.{{png,pdf}}")


if __name__ == "__main__":
    main()
