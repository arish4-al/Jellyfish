#!/usr/bin/env python3
r"""
Neuron loss and exclusion parameters from the tracks, for the neuron agents of the birth-ADR
simulation. Movement (v_N, D_N) comes from neuron_transport.py; run that first.

Loss
  - A track end is *observed* when the track's last row is not on the animal's last frame and
    the next frame exists without an imaging gap (real_time step <= 0.5 h). Other ends are
    censored.
  - A *tracking break* is an observed end followed within ``LINK_FRAMES`` frames by a new
    track starting within ``LINK_UM`` of the end position. A break counts as neither a loss
    nor (in principle) a birth. The script reports how many births are such re-links.
  - Loss hazard m_N = (observed ends - breaks) / exposure, exposure = neuron-hours
    (one row = 1/3 h), overall and by r/R bin.

Exclusion (2D, mouth-centered x, y in µm)
  - Neuron-neuron pair correlation g_NN(d): pair-distance histogram over frames (every
    ``FRAME_STRIDE``-th frame) divided by the same histogram after giving every neuron a random
    angle at its own radius (``N_NULL`` draws). This null keeps the radial profile and removes
    only angular arrangement.
  - Birth-neuron correlation g_BN(d): distances from each birth to the neurons present at its
    frame, divided by the same with the birth at a random angle at its radius.
  - sigma: the smallest d > 5 µm at which g (3-bin running mean) reaches 0.5 (half-depletion
    distance). core: the edge of the hole where raw g < 0.25 (cell size). The 0-5 µm bin
    holds duplicate detections and is ignored.

Outputs (outputs/birth_fan_adr/neuron_params/):
  neuron_params.csv          per condition: v_N, D_N (from neuron_transport), m_N, sigma_NN, sigma_BN, core_NN
  neuron_loss_by_animal.csv  ends, censored, breaks, exposure, m_N, births that are re-links
  neuron_loss_profile.csv    m_N by r/R bin
  neuron_exclusion_g.csv     g_NN and g_BN by distance, per animal and per condition
  neuron_params.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from real_data_birth_front_plots import (
    LEGEND_FONTSIZE,
    PIXEL_TO_MICRONS,
    finalize_birth_plot_figure,
    infer_disk_radius_px_from_bulbs,
    load_processed_tracks,
    style_birth_plot_axes,
)

OUT_DIR = Path("outputs/birth_fan_adr/neuron_params")
TRANSPORT_CSV = Path("outputs/birth_fan_adr/neuron_transport/neuron_transport_pooled.csv")
CONDITIONS = {"homeostasis": ("homeostasis1", "homeostasis2"), "regen": ("regen1", "regen2")}
FRAME_H = 1.0 / 3.0
GAP_H = 0.5
LINK_UM = 20.0
LINK_FRAMES = 2
RR_EDGES = np.array([0.0, 0.3, 0.45, 0.6, 0.7, 0.8, 0.9, 1.2])
D_EDGES = np.arange(0.0, 205.0, 5.0)
FRAME_STRIDE = 3
N_NULL = 10
MIN_D_UM = 5.0  # first distance bin: two tracks on one cell (duplicate detections), ignored
COLORS = {"homeostasis1": "#1f77b4", "homeostasis2": "#6baed6", "homeostasis3": "#08519c", "homeostasis4": "#9ecae1",
          "regen1": "#d62728", "regen2": "#fc9272"}


def load(animal: str) -> tuple[pd.DataFrame, float]:
    df = load_processed_tracks(animal).sort_values(["track_id", "real_time"]).reset_index(drop=True)
    df["r_um"] = df["r"].astype(float) * PIXEL_TO_MICRONS
    df["x_um"] = df["r_um"] * np.cos(df["theta"].astype(float))
    df["y_um"] = df["r_um"] * np.sin(df["theta"].astype(float))
    R = infer_disk_radius_px_from_bulbs(animal) * PIXEL_TO_MICRONS
    return df, R


def loss_stats(df: pd.DataFrame, R: float, animal: str) -> tuple[dict, list[dict]]:
    times = np.sort(df["real_time"].unique())
    t_next = dict(zip(times[:-1], times[1:]))
    first = df.groupby("track_id", sort=False).head(1).set_index("track_id")
    last = df.groupby("track_id", sort=False).tail(1).set_index("track_id")
    t0, t_end = times[0], times[-1]
    observed = [
        tid for tid, row in last.iterrows()
        if row.real_time < t_end and (t_next[row.real_time] - row.real_time) <= GAP_H
    ]
    starts = first[first.real_time > t0]
    breaks, relinked_births = [], set()
    for tid in observed:
        e = last.loc[tid]
        win = starts[(starts.real_time > e.real_time) & (starts.real_time <= e.real_time + LINK_FRAMES * FRAME_H + 0.05)]
        d = np.hypot(win.x_um - e.x_um, win.y_um - e.y_um)
        if len(d) and d.min() <= LINK_UM:
            breaks.append(tid)
            relinked_births.add(d.idxmin())
    losses = [t for t in observed if t not in set(breaks)]
    exposure_h = len(df) * FRAME_H
    row = {
        "animal": animal, "n_tracks": len(last), "ends_observed": len(observed),
        "ends_censored": len(last) - len(observed), "tracking_breaks": len(breaks),
        "losses": len(losses), "exposure_h": exposure_h,
        "m_N": len(losses) / exposure_h, "m_N_se": np.sqrt(max(len(losses), 1)) / exposure_h,
        "births": len(starts), "births_relinked": len(relinked_births),
    }
    rr_rows = df["r_um"] / R
    rr_loss = last.loc[losses, "r_um"] / R
    prof = []
    for lo, hi in zip(RR_EDGES[:-1], RR_EDGES[1:]):
        exp_h = float(((rr_rows >= lo) & (rr_rows < hi)).sum()) * FRAME_H
        n = int(((rr_loss >= lo) & (rr_loss < hi)).sum())
        prof.append({"animal": animal, "rR_lo": lo, "rR_hi": hi, "losses": n, "exposure_h": exp_h,
                     "m_N": n / exp_h if exp_h > 0 else np.nan})
    return row, prof


def pair_hist(P: np.ndarray) -> np.ndarray:
    d = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
    return np.histogram(d[np.triu_indices(len(P), 1)], D_EDGES)[0].astype(float)


def exclusion_hists(df: pd.DataFrame, rng: np.random.Generator) -> dict[str, np.ndarray]:
    frames = np.sort(df["t"].unique())
    nn_obs = np.zeros(D_EDGES.size - 1)
    nn_null = np.zeros_like(nn_obs)
    for t in frames[::FRAME_STRIDE]:
        s = df[df.t == t]
        if len(s) < 5:
            continue
        nn_obs += pair_hist(s[["x_um", "y_um"]].to_numpy())
        r = s["r_um"].to_numpy()
        for _ in range(N_NULL):
            th = rng.uniform(0.0, 2.0 * np.pi, r.size)
            nn_null += pair_hist(np.c_[r * np.cos(th), r * np.sin(th)]) / N_NULL
    bn_obs = np.zeros_like(nn_obs)
    bn_null = np.zeros_like(nn_obs)
    t0 = frames[0]
    first = df.groupby("track_id", sort=False).head(1)
    by_frame = {t: g for t, g in df.groupby("t")}
    for _, b in first[first.t > t0].iterrows():
        s = by_frame[b.t]
        s = s[s.track_id != b.track_id]
        if len(s) < 3:
            continue
        P = s[["x_um", "y_um"]].to_numpy()
        bn_obs += np.histogram(np.hypot(P[:, 0] - b.x_um, P[:, 1] - b.y_um), D_EDGES)[0]
        th = rng.uniform(0.0, 2.0 * np.pi, N_NULL)
        for x, y in zip(b.r_um * np.cos(th), b.r_um * np.sin(th)):
            bn_null += np.histogram(np.hypot(P[:, 0] - x, P[:, 1] - y), D_EDGES)[0] / N_NULL
    return {"nn_obs": nn_obs, "nn_null": nn_null, "bn_obs": bn_obs, "bn_null": bn_null}


def half_depletion(g: np.ndarray) -> float:
    centers = 0.5 * (D_EDGES[:-1] + D_EDGES[1:])
    g = np.where(centers > MIN_D_UM, np.nan_to_num(g, nan=0.0), 0.0)  # duplicate-detection bin -> hole
    gs = np.convolve(g, np.ones(3) / 3.0, mode="same")
    above = np.where((gs >= 0.5) & (centers > MIN_D_UM))[0]
    return float(centers[above[0]]) if above.size else float("nan")


def core_radius(g: np.ndarray) -> float:
    """Largest d (beyond the duplicate-detection bin) up to which raw g stays below 0.25."""
    centers = 0.5 * (D_EDGES[:-1] + D_EDGES[1:])
    ok = centers > MIN_D_UM
    above = np.where(ok & (np.nan_to_num(g, nan=1.0) >= 0.25))[0]
    return float(D_EDGES[above[0]]) if above.size else float("nan")


def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / b, np.nan)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--transport-csv", type=Path, default=TRANSPORT_CSV)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--homeo", nargs="+", default=None,
                    help="homeostasis animals to pool (default homeostasis1 homeostasis2)")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.homeo:
        CONDITIONS["homeostasis"] = tuple(args.homeo)
    rng = np.random.default_rng(args.seed)

    loss_rows, loss_prof, hists = [], [], {}
    for animals in CONDITIONS.values():
        for a in animals:
            df, R = load(a)
            row, prof = loss_stats(df, R, a)
            loss_rows.append(row)
            loss_prof += prof
            hists[a] = exclusion_hists(df, rng)
            print(f"{a}: {row}", flush=True)
    loss = pd.DataFrame(loss_rows)

    centers = 0.5 * (D_EDGES[:-1] + D_EDGES[1:])
    g_rows, sig = [], {}
    groups = {**{a: (a,) for a in hists}, **CONDITIONS}
    for name, animals in groups.items():
        h = {k: sum(hists[a][k] for a in animals) for k in ("nn_obs", "nn_null", "bn_obs", "bn_null")}
        g_nn, g_bn = ratio(h["nn_obs"], h["nn_null"]), ratio(h["bn_obs"], h["bn_null"])
        sig[name] = (half_depletion(g_nn), half_depletion(g_bn), core_radius(g_nn))
        for d, a_, b_ in zip(centers, g_nn, g_bn):
            g_rows.append({"group": name, "d_um": d, "g_NN": a_, "g_BN": b_})
    g_tab = pd.DataFrame(g_rows)

    tr = pd.read_csv(args.transport_csv).set_index("condition")
    params = []
    for cond, animals in CONDITIONS.items():
        L = loss[loss.animal.isin(animals)]
        params.append({
            "condition": cond,
            "v_N": float(tr.loc[cond, "c_ito"]), "v_N_se": float(tr.loc[cond, "c_ito_se"]),
            "D_N": float(tr.loc[cond, "D"]), "D_N_se": float(tr.loc[cond, "D_se"]),
            "m_N": float(L.losses.sum() / L.exposure_h.sum()),
            "m_N_se": float(np.sqrt(max(L.losses.sum(), 1)) / L.exposure_h.sum()),
            "sigma_NN": sig[cond][0], "sigma_BN": sig[cond][1], "core_NN": sig[cond][2],
        })
    params = pd.DataFrame(params)
    for a in hists:
        loss.loc[loss.animal == a, "sigma_NN"] = sig[a][0]
        loss.loc[loss.animal == a, "sigma_BN"] = sig[a][1]
        loss.loc[loss.animal == a, "core_NN"] = sig[a][2]

    loss.to_csv(args.out_dir / "neuron_loss_by_animal.csv", index=False)
    pd.DataFrame(loss_prof).to_csv(args.out_dir / "neuron_loss_profile.csv", index=False)
    g_tab.to_csv(args.out_dir / "neuron_exclusion_g.csv", index=False)
    params.to_csv(args.out_dir / "neuron_params.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(21, 6.5))
    for a in hists:
        s = g_tab[g_tab.group == a]
        axes[0].plot(s.d_um, s.g_NN, "-o", ms=3, color=COLORS[a], label=f"{a}: σ={sig[a][0]:.0f}")
        axes[1].plot(s.d_um, s.g_BN, "-o", ms=3, color=COLORS[a], label=f"{a}: σ={sig[a][1]:.0f}")
        p = pd.DataFrame([x for x in loss_prof if x["animal"] == a])
        axes[2].plot(0.5 * (p.rR_lo + p.rR_hi.clip(upper=1.0)), 1e3 * p.m_N, "-o", color=COLORS[a], label=a)
    for ax, title in zip(axes[:2], ("Neuron-neuron g(d)", "Birth-neuron g(d)")):
        ax.axhline(1.0, color="0.6", lw=0.8)
        ax.axhline(0.5, color="0.8", lw=0.8, ls="--")
        ax.set_xlabel("distance (µm)")
        ax.set_ylabel("g(d) vs random angle")
        ax.set_title(title)
    axes[2].set_xlabel("r/R")
    axes[2].set_ylabel(r"loss $m_N$ ($10^{-3}$/h)")
    axes[2].set_title("Neuron loss vs radius")
    for ax in axes:
        style_birth_plot_axes(ax)
        ax.legend(frameon=False, fontsize=LEGEND_FONTSIZE)
    finalize_birth_plot_figure(fig)
    fig.savefig(args.out_dir / "neuron_params.pdf")
    plt.close(fig)

    with pd.option_context("display.width", 220, "display.precision", 4):
        print(loss.to_string(index=False))
        print(params.to_string(index=False))
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
