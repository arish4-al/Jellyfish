#!/usr/bin/env python3
r"""
Replay check of the neuron compartment alone (no progenitors, no fitting).

Neurons are placed where and when the data show them: the neurons present at the first frame
and every later birth (first row of a track), at their observed radius. They then move by
the radial Itô SDE of tex eq. ito-N-y,

    dr = (-v_N + D_N / r) dt + sqrt(2 D_N) dW,

with reflecting walls at the rim R (bulbs) and at the mouth edge r_m (1% quantile of r), and
are removed at hazard m_N. The simulated radial occupancy is read on the animal's own frame
times and compared with the observed occupancy. This tests whether the measured movement and
loss (neuron_transport.py, neuron_params.py) reproduce n(r, t) before they go into the
birth-ADR simulation.

Variants
  pooled     condition-pooled v_N, D_N; uniform m_N
  pooled_mr  condition-pooled v_N, D_N; m_N(r/R) profile (condition-pooled)
  animal     the animal's own v_N, D_N; m_N(r/R)
  animal_vr  the animal's own measured mean radial velocity <r_dot>(r/R) (interpolated, already
             includes the D/r term) and D_N; m_N(r/R)
  frozen     no movement; m_N(r/R)

Scores per animal and time window (``N_WIN`` equal windows of the imaging span):
count ratio sim/data, mean r/R, and R^2 of the occupancy shape (14 r/R bins, each
normalized to unit sum). Also the time-pooled Poisson half-deviance of the per-frame-averaged
occupancy, (window x r/R bin).

Outputs (outputs/birth_fan_adr/neuron_replay/): neuron_replay_scores.csv,
neuron_replay_windows.csv, neuron_replay_<animal>.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fit_birth_fan_adr import infer_mouth_radius_um
from real_data_birth_front_plots import (
    LEGEND_FONTSIZE,
    PIXEL_TO_MICRONS,
    finalize_birth_plot_figure,
    infer_disk_radius_px_from_bulbs,
    load_processed_tracks,
    style_birth_plot_axes,
)

OUT_DIR = Path("outputs/birth_fan_adr/neuron_replay")
TRANSPORT_DIR = Path("outputs/birth_fan_adr/neuron_transport")
PARAMS_DIR = Path("outputs/birth_fan_adr/neuron_params")
CONDITIONS = {"homeostasis": ("homeostasis1", "homeostasis2"), "regen": ("regen1", "regen2")}
VARIANTS = ("pooled", "pooled_mr", "animal", "animal_vr", "frozen")
RR_EDGES = np.linspace(0.0, 1.05, 15)
N_WIN = 6
DT = 0.05
N_REP = 20
COLORS = {"data": "k", "pooled": "#1f77b4", "pooled_mr": "#2ca02c", "animal": "#d62728",
          "animal_vr": "#9467bd", "frozen": "#7f7f7f"}


def condition_of(animal: str) -> str:
    return next(c for c, an in CONDITIONS.items() if animal in an)


def loss_profile(cond: str) -> tuple[np.ndarray, np.ndarray]:
    """Condition-pooled m_N by r/R bin (edges, rates)."""
    p = pd.read_csv(PARAMS_DIR / "neuron_loss_profile.csv")
    p = p[p.animal.isin(CONDITIONS[cond])].groupby(["rR_lo", "rR_hi"], as_index=False)[["losses", "exposure_h"]].sum()
    edges = np.r_[p.rR_lo.to_numpy(), p.rR_hi.to_numpy()[-1]]
    return edges, (p.losses / p.exposure_h.clip(lower=1.0)).to_numpy()


def variant_params(animal: str, variant: str) -> dict:
    cond = condition_of(animal)
    pooled = pd.read_csv(PARAMS_DIR / "neuron_params.csv").set_index("condition").loc[cond]
    by_an = pd.read_csv(TRANSPORT_DIR / "neuron_transport_by_animal.csv").set_index("animal").loc[animal]
    m_edges, m_rates = loss_profile(cond)
    out = {"v_N": float(pooled.v_N), "D_N": float(pooled.D_N), "m_edges": m_edges, "m_rates": m_rates,
           "vr": None}
    if variant == "pooled":
        out["m_rates"] = np.full_like(m_rates, float(pooled.m_N))
    if variant in ("animal", "animal_vr"):
        out["v_N"], out["D_N"] = float(by_an.c_ito), float(by_an.D)
    if variant == "animal_vr":
        prof = pd.read_csv(TRANSPORT_DIR / "neuron_transport_profile.csv")
        prof = prof[prof.animal == animal]
        out["vr"] = (0.5 * (prof.rR_lo + prof.rR_hi.clip(upper=1.0))).to_numpy(), prof.v.to_numpy()
    if variant == "frozen":
        out["v_N"], out["D_N"] = 0.0, 0.0
    return out


def load_animal(animal: str) -> dict:
    df = load_processed_tracks(animal).sort_values(["track_id", "real_time"])
    df["r_um"] = df["r"].astype(float) * PIXEL_TO_MICRONS
    R = infer_disk_radius_px_from_bulbs(animal) * PIXEL_TO_MICRONS
    times = np.sort(df.real_time.unique())
    first = df.groupby("track_id", sort=False).head(1)
    return {
        "R": R, "r_m": infer_mouth_radius_um(animal), "times": times, "t0": times[0],
        "add_t": first.real_time.to_numpy(), "add_r": first.r_um.to_numpy(),
        "occ_t": df.real_time.to_numpy(), "occ_r": df.r_um.to_numpy(),
    }


def replay(d: dict, par: dict, seed: int) -> np.ndarray:
    """Occupancy counts (frame x r/R bin) for one stochastic replay."""
    rng = np.random.default_rng(seed)
    R, r_m, times = d["R"], d["r_m"], d["times"]
    order = np.argsort(d["add_t"], kind="stable")
    add_t, add_r = d["add_t"][order], d["add_r"][order]
    r = np.empty(0)
    hist = np.zeros((times.size, RR_EDGES.size - 1))
    i_add, t = 0, times[0] - 1e-9
    v_N, D_N = par["v_N"], par["D_N"]
    m_edges, m_rates = par["m_edges"], par["m_rates"]
    for j, t_frame in enumerate(times):
        while t < t_frame - 1e-9:
            h = min(DT, t_frame - t)
            if r.size:
                if par["vr"] is not None:
                    drift = np.interp(r / R, *par["vr"])
                else:
                    drift = -v_N + D_N / np.maximum(r, r_m)
                r = r + drift * h + np.sqrt(2.0 * D_N * h) * rng.standard_normal(r.size)
                r = np.where(r > R, 2.0 * R - r, r)
                r = np.where(r < r_m, 2.0 * r_m - r, r)
                r = np.clip(r, r_m, R)
                m = m_rates[np.clip(np.searchsorted(m_edges, r / R, side="right") - 1, 0, m_rates.size - 1)]
                r = r[rng.random(r.size) < np.exp(-m * h)]  # survive this step
            t += h
        k = i_add
        while k < add_t.size and add_t[k] <= t_frame + 1e-9:
            k += 1
        if k > i_add:
            r = np.r_[r, add_r[i_add:k]]
            i_add = k
        hist[j] = np.histogram(r / R, RR_EDGES)[0]
    return hist


def windows(times: np.ndarray) -> np.ndarray:
    edges = np.linspace(times[0], times[-1] + 1e-6, N_WIN + 1)
    return np.clip(np.searchsorted(edges, times, side="right") - 1, 0, N_WIN - 1)


def half_deviance(lam: np.ndarray, n: np.ndarray) -> float:
    lam = np.clip(lam, 1e-2, None)
    pos = n > 0
    return float(np.sum(lam - n) + np.sum(n[pos] * np.log(n[pos] / lam[pos])))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--n-rep", type=int, default=N_REP)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    centers = 0.5 * (RR_EDGES[:-1] + RR_EDGES[1:])
    score_rows, win_rows = [], []
    for animals in CONDITIONS.values():
        for animal in animals:
            d = load_animal(animal)
            times = d["times"]
            fi = {t: i for i, t in enumerate(times)}
            data = np.zeros((times.size, RR_EDGES.size - 1))
            np.add.at(data, (np.array([fi[t] for t in d["occ_t"]]),
                             np.clip(np.searchsorted(RR_EDGES, d["occ_r"] / d["R"], side="right") - 1, 0, RR_EDGES.size - 2)), 1.0)
            w = windows(times)
            nf = np.bincount(w, minlength=N_WIN).astype(float)
            data_w = np.vstack([data[w == k].sum(0) for k in range(N_WIN)]) / nf[:, None]
            sims = {}
            for v in VARIANTS:
                par = variant_params(animal, v)
                sim = np.mean([replay(d, par, s) for s in range(args.n_rep)], axis=0)
                sims[v] = sim
                sim_w = np.vstack([sim[w == k].sum(0) for k in range(N_WIN)]) / nf[:, None]
                r2s = []
                for k in range(N_WIN):
                    a, b = data_w[k] / max(data_w[k].sum(), 1e-9), sim_w[k] / max(sim_w[k].sum(), 1e-9)
                    r2 = 1.0 - np.sum((a - b) ** 2) / np.sum((a - a.mean()) ** 2)
                    r2s.append(r2)
                    win_rows.append({
                        "animal": animal, "variant": v, "window": k,
                        "t_mid_h": float(np.mean(times[w == k]) - times[0]),
                        "count_data": data_w[k].sum(), "count_sim": sim_w[k].sum(),
                        "mean_rR_data": float(np.sum(centers * data_w[k]) / data_w[k].sum()),
                        "mean_rR_sim": float(np.sum(centers * sim_w[k]) / max(sim_w[k].sum(), 1e-9)),
                        "shape_R2": r2,
                    })
                score_rows.append({
                    "animal": animal, "variant": v, "v_N": par["v_N"], "D_N": par["D_N"],
                    "shape_R2_mean": float(np.mean(r2s)),
                    "count_ratio_last": float(sim_w[-1].sum() / data_w[-1].sum()),
                    "half_dev_per_frame": half_deviance(sim_w, data_w),
                })
                print(f"{animal} {v:10s} R2={np.mean(r2s):.3f} count_last={sim_w[-1].sum():.0f}/{data_w[-1].sum():.0f} "
                      f"dev={score_rows[-1]['half_dev_per_frame']:.1f}", flush=True)
            fig, axes = plt.subplots(1, 4, figsize=(26, 6.5))
            axes[0].plot(times - times[0], data.sum(1), color="k", lw=2, label="data")
            for v in VARIANTS:
                axes[0].plot(times - times[0], sims[v].sum(1), color=COLORS[v], label=v)
            axes[0].set_xlabel("time (h)")
            axes[0].set_ylabel("neurons")
            axes[0].set_title(f"{animal}: count")
            for ax, k in zip(axes[1:], (0, N_WIN // 2, N_WIN - 1)):
                ax.step(centers, data_w[k], where="mid", color="k", lw=2, label="data")
                for v in VARIANTS:
                    sim_w = sims[v][w == k].mean(0)
                    ax.step(centers, sim_w, where="mid", color=COLORS[v], label=v)
                ax.set_xlabel("r/R")
                ax.set_ylabel("neurons per bin")
                ax.set_title(f"window {k + 1}/{N_WIN}")
            for ax in axes:
                style_birth_plot_axes(ax)
                ax.legend(frameon=False, fontsize=LEGEND_FONTSIZE)
            finalize_birth_plot_figure(fig)
            fig.savefig(args.out_dir / f"neuron_replay_{animal}.pdf")
            plt.close(fig)
    pd.DataFrame(score_rows).to_csv(args.out_dir / "neuron_replay_scores.csv", index=False)
    pd.DataFrame(win_rows).to_csv(args.out_dir / "neuron_replay_windows.csv", index=False)
    print(pd.DataFrame(score_rows).round(3).to_string(index=False))
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
