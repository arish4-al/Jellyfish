#!/usr/bin/env python3
r"""
Radial transport of observed neurons (drift and diffusion), per animal and pooled per condition.

These are the movement parameters of the neuron compartment (tex eq. ito-N-y): neurons
appear where progenitors mature and then drift and diffuse in the same disk.

Estimators (radial coordinate r in µm, mouth-centered):
  - Increments Δr over lag L frames (L·20 min), only when both rows are L frames apart in
    real_time (no overnight / post-ablation gap inside). Per lag, increments farther than
    5 robust sd from the median are dropped (tracking jumps).
  - D: fit Var[Δr](τ) = a + 2 D τ + b τ² over lags 1..12 (a = localization noise,
    b = cell-to-cell drift spread).
  - Drift: v = E[Δr]/τ at lag 3. The model's Itô drift for the inward coordinate is
    v_N - D/r (tex eq. ito-N-y), so E[ṙ] = -v_N + D E[1/r] and the inward speed is
    v_N = -v + D E[1/r] (column ``c_ito``).
  - SEs: bootstrap over tracks (300 draws). Pooled values are equal-weight means of the two
    animals of a condition; ``sd_log_between`` is the between-animal sd of log(value).

Outputs (outputs/birth_fan_adr/neuron_transport/):
  neuron_transport_by_animal.csv, neuron_transport_pooled.csv,
  neuron_transport_profile.csv (v by r/R bin), neuron_transport_time.csv (v by 24 h window),
  neuron_transport.pdf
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
    style_birth_plot_legend,
)

OUT_DIR = Path("outputs/birth_fan_adr/neuron_transport")
CONDITIONS = {"homeostasis": ("homeostasis1", "homeostasis2"), "regen": ("regen1", "regen2")}
FRAME_H = 1.0 / 3.0
LAGS = np.arange(1, 13)
DRIFT_LAG = 3
TRIM_SD = 5.0
N_BOOT = 300
RR_EDGES = np.array([0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.05])
TIME_WIN_H = 24.0
COLORS = {"homeostasis1": "#1f77b4", "homeostasis2": "#6baed6", "homeostasis3": "#08519c", "homeostasis4": "#9ecae1",
          "regen1": "#d62728", "regen2": "#fc9272"}


def lag_increments(df: pd.DataFrame, lag: int) -> pd.DataFrame:
    """Δr over ``lag`` frames within one track and one contiguous imaging block, trimmed."""
    g = df.groupby("track_id", sort=False)
    dr = g["r_um"].shift(-lag) - df["r_um"]
    dt = g["real_time"].shift(-lag) - df["real_time"]
    ok = ((dt - lag * FRAME_H).abs() < 0.05) & dr.notna()
    out = pd.DataFrame({
        "tid": df.loc[ok, "tid"].to_numpy(),
        "dr": dr[ok].to_numpy(),
        "r0": df.loc[ok, "r_um"].to_numpy(),
        "t0": df.loc[ok, "real_time"].to_numpy(),
    })
    med = np.median(out.dr)
    sd = 1.4826 * np.median(np.abs(out.dr - med))
    return out[np.abs(out.dr - med) < TRIM_SD * sd].reset_index(drop=True)


def per_track_sums(inc: dict[int, pd.DataFrame], n_tr: int) -> dict[str, np.ndarray]:
    """Per-track sufficient statistics, shape (n_lags, n_tracks), for fast bootstrap."""
    n = np.vstack([np.bincount(inc[L].tid, minlength=n_tr) for L in LAGS]).astype(float)
    s1 = np.vstack([np.bincount(inc[L].tid, weights=inc[L].dr, minlength=n_tr) for L in LAGS])
    s2 = np.vstack([np.bincount(inc[L].tid, weights=inc[L].dr ** 2, minlength=n_tr) for L in LAGS])
    d = inc[DRIFT_LAG]
    inv_r = np.bincount(d.tid, weights=1.0 / np.maximum(d.r0, 1.0), minlength=n_tr)
    return {"n": n, "s1": s1, "s2": s2, "inv_r": inv_r}


def estimate(sums: dict[str, np.ndarray], w: np.ndarray) -> dict[str, float]:
    N = sums["n"] @ w
    m = (sums["s1"] @ w) / N
    var = (sums["s2"] @ w) / N - m ** 2
    tau = LAGS * FRAME_H
    A = np.vstack([np.ones_like(tau), 2.0 * tau, tau ** 2]).T
    a, D, b = np.linalg.lstsq(A, var, rcond=None)[0]
    i = int(np.where(LAGS == DRIFT_LAG)[0][0])
    v = m[i] / (DRIFT_LAG * FRAME_H)
    mean_inv_r = float(sums["inv_r"] @ w) / N[i]
    return {"v": float(v), "D": float(D), "noise": float(a), "b": float(b),
            "c_ito": float(-v + D * mean_inv_r), "var": var}


def analyze_animal(animal: str, rng: np.random.Generator) -> dict:
    df = load_processed_tracks(animal).sort_values(["track_id", "real_time"]).reset_index(drop=True)
    df["r_um"] = df["r"].astype(float) * PIXEL_TO_MICRONS
    df["tid"] = pd.factorize(df["track_id"])[0]
    n_tr = int(df.tid.max()) + 1
    R = infer_disk_radius_px_from_bulbs(animal) * PIXEL_TO_MICRONS
    inc = {int(L): lag_increments(df, int(L)) for L in LAGS}
    sums = per_track_sums(inc, n_tr)
    est = estimate(sums, np.ones(n_tr))
    boot = [estimate(sums, rng.multinomial(n_tr, np.full(n_tr, 1.0 / n_tr)).astype(float)) for _ in range(N_BOOT)]
    row = {"animal": animal, "R_um": R, "n_tracks": n_tr, "n_incr_lag1": len(inc[1])}
    for k in ("v", "c_ito", "D", "noise", "b"):
        row[k] = est[k]
        row[f"{k}_se"] = float(np.std([bb[k] for bb in boot], ddof=1))
    d = inc[DRIFT_LAG]
    tau = DRIFT_LAG * FRAME_H
    prof = []
    rr = d.r0 / R
    for lo, hi in zip(RR_EDGES[:-1], RR_EDGES[1:]):
        s = d.dr[(rr >= lo) & (rr < hi)] / tau
        if len(s) >= 30:
            prof.append({"animal": animal, "rR_lo": lo, "rR_hi": hi, "n": len(s),
                         "v": float(s.mean()), "v_se": float(s.std(ddof=1) / np.sqrt(len(s)))})
    tw = []
    t_edges = np.arange(d.t0.min(), d.t0.max() + TIME_WIN_H, TIME_WIN_H)
    for lo, hi in zip(t_edges[:-1], t_edges[1:]):
        s = d.dr[(d.t0 >= lo) & (d.t0 < hi)] / tau
        if len(s) >= 30:
            tw.append({"animal": animal, "t_lo": lo, "t_hi": hi, "n": len(s),
                       "v": float(s.mean()), "v_se": float(s.std(ddof=1) / np.sqrt(len(s)))})
    return {"row": row, "var": est["var"], "fit": est, "boot": boot, "profile": prof, "time": tw}


def pooled_table(res: dict[str, dict]) -> pd.DataFrame:
    rows = []
    # "all": every animal, for the single D the birth-fan model shares between conditions.
    groups = {**CONDITIONS, "all": tuple(a for an in CONDITIONS.values() for a in an)}
    for cond, animals in groups.items():
        row = {"condition": cond}
        for k in ("c_ito", "v", "D"):
            vals = np.array([res[a]["row"][k] for a in animals])
            draws = np.mean([[bb[k] for bb in res[a]["boot"]] for a in animals], axis=0)
            row[k] = float(vals.mean())
            row[f"{k}_se"] = float(np.std(draws, ddof=1))
            row[f"{k}_sd_log_between"] = float(np.std(np.log(np.abs(vals)), ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def plot(res: dict[str, dict], pooled: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.5))
    tau = LAGS * FRAME_H
    ax = axes[0]
    for a, r in res.items():
        f = r["fit"]
        ax.plot(tau, r["var"], "o", color=COLORS[a], ms=5)
        tt = np.linspace(0, tau.max(), 50)
        ax.plot(tt, f["noise"] + 2 * f["D"] * tt + f["b"] * tt ** 2, "-", color=COLORS[a],
                label=f"{a}: D={f['D']:.0f}")
    ax.set_xlabel("lag (h)")
    ax.set_ylabel(r"Var[$\Delta r$] (µm$^2$)")
    ax.set_title("Radial MSD")
    style_birth_plot_axes(ax)
    style_birth_plot_legend(ax, loc="upper left")
    ax = axes[1]
    for a, r in res.items():
        p = pd.DataFrame(r["profile"])
        ax.errorbar(0.5 * (p.rR_lo + p.rR_hi), p.v, yerr=p.v_se, color=COLORS[a], marker="o",
                    label=f"{a}: c={r['row']['c_ito']:.2f}")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xlabel("r/R")
    ax.set_ylabel(r"$\langle\dot r\rangle$ (µm/h)")
    ax.set_title("Drift vs radius")
    style_birth_plot_axes(ax)
    ax.legend(loc="lower left", frameon=False, fontsize=LEGEND_FONTSIZE)
    ax = axes[2]
    for a, r in res.items():
        p = pd.DataFrame(r["time"])
        ax.errorbar(0.5 * (p.t_lo + p.t_hi), p.v, yerr=p.v_se, color=COLORS[a], marker="o", label=a)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xlabel("time (h)")
    ax.set_ylabel(r"$\langle\dot r\rangle$ (µm/h)")
    ax.set_title("Drift vs time")
    style_birth_plot_axes(ax)
    ax.legend(loc="lower left", frameon=False, fontsize=LEGEND_FONTSIZE)
    finalize_birth_plot_figure(fig)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--homeo", nargs="+", default=None,
                    help="homeostasis animals to pool (default homeostasis1 homeostasis2)")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.homeo:
        CONDITIONS["homeostasis"] = tuple(args.homeo)
    rng = np.random.default_rng(args.seed)
    res = {a: analyze_animal(a, rng) for animals in CONDITIONS.values() for a in animals}
    by_animal = pd.DataFrame([r["row"] for r in res.values()])
    pooled = pooled_table(res)
    by_animal.to_csv(args.out_dir / "neuron_transport_by_animal.csv", index=False)
    pooled.to_csv(args.out_dir / "neuron_transport_pooled.csv", index=False)
    pd.DataFrame([x for r in res.values() for x in r["profile"]]).to_csv(
        args.out_dir / "neuron_transport_profile.csv", index=False)
    pd.DataFrame([x for r in res.values() for x in r["time"]]).to_csv(
        args.out_dir / "neuron_transport_time.csv", index=False)
    plot(res, pooled, args.out_dir / "neuron_transport.pdf")
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(by_animal.to_string(index=False))
        print(pooled.to_string(index=False))
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
