#!/usr/bin/env python3
r"""
Homeostasis animals: 1D radial velocity vs 1D radial cell density.

Reduce the disk to the radial coordinate r (distance from mouth). In each
radial bin compute
  - 1D density ρ(r): time-averaged cells per micron (no 2πr Jacobian),
  - radial velocity v_r(r) = ⟨ṙ⟩ from consecutive-frame increments.

The requested plot is v_r vs ρ; companion panels show both quantities vs r.

Outputs (outputs/birth_fan_adr/):
  homeostasis_velocity_vs_density.pdf / .png          (r in µm)
  homeostasis_velocity_vs_density_rR.pdf / .png       (distance in r/R)
  homeostasis_velocity_vs_density.csv
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy.stats import gaussian_kde, linregress, pearsonr

PIXEL_TO_MICRONS = 0.6239270976616231
OUT_DIR = "outputs/birth_fan_adr"
KEYS = ("homeostasis1", "homeostasis2")
RIM_FILE = {"homeostasis1": "bulbs.csv", "homeostasis2": "tentacle_bulbs.csv"}
N_RBINS = 18
MIN_VEL_SAMPLES = 60
KDE_BW = 0.18


def load(key: str) -> pd.DataFrame:
    df = pd.read_csv(f"{key}/final_nomouth_processed.csv")
    df = df.dropna(subset=["r", "real_time"]).copy()
    df["r_um"] = df["r"].astype(float) * PIXEL_TO_MICRONS
    return df


def geometry(key: str, df: pd.DataFrame) -> dict:
    m = pd.read_csv(f"{key}/mouth.csv")
    mx, my = m["x"].mean(), m["y"].mean()

    def ring(fname: str) -> np.ndarray:
        g = pd.read_csv(f"{key}/{fname}")
        return np.hypot(g["x"] - mx, g["y"] - my).to_numpy(float) * PIXEL_TO_MICRONS

    return dict(
        R=float(np.median(ring(RIM_FILE[key]))),
        r_g=float(np.median(ring("gonads.csv"))),
        r_m=float(np.quantile(df["r_um"], 0.01)),
        r_max=float(np.quantile(df["r_um"], 0.995)),
    )


def step_table(df: pd.DataFrame) -> pd.DataFrame:
    """Consecutive-frame radial increments; jump-flagged frames dropped."""
    d = df.sort_values(["track_id", "t"]).copy()
    if "jump" in d.columns:
        d = d[~d["jump"].astype(bool)]
    g = d.groupby("track_id")
    out = pd.DataFrame(dict(
        r0=d["r_um"],
        dr=g["r_um"].diff().shift(-1),
        dt=g["real_time"].diff().shift(-1),
        dframe=g["t"].diff().shift(-1),
    ))
    return out[(out["dframe"] == 1) & out["dr"].notna() & (out["dt"] > 0)]


def occupancy_1d(df: pd.DataFrame, edges: np.ndarray) -> np.ndarray:
    """Time-averaged 1D density: mean cells per frame in each bin, per micron."""
    n_frames = int(df["t"].nunique())
    counts, _ = np.histogram(df["r_um"].to_numpy(float), bins=edges)
    width = np.diff(edges)
    return counts / (n_frames * width)


def analyze(key: str) -> tuple[pd.DataFrame, dict]:
    df = load(key)
    geo = geometry(key, df)
    st = step_table(df)
    r_hi = min(geo["R"], geo["r_max"])
    edges = np.linspace(geo["r_m"], r_hi, N_RBINS + 1)
    rho = occupancy_1d(df, edges)
    n_frames = int(df["t"].nunique())
    n_mean = len(df) / n_frames

    r_grid = np.linspace(geo["r_m"], r_hi, 400)
    kde = gaussian_kde(df["r_um"].to_numpy(float), bw_method=KDE_BW)
    rho_kde = n_mean * kde(r_grid)

    rows = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        s = st[(st["r0"] >= lo) & (st["r0"] < hi)]
        if len(s) < MIN_VEL_SAMPLES:
            continue
        rate = (s["dr"] / s["dt"]).to_numpy()
        rows.append(dict(
            key=key,
            r_center=0.5 * (lo + hi),
            r_lo=lo,
            r_hi=hi,
            r_over_R=(0.5 * (lo + hi)) / geo["R"],
            r_lo_over_R=lo / geo["R"],
            r_hi_over_R=hi / geo["R"],
            rho_per_um=float(rho[i]),
            rho_per_xi=float(rho[i]) * geo["R"],
            v_r=float(rate.mean()),
            v_r_se=float(rate.std(ddof=1) / np.sqrt(len(s))),
            v_xi=float(rate.mean()) / geo["R"],
            v_xi_se=float(rate.std(ddof=1) / np.sqrt(len(s))) / geo["R"],
            n_vel=int(len(s)),
            n_frames=n_frames,
            n_cells_mean=n_mean,
            R_um=geo["R"],
            r_g_um=geo["r_g"],
            r_m_um=geo["r_m"],
        ))
    bins = pd.DataFrame(rows)
    if bins.empty:
        raise RuntimeError(f"{key}: no radial bins met MIN_VEL_SAMPLES={MIN_VEL_SAMPLES}")

    lr = linregress(bins["rho_per_um"], bins["v_r"])
    pr, pp = pearsonr(bins["rho_per_um"], bins["v_r"])
    lr_xi = linregress(bins["rho_per_xi"], bins["v_xi"])
    stats = dict(
        key=key, geo=geo, r_grid=r_grid, rho_kde=rho_kde,
        n_mean=n_mean, n_frames=n_frames,
        slope=float(lr.slope), intercept=float(lr.intercept),
        slope_xi=float(lr_xi.slope), intercept_xi=float(lr_xi.intercept),
        p=float(lr.pvalue), r=float(pr), p_pearson=float(pp), n_bins=len(bins),
        v_mean=float((st["dr"] / st["dt"]).mean()),
    )
    print(
        f"[{key}] frames={n_frames}  ⟨N⟩={n_mean:.1f}  "
        f"⟨v_r⟩={stats['v_mean']:+.2f} µm/h  "
        f"⟨ṙ/R⟩={stats['v_mean']/geo['R']:+.4f} h^{{-1}}  "
        f"v vs ρ: slope={lr.slope:+.3f} (µm/h)/(cells/µm)  "
        f"Pearson={pr:+.2f}  p={pp:.2g}  n_bins={len(bins)}"
    )
    return bins, stats


def mark_r(ax, geo: dict, dimensionless: bool) -> None:
    rg = geo["r_g"] / geo["R"] if dimensionless else geo["r_g"]
    rr = 1.0 if dimensionless else geo["R"]
    dx = 0.015 if dimensionless else 8.0
    ax.axvline(rg, color="C0", lw=1.0, alpha=0.6, ls="--")
    ax.text(rg + dx, ax.get_ylim()[0], r"$r_g$", color="C0", fontsize=9,
            va="bottom")
    ax.axvline(rr, color="0.5", lw=1.0, alpha=0.5, ls=":")


def plot_figure(results: list, all_bins: pd.DataFrame, dimensionless: bool) -> str:
    fig, axes = plt.subplots(3, 2, figsize=(11.5, 10.5), constrained_layout=True)
    cmap = plt.cm.viridis
    r_col = "r_over_R" if dimensionless else "r_center"
    for col, (bins, stats) in enumerate(results):
        geo = stats["geo"]
        R = geo["R"]
        r = bins[r_col].to_numpy()
        if dimensionless:
            rho = bins["rho_per_xi"].to_numpy()
            vr = bins["v_xi"].to_numpy()
            se = bins["v_xi_se"].to_numpy()
            widths = (bins["r_hi_over_R"] - bins["r_lo_over_R"]).to_numpy()
            r_grid = stats["r_grid"] / R
            rho_kde = stats["rho_kde"] * R
            slope, intercept = stats["slope_xi"], stats["intercept_xi"]
            xlab_r = r"radius $r/R$"
            ylab_rho = r"1D density $\rho(r/R)$ (cells per unit $r/R$)"
            ylab_v = r"radial velocity $\dot{r}/R$ (h$^{-1}$)"
            xlab_rho = r"1D density $\rho$ (cells per unit $r/R$)"
            cbar_lab = r"bin radius $r/R$"
            kde_lab = r"KDE $\langle N\rangle f(r/R)$"
            slope_lab = rf"OLS slope ${slope:+.4f}$"
        else:
            rho = bins["rho_per_um"].to_numpy()
            vr = bins["v_r"].to_numpy()
            se = bins["v_r_se"].to_numpy()
            widths = (bins["r_hi"] - bins["r_lo"]).to_numpy()
            r_grid = stats["r_grid"]
            rho_kde = stats["rho_kde"]
            slope, intercept = stats["slope"], stats["intercept"]
            xlab_r = r"radius $r$ (µm)"
            ylab_rho = r"1D density $\rho(r)$ (cells/µm)"
            ylab_v = r"radial velocity $v_r=\dot{r}$ (µm/h)"
            xlab_rho = r"1D density $\rho$ (cells/µm)"
            cbar_lab = r"bin radius $r$ (µm)"
            kde_lab = r"KDE $\langle N\rangle f(r)$"
            slope_lab = rf"OLS slope ${slope:+.2f}$"

        ax = axes[0, col]
        ax.bar(r, rho, width=widths, color="0.75", edgecolor="0.4",
               align="center", label="binned")
        ax.plot(r_grid, rho_kde, color="k", lw=1.6, label=kde_lab)
        mark_r(ax, geo, dimensionless)
        ax.set_ylabel(ylab_rho)
        ax.set_title(f"{stats['key']}: radial occupancy")
        ax.set_xlabel(xlab_r)
        ax.legend(fontsize=8, loc="upper left")

        ax = axes[1, col]
        ax.axhline(0.0, color="k", lw=1.0)
        ax.errorbar(r, vr, yerr=se, fmt="o-", color="C3", lw=1.6, capsize=3)
        mark_r(ax, geo, dimensionless)
        ax.set_ylabel(ylab_v)
        ax.set_title(f"{stats['key']}: $v_r(r)$")
        ax.set_xlabel(xlab_r)

        ax = axes[2, col]
        ax.axhline(0.0, color="k", lw=1.0)
        ax.errorbar(rho, vr, yerr=se, fmt="none", ecolor="0.6", capsize=3, zorder=1)
        ax.scatter(rho, vr, c=r, cmap=cmap, s=55, edgecolors="k", linewidths=0.4,
                   zorder=2)
        xline = np.linspace(rho.min(), rho.max(), 50)
        ax.plot(xline, intercept + slope * xline, color="0.2", lw=1.4, ls="--",
                label=(f"{slope_lab}"
                       rf"  Pearson ${stats['r']:+.2f}$  $p={stats['p']:.2g}$"))
        ax.set_xlabel(xlab_rho)
        ax.set_ylabel(ylab_v)
        ax.set_title(f"{stats['key']}: $v_r$ vs $\\rho$")
        ax.legend(fontsize=8, loc="best")

    sm = ScalarMappable(norm=Normalize(vmin=all_bins[r_col].min(),
                                       vmax=all_bins[r_col].max()),
                        cmap=cmap)
    sm.set_array([])
    fig.colorbar(sm, ax=axes[2, :].tolist(), fraction=0.035, pad=0.02,
                 label=cbar_lab)
    tag = "_rR" if dimensionless else ""
    out = os.path.join(OUT_DIR, f"homeostasis_velocity_vs_density{tag}.pdf")
    fig.savefig(out, dpi=180)
    fig.savefig(out.replace(".pdf", ".png"), dpi=130)
    plt.close(fig)
    print("Wrote", out)
    return out


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    results = [analyze(key) for key in KEYS]
    all_bins = pd.concat([b for b, _ in results], ignore_index=True)
    plot_figure(results, all_bins, dimensionless=False)
    plot_figure(results, all_bins, dimensionless=True)
    csv = os.path.join(OUT_DIR, "homeostasis_velocity_vs_density.csv")
    all_bins.to_csv(csv, index=False)
    print("Wrote", csv)


if __name__ == "__main__":
    main()
