#!/usr/bin/env python3
r"""
Discriminator for the homeostasis inner density peak (Sec. 9 follow-up):
is the "inner band" a genuine interior source (e.g. gonads) or a mouth-edge pile-up
(consistent with death near the mouth / intermittent burst arrivals)?

For each homeostasis dataset:
 - infer mouth radius = inner edge of the tracked neuron annulus (low percentile of r),
 - infer gonad ring radius from gonads.csv (distance from the mouth centroid),
 - build column-normalized heatmaps over sliding real-time windows of
     (a) raw radial count density f(r)  [KDE of r; peak from real counts], and
     (b) areal density n(r) = f(r)/(2π r) [what Sec. 9 plots; 1/r amplifies small r],
 - overlay mouth-edge and gonad radius, and track inner-region amplitude/counts vs time
   to test whether the inner peak disappears (pulses) and whether it is a 1/r artifact.

Output: outputs/birth_fan_adr/homeostasis_inner_peak_check_<key>.{pdf,png}
        outputs/birth_fan_adr/homeostasis_inner_peak_check_summary.csv
"""
from __future__ import annotations

import os
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde, linregress, pearsonr

PIXEL_TO_MICRONS = 0.6239270976616231
OUT_DIR = "outputs/birth_fan_adr"
KEYS = ("homeostasis1", "homeostasis2")

N_WINDOWS = 18
WINDOW_FRAC = 1.0 / 7.0
N_RGRID = 400
KDE_BW = 0.18
MIN_SAMPLES = 200


def mouth_center(key: str) -> Tuple[float, float]:
    m = pd.read_csv(f"{key}/mouth.csv").iloc[0]
    return float(m["x"]), float(m["y"])


def gonad_radius_um(key: str, mx: float, my: float) -> Tuple[float, float, float]:
    g = pd.read_csv(f"{key}/gonads.csv")
    gr = np.hypot(g["x"] - mx, g["y"] - my).to_numpy() * PIXEL_TO_MICRONS
    return float(np.quantile(gr, 0.05)), float(np.median(gr)), float(np.quantile(gr, 0.95))


def kde_on_grid(samples: np.ndarray, grid: np.ndarray, bw: float) -> np.ndarray:
    if samples.size < 5:
        return np.full_like(grid, np.nan)
    return gaussian_kde(samples, bw_method=bw)(grid)


def col_norm(a: np.ndarray) -> np.ndarray:
    peak = np.nanmax(a)
    return a / peak if peak and peak > 0 else a


def slope(t: np.ndarray, y: np.ndarray):
    m = np.isfinite(t) & np.isfinite(y)
    if m.sum() < 4:
        return None
    lr = linregress(t[m], y[m])
    r_p, p_p = pearsonr(t[m], y[m])
    return dict(slope=float(lr.slope), p=float(lr.pvalue), r=float(r_p),
                intercept=float(lr.intercept), n=int(m.sum()))


def analyze(key: str) -> dict:
    mx, my = mouth_center(key)
    g_lo, g_med, g_hi = gonad_radius_um(key, mx, my)

    df = pd.read_csv(f"{key}/final_nomouth_processed.csv").dropna(subset=["r", "real_time"])
    r = df["r"].to_numpy(float) * PIXEL_TO_MICRONS
    t = df["real_time"].to_numpy(float)

    mouth_r = float(np.quantile(r, 0.01))   # inner edge of neuron annulus ~ mouth radius
    r_max = float(np.quantile(r, 0.995))
    r_grid = np.linspace(0.02 * r_max, r_max, N_RGRID)

    t_lo, t_hi = float(t.min()), float(t.max())
    half = WINDOW_FRAC * (t_hi - t_lo)
    t_centers = np.linspace(t_lo + half, t_hi - half, N_WINDOWS)
    split = 0.5 * (mouth_r + g_med)  # inner region = below the mouth-gonad midpoint

    F = np.full((N_WINDOWS, N_RGRID), np.nan)  # raw radial count density (col-norm)
    Nn = np.full((N_WINDOWS, N_RGRID), np.nan)  # areal density (col-norm)
    rows: List[dict] = []
    jac = 2.0 * np.pi * np.maximum(r_grid, 1e-9)
    inner_mask = r_grid < split
    for i, tc in enumerate(t_centers):
        sel = (t >= tc - half) & (t <= tc + half)
        rw = r[sel]
        if rw.size < MIN_SAMPLES:
            continue
        f = kde_on_grid(rw, r_grid, KDE_BW)
        n = f / jac
        F[i] = col_norm(f)
        Nn[i] = col_norm(n)
        # inner-region peaks in raw counts f vs areal n
        def peak_in(arr):
            a = arr[inner_mask]
            if not np.any(np.isfinite(a)):
                return np.nan, np.nan
            pk, _ = find_peaks(np.nan_to_num(a), prominence=0.03)
            idx = np.where(inner_mask)[0]
            cand = idx[pk] if pk.size else idx[[int(np.nanargmax(a))]]
            j = cand[int(np.argmax(arr[cand]))]
            return float(r_grid[j]), float(arr[j])
        f_pk_r, _ = peak_in(F[i])
        n_pk_r, _ = peak_in(Nn[i])
        # amplitudes at fixed mouth-edge location (raw counts and areal), plus inner fraction
        j_edge = int(np.argmin(np.abs(r_grid - mouth_r)))
        rows.append(dict(
            t_center_h=tc, n_samples=int(rw.size),
            inner_peak_r_counts_um=f_pk_r, inner_peak_r_areal_um=n_pk_r,
            f_at_edge=float(F[i, j_edge]), n_at_edge=float(Nn[i, j_edge]),
            frac_inner=float(np.mean(rw < split)),
            has_inner_peak_counts=bool(np.isfinite(f_pk_r)),
        ))
    pt = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8))
    extent = [r_grid[0], r_grid[-1], t_centers[0], t_centers[-1]]

    def draw_heat(ax, M, title):
        im = ax.imshow(np.nan_to_num(M), origin="lower", aspect="auto",
                       extent=extent, cmap="magma", vmin=0, vmax=1)
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.axvline(mouth_r, color="deepskyblue", ls="-", lw=1.6, label=f"mouth edge {mouth_r:.0f}um")
        ax.axvspan(g_lo, g_hi, color="lime", alpha=0.15)
        ax.axvline(g_med, color="lime", ls="--", lw=1.4, label=f"gonad ring {g_med:.0f}um")
        ax.set_xlabel(r"distance from mouth $r$ ($\mu$m)")
        ax.set_ylabel("real time (h)")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=7, framealpha=0.85)

    draw_heat(axes[0], F, f"{key}: raw radial count density $f(r,t)$")
    if len(pt):
        axes[0].scatter(pt["inner_peak_r_counts_um"], pt["t_center_h"], s=14,
                        c="cyan", edgecolors="k", linewidths=0.3, zorder=5)
    draw_heat(axes[1], Nn, f"{key}: areal density $n=f/(2\\pi r)$")
    if len(pt):
        axes[1].scatter(pt["inner_peak_r_areal_um"], pt["t_center_h"], s=14,
                        c="cyan", edgecolors="k", linewidths=0.3, zorder=5)

    ax = axes[2]
    if len(pt):
        ax.plot(pt["t_center_h"], pt["f_at_edge"], "o-", color="C0", label="counts $f$ at mouth edge")
        ax.plot(pt["t_center_h"], pt["n_at_edge"], "s--", color="C3", label="areal $n$ at mouth edge")
        ax.plot(pt["t_center_h"], pt["frac_inner"] / max(pt["frac_inner"].max(), 1e-9),
                "^:", color="C2", alpha=0.8, label="frac cells inner (norm.)")
    ax.set_xlabel("real time (h)")
    ax.set_ylabel("column-normalized amplitude")
    ax.set_title("Inner (mouth-edge) amplitude vs time")
    ax.legend(loc="best", fontsize=8)
    ax.set_ylim(0, 1.05)

    frac_counts_have_inner = float(pt["has_inner_peak_counts"].mean()) if len(pt) else np.nan
    inner_r_counts_med = float(pt["inner_peak_r_counts_um"].median()) if len(pt) else np.nan
    fit_fedge = slope(pt["t_center_h"].to_numpy(), pt["f_at_edge"].to_numpy()) if len(pt) else None
    fit_fin = slope(pt["t_center_h"].to_numpy(), pt["frac_inner"].to_numpy()) if len(pt) else None

    at_mouth = (np.isfinite(inner_r_counts_med) and inner_r_counts_med < split
                and abs(inner_r_counts_med - mouth_r) < 0.5 * (g_med - mouth_r))
    footer = (f"mouth edge={mouth_r:.0f}um | gonad ring={g_med:.0f}um (p5-p95 {g_lo:.0f}-{g_hi:.0f}) | "
              f"inner-peak(counts) med={inner_r_counts_med:.0f}um -> "
              f"{'AT MOUTH EDGE' if at_mouth else 'not at mouth edge'} | "
              f"counts show inner peak in {100*frac_counts_have_inner:.0f}% windows")
    fig.text(0.5, 0.01, footer, ha="center", va="bottom", fontsize=8, family="monospace")
    fig.suptitle(f"{key}: is the inner peak at the mouth (pile-up/death) or the gonads (source)?", y=0.99)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f"homeostasis_inner_peak_check_{key}.pdf")
    fig.savefig(out, dpi=160)
    fig.savefig(out.replace(".pdf", ".png"), dpi=130)
    plt.close(fig)

    print(f"[{key}] mouth_edge={mouth_r:.0f}um gonad={g_med:.0f}um split={split:.0f}um "
          f"inner_peak(counts) med={inner_r_counts_med:.0f}um at_mouth={at_mouth} "
          f"counts_inner_peak_frac={frac_counts_have_inner:.2f}")
    if fit_fedge:
        print(f"        f@edge vs t: {fit_fedge['slope']:+.4f}/h p={fit_fedge['p']:.3f} r={fit_fedge['r']:+.2f}")
    if fit_fin:
        print(f"        frac_inner vs t: {fit_fin['slope']:+.5f}/h p={fit_fin['p']:.3f} r={fit_fin['r']:+.2f}")
    return dict(
        key=key, mouth_edge_um=mouth_r, gonad_ring_um=g_med, gonad_lo_um=g_lo, gonad_hi_um=g_hi,
        split_um=split, inner_peak_counts_med_um=inner_r_counts_med, inner_at_mouth=bool(at_mouth),
        counts_inner_peak_frac=frac_counts_have_inner,
        f_edge_slope_per_h=fit_fedge["slope"] if fit_fedge else np.nan,
        f_edge_p=fit_fedge["p"] if fit_fedge else np.nan,
        frac_inner_slope_per_h=fit_fin["slope"] if fit_fin else np.nan,
        frac_inner_p=fit_fin["p"] if fit_fin else np.nan,
    )


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = [analyze(k) for k in KEYS]
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "homeostasis_inner_peak_check_summary.csv"), index=False)
    print("Wrote", os.path.join(OUT_DIR, "homeostasis_inner_peak_check_summary.csv"))


if __name__ == "__main__":
    main()
