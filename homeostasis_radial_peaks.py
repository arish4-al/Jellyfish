#!/usr/bin/env python3
r"""
Test the Sec. 9 (birth_fan_adr_derivation) "discrete birth bursts" prediction that
radial density peaks travel inward over time in homeostasis.

Data: <key>/final_nomouth_processed.csv (already mouth-recentered polar coords).
- r  : mouth-centered radius in PIXELS -> converted to microns via PIXEL_TO_MICRONS.
- real_time : gap-corrected time in HOURS.

Standing *areal* neuron density vs distance-from-mouth:
    samples r_i (one per tracked cell-frame present in a time window)
    -> KDE f(r) of the radial coordinate
    -> areal density  n(r) ∝ f(r) / (2π r)   (isotropic annulus Jacobian).
Peaks of n(r) are the "radial density peaks". We slide a window over real_time,
find the peaks per window, and test whether the dominant peak radius decreases
(travels inward) with time via OLS slope + Pearson r.

Outputs (outputs/birth_fan_adr/):
  homeostasis_radial_peaks_<key>.pdf     : heatmap n(r,t) + peak tracks + inner-peak fit
  homeostasis_radial_peaks_<key>.csv     : per-window peak radii (microns) and density stats
  homeostasis_radial_peaks_summary.csv   : cross-animal slope summary
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde, linregress, pearsonr

PIXEL_TO_MICRONS = 0.6239270976616231

OUT_DIR = "outputs/birth_fan_adr"
KEYS = ("homeostasis1", "homeostasis2")

N_WINDOWS = 18          # sliding-window centers along real_time
WINDOW_FRAC = 1.0 / 7.0 # half-width of each window as fraction of the time span
N_RGRID = 400           # radial grid points
KDE_BW = 0.18           # gaussian_kde bandwidth (relative); larger = smoother
R_MIN_FRAC = 0.02       # ignore r below this fraction of r_max (annulus 1/r blowup)
MIN_SAMPLES_PER_WINDOW = 200


@dataclass
class RadialField:
    key: str
    r_grid: np.ndarray         # microns
    t_centers: np.ndarray      # hours
    n_rt: np.ndarray           # (n_t, n_r) column-normalized areal density
    peak_tracks: pd.DataFrame  # per-window peak table


def load_homeo(key: str) -> pd.DataFrame:
    df = pd.read_csv(f"{key}/final_nomouth_processed.csv")
    df = df[["track_id", "t", "r", "theta", "real_time"]].copy()
    df["r_um"] = df["r"].astype(float) * PIXEL_TO_MICRONS
    df = df.dropna(subset=["r_um", "real_time"])
    return df


def areal_density_profile(
    r_samples: np.ndarray, r_grid: np.ndarray, bw: float
) -> np.ndarray:
    """f(r) via KDE, converted to areal density n(r) ∝ f(r)/(2π r), then peak-normalized."""
    if r_samples.size < 5:
        return np.full_like(r_grid, np.nan)
    kde = gaussian_kde(r_samples, bw_method=bw)
    f = kde(r_grid)
    n = f / (2.0 * np.pi * np.maximum(r_grid, 1e-9))
    peak = np.nanmax(n)
    return n / peak if peak > 0 else n


def global_bands(r_grid: np.ndarray, n_rt: np.ndarray) -> Tuple[np.ndarray, float]:
    """Time-averaged areal density peaks (persistent bands) and the valley split radius."""
    prof = np.nanmean(n_rt, axis=0)
    prof = prof / (np.nanmax(prof) or 1.0)
    pk, props = find_peaks(np.nan_to_num(prof), prominence=0.05, distance=N_RGRID // 20)
    if pk.size < 2:
        return r_grid[pk] if pk.size else np.array([]), float(np.median(r_grid))
    # two most prominent bands
    top2 = pk[np.argsort(props["prominences"])[::-1][:2]]
    top2 = np.sort(top2)
    valley = int(top2[0] + np.argmin(prof[top2[0]:top2[1] + 1]))
    return r_grid[np.sort(pk)], float(r_grid[valley])


def _band_peak(r_grid, n, lo, hi) -> Tuple[float, float]:
    """Tallest peak radius/height within [lo, hi); NaN if none."""
    reg = (r_grid >= lo) & (r_grid < hi)
    if not np.any(reg) or not np.any(np.isfinite(n[reg])):
        return float("nan"), float("nan")
    idx = np.where(reg)[0]
    pk, _ = find_peaks(np.nan_to_num(n[idx]), prominence=0.03)
    cand = idx[pk] if pk.size else idx[[int(np.nanargmax(n[idx]))]]
    j = cand[int(np.argmax(n[cand]))]
    return float(r_grid[j]), float(n[j])


def build_field(df: pd.DataFrame, key: str) -> RadialField:
    t = df["real_time"].to_numpy(float)
    r = df["r_um"].to_numpy(float)
    t_lo, t_hi = float(t.min()), float(t.max())
    span = t_hi - t_lo
    half = WINDOW_FRAC * span
    t_centers = np.linspace(t_lo + half, t_hi - half, N_WINDOWS)

    r_max = float(np.quantile(r, 0.995))
    r_min = R_MIN_FRAC * r_max
    r_grid = np.linspace(r_min, r_max, N_RGRID)

    n_rt = np.full((N_WINDOWS, N_RGRID), np.nan)
    win_r: List[np.ndarray] = []
    for i, tc in enumerate(t_centers):
        m = (t >= tc - half) & (t <= tc + half)
        r_win = r[m]
        win_r.append(r_win)
        if r_win.size < MIN_SAMPLES_PER_WINDOW:
            continue
        n_rt[i, :] = areal_density_profile(r_win, r_grid, KDE_BW)

    band_r, r_split = global_bands(r_grid, n_rt)

    rows: List[dict] = []
    for i, tc in enumerate(t_centers):
        n = n_rt[i, :]
        r_win = win_r[i]
        if r_win.size < MIN_SAMPLES_PER_WINDOW or not np.any(np.isfinite(n)):
            continue
        pk, _ = find_peaks(np.nan_to_num(n), prominence=0.05, distance=N_RGRID // 20)
        inner_r, inner_h = _band_peak(r_grid, n, r_grid[0], r_split)
        outer_r, outer_h = _band_peak(r_grid, n, r_split, r_grid[-1] + 1)
        rows.append(
            dict(
                window=i,
                t_center_h=tc,
                n_samples=int(r_win.size),
                n_peaks=int(pk.size),
                inner_band_r_um=inner_r,
                inner_band_h=inner_h,
                outer_band_r_um=outer_r,
                outer_band_h=outer_h,
                r_median_um=float(np.median(r_win)),
                r_p95_um=float(np.quantile(r_win, 0.95)),
            )
        )
    peak_tracks = pd.DataFrame(rows)
    peak_tracks.attrs["r_split"] = r_split
    peak_tracks.attrs["band_r"] = band_r
    return RadialField(key, r_grid, t_centers, n_rt, peak_tracks)


def _slope_report(t: np.ndarray, y: np.ndarray) -> Optional[dict]:
    mask = np.isfinite(t) & np.isfinite(y)
    if int(mask.sum()) < 4:
        return None
    lr = linregress(t[mask], y[mask])
    r_p, p_p = pearsonr(t[mask], y[mask])
    return dict(
        slope=float(lr.slope),
        stderr=float(lr.stderr) if lr.stderr is not None else float("nan"),
        intercept=float(lr.intercept),
        p_value=float(lr.pvalue),
        pearson_r=float(r_p),
        pearson_p=float(p_p),
        n=int(mask.sum()),
    )


def plot_field(field: RadialField, out_path: str) -> dict:
    pt = field.peak_tracks
    r_split = float(pt.attrs.get("r_split", np.nan))
    t = pt["t_center_h"].to_numpy() if len(pt) else np.array([])
    fit_inner = _slope_report(t, pt["inner_band_r_um"].to_numpy()) if len(pt) else None
    fit_outer = _slope_report(t, pt["outer_band_r_um"].to_numpy()) if len(pt) else None
    fit_med = _slope_report(t, pt["r_median_um"].to_numpy()) if len(pt) else None
    fit_p95 = _slope_report(t, pt["r_p95_um"].to_numpy()) if len(pt) else None

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.2))

    ax = axes[0]
    extent = [field.r_grid[0], field.r_grid[-1], field.t_centers[0], field.t_centers[-1]]
    im = ax.imshow(
        np.nan_to_num(field.n_rt), origin="lower", aspect="auto",
        extent=extent, cmap="magma", vmin=0.0, vmax=1.0,
    )
    fig.colorbar(im, ax=ax, label="areal density (column-normalized)")
    if len(pt):
        ax.scatter(pt["inner_band_r_um"], pt["t_center_h"], s=26, c="cyan",
                   edgecolors="k", linewidths=0.4, label="inner band peak", zorder=5)
        ax.scatter(pt["outer_band_r_um"], pt["t_center_h"], s=26, c="white", marker="s",
                   edgecolors="k", linewidths=0.4, label="outer band peak", zorder=5)
    if np.isfinite(r_split):
        ax.axvline(r_split, color="lime", ls=":", lw=1.2, label="band split")
    ax.set_xlabel(r"distance from mouth $r$ ($\mu$m)")
    ax.set_ylabel("real time (h)")
    ax.set_title(f"{field.key}: standing areal density $n(r,t)$")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.85)

    ax = axes[1]
    if len(pt):
        ax.plot(pt["t_center_h"], pt["inner_band_r_um"], "o-", color="C0", label="inner band")
        ax.plot(pt["t_center_h"], pt["outer_band_r_um"], "s-", color="C3", label="outer band")
        ax.plot(pt["t_center_h"], pt["r_median_um"], "^:", color="C2", alpha=0.7, label="median r")
        for fit, color in ((fit_inner, "C0"), (fit_outer, "C3"), (fit_med, "C2")):
            if fit is not None:
                tt = np.array([t.min(), t.max()])
                ax.plot(tt, fit["intercept"] + fit["slope"] * tt, color=color, lw=1.2, alpha=0.5)
    ax.set_xlabel("real time (h)")
    ax.set_ylabel(r"band peak radius ($\mu$m)")
    ax.set_title("Per-band peak radius vs time (inward = negative slope)")
    ax.legend(loc="best", fontsize=8)

    def _fmt(name: str, f: Optional[dict]) -> str:
        if f is None:
            return f"{name}: n/a"
        return (f"{name}: {f['slope']:+.2f} um/h (SE {f['stderr']:.2f}), "
                f"p={f['p_value']:.3f}, r={f['pearson_r']:+.2f}")
    footer = "   |   ".join([
        _fmt("inner band", fit_inner), _fmt("outer band", fit_outer),
        _fmt("median", fit_med), _fmt("p95", fit_p95),
    ])
    fig.text(0.5, 0.005, footer, ha="center", va="bottom", fontsize=8, family="monospace")

    fig.suptitle(
        f"{field.key}: do radial density peaks travel inward? "
        f"(sliding window ±{WINDOW_FRAC:.2f}·span, KDE bw={KDE_BW})",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=160)
    fig.savefig(os.path.splitext(out_path)[0] + ".png", dpi=130)
    plt.close(fig)

    return dict(
        key=field.key,
        r_split_um=r_split,
        slope_inner_um_per_h=fit_inner["slope"] if fit_inner else np.nan,
        p_inner=fit_inner["p_value"] if fit_inner else np.nan,
        pearson_inner=fit_inner["pearson_r"] if fit_inner else np.nan,
        slope_outer_um_per_h=fit_outer["slope"] if fit_outer else np.nan,
        p_outer=fit_outer["p_value"] if fit_outer else np.nan,
        pearson_outer=fit_outer["pearson_r"] if fit_outer else np.nan,
        slope_median_um_per_h=fit_med["slope"] if fit_med else np.nan,
        p_median=fit_med["p_value"] if fit_med else np.nan,
        slope_p95_um_per_h=fit_p95["slope"] if fit_p95 else np.nan,
        p_p95=fit_p95["p_value"] if fit_p95 else np.nan,
        frac_windows_bimodal=float((pt["n_peaks"] >= 2).mean()) if len(pt) else np.nan,
        n_windows=int(len(pt)),
    )


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    summaries: List[dict] = []
    for key in KEYS:
        df = load_homeo(key)
        field = build_field(df, key)
        pdf = os.path.join(OUT_DIR, f"homeostasis_radial_peaks_{key}.pdf")
        csv = os.path.join(OUT_DIR, f"homeostasis_radial_peaks_{key}.csv")
        field.peak_tracks.to_csv(csv, index=False)
        summ = plot_field(field, pdf)
        summaries.append(summ)
        print(f"[{key}] windows={summ['n_windows']} split={summ['r_split_um']:.0f}um  "
              f"inner band slope={summ['slope_inner_um_per_h']:+.2f} um/h "
              f"(p={summ['p_inner']:.3f}, r={summ['pearson_inner']:+.2f}); "
              f"outer band slope={summ['slope_outer_um_per_h']:+.2f} um/h "
              f"(p={summ['p_outer']:.3f}, r={summ['pearson_outer']:+.2f}); "
              f"bimodal frac={summ['frac_windows_bimodal']:.2f}")
        print(f"  wrote {pdf}\n        {csv}")
    pd.DataFrame(summaries).to_csv(os.path.join(OUT_DIR, "homeostasis_radial_peaks_summary.csv"), index=False)
    print("Wrote", os.path.join(OUT_DIR, "homeostasis_radial_peaks_summary.csv"))


if __name__ == "__main__":
    main()
