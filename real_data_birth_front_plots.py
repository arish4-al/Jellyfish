#!/usr/bin/env python3
"""
Birth-event front analysis on real tracking data (homeostasis vs regeneration).

Mirrors the observable-births figure layout from birth_fan_adr_particle_sim.py:
  - Top row: scatter of every birth in **real_time (hours)** vs **normalized mouth-centered radius**
    $r / R_{\\rm disk}$ (mouth at $r=0$, rim at $r \\approx R_{\\rm disk}$). For each animal,
    $R_{\\rm disk}$ (px) is inferred as the **median** mouth-to-bulb radial distance using the first
    row per ``track_id`` in the rim CSV (``bulbs.csv`` or ``tentacle_bulbs.csv``). Override with
    ``--disk-radius-px`` to force one radius for all animals (legacy).
  - Bottom row: **incremental** bins: mean and variance of $r/R_{\\rm disk}$ vs bin-center time (h).
    Bin edges are anchored at the homeostasis animal's $t_{\\min}$ with $\\Delta t$ set from its
    span; the same alignment is used for every regen comparison. The variance panel uses **coarser**
    $\\Delta t$ (and omits bins with $<2$ births). Linear fits on the **full** plotted span give
    $v_{\\rm birth} \\approx d\\langle r/R\\rangle/dt$ and $d\\,\\mathrm{var}(r/R)/dt$.

Reads ``<animal>/final_nomouth_processed.csv`` (mouth-centered ``r``, clock ``real_time`` in hours).
Birth = first row per ``track_id``; homeostasis excludes tracks already present at the start.

Outputs (default):
  outputs/birth/real_birth_front_homeostasis_vs_regen1.pdf
  outputs/birth/real_birth_front_homeostasis_vs_regen2.pdf
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import linregress, t as student_t

PIXEL_TO_MICRONS = 0.6239270976616231
TIME_UNIT_LABEL = "h"

AXIS_LABEL_FONTSIZE = 24
TICK_LABEL_FONTSIZE = 20
TITLE_FONTSIZE = 24
LEGEND_FONTSIZE = 10
SCATTER_SIZE_BIRTH = 15  # top-row r/R vs time (many points)
SCATTER_SIZE_BINNED = 50  # incremental mean/var bins
SCATTER_SIZE_DISK = 28  # 2D disk birth positions


def style_birth_plot_axes(ax, *, colorbar=None) -> None:
    """Axis/title 24 pt, tick labels 20 pt; hide top/right spines."""
    ax.xaxis.label.set_fontsize(AXIS_LABEL_FONTSIZE)
    ax.yaxis.label.set_fontsize(AXIS_LABEL_FONTSIZE)
    ax.title.set_fontsize(TITLE_FONTSIZE)
    ax.tick_params(axis="both", which="major", labelsize=TICK_LABEL_FONTSIZE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if colorbar is not None:
        colorbar.ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)
        colorbar.ax.yaxis.label.set_fontsize(AXIS_LABEL_FONTSIZE)


def style_birth_plot_legend(ax, **kwargs) -> None:
    """Legend for line artists only; label color matches line; no frame."""
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    opts = {
        "loc": "best",
        "fontsize": LEGEND_FONTSIZE,
        "frameon": False,
        "handlelength": 0,
        "handletextpad": 0,
    }
    opts.update(kwargs)
    leg = ax.legend(handles, labels, **opts)
    for text, handle in zip(leg.get_texts(), handles):
        try:
            color = handle.get_color()
        except AttributeError:
            color = handle.get_edgecolor()
        if isinstance(color, (list, tuple, np.ndarray)) and len(color):
            color = color[0]
        text.set_color(color)


def finalize_birth_plot_figure(
    fig,
    *,
    rect: Optional[Tuple[float, float, float, float]] = None,
    h_pad: float = 4.0,
    w_pad: float = 4.0,
    pad: float = 2.5,
) -> None:
    """tight_layout with extra padding for large titles/axis labels."""
    tl_kw = {"pad": pad, "h_pad": h_pad, "w_pad": w_pad}
    if rect is not None:
        fig.tight_layout(rect=rect, **tl_kw)
    else:
        fig.tight_layout(**tl_kw)


ANIMAL_CONFIG: Dict[str, dict] = {
    "regen1": {
        "no_mouth": "final_nomouth_processed.csv",
        "mouth": "mouth.csv",
        "bulbs": "bulbs.csv",
        "exclude_initial_births": False,
    },
    "regen2": {
        "no_mouth": "final_nomouth_processed.csv",
        "mouth": "mouth.csv",
        "bulbs": "bulbs.csv",
        "exclude_initial_births": False,
    },
    "homeostasis1": {
        "no_mouth": "final_nomouth_processed.csv",
        "mouth": "mouth.csv",
        "bulbs": "bulbs.csv",
        "exclude_initial_births": True,
    },
    "homeostasis2": {
        "no_mouth": "final_nomouth_processed.csv",
        "mouth": "mouth.csv",
        "bulbs": "tentacle_bulbs.csv",
        "exclude_initial_births": True,
    },
    # Added 2026-12-06: processed from *_results.csv by process_raw_tracks.py (homeostasis3: last
    # frame, 237, dropped; it holds one cell).
    "homeostasis3": {
        "no_mouth": "final_nomouth_processed.csv",
        "mouth": "homeostasis3_mouth.csv",
        "bulbs": "homeostasis3_tentacle_bulbs.csv",
        "exclude_initial_births": True,
    },
    "homeostasis4": {
        "no_mouth": "final_nomouth_processed.csv",
        "mouth": "homeostasis4_mouth.csv",
        "bulbs": "homeostasis4_bulbs.csv",
        "exclude_initial_births": True,
    },
}


def infer_disk_radius_px_from_bulbs(animal: str) -> float:
    """
    Estimate R_disk (px) from bulb positions on the rim: for each bulb track, take the
    earliest time row, compute Euclidean distance from the mouth; return the median of
    those distances (robust if one bulb is off the circle).
    """
    cfg = ANIMAL_CONFIG[animal]
    base = Path(animal)
    mouth = pd.read_csv(base / cfg["mouth"])
    x0 = float(mouth.iloc[0]["x"])
    y0 = float(mouth.iloc[0]["y"])
    bulbs_path = base / str(cfg["bulbs"])
    b = pd.read_csv(bulbs_path)
    need = {"track_id", "t", "x", "y"}
    miss = need.difference(b.columns)
    if miss:
        raise ValueError(f"{bulbs_path} missing columns {sorted(miss)}")
    b = b.sort_values(["track_id", "t"])
    first = b.groupby("track_id", sort=False).first().reset_index()
    x = first["x"].to_numpy(dtype=float)
    y = first["y"].to_numpy(dtype=float)
    r = np.hypot(x - x0, y - y0)
    if r.size == 0:
        raise ValueError(f"No bulb tracks after grouping: {bulbs_path}")
    return float(np.median(r))


def load_processed_tracks(animal: str) -> pd.DataFrame:
    """Load ``final_nomouth_processed.csv`` for one experiment; require ``r`` and ``real_time``."""
    cfg = ANIMAL_CONFIG[animal]
    path = Path(animal) / str(cfg["no_mouth"])
    df = pd.read_csv(path)
    need = {"track_id", "r", "real_time"}
    miss = need.difference(df.columns)
    if miss:
        raise ValueError(f"{path} missing columns {sorted(miss)}")
    out = df.dropna(subset=["r", "real_time"]).copy()
    out["r"] = pd.to_numeric(out["r"], errors="coerce")
    out["real_time"] = pd.to_numeric(out["real_time"], errors="coerce")
    out = out.dropna(subset=["r", "real_time"])
    return out


def first_detection_table(animal: str) -> Tuple[pd.DataFrame, int]:
    """
    First observation per ``track_id`` in clock time (hours).

    Returns (table, n_initial_excluded). Homeostasis drops tracks already present at t_min.
    """
    cfg = ANIMAL_CONFIG[animal]
    df = load_processed_tracks(animal)
    first = (
        df.sort_values(["track_id", "real_time"])
        .groupby("track_id", sort=False)
        .first()
        .reset_index()
    )
    n_excl = 0
    if bool(cfg["exclude_initial_births"]) and not first.empty:
        t0 = float(first["real_time"].min())
        keep = first["real_time"].to_numpy(dtype=float) > (t0 + 1e-9)
        n_excl = int(np.sum(~keep))
        first = first.loc[keep].reset_index(drop=True)
    if first.empty:
        raise ValueError(f"No birth events after filtering: {animal}")
    return first, n_excl


def load_birth_events(
    animal: str,
    disk_radius_px: float,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Returns (birth_time_hours, r_over_R, n_initial_excluded) with r_over_R = r / R_disk
    (mouth at r=0), clipped to [0, 1]. ``r`` and ``R_disk`` are in pixels.
    """
    first, n_excl = first_detection_table(animal)
    t = first["real_time"].to_numpy(dtype=float)
    r_px = first["r"].to_numpy(dtype=float)
    r_over_R = np.clip(r_px / float(disk_radius_px), 0.0, 1.0)
    return t, r_over_R, n_excl


def load_birth_events_disk(
    animal: str,
    disk_radius_px: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Birth times (hours) and positions on the unit disk: $(x/R_{\rm disk}, y/R_{\rm disk})$.

    Mouth at the origin; $r/R_{\rm disk}$ increases toward the rim. Prefers processed
    ``x_norm``/``y_norm`` (already mouth-centered); falls back to polar ``r``, ``theta``.
    """
    first, _ = first_detection_table(animal)
    Rd = float(disk_radius_px)
    if "x_norm" in first.columns and "y_norm" in first.columns:
        dx = pd.to_numeric(first["x_norm"], errors="coerce").to_numpy(dtype=float)
        dy = pd.to_numeric(first["y_norm"], errors="coerce").to_numpy(dtype=float)
        good = np.isfinite(dx) & np.isfinite(dy)
        dx = np.where(good, dx, np.nan)
        dy = np.where(good, dy, np.nan)
        r_px = np.hypot(dx, dy)
        if not np.all(good):
            r_fb = first["r"].to_numpy(dtype=float)
            th_fb = (
                first["theta"].to_numpy(dtype=float)
                if "theta" in first.columns
                else np.zeros_like(r_fb)
            )
            dx = np.where(good, dx, r_fb * np.cos(th_fb))
            dy = np.where(good, dy, r_fb * np.sin(th_fb))
            r_px = np.hypot(dx, dy)
    else:
        r_px = first["r"].to_numpy(dtype=float)
        theta = (
            first["theta"].to_numpy(dtype=float)
            if "theta" in first.columns
            else np.zeros_like(r_px)
        )
        dx = r_px * np.cos(theta)
        dy = r_px * np.sin(theta)
    r_over_R = np.clip(r_px / Rd, 0.0, 1.0)
    theta = np.arctan2(dy, dx)
    x_disk = r_over_R * np.cos(theta)
    y_disk = r_over_R * np.sin(theta)
    t = first["real_time"].to_numpy(dtype=float)
    return t, x_disk, y_disk, r_over_R


def default_incremental_dt(
    homeo_span: float,
    dt_bin: Optional[float],
    dt_bin_var: Optional[float],
) -> Tuple[float, float]:
    """Default mean / variance bin widths from the homeostasis timeline span (hours)."""
    span = max(float(homeo_span), 1e-9)
    dt = float(dt_bin) if dt_bin is not None else span / 100.0
    dt_var = (
        float(dt_bin_var)
        if dt_bin_var is not None
        else max(5.0 * dt, span / 30.0)
    )
    return dt, dt_var


def incremental_radial_moments_shared_bins(
    events: List[Tuple[np.ndarray, np.ndarray]],
    t_bin_min: float,
    t_bin_max: float,
    dt_bin: float,
    *,
    min_count_for_var: int = 2,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Histogram each series into bins ``[t_bin_min, t_bin_max]`` with fixed width ``dt_bin``; return (tau_c, mu, var).

    Bin edges start at ``t_bin_min`` (homeostasis anchor) and extend through ``t_bin_max`` (may include
    later regen-only frames). If a bin has fewer than ``min_count_for_var`` births, ``var`` is NaN.
    """
    t_edges = np.arange(float(t_bin_min), float(t_bin_max) + float(dt_bin), float(dt_bin))
    n_t = len(t_edges) - 1
    tau_c = 0.5 * (t_edges[:-1] + t_edges[1:])
    out: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for t, r_over_R in events:
        mu_y = np.full(n_t, np.nan, dtype=float)
        var_y = np.full(n_t, np.nan, dtype=float)
        for j in range(n_t):
            lo, hi = t_edges[j], t_edges[j + 1]
            if j == 0:
                m = (t >= lo) & (t <= hi)
            else:
                m = (t > lo) & (t <= hi)
            if not np.any(m):
                continue
            rv = r_over_R[m]
            mu_y[j] = float(np.mean(rv))
            if rv.size >= int(min_count_for_var):
                var_y[j] = float(np.var(rv, ddof=0))
        out.append((tau_c, mu_y, var_y))
    return out


def fit_tau_hi_first_n(
    tau: np.ndarray,
    y: np.ndarray,
    tau_lo: float,
    tau_hi: float,
    n_points: int,
) -> float:
    """Largest ``tau`` among the earliest ``n_points`` finite samples (by ``tau``)."""
    m = np.isfinite(y) & (tau > tau_lo) & (tau <= tau_hi)
    idx = np.flatnonzero(m)
    if idx.size == 0:
        return float("nan")
    order = np.argsort(tau[idx])
    idx = idx[order[: min(int(n_points), idx.size)]]
    return float(np.max(tau[idx]))


def incremental_fit_tau_hi(
    tau: np.ndarray,
    y: np.ndarray,
    tau_lo: float,
    tau_hi: float,
    *,
    max_points: int,
) -> float:
    """Upper ``tau`` (inclusive) for the earliest ``max_points`` finite samples, sorted by ``tau``."""
    m = np.isfinite(y) & (tau > tau_lo) & (tau <= tau_hi)
    idx = np.flatnonzero(m)
    if idx.size == 0:
        return float(tau_hi)
    order = np.argsort(tau[idx])
    idx = idx[order[: int(max_points)]]
    return float(tau[idx[-1]])


def _incremental_fit_mask(
    tau: np.ndarray,
    y: np.ndarray,
    tau_lo: float,
    tau_hi: float,
    *,
    max_points: Optional[int] = None,
) -> np.ndarray:
    tau_hi_eff = float(tau_hi)
    if max_points is not None:
        tau_hi_eff = incremental_fit_tau_hi(tau, y, tau_lo, tau_hi, max_points=int(max_points))
    return np.isfinite(y) & (tau > tau_lo) & (tau <= tau_hi_eff)


@dataclass(frozen=True)
class IncrementalSlopeInference:
    """OLS inference for incremental slope (e.g. $d\\,\\mathrm{var}(r/R)/dt$)."""

    slope: float
    slope_se: float
    intercept: float
    n: int
    df: int
    ci_lo: float
    ci_hi: float
    p_slope_ne_zero: float
    pearson_r: float
    pearson_p: float
    r_squared: float
    slope_theory: Optional[float] = None
    p_vs_theory: Optional[float] = None


def incremental_slope(
    tau: np.ndarray,
    y: np.ndarray,
    tau_lo: float,
    tau_hi: float,
    *,
    min_points: int = 4,
    max_points: Optional[int] = None,
) -> Tuple[float, float, Any]:
    """Linear regression of y vs tau on (tau_lo, tau_hi]; return (slope, stderr, LinregressResult or None).

    If ``max_points`` is set, only samples with ``tau`` up to the ``max_points``-th earliest finite
    point are used (requires enough bins before truncation to matter).
    """
    m = _incremental_fit_mask(tau, y, tau_lo, tau_hi, max_points=max_points)
    if np.count_nonzero(m) < int(min_points):
        return float("nan"), float("nan"), None
    lr = linregress(tau[m], y[m])
    se = float(lr.stderr) if lr.stderr is not None else float("nan")
    return float(lr.slope), se, lr


def incremental_slope_inference(
    tau: np.ndarray,
    y: np.ndarray,
    tau_lo: float,
    tau_hi: float,
    *,
    min_points: int = 4,
    max_points: Optional[int] = None,
    slope_theory: Optional[float] = None,
    alpha: float = 0.05,
) -> Optional[IncrementalSlopeInference]:
    """OLS of ``y`` vs ``tau`` with two-sided tests and a ``1-alpha`` CI on the slope.

    - ``p_slope_ne_zero`` / ``pearson_p``: H0 slope = 0 (equals H0 Pearson $\\rho=0$ for OLS).
    - ``pearson_r``: Pearson correlation of ``tau`` vs ``y`` over fit bins.
    - If ``slope_theory`` is set: ``p_vs_theory`` tests H0 slope = ``slope_theory`` (t on ``n-2`` df).
    """
    m = _incremental_fit_mask(tau, y, tau_lo, tau_hi, max_points=max_points)
    n = int(np.count_nonzero(m))
    if n < int(min_points):
        return None
    lr = linregress(tau[m], y[m])
    slope = float(lr.slope)
    intercept = float(lr.intercept)
    se = float(lr.stderr) if lr.stderr is not None else float("nan")
    df = n - 2
    p_slope = float(lr.pvalue) if lr.pvalue is not None else float("nan")
    pearson_r = float(lr.rvalue) if lr.rvalue is not None else float("nan")
    pearson_p = p_slope
    r2 = float(lr.rvalue**2) if lr.rvalue is not None else float("nan")
    if df < 1 or not np.isfinite(se) or se <= 0:
        ci_lo = ci_hi = float("nan")
        p_vs_theory = float("nan") if slope_theory is not None else None
    else:
        t_crit = float(student_t.ppf(1.0 - 0.5 * alpha, df))
        ci_lo = slope - t_crit * se
        ci_hi = slope + t_crit * se
        if slope_theory is not None:
            t_stat = (slope - float(slope_theory)) / se
            p_vs_theory = float(2.0 * student_t.sf(abs(t_stat), df))
        else:
            p_vs_theory = None
    return IncrementalSlopeInference(
        slope=slope,
        slope_se=se,
        intercept=intercept,
        n=n,
        df=df,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        p_slope_ne_zero=p_slope,
        pearson_r=pearson_r,
        pearson_p=pearson_p,
        r_squared=r2,
        slope_theory=slope_theory,
        p_vs_theory=p_vs_theory,
    )


def _format_p_value(p: float) -> str:
    if not np.isfinite(p):
        return "p=—"
    if p < 0.001:
        return "p<0.001"
    return f"p={p:.3f}"


def _format_pearson(inf: IncrementalSlopeInference) -> str:
    if not np.isfinite(inf.pearson_r):
        rho_str = r"$\rho$=—"
    else:
        rho_str = rf"$\rho={inf.pearson_r:.3f}$"
    return f"{rho_str}, {_format_p_value(inf.pearson_p)}"


def _vbirth_unit_tex(unit: str = "h") -> str:
    if unit == "h":
        return r"\ \mathrm{h}^{-1}"
    if unit == "frame":
        return r"\ \mathrm{frame}^{-1}"
    return ""


def format_vbirth_legend(
    label: str, inf: IncrementalSlopeInference, *, unit: str = "h"
) -> str:
    """Legend line for incremental mean slope ($v_{\rm birth}$) with Pearson $\\rho$ on binned $\\tau$."""
    return rf"{label} $v_{{\rm birth}}={inf.slope:.4g}{_vbirth_unit_tex(unit)}$"


def format_vbirth_footer(
    label: str, inf: Optional[IncrementalSlopeInference], *, unit: str = "h"
) -> str:
    if inf is None:
        return rf"{label}: $v_{{\rm birth}}$ fit failed"
    seg = (
        rf"{label}: $v_{{\rm birth}}={inf.slope:.4g}{_vbirth_unit_tex(unit)}$ "
        rf"$[{inf.ci_lo:.3g},{inf.ci_hi:.3g}]$, {_format_pearson(inf)} ($n={inf.n}$ bins)"
    )
    if inf.slope_theory is not None and inf.p_vs_theory is not None:
        seg += rf"; vs theory ${inf.slope_theory:.4g}$: {_format_p_value(inf.p_vs_theory)}"
    return seg


def format_var_slope_legend(label: str, inf: IncrementalSlopeInference) -> str:
    """Legend line for var slope fit with Pearson $\\rho$ on binned $\\tau$."""
    # return rf"{label} $d\sigma^2/dt={inf.slope:.4g}$ ({_format_pearson(inf)}, $n={inf.n}$)"
    return rf"{label} $d\sigma^2/dt={inf.slope:.4g}$"


def format_var_slope_footer(label: str, inf: Optional[IncrementalSlopeInference]) -> str:
    if inf is None:
        return rf"{label}: var slope fit failed"
    seg = (
        rf"{label}: $d\sigma^2/dt={inf.slope:.4g}$ "
        rf"$[{inf.ci_lo:.3g},{inf.ci_hi:.3g}]$, {_format_pearson(inf)} ($n={inf.n}$ bins)"
    )
    if inf.slope_theory is not None and inf.p_vs_theory is not None:
        seg += rf"; vs theory ${inf.slope_theory:.4g}$: {_format_p_value(inf.p_vs_theory)}"
    return seg


def incremental_slope_first_n(
    tau: np.ndarray,
    y: np.ndarray,
    tau_lo: float,
    tau_hi: float,
    n_points: int,
    *,
    min_points: int = 4,
) -> Tuple[float, float, Any, float]:
    """Fit on the first ``n_points`` finite bins; return (slope, stderr, LinregressResult, tau_fit_hi)."""
    tau_fit_hi = fit_tau_hi_first_n(tau, y, tau_lo, tau_hi, n_points)
    if not np.isfinite(tau_fit_hi):
        return float("nan"), float("nan"), None, float("nan")
    slope, se, lr = incremental_slope(tau, y, tau_lo, tau_fit_hi, min_points=min_points)
    return slope, se, lr, tau_fit_hi


def plot_homeo_vs_regen(
    homeo_key: str,
    reg_key: str,
    out_path: Path,
    *,
    disk_radius_px: Optional[float],
    t_bin_min: float,
    dt_bin: float,
    dt_bin_var: float,
) -> dict:
    r_disk_h = float(disk_radius_px) if disk_radius_px is not None else infer_disk_radius_px_from_bulbs(homeo_key)
    r_disk_r = float(disk_radius_px) if disk_radius_px is not None else infer_disk_radius_px_from_bulbs(reg_key)
    t_h, r_h, ex_h = load_birth_events(homeo_key, r_disk_h)
    t_r, r_r, ex_r = load_birth_events(reg_key, r_disk_r)

    t_bin_min = float(t_bin_min)
    t_plot_max = float(max(t_h.max(), t_r.max()))
    span_plot = max(t_plot_max - t_bin_min, 1.0)
    homeo_span = max(float(t_h.max() - t_h.min()), 1.0)

    series = [(t_h, r_h), (t_r, r_r)]
    bins_list = incremental_radial_moments_shared_bins(
        series, t_bin_min, t_plot_max, dt_bin, min_count_for_var=1
    )
    tau_c, mu_h, _var_h_unused = bins_list[0]
    _, mu_r, _var_r_unused = bins_list[1]

    bins_var = incremental_radial_moments_shared_bins(
        series, t_bin_min, t_plot_max, dt_bin_var, min_count_for_var=2
    )
    tau_c_var, _mu_h_u, var_h = bins_var[0]
    _, _mu_r_u, var_r = bins_var[1]

    # Linear fits use the full plotted timeline (homeo-anchored bins through regen extent).
    fit_lo = t_bin_min - 1e-6
    fit_hi = t_plot_max + 1e-6

    inf_mu_h = incremental_slope_inference(tau_c, mu_h, fit_lo, fit_hi)
    inf_mu_r = incremental_slope_inference(tau_c, mu_r, fit_lo, fit_hi)
    v_h = inf_mu_h.slope if inf_mu_h is not None else float("nan")
    v_r = inf_mu_r.slope if inf_mu_r is not None else float("nan")
    vseh = inf_mu_h.slope_se if inf_mu_h is not None else float("nan")
    vser = inf_mu_r.slope_se if inf_mu_r is not None else float("nan")
    inf_var_h = incremental_slope_inference(tau_c_var, var_h, fit_lo, fit_hi)
    inf_var_r = incremental_slope_inference(tau_c_var, var_r, fit_lo, fit_hi)
    dvar_h = inf_var_h.slope if inf_var_h is not None else float("nan")
    dvar_r = inf_var_r.slope if inf_var_r is not None else float("nan")
    dvarseh = inf_var_h.slope_se if inf_var_h is not None else float("nan")
    dvarser = inf_var_r.slope_se if inf_var_r is not None else float("nan")

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5))
    ax0h, ax0r = axes[0, 0], axes[0, 1]
    ax_mu, ax_var = axes[1, 0], axes[1, 1]

    ax0h.scatter(t_h, r_h, s=SCATTER_SIZE_BIRTH, alpha=0.35, c="C0", edgecolors="none")
    ax0h.set_xlim(t_bin_min, t_plot_max)
    ax0h.set_xlabel("time (h)")
    ax0h.set_ylabel(r"$r\,/\,R$ (mouth at $r=0$)")
    ax0h.set_title(f"{homeo_key}: births (n={len(t_h)})")
    ax0h.set_ylim(0.0, 1.02)

    ax0r.scatter(t_r, r_r, s=SCATTER_SIZE_BIRTH, alpha=0.35, c="C1", edgecolors="none")
    ax0r.set_xlim(t_bin_min, t_plot_max)
    ax0r.set_xlabel("time (h)")
    ax0r.set_ylabel(r"$r\,/\,R$ (mouth at $r=0$)")
    ax0r.set_title(f"{reg_key}: births (n={len(t_r)})")
    ax0r.set_ylim(0.0, 1.02)

    good_h = np.isfinite(mu_h)
    good_r = np.isfinite(mu_r)
    ax_mu.scatter(
        tau_c[good_h], mu_h[good_h], s=SCATTER_SIZE_BINNED, alpha=0.7, c="C0", edgecolors="none"
    )
    ax_mu.scatter(
        tau_c[good_r], mu_r[good_r], s=SCATTER_SIZE_BINNED, alpha=0.7, c="C1", edgecolors="none"
    )
    ax_var.scatter(
        tau_c_var[np.isfinite(var_h)], var_h[np.isfinite(var_h)], s=SCATTER_SIZE_BINNED, alpha=0.7, c="C0", edgecolors="none"
    )
    ax_var.scatter(
        tau_c_var[np.isfinite(var_r)], var_r[np.isfinite(var_r)], s=SCATTER_SIZE_BINNED, alpha=0.7, c="C1", edgecolors="none"
    )

    tf = np.linspace(t_bin_min, t_plot_max, max(50, int(span_plot)))
    if inf_mu_h is not None and np.isfinite(v_h):
        ax_mu.plot(
            tf,
            inf_mu_h.intercept + inf_mu_h.slope * tf,
            color="C0",
            lw=2.0,
            ls="-",
            label=format_vbirth_legend(homeo_key, inf_mu_h, unit="h"),
        )
    if inf_mu_r is not None and np.isfinite(v_r):
        ax_mu.plot(
            tf,
            inf_mu_r.intercept + inf_mu_r.slope * tf,
            color="C1",
            lw=2.0,
            ls="-",
            label=format_vbirth_legend(reg_key, inf_mu_r, unit="h"),
        )

    if inf_var_h is not None and np.isfinite(dvar_h):
        ax_var.plot(
            tf,
            inf_var_h.intercept + inf_var_h.slope * tf,
            color="C0",
            lw=2.0,
            ls="-",
            label=format_var_slope_legend(homeo_key, inf_var_h),
        )
    if inf_var_r is not None and np.isfinite(dvar_r):
        ax_var.plot(
            tf,
            inf_var_r.intercept + inf_var_r.slope * tf,
            color="C1",
            lw=2.0,
            ls="-",
            label=format_var_slope_legend(reg_key, inf_var_r),
        )

    ax_mu.set_xlim(t_bin_min, t_plot_max)
    ax_mu.set_xlabel("time bin center (h)")
    ax_mu.set_ylabel(r"mean $(r/R)$ in bin")
    ax_mu.set_title(r"Incremental mean $r/R$")
    style_birth_plot_legend(ax_mu, loc="best")

    ax_var.set_xlim(t_bin_min, t_plot_max)
    ax_var.set_xlabel(rf"time bin center (h), $\Delta t={dt_bin_var:g}$")
    ax_var.set_ylabel(r"var$(r/R)$ in bin")
    ax_var.set_title(r"Incremental var($r/R$)")
    style_birth_plot_legend(ax_var, loc="best")

    fig.suptitle(
        rf"Real births: {homeo_key} vs {reg_key} "
        rf"($R$ px: {homeo_key}={r_disk_h:g}, {reg_key}={r_disk_r:g} from bulbs; "
        rf"bins from {homeo_key} $t_{{\min}}={t_bin_min:g}$; "
        rf"mean $\Delta t={dt_bin:g}$, var $\Delta t={dt_bin_var:g}$ h)",
        y=0.995,
    )
    fig.text(
        0.5,
        0.022,
        format_vbirth_footer(homeo_key, inf_mu_h, unit="h")
        + "  |  "
        + format_vbirth_footer(reg_key, inf_mu_r, unit="h"),
        ha="center",
        va="bottom",
        fontsize=7,
        family="monospace",
        transform=fig.transFigure,
    )
    fig.text(
        0.5,
        0.005,
        format_var_slope_footer(homeo_key, inf_var_h)
        + "  |  "
        + format_var_slope_footer(reg_key, inf_var_r)
        + rf"  (fits {t_bin_min:.0f}–{t_plot_max:.0f} h)",
        ha="center",
        va="bottom",
        fontsize=7,
        family="monospace",
        transform=fig.transFigure,
    )
    for ax in axes.ravel():
        style_birth_plot_axes(ax)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    finalize_birth_plot_figure(fig, rect=(0.0, 0.09, 1.0, 0.96))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return {
        "comparison": f"{homeo_key}_vs_{reg_key}",
        "disk_radius_px_homeo": r_disk_h,
        "disk_radius_px_regen": r_disk_r,
        "disk_radius_override_px": float(disk_radius_px) if disk_radius_px is not None else float("nan"),
        "bin_anchor_t_min": t_bin_min,
        "t_plot_max": t_plot_max,
        "homeo_span_h": homeo_span,
        "dt_bin_h": dt_bin,
        "dt_bin_var_h": dt_bin_var,
        "fit_lo_h": fit_lo,
        "fit_hi_h": fit_hi,
        "span_plot_h": span_plot,
        "v_birth_homeo": v_h,
        "v_birth_se_homeo": vseh,
        "v_birth_p_homeo": inf_mu_h.p_slope_ne_zero if inf_mu_h else float("nan"),
        "v_birth_pearson_r_homeo": inf_mu_h.pearson_r if inf_mu_h else float("nan"),
        "v_birth_pearson_p_homeo": inf_mu_h.pearson_p if inf_mu_h else float("nan"),
        "v_birth_ci_lo_homeo": inf_mu_h.ci_lo if inf_mu_h else float("nan"),
        "v_birth_ci_hi_homeo": inf_mu_h.ci_hi if inf_mu_h else float("nan"),
        "v_birth_n_bins_homeo": inf_mu_h.n if inf_mu_h else 0,
        "dvar_slope_homeo": dvar_h,
        "dvar_slope_se_homeo": dvarseh,
        "dvar_slope_p_homeo": inf_var_h.p_slope_ne_zero if inf_var_h else float("nan"),
        "dvar_pearson_r_homeo": inf_var_h.pearson_r if inf_var_h else float("nan"),
        "dvar_pearson_p_homeo": inf_var_h.pearson_p if inf_var_h else float("nan"),
        "dvar_slope_ci_lo_homeo": inf_var_h.ci_lo if inf_var_h else float("nan"),
        "dvar_slope_ci_hi_homeo": inf_var_h.ci_hi if inf_var_h else float("nan"),
        "dvar_slope_n_bins_homeo": inf_var_h.n if inf_var_h else 0,
        "v_birth_regen": v_r,
        "v_birth_se_regen": vser,
        "v_birth_p_regen": inf_mu_r.p_slope_ne_zero if inf_mu_r else float("nan"),
        "v_birth_pearson_r_regen": inf_mu_r.pearson_r if inf_mu_r else float("nan"),
        "v_birth_pearson_p_regen": inf_mu_r.pearson_p if inf_mu_r else float("nan"),
        "v_birth_ci_lo_regen": inf_mu_r.ci_lo if inf_mu_r else float("nan"),
        "v_birth_ci_hi_regen": inf_mu_r.ci_hi if inf_mu_r else float("nan"),
        "v_birth_n_bins_regen": inf_mu_r.n if inf_mu_r else 0,
        "dvar_slope_regen": dvar_r,
        "dvar_slope_se_regen": dvarser,
        "dvar_slope_p_regen": inf_var_r.p_slope_ne_zero if inf_var_r else float("nan"),
        "dvar_pearson_r_regen": inf_var_r.pearson_r if inf_var_r else float("nan"),
        "dvar_pearson_p_regen": inf_var_r.pearson_p if inf_var_r else float("nan"),
        "dvar_slope_ci_lo_regen": inf_var_r.ci_lo if inf_var_r else float("nan"),
        "dvar_slope_ci_hi_regen": inf_var_r.ci_hi if inf_var_r else float("nan"),
        "dvar_slope_n_bins_regen": inf_var_r.n if inf_var_r else 0,
        "n_birth_homeo": int(len(t_h)),
        "n_birth_regen": int(len(t_r)),
        "n_excl_initial_homeo": ex_h,
        "n_excl_initial_regen": ex_r,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Real-data birth front plots: homeostasis vs regen.")
    ap.add_argument(
        "--disk-radius-px",
        type=float,
        default=None,
        help="If set, use this mouth-centered disk radius (px) for both animals. "
        "Default: infer per animal from the rim CSV (median rim radius).",
    )
    ap.add_argument(
        "--dt-bin",
        dest="dt_bin_frames",
        type=float,
        default=None,
        help="Mean-panel bin width in hours (default: homeostasis span/100).",
    )
    ap.add_argument(
        "--dt-bin-var",
        dest="dt_bin_frames_var",
        type=float,
        default=None,
        help="Variance-panel bin width in hours (default: max(5×mean Δt, homeo span/30); "
        "bins with <2 births omitted).",
    )
    ap.add_argument(
        "--out-dir",
        type=str,
        default="outputs/birth",
        help="Directory for output PDFs.",
    )
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    rows = []

    homeo_key = "homeostasis1"
    r_disk_h = float(args.disk_radius_px) if args.disk_radius_px is not None else infer_disk_radius_px_from_bulbs(homeo_key)
    t_h, _, _ = load_birth_events(homeo_key, r_disk_h)
    t_bin_min = float(t_h.min())
    homeo_span = max(float(t_h.max() - t_h.min()), 1.0)
    dt_bin, dt_bin_var = default_incremental_dt(homeo_span, args.dt_bin_frames, args.dt_bin_frames_var)

    for reg_label, reg_key in (("regen1", "regen1"), ("regen2", "regen2")):
        out_pdf = out_dir / f"real_birth_front_homeostasis_vs_{reg_label}.pdf"
        row = plot_homeo_vs_regen(
            homeo_key,
            reg_key,
            out_pdf,
            disk_radius_px=args.disk_radius_px,
            t_bin_min=t_bin_min,
            dt_bin=dt_bin,
            dt_bin_var=dt_bin_var,
        )
        rows.append(row)
        print("Wrote:", out_pdf)

    csv_path = out_dir / "real_birth_front_summary.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print("Wrote:", csv_path)


if __name__ == "__main__":
    main()
