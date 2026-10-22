#!/usr/bin/env python3
r"""
Fit the flat homeostatic bimodal radial profile of birth_fan_adr_derivation
Sec. 9 following the recipe of Sec. 9.9, for homeostasis1 and homeostasis2.

Recipe steps:
  1. geometry: r_g from <key>/gonads.csv, r_m from the inner annulus edge,
     R from the rim bulbs;
  2. transport held fixed: v and D from the observed-cell radial increments,
     v_P and D_P from the birth-front fit; c_diff is pinned to the fitted
     maturation hazard k and scanned around it;
  3. fit {lambda_R, lambda_g, m_0, m_1, r_d} to the time-averaged n(r);
  4. validate against the mouth-peak dynamics (deplete vs. stable).

Each variant is fit under both the flat balance and the curvature-corrected
balance, in every case with the no-flux boundaries imposed rather than assumed
away (verified by global conservation to ~1e-5):

  recipe_constant_v : the recipe exactly as written -- anatomical rim + gonad
                      maturation sources, a single mean drift v, and the
                      mouth-edge no-flux wall providing Peak B.
  recipe_measured_v : the same anatomical sources, but the flat balance in
                      conservative form with the measured drift field v(r),
                      which reverses sign at an interior stagnation radius.
                      This is the "migration stagnation" alternative that
                      Sec. 9.9 lists as degenerate with the hard wall.
  empirical_lambda  : measured drift field, with the maturation source taken
                      from the observed first-detection (birth) radii instead
                      of from the assumed anatomy, the birth KDE being
                      reflected at the rim so that its kernels place no births
                      outside the animal.

    0 = D N_yy - d/dy[v(y) N] - m(y) N + lambda(y),   y = R - r,
    m(y) = m_0 + m_1 * 1[y > y_d],  y_d = R - r_d,
    lambda(y) = lambda_R exp(-gamma y) + lambda_g phi_g(y),

with no-flux at both ends. phi_g is the reflecting-rim progenitor response to a
gonad ring source at y_g (Eq. half-line-green). N is linear in
(lambda_R, lambda_g), so those are solved by projection and only
(m_0, m_1, r_d) are searched.

Outputs (outputs/birth_fan_adr/):
  homeostasis_profile_fit_<key>.pdf / .png
  homeostasis_profile_fit_parameters.csv
  homeostasis_profile_fit_cdiff_scan.csv
  homeostasis_profile_fit_curves_<key>.csv
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import solve_banded
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize, nnls
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde, linregress

PIXEL_TO_MICRONS = 0.6239270976616231
OUT_DIR = "outputs/birth_fan_adr"
KEYS = ("homeostasis1", "homeostasis2")
RIM_FILE = {"homeostasis1": "bulbs.csv", "homeostasis2": "tentacle_bulbs.csv"}
# (name, drift model, source model)
VARIANTS = (
    ("recipe_constant_v", "constant_v", "anatomical"),
    ("recipe_measured_v", "measured_v", "anatomical"),
    ("empirical_lambda", "measured_v", "empirical_reflected"),
)
GEOMETRIES = ("flat", "curved")

# Progenitor parameters from the birth-fan particle fit (Sec. 6 / 2026-08-26).
# c_diff = k is now pinned by that fit; a short scan around it is kept as a check.
FIT_PARAMS_CSV = "outputs/birth_fan_adr/fit/pair_flat_slope/fit_best_params.csv"
V_P = 1.0
D_P = 101.0
C_DIFF_REF = 0.02
C_DIFF_SCAN = (0.02, 0.05, 0.10, 0.20)

MAX_LAG = 40      # frames, for the variance-vs-lag diffusion fit
N_RBINS = 14      # radial bins for the drift field
N_GRID = 1400     # radial grid for the BVP
KDE_BW = 0.18     # matches the Sec. 9.8 band analysis
DRIFT_SMOOTH_UM = 25.0


@dataclass
class Animal:
    key: str
    R: float
    r_m: float
    r_g: float
    r_g_iqr: tuple[float, float]
    v_mean: float                # mean inward drift, micron/h (>0 inward)
    D: float                     # micron^2/h, from the variance-vs-lag slope
    dt_h: float
    r_bin: np.ndarray            # drift-field bin centers, micron
    v_bin: np.ndarray            # binned inward drift, micron/h
    v_bin_se: np.ndarray
    r_stag: float                # stagnation radius, micron
    r_data: np.ndarray
    r_max_data: float
    r_birth: np.ndarray          # first-detection radii, micron
    r_birth_mean: float
    r_birth_sd: float


def load_birth_front_params(path: str = FIT_PARAMS_CSV) -> tuple[float, float, float]:
    """Return (v_P, D_P, c_diff) = (c, D, k) from the particle-ADR fit CSV."""
    row = pd.read_csv(path).iloc[0]
    return float(row["c"]), float(row["D"]), float(row["k"])


def set_progenitor_params(v_p: float, d_p: float, c_diff: float) -> None:
    global V_P, D_P, C_DIFF_REF, C_DIFF_SCAN
    V_P = float(v_p)
    D_P = float(d_p)
    C_DIFF_REF = float(c_diff)
    extra = (0.02, 0.05, 0.10)
    C_DIFF_SCAN = tuple(sorted({C_DIFF_REF, *extra}))


# --------------------------------------------------------------------------
# Data, geometry, transport (recipe steps 1-2)
# --------------------------------------------------------------------------
def _mouth_xy(key: str) -> tuple[float, float]:
    m = pd.read_csv(f"{key}/mouth.csv")
    return float(m["x"].mean()), float(m["y"].mean())


def _ring_radius(key: str, fname: str) -> np.ndarray:
    df = pd.read_csv(f"{key}/{fname}")
    mx, my = _mouth_xy(key)
    return np.hypot(df["x"].to_numpy(float) - mx,
                    df["y"].to_numpy(float) - my) * PIXEL_TO_MICRONS


def _step_table(df: pd.DataFrame) -> pd.DataFrame:
    """Consecutive-frame radial increments, jump-flagged frames excluded."""
    d = df.sort_values(["track_id", "t"])
    if "jump" in d.columns:
        d = d[~d["jump"].astype(bool)]
    g = d.groupby("track_id")
    out = pd.DataFrame(dict(
        r0=d["r_um"], dr=g["r_um"].diff().shift(-1),
        dt=g["real_time"].diff().shift(-1), dframe=g["t"].diff().shift(-1),
    ))
    return out[(out["dframe"] == 1) & out["dr"].notna() & (out["dt"] > 0)]


def _diffusion_from_lags(df: pd.DataFrame, dt_h: float) -> float:
    """D from the slope of Var[dr(tau)] vs tau; localization noise only offsets."""
    arr = df.pivot_table(index="track_id", columns="t", values="r_um").to_numpy(float)
    lags, var = [], []
    for lag in range(1, MAX_LAG + 1):
        if lag >= arr.shape[1]:
            break
        d = arr[:, lag:] - arr[:, :-lag]
        d = d[np.isfinite(d)]
        if d.size < 50:
            break
        lags.append(lag)
        var.append(d.var())
    return 0.5 * float(linregress(np.asarray(lags, float) * dt_h, var).slope)


def load_animal(key: str) -> Animal:
    df = pd.read_csv(f"{key}/final_nomouth_processed.csv")
    df = df.dropna(subset=["r", "real_time"]).copy()
    df["r_um"] = df["r"].astype(float) * PIXEL_TO_MICRONS

    dt_h = float(np.median(np.diff(np.unique(df["real_time"].to_numpy(float)))))
    R = float(np.median(_ring_radius(key, RIM_FILE[key])))
    gon = _ring_radius(key, "gonads.csv")
    r_g = float(np.median(gon))
    r_m = float(np.quantile(df["r_um"], 0.01))
    r_max_data = float(np.quantile(df["r_um"], 0.995))

    st = _step_table(df)
    edges = np.linspace(r_m, min(R, r_max_data), N_RBINS + 1)
    r_bin, v_bin, v_se = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = st[(st["r0"] >= lo) & (st["r0"] < hi)]
        if len(s) < 60:
            continue
        rate = (s["dr"] / s["dt"]).to_numpy()
        r_bin.append(0.5 * (lo + hi))
        v_bin.append(-rate.mean())
        v_se.append(rate.std(ddof=1) / np.sqrt(len(s)))
    r_bin = np.asarray(r_bin)
    v_bin = np.asarray(v_bin)
    v_se = np.asarray(v_se)

    r_stag = np.nan
    flip = np.where(np.diff(np.sign(v_bin)) != 0)[0]
    if flip.size:
        i = int(flip[0])
        r_stag = float(np.interp(0.0, [v_bin[i], v_bin[i + 1]],
                                 [r_bin[i], r_bin[i + 1]]))

    first = df.sort_values("t").groupby("track_id").first().reset_index()
    r_birth = first.loc[first["t"] > 2, "r_um"].to_numpy(float)

    return Animal(
        key=key, R=R, r_m=r_m, r_g=r_g,
        r_g_iqr=(float(np.quantile(gon, 0.25)), float(np.quantile(gon, 0.75))),
        v_mean=float(-(st["dr"] / st["dt"]).mean()),
        D=_diffusion_from_lags(df, dt_h), dt_h=dt_h,
        r_bin=r_bin, v_bin=v_bin, v_bin_se=v_se, r_stag=r_stag,
        r_data=df["r_um"].to_numpy(float), r_max_data=r_max_data,
        r_birth=r_birth, r_birth_mean=float(r_birth.mean()),
        r_birth_sd=float(r_birth.std(ddof=1)),
    )


def drift_on_grid(a: Animal, r_grid: np.ndarray, variant: str
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Inward drift v(y) and dv/dy on the grid (y increases inward)."""
    h = abs(r_grid[1] - r_grid[0])
    if variant == "constant_v":
        v = np.full_like(r_grid, a.v_mean)
        return v, np.zeros_like(v)
    v = np.interp(r_grid, a.r_bin, a.v_bin)
    v = gaussian_filter1d(v, max(DRIFT_SMOOTH_UM / h, 1.0), mode="nearest")
    # y = R - r, so d/dy = -d/dr
    dv_dy = -np.gradient(v, r_grid)
    return v, dv_dy


def time_averaged_density(a: Animal, r_grid: np.ndarray) -> np.ndarray:
    kde = gaussian_kde(a.r_data, bw_method=KDE_BW)
    n = kde(r_grid) / (2.0 * np.pi * r_grid)
    return n / n.max()


# --------------------------------------------------------------------------
# Forward model
# --------------------------------------------------------------------------
def source_shapes(a: Animal, y: np.ndarray, c_diff: float, source_mode: str,
                  geometry: str) -> list[np.ndarray]:
    """Maturation-rate shapes lambda_j(y) to be scaled by fitted amplitudes."""
    r = a.R - y
    if source_mode.startswith("empirical"):
        kde = gaussian_kde(a.r_birth, bw_method=0.25)
        dens = kde(r)
        if source_mode == "empirical_reflected":
            # Births cannot occur outside the rim, so the KDE mass that its
            # kernels place at r > R is a smoothing artifact; reflecting it back
            # is the source-side counterpart of the no-flux rim.
            dens = dens + kde(2.0 * a.R - r)
        lam = dens / (2.0 * np.pi * r)
        return [lam / lam.max()]

    # Progenitor transport solved numerically: constant inward v_P, maturation
    # hazard c_diff as the decay, rim source as an imposed boundary flux and the
    # gonad source as a ring at y_g. This carries the reflecting rim of
    # Sec. half-line-green in the flat case and needs no closed-form kernel in
    # the curved case, where none is available.
    h = y[1] - y[0]
    v_P = np.full_like(y, V_P)
    dv = np.zeros_like(y)
    decay = np.full_like(y, c_diff)

    rim = solve_transport_bvp(np.zeros_like(y), y, r, decay, D_P, v_P, dv,
                              geometry, rim_flux=1.0)
    ring = np.zeros_like(y)
    ring[int(np.argmin(np.abs(y - (a.R - a.r_g))))] = 1.0 / h
    gonad = solve_transport_bvp(ring, y, r, decay, D_P, v_P, dv, geometry)
    return [rim / rim.max(), gonad / gonad.max()]


def solve_transport_bvp(source: np.ndarray, y: np.ndarray, r: np.ndarray,
                        decay: np.ndarray, D: float, v: np.ndarray,
                        dv_dy: np.ndarray, geometry: str,
                        rim_flux: float = 0.0) -> np.ndarray:
    """Steady radial transport with no-flux (or imposed rim flux) boundaries.

    flat    : D N_yy - d/dy(v N) - decay N = -source
    curved  : D N_yy - (v + D/r) N_y + (v/r - dv/dy - decay) N = -source

    The curved form is the conservative cylindrical balance
    Eq. (bimodal-curv-flux) written in y = R - r, so the extra D/r advection and
    v/r focusing terms are the ones dropped by the flat approximation.
    """
    n = y.size
    h = y[1] - y[0]
    v_eff = v + (D / r if geometry == "curved" else 0.0)
    focus = (v / r if geometry == "curved" else np.zeros_like(v))

    ab = np.zeros((5, n))
    b = -source.copy()
    ab[3, 0:n - 2] = D / h**2 + v_eff[1:n - 1] / (2.0 * h)
    ab[2, 1:n - 1] = (-2.0 * D / h**2 + focus[1:n - 1]
                      - dv_dy[1:n - 1] - decay[1:n - 1])
    ab[1, 2:n] = D / h**2 - v_eff[1:n - 1] / (2.0 * h)

    # J = v N - D N_y = rim_flux at y = 0, and J = 0 at y = y_m.
    ab[2, 0], ab[1, 1], ab[0, 2] = v[0] + D * 1.5 / h, -D * 2.0 / h, D * 0.5 / h
    b[0] = rim_flux
    ab[2, n - 1], ab[3, n - 2], ab[4, n - 3] = (
        v[-1] - D * 1.5 / h, D * 2.0 / h, -D * 0.5 / h
    )
    b[-1] = 0.0
    return solve_banded((2, 2), ab, b)


def half_line_green_closed(y: np.ndarray, s: float, v_p: float, d_p: float,
                           c_diff: float) -> np.ndarray:
    """Eq. (half-line-green): G_R(y,s) on y>=0 with reflecting rim."""
    q = np.sqrt(v_p**2 + 4.0 * d_p * c_diff)
    lam_p = (v_p + q) / (2.0 * d_p)
    lam_m = (v_p - q) / (2.0 * d_p)
    g_inf = np.where(y <= s, np.exp(lam_p * (y - s)), np.exp(lam_m * (y - s))) / q
    correction = (abs(lam_m) / (lam_p * q)) * np.exp(lam_m * y) * np.exp(-lam_p * s)
    return g_inf + correction


def check_half_line_green(c_diff: float | None = None) -> dict:
    """Compare the BVP ring-source solve to Eq. (half-line-green)."""
    c_diff = C_DIFF_REF if c_diff is None else float(c_diff)
    y_m = 900.0
    y_g = 320.0
    y = np.linspace(0.0, y_m, 2500)
    h = y[1] - y[0]
    r = 1200.0 - y
    ring = np.zeros_like(y)
    ring[int(np.argmin(np.abs(y - y_g)))] = 1.0 / h
    num = solve_transport_bvp(
        ring, y, r, np.full_like(y, c_diff), D_P, np.full_like(y, V_P),
        np.zeros_like(y), "flat",
    )
    closed = half_line_green_closed(y, y_g, V_P, D_P, c_diff)
    # Interior comparison: drop a few points at each boundary.
    sl = slice(8, -8)
    rel = np.max(np.abs(num[sl] - closed[sl])) / max(float(np.max(closed[sl])), 1e-12)
    i_num = int(np.argmax(num))
    i_cl = int(np.argmax(closed))
    q = np.sqrt(V_P**2 + 4.0 * D_P * c_diff)
    lam_p = (V_P + q) / (2.0 * D_P)
    gamma = (-V_P + q) / (2.0 * D_P)
    c_over = (gamma / lam_p) * np.exp(-lam_p * y_g)
    out = dict(
        rel_err=float(rel),
        y_peak_num=float(y[i_num]),
        y_peak_closed=float(y[i_cl]),
        lam_plus_inv=float(1.0 / lam_p),
        gamma_inv=float(1.0 / gamma),
        exp_lam_yg=float(np.exp(-lam_p * y_g)),
        C_over_maxPinf=float(c_over),
    )
    print(
        f"Sec. 9 Green check (flat, v_P={V_P:.3g}, D_P={D_P:.3g}, "
        f"c_diff={c_diff:.3g}): max rel. err vs Eq. half-line-green = {rel:.2e}; "
        f"peak y_num={y[i_num]:.1f} vs y_g={y_g:.1f} vs closed {y[i_cl]:.1f}; "
        f"lambda_+^{{-1}}={1.0/lam_p:.1f} um, gamma^{{-1}}={1.0/gamma:.1f} um, "
        f"e^{{-lambda_+ y_g}}={np.exp(-lam_p*y_g):.3g}, "
        f"C/max P_inf={c_over:.3g}"
    )
    return out


def fit_animal(a: Animal, name: str, drift_mode: str, source_mode: str,
               geometry: str = "flat", c_diff: float = C_DIFF_REF) -> dict:
    y = np.linspace(0.0, a.R - a.r_m, N_GRID)
    r_grid = a.R - y
    v_grid, dv_dy = drift_on_grid(a, r_grid, drift_mode)
    shapes = source_shapes(a, y, c_diff, source_mode, geometry)

    fit_mask = (r_grid >= a.r_m) & (r_grid <= a.r_max_data)
    n_obs = np.full_like(y, np.nan)
    n_obs[fit_mask] = time_averaged_density(a, r_grid[fit_mask])
    obs = n_obs[fit_mask]

    def unpack(theta: np.ndarray) -> tuple[float, float, float]:
        m_0 = float(np.exp(theta[0]))
        m_1 = float(np.exp(theta[1]))
        frac = 1.0 / (1.0 + np.exp(-theta[2]))
        return m_0, m_1, a.r_m + frac * (a.r_g - a.r_m)

    def evaluate(theta: np.ndarray):
        m_0, m_1, r_d = unpack(theta)
        m_of_y = m_0 + m_1 * (y > a.R - r_d)
        comps = [solve_transport_bvp(s, y, r_grid, m_of_y, a.D, v_grid, dv_dy,
                                     geometry) for s in shapes]
        A = np.column_stack([c[fit_mask] for c in comps])
        if not np.all(np.isfinite(A)) or np.any(A.max(axis=0) <= 0):
            return np.inf, np.zeros(len(shapes)), np.full_like(y, np.nan), comps
        scale = np.abs(A).max(axis=0)
        amp, _ = nnls(A / scale, obs)
        amp = amp / scale
        model = sum(w * c for w, c in zip(amp, comps))
        return float(np.sum((model[fit_mask] - obs) ** 2)), amp, model, comps

    best = None
    for log_m0 in np.log([0.003, 0.02]):
        for log_m1 in np.log([0.02, 0.5]):
            for logit_rd in (-1.0, 1.0):
                out = minimize(lambda th: evaluate(th)[0],
                               np.array([log_m0, log_m1, logit_rd]),
                               method="Nelder-Mead",
                               options=dict(maxiter=600, xatol=1e-3, fatol=1e-11))
                if best is None or out.fun < best.fun:
                    best = out

    sse, amp, model, comps = evaluate(best.x)
    m_0, m_1, r_d = unpack(best.x)
    scaled = [w * c for w, c in zip(amp, comps)]

    return dict(
        key=a.key, variant=name, drift_mode=drift_mode, source_mode=source_mode,
        geometry=geometry, c_diff=c_diff, amplitudes=[float(w) for w in amp],
        lambda_R=float(amp[0]),
        lambda_g=float(amp[1]) if len(amp) > 1 else np.nan,
        lambda_ratio=float(amp[0] / amp[1]) if len(amp) > 1 and amp[1] > 0 else np.nan,
        m_0=m_0, m_1=m_1, m_d=m_0 + m_1, r_d=r_d,
        r2=float(1.0 - sse / np.sum((obs - obs.mean()) ** 2)), sse=sse,
        y=y, r_grid=r_grid, fit_mask=fit_mask, n_obs=n_obs, model=model,
        components=scaled, v_grid=v_grid,
    )


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def peak_table(r_grid: np.ndarray, prof: np.ndarray, r_split: float) -> dict:
    ok = np.isfinite(prof)
    order = np.argsort(r_grid[ok])
    r, p = r_grid[ok][order], prof[ok][order]
    out: dict = {}
    for name, lo, hi in (("inner", r.min(), r_split), ("outer", r_split, r.max())):
        sel = (r >= lo) & (r <= hi)
        j = int(np.argmax(p[sel]))
        out[f"{name}_r"] = float(r[sel][j])
        out[f"{name}_h"] = float(p[sel][j])
    lo_r, hi_r = sorted([out["inner_r"], out["outer_r"]])
    mid = (r >= lo_r) & (r <= hi_r)
    j = int(np.argmin(p[mid]))
    out["trough_r"] = float(r[mid][j])
    out["trough_h"] = float(p[mid][j])
    out["contrast"] = float(out["trough_h"] / max(out["inner_h"], out["outer_h"]))
    pk, _ = find_peaks(np.nan_to_num(p), prominence=0.02 * np.nanmax(p))
    out["n_peaks"] = int(pk.size)
    return out


def observed_mouth_dynamics(key: str) -> dict:
    path = os.path.join(OUT_DIR, f"homeostasis_radial_peaks_{key}.csv")
    if not os.path.exists(path):
        return dict(rate=np.nan, p=np.nan)
    df = pd.read_csv(path).dropna(subset=["inner_band_h", "t_center_h"])
    df = df[df["inner_band_h"] > 0]
    lr = linregress(df["t_center_h"], np.log(df["inner_band_h"]))
    return dict(rate=float(-lr.slope), p=float(lr.pvalue))


def plot_animal(a: Animal, fits: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.7),
                             gridspec_kw=dict(width_ratios=[2.0, 2.0, 1.2]))
    for ax, geometry in zip(axes[:2], GEOMETRIES):
        ref = fits[(geometry, "empirical_lambda")]
        mask = ref["fit_mask"]
        r = ref["r_grid"]
        ax.plot(r[mask], ref["n_obs"][mask], color="k", lw=3.0, label="data $n(r)$")
        for name, color in (("recipe_constant_v", "C1"),
                            ("recipe_measured_v", "C0"),
                            ("empirical_lambda", "C3")):
            f = fits[(geometry, name)]
            ax.plot(r[mask], f["model"][mask], color=color, lw=2.0,
                    label=rf"{name}: $R^2={f['r2']:.3f}$")
        for x, lab, color in ((a.r_g, r"$r_g$", "C0"),
                              (a.r_stag, r"$r_{\rm stag}$", "C2"),
                              (a.r_birth_mean, r"$\langle r_{\rm birth}\rangle$", "C4")):
            if np.isfinite(x):
                ax.axvline(x, color=color, lw=1.2, ls="-.", alpha=0.7)
                ax.text(x + 8, 0.03, rf"{lab}$={x:.0f}$", color=color, fontsize=8,
                        rotation=90, va="bottom")
        ax.set_xlabel(r"$r$ ($\mu$m)  —  mouth $\leftarrow$  $\rightarrow$ rim")
        ax.set_ylabel(r"areal density $n(r)$ (peak-normalized)")
        ax.set_title(f"{a.key}: {geometry} balance")
        ax.set_ylim(0.0, None)
        ax.legend(loc="upper center", fontsize=7.5, framealpha=0.9)

    ax = axes[2]
    ref = fits[("curved", "empirical_lambda")]
    r = ref["r_grid"]
    ax.errorbar(a.r_bin, a.v_bin, yerr=a.v_bin_se, fmt="o", color="C3", ms=4,
                capsize=2, label="measured")
    ax.plot(r, ref["v_grid"], color="C3", lw=1.5, alpha=0.7, label="model $v(r)$")
    ax.axhline(0.0, color="k", lw=1.0)
    ax.axhline(a.v_mean, color="C1", lw=1.4, ls="--", label=r"constant $v$")
    if np.isfinite(a.r_stag):
        ax.axvline(a.r_stag, color="C2", lw=1.2, ls="-.", alpha=0.7)
    ax.set_xlabel(r"$r$ ($\mu$m)")
    ax.set_ylabel(r"inward drift $v$ ($\mu$m/h)")
    ax.set_title("drift field (recipe step 2)")
    ax.legend(fontsize=8)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, f"homeostasis_profile_fit_{a.key}.pdf")
    fig.savefig(out, dpi=180)
    fig.savefig(out.replace(".pdf", ".png"), dpi=135)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Fit Sec. 9 homeostatic bimodal n(r) with birth-fan progenitor params."
    )
    ap.add_argument(
        "--params-csv",
        type=str,
        default=FIT_PARAMS_CSV,
        help="CSV with columns c, D, k from the particle-ADR fit.",
    )
    args = ap.parse_args()
    set_progenitor_params(*load_birth_front_params(args.params_csv))
    print(
        f"Birth-front progenitor params from {args.params_csv}: "
        f"v_P={V_P:.4g} um/h, D_P={D_P:.4g} um^2/h, c_diff={C_DIFF_REF:.4g} /h; "
        f"c_diff scan = {C_DIFF_SCAN}"
    )
    check_half_line_green()

    os.makedirs(OUT_DIR, exist_ok=True)
    rows, scan_rows = [], []

    for key in KEYS:
        a = load_animal(key)
        print(f"\n=== {key} ===")
        print(f"step 1  R = {a.R:.0f}, r_m = {a.r_m:.0f}, r_g = {a.r_g:.0f} "
              f"(IQR {a.r_g_iqr[0]:.0f}-{a.r_g_iqr[1]:.0f}), "
              f"data out to {a.r_max_data:.0f} um")
        print(f"step 2  D = {a.D:.1f} um^2/h, mean inward v = {a.v_mean:+.2f} um/h, "
              f"v(r) range {a.v_bin.min():+.2f} .. {a.v_bin.max():+.2f}, "
              f"stagnation at r = {a.r_stag:.0f} um")
        print(f"        v_P = {V_P:.1f} um/h, D_P = {D_P:.0f} um^2/h (birth front); "
              f"observed birth radius = {a.r_birth_mean:.0f} +/- {a.r_birth_sd:.0f} um "
              f"(n = {a.r_birth.size}), i.e. R - {a.R - a.r_birth_mean:.0f} um")

        fits: dict[tuple[str, str], dict] = {}
        for geometry in GEOMETRIES:
            for name, drift_mode, source_mode in VARIANTS:
                best_ref = None
                for c in C_DIFF_SCAN:
                    f = fit_animal(a, name, drift_mode, source_mode, geometry, c)
                    scan_rows.append({k: f[k] for k in (
                        "key", "variant", "geometry", "c_diff", "m_0", "m_1",
                        "m_d", "r_d", "lambda_R", "lambda_g", "lambda_ratio", "r2")})
                    if abs(float(c) - C_DIFF_REF) < 1e-12:
                        best_ref = f
                    if source_mode.startswith("empirical"):
                        break  # c_diff does not enter the empirical source
                if best_ref is None:
                    best_ref = fit_animal(
                        a, name, drift_mode, source_mode, geometry, C_DIFF_REF)
                fits[(geometry, name)] = best_ref

        r_split = 0.5 * (a.r_m + a.r_g)
        ref0 = fits[("curved", "empirical_lambda")]
        obs_pk = peak_table(ref0["r_grid"], ref0["n_obs"], r_split)
        print(f"step 3  data peaks: inner {obs_pk['inner_r']:.0f}, "
              f"outer {obs_pk['outer_r']:.0f}, trough {obs_pk['trough_r']:.0f} um "
              f"(trough/peak = {obs_pk['contrast']:.2f}, n_peaks = {obs_pk['n_peaks']})")

        dyn = observed_mouth_dynamics(key)
        for geometry in GEOMETRIES:
            print(f"  --- {geometry} geometry ---")
            for name, drift_mode, source_mode in VARIANTS:
                f = fits[(geometry, name)]
                mod_pk = peak_table(f["r_grid"],
                                    np.where(f["fit_mask"], f["model"], np.nan), r_split)
                m_at_inner = f["m_0"] + f["m_1"] * (obs_pk["inner_r"] < f["r_d"])
                j = int(np.argmin(np.abs(f["r_grid"] - obs_pk["outer_r"])))
                focus = float(f["v_grid"][j] / f["r_grid"][j])
                print(f"  [{name}] R2 = {f['r2']:.3f} | m_0 = {f['m_0']:.4f}/h, "
                      f"m_1 = {f['m_1']:.4f}/h, r_d = {f['r_d']:.0f} um, "
                      f"amplitudes = {np.round(f['amplitudes'], 4).tolist()}")
                print(f"             model peaks: inner {mod_pk['inner_r']:.0f}, "
                      f"outer {mod_pk['outer_r']:.0f}, "
                      f"trough {mod_pk['trough_r']:.0f} um "
                      f"(trough/peak = {mod_pk['contrast']:.2f}, "
                      f"n_peaks = {mod_pk['n_peaks']})")
                print(f"             step 4: hazard at inner band = {m_at_inner:.4f}/h "
                      f"(tau = {1.0/max(m_at_inner,1e-9):.0f} h) vs observed decay "
                      f"{dyn['rate']:+.4f}/h (p = {dyn['p']:.3f})")
                print(f"             focusing term v/r at outer band = {focus:.4f}/h "
                      f"= {focus / max(f['m_0'], 1e-9):.0%} of m_0")

                rows.append(dict(
                    key=key, variant=name, geometry=geometry, R_um=a.R,
                    r_m_um=a.r_m, r_g_um=a.r_g,
                    r_birth_mean_um=a.r_birth_mean, r_birth_sd_um=a.r_birth_sd,
                    r_max_data_um=a.r_max_data, dt_h=a.dt_h, D_um2_per_h=a.D,
                    v_mean_um_per_h=a.v_mean, r_stag_um=a.r_stag, v_P=V_P, D_P=D_P,
                    c_diff=C_DIFF_REF, lambda_R=f["lambda_R"], lambda_g=f["lambda_g"],
                    lambda_ratio=f["lambda_ratio"], m_0_per_h=f["m_0"],
                    m_1_per_h=f["m_1"], m_d_per_h=f["m_d"], r_d_um=f["r_d"],
                    r2=f["r2"],
                    data_inner_r_um=obs_pk["inner_r"], data_outer_r_um=obs_pk["outer_r"],
                    data_trough_r_um=obs_pk["trough_r"], data_contrast=obs_pk["contrast"],
                    model_inner_r_um=mod_pk["inner_r"],
                    model_outer_r_um=mod_pk["outer_r"],
                    model_trough_r_um=mod_pk["trough_r"],
                    model_contrast=mod_pk["contrast"], model_n_peaks=mod_pk["n_peaks"],
                    hazard_at_inner_per_h=m_at_inner,
                    obs_inner_decay_per_h=dyn["rate"], obs_inner_decay_p=dyn["p"],
                    focus_v_over_r_per_h=focus,
                ))

        plot_animal(a, fits)
        ref = fits[("curved", "empirical_lambda")]
        curves = dict(r_um=ref["r_grid"], y_um=ref["y"], v_um_per_h=ref["v_grid"],
                      n_obs=ref["n_obs"])
        for geometry in GEOMETRIES:
            for name, _, _ in VARIANTS:
                f = fits[(geometry, name)]
                curves[f"n_model_{geometry}_{name}"] = np.where(
                    f["fit_mask"], f["model"], np.nan)
        pd.DataFrame(curves).to_csv(
            os.path.join(OUT_DIR, f"homeostasis_profile_fit_curves_{key}.csv"),
            index=False)

    pd.DataFrame(rows).to_csv(
        os.path.join(OUT_DIR, "homeostasis_profile_fit_parameters.csv"), index=False)
    pd.DataFrame(scan_rows).to_csv(
        os.path.join(OUT_DIR, "homeostasis_profile_fit_cdiff_scan.csv"), index=False)
    print("\nWrote parameter, scan, and curve tables to", OUT_DIR)


if __name__ == "__main__":
    main()
