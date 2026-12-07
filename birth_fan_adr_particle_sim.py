#!/usr/bin/env python3
r"""
Particle (individual progenitor) simulation for the birth-fan ADR reduction in
birth_fan_adr_derivation.tex.

- y = R - r is inward distance from the outer boundary (y = 0 at the rim).
- Flat mode: dY = c dt + sqrt(2D) dW (u_t = D u_yy - c u_y - k u + S δ(y)); reflect at
  y=0 (rim) and at y = R_disk - r_mouth (mouth edge, not the geometric center).
- Curvature mode: Itô drift μ(y) = c - D/(R_disk - y) (tex eq. ito-y), same diffusion
  and scalar maturation hazard k; same reflecting boundaries. The areal PDE coefficient
  c + D/(R-y) is not this drift (tex eq. ito-wrong). WKB / frozen-front helpers stay
  on that plus-sign expansion of P.
- Source at y = 0: Poisson injection with rate S(t).

Homeostasis figure (flat): trajectories, last-30-snapshot $\hat u(y,t)$ (counts$/\Delta y$), exp fit,
and flat analytical $u_{\rm ss}$. Curvature figures remain in code but are skipped by default CLI
(``--include-curvature`` to regenerate them).

Regeneration (flat): SS burn to $t=T_1$, then elevated $S_1$ on $[0,T_{\rm regen}]$ with snapshots,
trajectories, and flat step-response theory.

Observable births (flat): late-SS vs regeneration $r$--$t$ scatters; lower row **incremental**
mean/variance in time bins with linear fits (ADR reference curves on those panels are optional;
``--show-incremental-theory``). One shared flat SS+regen simulation feeds the regeneration and birth
PDFs when ``main`` runs both (avoids duplicate burn).

Maturation / observable births: optional ``--birth-align-replicates`` pools extra independent runs
for the regeneration incremental panels only (late SS uses replicate 0).
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.optimize import curve_fit
from scipy.stats import linregress
from numba import njit

from real_data_birth_front_plots import (
    default_incremental_dt,
    format_var_slope_footer,
    format_var_slope_legend,
    format_vbirth_footer,
    format_vbirth_legend,
    incremental_radial_moments_shared_bins,
    incremental_slope_inference,
    finalize_birth_plot_figure,
    SCATTER_SIZE_BIRTH,
    SCATTER_SIZE_BINNED,
    style_birth_plot_axes,
    style_birth_plot_legend,
)

MaturationLog = List[Tuple[float, float, float]]


@dataclass
class FlatSsRegenSim:
    """One flat homeostasis burn through $T_1$ plus regeneration segment (shared by regen + birth figures)."""

    parts: List[TrackedParticle]
    y_cent: np.ndarray
    H: np.ndarray
    mat_ss: MaturationLog
    mat_reg: MaturationLog
    snap_reg: np.ndarray


@dataclass
class Params:
    D: float = 194.0  # µm^2 / h (fit 2026-08-26)
    c: float = 1.00  # inward drift during homeostasis (SS), µm/h
    c1: float = 5.89  # inward drift during regeneration (post-switch), µm/h
    k: float = 0.028  # maturation hazard, 1/h
    R: float = 1.0
    S0: float = 2.57  # progenitor injection rate, 1/h
    S1: float = 3.02  # regeneration injection rate, 1/h
    # Disk radius (µm). Histogram y_max is a rim layer; particles still traverse the disk.
    R_disk: float = 1227.0
    # Mouth-edge radius (µm). Inner reflecting wall is r = r_mouth, not r = 0.
    r_mouth: float = 220.0
    a0: float = 0.0  # maturation delay (h): hazard is 0 until age a0, then k
    k1: float = 0.0  # regen maturation hazard, 1/h; 0 means use k
    a0_1: float = -1.0  # regen maturation delay (h), for every progenitor after ablation; <0 means use a0
    beta: float = 0.0  # µm. Inward speed is v/(1+beta*rho_N); 0 turns the coupling off.
    gamma: float = 0.0  # µm². Source is S/(1+gamma*rho); rho is neurons per µm² on occupied rings.
    m_n: float = 0.02  # neuron removal, 1/h. Used only when beta>0 or gamma>0. Not fitted.
    f_surv: float = 1.0  # fraction of hidden progenitors that survive ablation (each kept independently)
    sigma: float = 0.0  # µm. Exclusion radius of the neuron-agent model (simulate_births_neurons*); 0 = off
    n_stages: int = 1  # maturation stages, each at hazard n_stages*k: Erlang age (mean 1/k, CV 1/sqrt(n)); 1 = old model
    # Niche filling: maturation hazard k (1+alpha_n) / (1 + alpha_n N/n_target), N = total neuron count
    # in the disk (no positions). Homeostasis loses neurons at S0/n_target each (N holds at n_target);
    # ablation sets N = 0 and regeneration loses them at m_n_regen. alpha_n = 0 turns it off.
    alpha_n: float = 0.0
    n_target: float = 241.6  # observed mean homeostasis neuron count per frame
    m_n_regen: float = 3.5e-4  # measured pooled regen neuron loss, 1/h (neuron_loss_profile.csv)


# Clock time in hours (same units as processed ``real_time``).
T_HOMEOSTASIS_END = 200.0  # SS burn + observation window
T_REGEN_POST_SS = 120.0  # regeneration segment length after SS (S1, c1 phase)
T_SS_LATE_START = 80.0  # late-SS maturation window [T_SS_LATE_START, T_HOMEOSTASIS_END]
SIM_DT = 0.05  # Euler–Maruyama step (h)


def gamma_flat(c: float, D: float, k: float) -> float:
    disc = c * c + 4.0 * D * k
    return (-c + np.sqrt(disc)) / (2.0 * D)


def amplitude_flat(S0: float, c: float, D: float, gam: float) -> float:
    return S0 / (c + D * gam)


def u_steady_flat(y: np.ndarray, S0: float, c: float, D: float, k: float) -> np.ndarray:
    gam = gamma_flat(c, D, k)
    A = amplitude_flat(S0, c, D, gam)
    return A * np.exp(-gam * y)


def ito_drift_y(speed, D: float, r):
    """Itô drift of the inward coordinate Y = R - r (tex eq. ito-y, eq. ito-N-y).

    ``speed`` is the inward biological speed (v_P, or v(r) for observed neurons).
    ``r`` is the radial coordinate and must already be floored at the mouth edge.
    Returns ``v - D/r``.

    The coefficient of ``-P_y`` in the expanded areal PDE is ``v + D/r``. That is
    not this drift; the two differ by ``2D/r``. Killing stays a separate scalar hazard.
    """
    r_arr = np.asarray(r, dtype=float)
    if np.any(r_arr <= 0.0):
        raise ValueError("ito_drift_y requires r > 0; floor at r_mouth before calling")
    out = np.asarray(speed, dtype=float) - float(D) / r_arr
    if out.ndim == 0:
        return float(out)
    return out


def gamma_curv_at_r(r: float, c: float, D: float, k: float) -> float:
    """Areal WKB exponent (tex eq. gamma-curv). Plus-sign PDE expansion, not the Itô drift."""
    disc = (c - D / r) ** 2 + 4.0 * D * k
    return (-(c + D / r) + np.sqrt(max(float(disc), 0.0))) / (2.0 * D)


def amplitude_curv_wkb(S0: float, R_disk: float, c: float, D: float, k: float) -> float:
    """
    Rim flux matching for u_ss^curv ≈ A * shape(y) with shape(0)=1 (tex eq. curv-wkb-ss):
    J_y(0) ≈ A(c + D gamma_curv(R)) = S0, same construction as the flat A = S0/(c + D gamma).
    """
    gam_R = gamma_curv_at_r(R_disk, c, D, k)
    return S0 / (c + D * gam_R)


def _histogram_u_estimate(ys: List[float], edges: np.ndarray) -> np.ndarray:
    """Particle Monte Carlo estimate of u(y): bin counts divided by bin width (not ∫·dy=1 PDF)."""
    if not ys:
        return np.zeros(len(edges) - 1, dtype=float)
    counts, _ = np.histogram(ys, bins=edges)
    dy = float(edges[1] - edges[0])
    return counts.astype(float) / dy


def u_curvature_wkb_shape(y: np.ndarray, R_disk: float, c: float, D: float, k: float) -> np.ndarray:
    """
    u(y) / u(0) ~ exp[-∫_{R-y}^{R} gamma_curv(r) dr] (tex eq. curv-wkb-ss), normalized to 1 at y=0.
    Requires R_disk > y so that r = R_disk - y stays positive on the grid.
    """
    y_arr = np.asarray(y, dtype=float).ravel()
    if y_arr.size == 0:
        return np.zeros_like(y_arr).reshape(np.shape(y))
    r_lo_min = R_disk - float(np.max(y_arr))
    r_min = max(1e-8, r_lo_min * 0.999)
    n_r = 4096
    r_grid = np.linspace(r_min, R_disk, n_r)
    disc = (c - D / r_grid) ** 2 + 4.0 * D * k
    gam_r = (-(c + D / r_grid) + np.sqrt(np.maximum(disc, 0.0))) / (2.0 * D)
    I_nodes = np.zeros(n_r, dtype=float)
    for i in range(1, n_r):
        I_nodes[i] = I_nodes[i - 1] + 0.5 * (gam_r[i - 1] + gam_r[i]) * (r_grid[i] - r_grid[i - 1])

    def I_of_r(r_target: float) -> float:
        if r_target <= r_grid[0]:
            return 0.0
        if r_target >= r_grid[-1]:
            return float(I_nodes[-1])
        return float(np.interp(r_target, r_grid, I_nodes))

    I_R = float(I_nodes[-1])
    out = np.empty_like(y_arr)
    for i, yy in enumerate(y_arr):
        r_lo = R_disk - yy
        if r_lo <= 1e-10:
            out[i] = np.nan
        else:
            out[i] = np.exp(-(I_R - I_of_r(r_lo)))
    return out.reshape(np.shape(y))


def greens_integrand(y: float, a: float, c: float, D: float, k: float) -> float:
    if a <= 0.0:
        return 0.0
    pref = 1.0 / np.sqrt(4.0 * np.pi * D * a)
    return pref * np.exp(-((y - c * a) ** 2) / (4.0 * D * a)) * np.exp(-k * a)


def w_step_flat(y: float, tau: float, dS: float, c: float, D: float, k: float) -> float:
    if tau <= 0.0:
        return 0.0

    def integrand(a: float) -> float:
        return greens_integrand(y, a, c, D, k)

    val, _ = quad(integrand, 1e-9, tau, limit=200)
    return dS * val


def w_step_flat_vec(y: np.ndarray, tau: float, dS: float, c: float, D: float, k: float) -> np.ndarray:
    return np.array([w_step_flat(float(yy), tau, dS, c, D, k) for yy in y])


class TrackedParticle:
    __slots__ = ("birth", "y", "theta", "alive", "stage", "ysnap", "traj_t", "traj_y", "record_traj")

    def __init__(
        self,
        birth: float,
        n_snap: int,
        record_traj: bool,
        y0: float = 0.0,
        theta: float = 0.0,
        stage: int = 0,
    ) -> None:
        self.birth = birth
        self.y = float(y0)
        self.theta = float(theta)
        self.alive = True
        self.stage = int(stage)  # maturation stages completed (Params.n_stages)
        self.ysnap = np.full(n_snap, np.nan, dtype=float)
        self.traj_t: List[float] = []
        self.traj_y: List[float] = []
        self.record_traj = record_traj


N_RHO_BINS = 24


class NeuronPool:
    """Matured neurons on the inward coordinate. Ablation starts a fresh empty pool."""

    def __init__(self) -> None:
        self.y = np.empty(128, dtype=float)
        self.n = 0

    def add(self, y: float) -> None:
        if self.n >= self.y.size:
            grown = np.empty(self.y.size * 2, dtype=float)
            grown[: self.n] = self.y[: self.n]
            self.y = grown
        self.y[self.n] = float(y)
        self.n += 1

    def kill(self, rng: np.random.Generator, m: float, dt: float) -> None:
        if self.n <= 0 or m <= 0.0:
            return
        keep = rng.random(self.n) >= (1.0 - np.exp(-float(m) * float(dt)))
        n_keep = int(np.count_nonzero(keep))
        if n_keep < self.n:
            self.y[:n_keep] = self.y[: self.n][keep]
        self.n = n_keep

    def counts(self, y_cap: float, n_bins: int = N_RHO_BINS) -> np.ndarray:
        """Neuron counts on ``n_bins`` equal bins of ``[0, y_cap]``."""
        if self.n <= 0 or y_cap <= 0.0:
            return np.zeros(int(n_bins), dtype=float)
        hist, _ = np.histogram(self.y[: self.n], bins=int(n_bins), range=(0.0, float(y_cap)))
        return hist.astype(float)

    def density(self, y_cap: float, n_bins: int = N_RHO_BINS) -> Tuple[np.ndarray, float]:
        """1D occupancy (neurons per µm) on ``[0, y_cap]``."""
        width = float(y_cap) / float(n_bins)
        if self.n <= 0 or width <= 0.0:
            return np.zeros(n_bins, dtype=float), max(width, 1e-12)
        return self.counts(y_cap, n_bins) / width, width


def biological_speed(
    v_base: float, y: float, beta: float, rho: np.ndarray, width: float,
) -> float:
    """Inward speed slowed by local neuron density: ``v / (1 + beta * rho)``."""
    if beta <= 0.0 or width <= 0.0:
        return float(v_base)
    b = int(float(y) / float(width))
    if b < 0:
        b = 0
    elif b >= int(rho.size):
        b = int(rho.size) - 1
    return float(v_base) / (1.0 + float(beta) * float(rho[b]))


def annulus_area(R_disk: float, r_mouth: float) -> float:
    """Disk area outside the mouth, µm²."""
    return float(np.pi * max(float(R_disk) ** 2 - float(r_mouth) ** 2, 1.0))


def ring_areas(R_disk: float, y_cap: float, n_bins: int = N_RHO_BINS) -> np.ndarray:
    """Area of each inward bin, µm². Bin ``b`` is the annulus from ``y=b Δy`` to ``(b+1)Δy``."""
    dy = float(y_cap) / float(n_bins)
    idx = np.arange(int(n_bins), dtype=float)
    r_outer = float(R_disk) - idx * dy
    r_inner = r_outer - dy
    return np.pi * np.maximum(r_outer * r_outer - r_inner * r_inner, 0.0)


def occupied_areal_density(counts: np.ndarray, areas: np.ndarray) -> float:
    """Neurons per µm² on rings that contain at least one neuron. Empty rings are omitted."""
    occupied = np.asarray(counts, dtype=float) > 0.0
    if not np.any(occupied):
        return 0.0
    area = float(np.sum(np.asarray(areas, dtype=float)[occupied]))
    return float(np.sum(np.asarray(counts, dtype=float)[occupied]) / max(area, 1.0))


def source_from_density(S_base: float, gamma: float, rho: float) -> float:
    """One bare rate, slowed by areal density: ``S / (1 + gamma * rho)``."""
    if gamma <= 0.0 or rho <= 0.0:
        return float(S_base)
    return float(S_base) / (1.0 + float(gamma) * float(rho))


DEFAULT_R_MOUTH_UM = 220.0  # inner annulus edge used across Sec. 9 / MSD (µm)


def params_r_mouth(p: Params) -> float:
    """Inner-wall (mouth-edge) radius in µm."""
    val = getattr(p, "r_mouth", None)
    if val is None:
        return DEFAULT_R_MOUTH_UM
    return float(val)


def y_inner_cap(R_disk: float, r_mouth: Optional[float] = None) -> Tuple[float, float]:
    """Inner reflecting wall at the mouth edge, not the geometric center.

    Returns ``(y_cap, r_floor)`` with ``y_cap = R_disk - r_mouth`` (y=0 at the rim,
    y=y_cap at the mouth) and ``r_floor = r_mouth`` for the curvature singularity floor.
    The center-wall variant (``r_mouth=0``) was removed on 2026-10-21.
    """
    Rd = float(R_disk)
    r_m = DEFAULT_R_MOUTH_UM if r_mouth is None else float(r_mouth)
    if r_m <= 0.0:
        raise ValueError("r_mouth must be > 0: only the mouth-edge inner wall is supported")
    r_m = float(min(r_m, 0.85 * max(Rd, 1.0)))
    return Rd - r_m, r_m


def maturation_rate(
    p: Params, t: float, birth: float, *, k: Optional[float] = None, a0: Optional[float] = None,
) -> float:
    """Hazard at time t. If a0>0, hazard is 0 until age a0; the legacy sentinel birth=-inf is eligible.

    ``k`` overrides ``p.k`` (regeneration passes ``p.k1`` when that rate is set) and ``a0``
    overrides ``p.a0`` (regeneration passes ``regen_maturation_delay``).
    """
    haz = float(p.k if k is None else k)
    a0 = float(getattr(p, "a0", 0.0) or 0.0) if a0 is None else float(a0)
    if a0 <= 1e-12:
        return haz
    return haz if (float(t) - float(birth)) >= a0 else 0.0


def n_stages(p: Params) -> int:
    return max(int(getattr(p, "n_stages", 1) or 1), 1)


def advance_stage(tr: TrackedParticle, rate: float, n: int, dt: float, rng: np.random.Generator) -> bool:
    """One step of the n-stage maturation clock (stage hazard ``n * rate``); True when the last stage completes."""
    if rng.random() < 1.0 - np.exp(-n * rate * dt):
        tr.stage += 1
        return tr.stage >= n
    return False


def regen_maturation_hazard(p: Params) -> float:
    """Maturation hazard after the ablation switch. Falls back to ``p.k`` when ``k1`` is unset."""
    k1 = float(getattr(p, "k1", 0.0) or 0.0)
    return k1 if k1 > 0.0 else float(p.k)


def regen_maturation_delay(p: Params) -> float:
    """Maturation delay after the ablation switch (all progenitors, carried-over included).
    Falls back to ``p.a0`` when ``a0_1`` is unset (negative)."""
    a0_1 = float(getattr(p, "a0_1", -1.0))
    return a0_1 if a0_1 >= 0.0 else float(getattr(p, "a0", 0.0) or 0.0)


def niche_alpha(p: Params) -> float:
    return float(getattr(p, "alpha_n", 0.0) or 0.0)


def niche_factor(alpha: float, n_neurons: float, n_target: float) -> float:
    """Niche-filling hazard multiplier ``(1+alpha)/(1+alpha N/n_target)``: 1 at N = n_target, 1+alpha at N = 0."""
    return (1.0 + alpha) / (1.0 + alpha * float(n_neurons) / float(n_target))


def niche_kill(rng: np.random.Generator, n_neurons: int, m: float, dt: float) -> int:
    """Remove each counted neuron with probability ``1 - exp(-m dt)``."""
    if n_neurons <= 0 or m <= 0.0:
        return int(n_neurons)
    return int(n_neurons - rng.binomial(int(n_neurons), 1.0 - np.exp(-m * dt)))


def hist_y_max(R_disk: float, r_mouth: Optional[float] = None) -> float:
    """Histogram support in y: a rim layer that still sits inside the reflecting cap."""
    Rd = float(R_disk)
    y_cap, _ = y_inner_cap(Rd, r_mouth)
    if Rd >= 100.0:
        layer = min(400.0, 0.45 * Rd)
    else:
        layer = min(5.0, 0.95 * Rd)
    return float(min(layer, 0.98 * y_cap))


def reflect_y_step(y_new: float, y_cap: float) -> float:
    """Specular reflection at y=0 (rim) and at y_cap (mouth edge)."""
    if y_new < 0.0:
        y_new = -y_new
    if y_new > y_cap:
        y_new = 2.0 * y_cap - y_new
    if y_new < 0.0:
        y_new = 0.0
    if y_new > y_cap:
        y_new = y_cap
    return y_new


def simulate_adr(
    p: Params,
    t_start: float,
    t_end: float,
    dt: float,
    rng: np.random.Generator,
    source_fn: Callable[[float], float],
    snapshot_times: np.ndarray,
    y_max: Optional[float] = None,
    n_bins: int = 120,
    traj_birth_after: Optional[float] = None,
    curvature: bool = False,
    R_disk: Optional[float] = None,
    maturation_log: Optional[MaturationLog] = None,
) -> Tuple[List[TrackedParticle], np.ndarray, np.ndarray]:
    """
    Returns tracked particles, histogram bin centers, and H[i,j] ≈ u(y_j, t_i) (counts/Δy), bin j.

    Flat mode: dY = c dt + sqrt(2D) dW; reflect at y=0 (rim) and y = R - r_mouth
    (mouth edge). Curvature mode: Itô drift mu(y) = c - D/(R - y) (tex eq. ito-y),
    same diffusion and scalar hazard k; same boundaries. The geometric (c/r)P term
    in the areal PDE is the divergence of the radial flux and is not extra killing.

    Trajectories: record if traj_birth_after is None or birth time >= cutoff.

    If maturation_log is provided, append (t, r, birth_time, theta) with r = R_disk - y,
    birth_time = tr.birth, and theta the uniform azimuth assigned at injection (axisymmetric
    radial model). Regeneration logs carried-over progenitors with negative birth times.
    """
    snap_times = np.asarray(snapshot_times, dtype=float)
    n_snap = len(snap_times)
    Rd = float(R_disk if R_disk is not None else p.R_disk)
    r_m = params_r_mouth(p)
    if y_max is None:
        y_max = hist_y_max(Rd, r_m)
    y_max = float(y_max)
    edges = np.linspace(0.0, y_max, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    H = np.zeros((n_snap, n_bins))

    y_cap, eps_r = y_inner_cap(Rd, r_m)
    if y_max >= y_cap:
        raise ValueError(f"y_max={y_max} must be < mouth-edge cap y={y_cap:.3g} (r_mouth={r_m:.3g})")

    tracked: List[TrackedParticle] = []
    beta = float(getattr(p, "beta", 0.0) or 0.0)
    gamma = float(getattr(p, "gamma", 0.0) or 0.0)
    use_rho = beta > 0.0
    use_neurons = use_rho or gamma > 0.0
    neurons = NeuronPool()
    m_n = float(getattr(p, "m_n", 0.02) or 0.0)
    areas = ring_areas(Rd, y_cap)
    rho = np.zeros(N_RHO_BINS, dtype=float)
    rho_w = 1.0
    n_st = n_stages(p)
    alpha = niche_alpha(p)
    n_neu = int(round(float(p.n_target))) if alpha > 0.0 else 0  # niche count starts at the target
    m_niche = float(p.S0) / float(p.n_target)

    t = t_start
    while t < t_end - 1e-12:
        t_next = t + dt
        if use_neurons:
            neurons.kill(rng, m_n, dt)
            if use_rho:
                rho, rho_w = neurons.density(y_cap)
        rho_s = occupied_areal_density(neurons.counts(y_cap), areas) if gamma > 0.0 else 0.0
        S = source_from_density(float(source_fn(t)), gamma, rho_s)
        fac = 1.0
        if alpha > 0.0:
            n_neu = niche_kill(rng, n_neu, m_niche, dt)
            fac = niche_factor(alpha, n_neu, p.n_target)
        n_new = rng.poisson(S * dt)
        for _ in range(n_new):
            record_traj = traj_birth_after is None or t >= traj_birth_after
            tracked.append(
                TrackedParticle(
                    t,
                    n_snap,
                    record_traj=record_traj,
                    y0=0.0,
                    theta=float(rng.uniform(0.0, 2.0 * np.pi)),
                )
            )

        for tr in tracked:
            if not tr.alive:
                continue
            y_old = tr.y
            z = rng.standard_normal()
            v_bio = biological_speed(p.c, y_old, beta, rho, rho_w)
            if curvature:
                den = max(Rd - y_old, eps_r)
                drift = ito_drift_y(v_bio, p.D, den)
            else:
                drift = v_bio
            y_new = reflect_y_step(
                y_old + drift * dt + np.sqrt(2.0 * p.D * dt) * z,
                y_cap,
            )
            tr.y = y_new
            if advance_stage(tr, fac * maturation_rate(p, t_next, tr.birth), n_st, dt, rng):
                tr.alive = False
                n_neu += 1
                if use_neurons:
                    neurons.add(tr.y)
                if maturation_log is not None:
                    maturation_log.append(
                        (float(t_next), float(Rd - tr.y), float(tr.birth), float(tr.theta))
                    )

            if tr.record_traj and tr.alive:
                tr.traj_t.append(t_next)
                tr.traj_y.append(tr.y)

            if not tr.alive:
                continue

            for j, ts in enumerate(snap_times):
                if not (t < ts <= t_next):
                    continue
                if tr.birth > ts:
                    continue
                alpha = (ts - t) / dt
                tr.ysnap[j] = (1.0 - alpha) * y_old + alpha * tr.y

        t = t_next

    for j in range(n_snap):
        ys = [float(tr.ysnap[j]) for tr in tracked if tr.birth <= snap_times[j] and np.isfinite(tr.ysnap[j])]
        H[j, :] = _histogram_u_estimate(ys, edges)

    return tracked, centers, H


def greens_curv_frozen_integrand(y: float, a: float, c_r: float, D: float, k_r: float) -> float:
    """Green's kernel for frozen curvature step response (tex eq. curv-frozen / curv-step)."""
    if a <= 0.0:
        return 0.0
    pref = 1.0 / np.sqrt(4.0 * np.pi * D * a)
    return pref * np.exp(-((y - c_r * a) ** 2) / (4.0 * D * a)) * np.exp(-k_r * a)


def w_step_curv_frozen(y: float, tau: float, dS: float, c: float, D: float, k: float, R: float) -> float:
    """Frozen early-time areal kernel (tex eq. curv-effective). ``c + D/R`` is the PDE front, not the Itô step."""
    c_r = c + D / R
    k_r = k - c / R
    if tau <= 0.0:
        return 0.0
    if k_r <= 1e-12:
        return w_step_flat(y, tau, dS, c, D, k)

    def integrand(a: float) -> float:
        return greens_curv_frozen_integrand(y, a, c_r, D, k_r)

    val, _ = quad(integrand, 1e-9, tau, limit=200)
    return dS * val


def w_step_curv_frozen_vec(
    y: np.ndarray, tau: float, dS: float, c: float, D: float, k: float, R: float
) -> np.ndarray:
    return np.array([w_step_curv_frozen(float(yy), tau, dS, c, D, k, R) for yy in y])


def simulate_regen_from_ss(
    p: Params,
    initial_ys: List[float],
    t_end: float,
    dt: float,
    rng: np.random.Generator,
    snapshot_times: np.ndarray,
    y_max: float,
    n_bins: int,
    curvature: bool,
    R_disk: float,
    S1: float,
    max_traj_particles: int = 140,
    maturation_log: Optional[MaturationLog] = None,
    initial_births: Optional[List[float]] = None,
    initial_stages: Optional[List[int]] = None,
) -> Tuple[List[TrackedParticle], np.ndarray, np.ndarray]:
    """
    Continue from homeostasis terminal positions (t=0): constant elevated source S1 at y=0,
    same ADR dynamics as simulate_adr but with regeneration drift ``p.c1`` (not ``p.c``).
    Curvature uses the same Itô step, ``dY = (c1 - D/(R-y)) dt``.
    Each carried-over progenitor survives ablation with probability ``p.f_surv`` (default 1).
    When ``beta>0``, the neuron pool starts empty: ablation removes detected neurons,
    so progenitor speed begins at the full ``c1`` and falls as neurons reaccumulate.
    Trajectories recorded for up to max_traj_particles (legacy cohort first, then newest births).

    Pass ``initial_births`` (birth times shifted so the switch is t=0, i.e. negative) so carried-over
    progenitors keep their real ages under a maturation delay. Without it they get the legacy
    ``birth=-inf`` sentinel and are treated as already eligible. ``initial_stages`` carries their
    maturation stage (``Params.n_stages``); without it they restart at stage 0.
    """
    snap_times = np.asarray(snapshot_times, dtype=float)
    n_snap = len(snap_times)
    edges = np.linspace(0.0, y_max, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    H = np.zeros((n_snap, n_bins))

    Rd = float(R_disk)
    r_m = params_r_mouth(p)
    y_cap, eps_r = y_inner_cap(Rd, r_m)
    if y_max >= y_cap:
        raise ValueError(f"y_max={y_max} must be < mouth-edge cap y={y_cap:.3g} (r_mouth={r_m:.3g})")

    tracked: List[TrackedParticle] = []
    beta = float(getattr(p, "beta", 0.0) or 0.0)
    gamma = float(getattr(p, "gamma", 0.0) or 0.0)
    use_rho = beta > 0.0
    use_neurons = use_rho or gamma > 0.0
    neurons = NeuronPool()  # empty: ablation has removed the homeostatic neurons
    m_n = float(getattr(p, "m_n", 0.02) or 0.0)
    areas = ring_areas(Rd, y_cap)
    rho = np.zeros(N_RHO_BINS, dtype=float)
    rho_w = 1.0
    traj_left = max_traj_particles
    births = initial_births
    if births is not None and len(births) != len(initial_ys):
        raise ValueError("initial_births must match initial_ys")
    n_st = n_stages(p)
    alpha = niche_alpha(p)
    n_neu = 0  # ablation removes all neurons
    f_surv = float(getattr(p, "f_surv", 1.0))
    for i, y0 in enumerate(initial_ys):
        if f_surv < 1.0 and rng.random() >= f_surv:
            continue  # ablation also removes this hidden progenitor
        rec = traj_left > 0
        if rec:
            traj_left -= 1
        b0 = float(births[i]) if births is not None else -np.inf
        tracked.append(
            TrackedParticle(
                b0,
                n_snap,
                record_traj=rec,
                y0=float(np.clip(y0, 0.0, y_cap)),
                theta=float(rng.uniform(0.0, 2.0 * np.pi)),
                stage=int(initial_stages[i]) if initial_stages is not None else 0,
            )
        )

    for j, ts in enumerate(snap_times):
        if abs(ts) < 1e-12:
            for tr in tracked:
                if tr.alive and tr.birth <= ts + 1e-12:
                    tr.ysnap[j] = tr.y

    t = 0.0
    while t < t_end - 1e-12:
        t_next = t + dt
        if use_neurons:
            neurons.kill(rng, m_n, dt)
            if use_rho:
                rho, rho_w = neurons.density(y_cap)
        rho_s = occupied_areal_density(neurons.counts(y_cap), areas) if gamma > 0.0 else 0.0
        S = source_from_density(float(S1), gamma, rho_s)
        fac = 1.0
        if alpha > 0.0:
            n_neu = niche_kill(rng, n_neu, float(p.m_n_regen), dt)
            fac = niche_factor(alpha, n_neu, p.n_target)
        n_new = rng.poisson(S * dt)
        for _ in range(n_new):
            rec = traj_left > 0
            if rec:
                traj_left -= 1
            tracked.append(
                TrackedParticle(
                    t,
                    n_snap,
                    record_traj=rec,
                    y0=0.0,
                    theta=float(rng.uniform(0.0, 2.0 * np.pi)),
                )
            )

        for tr in tracked:
            if not tr.alive:
                continue
            y_old = tr.y
            z = rng.standard_normal()
            v_bio = biological_speed(p.c1, y_old, beta, rho, rho_w)
            if curvature:
                den = max(Rd - y_old, eps_r)
                drift = ito_drift_y(v_bio, p.D, den)
            else:
                drift = v_bio
            y_new = reflect_y_step(
                y_old + drift * dt + np.sqrt(2.0 * p.D * dt) * z,
                y_cap,
            )
            tr.y = y_new
            if advance_stage(
                tr, fac * maturation_rate(p, t_next, tr.birth, k=regen_maturation_hazard(p), a0=regen_maturation_delay(p)),
                n_st, dt, rng,
            ):
                tr.alive = False
                n_neu += 1
                if use_neurons:
                    neurons.add(tr.y)
                if maturation_log is not None:
                    maturation_log.append(
                        (float(t_next), float(Rd - tr.y), float(tr.birth), float(tr.theta))
                    )

            if tr.record_traj and tr.alive:
                tr.traj_t.append(t_next)
                tr.traj_y.append(tr.y)

            if not tr.alive:
                continue

            for j, ts in enumerate(snap_times):
                if not (t < ts <= t_next):
                    continue
                if tr.birth > ts:
                    continue
                alpha = (ts - t) / dt
                tr.ysnap[j] = (1.0 - alpha) * y_old + alpha * tr.y

        t = t_next

    for j in range(n_snap):
        ys = [float(tr.ysnap[j]) for tr in tracked if tr.birth <= snap_times[j] and np.isfinite(tr.ysnap[j])]
        H[j, :] = _histogram_u_estimate(ys, edges)

    return tracked, centers, H


@njit(cache=True)
def _fast_phase(
    y, birth, stage, n, t_start, n_steps, dt, S_base, v0, D, k, a0, n_stages, curvature, Rd, r_floor, y_cap,
    beta, gamma, m_n, use_neurons, ny, nn, areas, log_t, log_r, log_b, nlog,
    alpha_n, n_neu, m_niche, n_target,
):
    """One constant-parameter segment of the particle model (compiled twin of ``simulate_adr``).

    Same step order as ``simulate_adr`` / ``simulate_regen_from_ss``: kill neurons, read the
    neuron density, inject at y=0, then move, reflect, and test maturation for each progenitor.
    Maturation is ``n_stages`` exponential stages at hazard ``n_stages * k`` (``stage`` counts them).
    With ``alpha_n > 0`` the hazard is scaled by ``niche_factor`` of the neuron count ``n_neu``, which
    loses each neuron at ``m_niche`` and gains one per maturation.
    Arrays are preallocated; returns ``(n, nn, nlog, n_neu, overflow)``.
    """
    nb = areas.size
    width = y_cap / nb
    rho = np.zeros(nb)
    counts = np.zeros(nb)
    sq = np.sqrt(2.0 * D * dt)
    p_kill_n = 1.0 - np.exp(-m_n * dt)
    p_mat = 1.0 - np.exp(-n_stages * k * dt)
    cap = y.size
    overflow = False
    for step in range(n_steps):
        t = t_start + step * dt
        t_next = t + dt
        if use_neurons:
            j = 0
            for i in range(nn):
                if np.random.random() >= p_kill_n:
                    ny[j] = ny[i]
                    j += 1
            nn = j
            counts[:] = 0.0
            for i in range(nn):
                b = int(ny[i] / width)
                if b >= nb:
                    b = nb - 1
                counts[b] += 1.0
        if alpha_n > 0.0:
            if n_neu > 0:
                n_neu -= np.random.binomial(n_neu, 1.0 - np.exp(-m_niche * dt))
            fac = (1.0 + alpha_n) / (1.0 + alpha_n * n_neu / n_target)
            p_mat = 1.0 - np.exp(-n_stages * k * fac * dt)
        S = S_base
        if gamma > 0.0:
            num = 0.0
            area = 0.0
            for b in range(nb):
                if counts[b] > 0.0:
                    num += counts[b]
                    area += areas[b]
            if num > 0.0:
                S = S_base / (1.0 + gamma * num / max(area, 1.0))
        if beta > 0.0:
            for b in range(nb):
                rho[b] = counts[b] / width
        n_new = np.random.poisson(S * dt)
        for _ in range(n_new):
            if n >= cap:
                overflow = True
                break
            y[n] = 0.0
            birth[n] = t
            stage[n] = 0
            n += 1
        i = 0
        while i < n:
            yo = y[i]
            z = np.random.standard_normal()
            v = v0
            if beta > 0.0:
                b = int(yo / width)
                if b >= nb:
                    b = nb - 1
                v = v0 / (1.0 + beta * rho[b])
            if curvature:
                v = v - D / max(Rd - yo, r_floor)
            yn = yo + v * dt + sq * z
            if yn < 0.0:
                yn = -yn
            if yn > y_cap:
                yn = 2.0 * y_cap - yn
            if yn < 0.0:
                yn = 0.0
            if yn > y_cap:
                yn = y_cap
            y[i] = yn
            eligible = a0 <= 1e-12 or (t_next - birth[i]) >= a0
            if eligible and np.random.random() < p_mat:
                stage[i] += 1
            if stage[i] >= n_stages:
                if nlog < log_t.size:
                    log_t[nlog] = t_next
                    log_r[nlog] = Rd - yn
                    log_b[nlog] = birth[i]
                    nlog += 1
                else:
                    overflow = True
                if use_neurons and nn < ny.size:
                    ny[nn] = yn
                    nn += 1
                n_neu += 1
                n -= 1
                y[i] = y[n]
                birth[i] = birth[n]
                stage[i] = stage[n]
                continue
            i += 1
    return n, nn, nlog, n_neu, overflow


@njit(cache=True)
def _thin_survivors(y, birth, n, f_surv):
    """Keep each progenitor with probability ``f_surv`` (ablation); returns the new count."""
    j = 0
    for i in range(n):
        if np.random.random() < f_surv:
            y[j] = y[i]
            birth[j] = birth[i]
            j += 1
    return j


@njit(cache=True)
def _thin_survivors_staged(y, birth, stage, n, f_surv):
    """``_thin_survivors`` that also carries each survivor's maturation stage."""
    j = 0
    for i in range(n):
        if np.random.random() < f_surv:
            y[j] = y[i]
            birth[j] = birth[i]
            stage[j] = stage[i]
            j += 1
    return j


@njit(cache=True)
def _seed_numba(seed):
    np.random.seed(seed)


def simulate_births_fast(
    p: Params,
    seed: int,
    *,
    T1: float,
    T_regen: float,
    dt: float,
    curvature: bool = True,
    info: Optional[dict] = None,
) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Homeostasis on ``[0, T1]`` (S0, c, k, a0), then regeneration on ``[0, T_regen]`` (S1, c1, k1, a0_1).

    Statistically the same model as ``simulate_adr`` followed by ``simulate_regen_from_ss`` with
    real carried-over ages (``initial_births = birth - T1``), compiled for fitting. Returns
    ``(t, r, birth)`` maturation arrays for each segment. Ablation empties the neuron pool and
    keeps each progenitor with probability ``p.f_surv`` (1 = all survive). Survivors keep their
    maturation stage (``p.n_stages``). With ``p.alpha_n > 0`` (niche filling) the neuron count starts at
    ``n_target`` and ablation sets it to 0; ``info``, if given, receives the counts at each segment end.
    """
    Rd = float(p.R_disk)
    y_cap, r_floor = y_inner_cap(Rd, params_r_mouth(p))
    beta = float(getattr(p, "beta", 0.0) or 0.0)
    gamma = float(getattr(p, "gamma", 0.0) or 0.0)
    use_neurons = beta > 0.0 or gamma > 0.0
    m_n = float(getattr(p, "m_n", 0.02) or 0.0)
    a0 = float(getattr(p, "a0", 0.0) or 0.0)
    areas = ring_areas(Rd, y_cap)
    cap = int(max(p.S0, p.S1) * (T1 + T_regen) * 1.5 + 50.0 * np.sqrt(max(p.S0, p.S1) * (T1 + T_regen)) + 500)
    y = np.zeros(cap)
    birth = np.zeros(cap)
    stage = np.zeros(cap, dtype=np.int64)
    ny = np.zeros(cap)
    out = []
    _seed_numba(int(seed) % (2**32))
    n = 0
    alpha = niche_alpha(p)
    n_neu = int(round(float(p.n_target))) if alpha > 0.0 else 0
    for seg, (T, S, v0, k, a0) in enumerate(
        ((T1, p.S0, p.c, p.k, a0), (T_regen, p.S1, p.c1, regen_maturation_hazard(p), regen_maturation_delay(p)))
    ):
        if seg == 1:
            birth[:n] -= T1  # carried-over progenitors keep their real ages
            f_surv = float(getattr(p, "f_surv", 1.0))
            if f_surv < 1.0:
                n = _thin_survivors_staged(y, birth, stage, n, f_surv)
            n_neu = 0  # ablation removes all neurons
        m_niche = float(p.S0) / float(p.n_target) if seg == 0 else float(p.m_n_regen)
        log_t = np.zeros(cap)
        log_r = np.zeros(cap)
        log_b = np.zeros(cap)
        n_steps = int(round(float(T) / float(dt)))
        n, _, nlog, n_neu, overflow = _fast_phase(
            y, birth, stage, n, 0.0, n_steps, float(dt), float(S), float(v0), float(p.D), float(k), a0,
            n_stages(p), bool(curvature), Rd, float(r_floor), float(y_cap), beta, gamma, m_n, use_neurons,
            ny, 0, areas, log_t, log_r, log_b, 0, alpha, int(n_neu), m_niche, float(p.n_target),
        )
        if overflow:
            raise RuntimeError("simulate_births_fast: preallocated capacity exceeded")
        if info is not None:
            info["n_neurons_h_end" if seg == 0 else "n_neurons_r_end"] = int(n_neu)
        out.append((log_t[:nlog].copy(), log_r[:nlog].copy(), log_b[:nlog].copy()))
    return out[0], out[1]


# --- Neuron agents with mean-field exclusion -------------------------------------------------
#
# Mature neurons are agents on the same inward coordinate as the progenitors. A progenitor that
# matures becomes a neuron at its position. Neurons move by the Itô step of eq:ito-N-y,
# dY = (v_N - D_N/(R-Y)) dt + sqrt(2 D_N) dW, with the same reflecting walls, and are removed at
# hazard m_N(r/R). All neuron parameters are measured (neuron_params.py), not fitted.
# Exclusion is mean-field on rings of RING_UM: phi = (neurons + progenitors) * pi sigma^2 / ring area,
# and a progenitor step is accepted with probability 1 - phi of the target ring (rejected: it stays).
# Neuron steps are always accepted. Ablation removes all neurons.
# Step order (as in _fast_phase, with the neuron move after the kill):
#   kill neurons -> move neurons -> ring counts -> inject -> move/reflect/accept -> mature.
# Neuron moves and acceptance draws use a second random stream, so at sigma = 0 the progenitor
# draws, and hence the births, are identical to simulate_births_fast for the same seed.

RING_UM = 10.0  # exclusion ring width, µm


@dataclass
class NeuronSpec:
    """Measured neuron compartment, per condition. Loss rates are per r/R bin (``m_edges``)."""

    v_h: float  # homeostasis inward speed v_N, µm/h
    D_h: float  # homeostasis D_N, µm²/h
    v_r: float  # regeneration v_N
    D_r: float  # regeneration D_N
    m_edges: np.ndarray  # r/R bin edges of the loss profiles
    m_shape_h: np.ndarray  # homeostasis loss profile (1/h); rescaled during the burn
    m_r: np.ndarray  # regeneration loss profile (1/h), used as measured
    n_target: float  # observed homeostasis neuron count the burn rescaling aims at
    seed_rR: np.ndarray  # observed first-frame homeostasis r/R; the burn starts from n_target draws


def exclusion_rings(Rd: float, y_cap: float, r_floor: float) -> np.ndarray:
    """Areas (µm²) of the RING_UM-wide rings from the rim (ring 0) to the mouth edge (last ring, partial)."""
    n_ring = int(np.ceil(float(y_cap) / RING_UM - 1e-9))
    r_out = float(Rd) - RING_UM * np.arange(n_ring)
    r_in = np.maximum(r_out - RING_UM, float(r_floor))
    return np.pi * (r_out * r_out - r_in * r_in)


def neuron_burn_scale(m_shape: np.ndarray, m_edges: np.ndarray, rR: np.ndarray, S_ref: float, n_target: float,
                      s_old: float) -> float:
    """Loss scale ``s`` so that total loss ``s * sum_i m_shape(r_i)`` equals ``S_ref * N / n_target``.

    With no progenitor death the stationary birth rate is the injection rate ``S_ref = S0``, so
    the neuron count relaxes to ``n_target`` (dN/dt = births - S0 N / n_target). Keeps ``s_old``
    when no neuron sits in a bin with nonzero loss.
    """
    if rR.size == 0:
        return float(s_old)
    b = np.clip(np.searchsorted(m_edges, rR, side="right") - 1, 0, m_shape.size - 1)
    mean_m = float(np.mean(m_shape[b]))
    return float(S_ref / (n_target * mean_m)) if mean_m > 0.0 else float(s_old)


@njit(cache=True)
def _aux_normal(aux):
    """Standard normal from the auxiliary Generator (Box–Muller; numba lacks Generator.normal)."""
    u1 = aux.random()
    while u1 <= 1e-300:
        u1 = aux.random()
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * aux.random())


@njit(cache=True)
def _fast_phase_neurons(
    y, birth, n, step0, n_steps, dt, S_base, v0, D, k, a0, curvature, Rd, r_floor, y_cap,
    ny, nn, vN, DN, m_edges, m_rates, s, feedback, n_target, excl_area, ring_areas, aux,
    log_t, log_r, log_b, nlog,
):
    """One constant-parameter segment with neuron agents (compiled twin of ``simulate_births_neurons_ref``).

    Progenitor draws (injection, step noise, maturation) use the global stream in the same order
    as ``_fast_phase``; neuron moves/kills and acceptance draws use ``aux``. ``feedback`` rescales the
    loss ``s`` every step (burn only, see ``neuron_burn_scale``). Returns ``(n, nn, nlog, s, overflow)``.
    """
    nb = ring_areas.size
    nm = m_rates.size
    counts = np.zeros(nb)
    phi = np.zeros(nb)
    sq = np.sqrt(2.0 * D * dt)
    sqn = np.sqrt(2.0 * DN * dt)
    p_mat = 1.0 - np.exp(-k * dt)
    cap = y.size
    overflow = False
    for step in range(n_steps):
        t = (step0 + step) * dt
        t_next = t + dt
        # neuron loss (bin by r/R); burn: rescale so the count relaxes to n_target
        if feedback and nn > 0:
            msum = 0.0
            for i in range(nn):
                rr = (Rd - ny[i]) / Rd
                b = nm - 1
                for j in range(nm):
                    if rr < m_edges[j + 1]:
                        b = j
                        break
                msum += m_rates[b]
            if msum > 0.0:
                s = S_base / (n_target * (msum / nn))
        j = 0
        for i in range(nn):
            rr = (Rd - ny[i]) / Rd
            b = nm - 1
            for jj in range(nm):
                if rr < m_edges[jj + 1]:
                    b = jj
                    break
            if aux.random() >= 1.0 - np.exp(-s * m_rates[b] * dt):
                ny[j] = ny[i]
                j += 1
        nn = j
        # neuron move: always accepted
        for i in range(nn):
            yo = ny[i]
            v = vN
            if curvature:
                v = v - DN / max(Rd - yo, r_floor)
            yn = yo + v * dt + sqn * _aux_normal(aux)
            if yn < 0.0:
                yn = -yn
            if yn > y_cap:
                yn = 2.0 * y_cap - yn
            if yn < 0.0:
                yn = 0.0
            if yn > y_cap:
                yn = y_cap
            ny[i] = yn
        # ring occupancy (neurons + progenitors), taken once per step
        if excl_area > 0.0:
            counts[:] = 0.0
            for i in range(nn):
                b = int(ny[i] / RING_UM)
                if b >= nb:
                    b = nb - 1
                counts[b] += 1.0
            for i in range(n):
                b = int(y[i] / RING_UM)
                if b >= nb:
                    b = nb - 1
                counts[b] += 1.0
            for b in range(nb):
                phi[b] = min(counts[b] * excl_area / ring_areas[b], 1.0)
        n_new = np.random.poisson(S_base * dt)
        for _ in range(n_new):
            if n >= cap:
                overflow = True
                break
            y[n] = 0.0
            birth[n] = t
            n += 1
        i = 0
        while i < n:
            yo = y[i]
            z = np.random.standard_normal()
            v = v0
            if curvature:
                v = v - D / max(Rd - yo, r_floor)
            yn = yo + v * dt + sq * z
            if yn < 0.0:
                yn = -yn
            if yn > y_cap:
                yn = 2.0 * y_cap - yn
            if yn < 0.0:
                yn = 0.0
            if yn > y_cap:
                yn = y_cap
            if excl_area > 0.0:
                b = int(yn / RING_UM)
                if b >= nb:
                    b = nb - 1
                if phi[b] > 0.0 and aux.random() < phi[b]:
                    yn = yo  # step rejected: target ring crowded
            y[i] = yn
            eligible = a0 <= 1e-12 or (t_next - birth[i]) >= a0
            if eligible and np.random.random() < p_mat:
                if nlog < log_t.size:
                    log_t[nlog] = t_next
                    log_r[nlog] = Rd - yn
                    log_b[nlog] = birth[i]
                    nlog += 1
                else:
                    overflow = True
                if nn < ny.size:
                    ny[nn] = yn
                    nn += 1
                else:
                    overflow = True
                n -= 1
                y[i] = y[n]
                birth[i] = birth[n]
                continue
            i += 1
    return n, nn, nlog, s, overflow


def _neuron_seed_y(spec: NeuronSpec, Rd: float, y_cap: float, aux: np.random.Generator) -> np.ndarray:
    """``round(n_target)`` neurons drawn from the observed first-frame homeostasis r/R."""
    rR = aux.choice(np.asarray(spec.seed_rR, dtype=float), size=int(round(spec.n_target)), replace=True)
    return np.clip(Rd * (1.0 - rR), 0.0, y_cap)


def simulate_births_neurons(
    p: Params,
    spec: NeuronSpec,
    seed: int,
    *,
    T_burn: float,
    T1: float,
    T_regen: float,
    dt: float,
    curvature: bool = True,
) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray], dict]:
    """``simulate_births_fast`` with neuron agents and exclusion radius ``p.sigma`` (µm).

    Homeostasis on ``[0, T1]``: neurons start as ``n_target`` draws from the observed first frame,
    the loss scale is rescaled every step on ``[0, T_burn]`` and frozen after. Ablation at ``T1``
    removes all neurons and keeps each progenitor with probability ``f_surv``; regeneration on
    ``[0, T_regen]`` uses the regeneration neuron parameters, unscaled. The ``beta``/``gamma``
    couplings are not part of this model. Returns the two maturation logs, as
    ``simulate_births_fast``, and a dict of neuron diagnostics.
    """
    if float(getattr(p, "beta", 0.0) or 0.0) > 0.0 or float(getattr(p, "gamma", 0.0) or 0.0) > 0.0:
        raise ValueError("simulate_births_neurons does not support beta/gamma")
    if niche_alpha(p) > 0.0:
        raise ValueError("simulate_births_neurons does not support alpha_n (niche filling)")
    Rd = float(p.R_disk)
    y_cap, r_floor = y_inner_cap(Rd, params_r_mouth(p))
    areas = exclusion_rings(Rd, y_cap, r_floor)
    excl = float(np.pi * float(p.sigma) ** 2)
    a0 = float(getattr(p, "a0", 0.0) or 0.0)
    cap = int(max(p.S0, p.S1) * (T1 + T_regen) * 1.5 + 50.0 * np.sqrt(max(p.S0, p.S1) * (T1 + T_regen)) + 500)
    y = np.zeros(cap)
    birth = np.zeros(cap)
    ny = np.zeros(cap + int(round(spec.n_target)) + 10)
    aux = np.random.default_rng([int(seed) % (2**32), 7])
    seed_y = _neuron_seed_y(spec, Rd, y_cap, aux)
    ny[: seed_y.size] = seed_y
    nn = int(seed_y.size)
    edges = np.asarray(spec.m_edges, dtype=float)
    _seed_numba(int(seed) % (2**32))
    n_tot = int(round(float(T1) / float(dt)))
    n_burn = min(int(round(float(T_burn) / float(dt))), n_tot)
    log_t = np.zeros(cap)
    log_r = np.zeros(cap)
    log_b = np.zeros(cap)
    s = 1.0
    n, nlog = 0, 0
    info = {}
    for step0, n_steps, fb in ((0, n_burn, True), (n_burn, n_tot - n_burn, False)):
        n, nn, nlog, s, overflow = _fast_phase_neurons(
            y, birth, n, step0, n_steps, float(dt), float(p.S0), float(p.c), float(p.D), float(p.k), a0,
            bool(curvature), Rd, float(r_floor), float(y_cap), ny, nn, float(spec.v_h), float(spec.D_h),
            edges, np.asarray(spec.m_shape_h, dtype=float), float(s), fb, float(spec.n_target), excl, areas,
            aux, log_t, log_r, log_b, nlog,
        )
        if overflow:
            raise RuntimeError("simulate_births_neurons: preallocated capacity exceeded")
        info["n_neurons_burn_end" if fb else "n_neurons_h_end"] = int(nn)
    info["m_scale"] = float(s)
    ss = (log_t[:nlog].copy(), log_r[:nlog].copy(), log_b[:nlog].copy())
    birth[:n] -= T1
    f_surv = float(getattr(p, "f_surv", 1.0))
    if f_surv < 1.0:
        n = _thin_survivors(y, birth, n, f_surv)
    nlog = 0
    n_steps = int(round(float(T_regen) / float(dt)))
    n, nn, nlog, _, overflow = _fast_phase_neurons(
        y, birth, n, 0, n_steps, float(dt), float(p.S1), float(p.c1), float(p.D),
        float(regen_maturation_hazard(p)), float(regen_maturation_delay(p)), bool(curvature), Rd,
        float(r_floor), float(y_cap), ny, 0, float(spec.v_r), float(spec.D_r), edges,
        np.asarray(spec.m_r, dtype=float), 1.0, False, float(spec.n_target), excl, areas, aux,
        log_t, log_r, log_b, nlog,
    )
    if overflow:
        raise RuntimeError("simulate_births_neurons: preallocated capacity exceeded")
    info["n_neurons_r_end"] = int(nn)
    reg = (log_t[:nlog].copy(), log_r[:nlog].copy(), log_b[:nlog].copy())
    return ss, reg, info


def simulate_births_neurons_ref(
    p: Params,
    spec: NeuronSpec,
    seed: int,
    *,
    T_burn: float,
    T1: float,
    T_regen: float,
    dt: float,
    curvature: bool = True,
) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray], dict]:
    """Readable reference for ``simulate_births_neurons`` (numpy, vectorized per step; same model and
    step order, different random streams, so it agrees in distribution only)."""
    if niche_alpha(p) > 0.0:
        raise ValueError("simulate_births_neurons_ref does not support alpha_n (niche filling)")
    rng = np.random.default_rng(seed)
    Rd = float(p.R_disk)
    y_cap, r_floor = y_inner_cap(Rd, params_r_mouth(p))
    areas = exclusion_rings(Rd, y_cap, r_floor)
    nb = areas.size
    excl = float(np.pi * float(p.sigma) ** 2)
    edges = np.asarray(spec.m_edges, dtype=float)

    def ring_of(yy: np.ndarray) -> np.ndarray:
        return np.minimum((yy / RING_UM).astype(int), nb - 1)

    def step_y(yy: np.ndarray, v: float, Dv: float) -> np.ndarray:
        drift = ito_drift_y(v, Dv, np.maximum(Rd - yy, r_floor)) if curvature else v
        out = yy + drift * dt + np.sqrt(2.0 * Dv * dt) * rng.standard_normal(yy.size)
        out = np.where(out < 0.0, -out, out)
        out = np.where(out > y_cap, 2.0 * y_cap - out, out)
        return np.clip(out, 0.0, y_cap)

    def segment(y, birth, ny, t0_steps, n_steps, S, v0, k, a0, vN, DN, m_rates, s, feedback):
        logs = []
        for step in range(n_steps):
            t = (t0_steps + step) * dt
            t_next = t + dt
            m_i = m_rates[np.clip(np.searchsorted(edges, (Rd - ny) / Rd, side="right") - 1, 0, m_rates.size - 1)]
            if feedback and ny.size and m_i.mean() > 0.0:
                s = S / (spec.n_target * m_i.mean())
            ny = ny[rng.random(ny.size) >= 1.0 - np.exp(-s * m_i * dt)]  # kill neurons
            ny = step_y(ny, vN, DN) if ny.size else ny  # move neurons
            if excl > 0.0:  # ring occupancy
                cnt = np.bincount(ring_of(np.concatenate([ny, y])), minlength=nb).astype(float)
                phi = np.minimum(cnt * excl / areas, 1.0)
            n_new = rng.poisson(S * dt)  # inject
            y = np.concatenate([y, np.zeros(n_new)])
            birth = np.concatenate([birth, np.full(n_new, t)])
            yn = step_y(y, v0, p.D)  # move / reflect
            if excl > 0.0:
                yn = np.where(rng.random(y.size) < phi[ring_of(yn)], y, yn)  # accept with prob 1 - phi
            y = yn
            elig = (a0 <= 1e-12) | ((t_next - birth) >= a0)  # mature
            mat = elig & (rng.random(y.size) < 1.0 - np.exp(-k * dt))
            if np.any(mat):
                logs.append(np.c_[np.full(mat.sum(), t_next), Rd - y[mat], birth[mat]])
                ny = np.concatenate([ny, y[mat]])
                y, birth = y[~mat], birth[~mat]
        log = np.concatenate(logs) if logs else np.zeros((0, 3))
        return y, birth, ny, s, log

    ny = _neuron_seed_y(spec, Rd, y_cap, rng)
    y = np.zeros(0)
    birth = np.zeros(0)
    a0 = float(getattr(p, "a0", 0.0) or 0.0)
    n_tot = int(round(float(T1) / float(dt)))
    n_burn = min(int(round(float(T_burn) / float(dt))), n_tot)
    m_h = np.asarray(spec.m_shape_h, dtype=float)
    info = {}
    y, birth, ny, s, log_b = segment(y, birth, ny, 0, n_burn, p.S0, p.c, p.k, a0, spec.v_h, spec.D_h, m_h, 1.0, True)
    info["n_neurons_burn_end"] = int(ny.size)
    y, birth, ny, s, log_h = segment(y, birth, ny, n_burn, n_tot - n_burn, p.S0, p.c, p.k, a0, spec.v_h, spec.D_h,
                                     m_h, s, False)
    info["n_neurons_h_end"] = int(ny.size)
    info["m_scale"] = float(s)
    ss = np.concatenate([log_b, log_h])
    keep = rng.random(y.size) < float(getattr(p, "f_surv", 1.0))  # ablation
    y, birth = y[keep], birth[keep] - T1
    y, birth, ny, _, reg = segment(
        y, birth, np.zeros(0), 0, int(round(float(T_regen) / float(dt))), p.S1, p.c1,
        regen_maturation_hazard(p), regen_maturation_delay(p), spec.v_r, spec.D_r, np.asarray(spec.m_r, float),
        1.0, False,
    )
    info["n_neurons_r_end"] = int(ny.size)
    return (ss[:, 0], ss[:, 1], ss[:, 2]), (reg[:, 0], reg[:, 1], reg[:, 2]), info


def _run_homeostasis_burn(
    p: Params,
    rng: np.random.Generator,
    T1: float,
    dt: float,
    curvature: bool,
    R_disk: float,
) -> List[float]:
    """Return y positions of alive progenitors at t=T1 (flat or curvature dynamics, source S0)."""
    snap_dummy = np.array([T1])

    def source(_t: float) -> float:
        return p.S0

    tracked, _, _ = simulate_adr(
        p,
        0.0,
        T1,
        dt,
        rng,
        source,
        snap_dummy,
        y_max=hist_y_max(R_disk, p.r_mouth),
        n_bins=130,
        traj_birth_after=T1 + 1.0,
        curvature=curvature,
        R_disk=R_disk,
    )
    return [float(tr.y) for tr in tracked if tr.alive]


def run_flat_ss_then_regen(
    p: Params,
    rng: np.random.Generator,
    dt: float = SIM_DT,
    *,
    curvature: bool = False,
) -> FlatSsRegenSim:
    """
    Single SS burn on [0, T1] with maturation log, then regeneration on [0, T_regen] with S1.
    Used to avoid running two identical SS burns when both regeneration and observable-birth PDFs
    are generated for the same parameters and seed offset.
    """
    T1 = T_HOMEOSTASIS_END
    T_regen = T_REGEN_POST_SS
    R_disk = float(p.R_disk)
    mat_ss: MaturationLog = []
    mat_reg: MaturationLog = []
    snap_dummy = np.array([T1])

    def source(_t: float) -> float:
        return p.S0

    tracked_end, _, _ = simulate_adr(
        p,
        0.0,
        T1,
        dt,
        rng,
        source,
        snap_dummy,
        y_max=hist_y_max(R_disk, p.r_mouth),
        n_bins=130,
        traj_birth_after=T1 + 1.0,
        curvature=curvature,
        R_disk=R_disk,
        maturation_log=mat_ss,
    )
    initial_ys = [float(tr.y) for tr in tracked_end if tr.alive]
    initial_births = [float(tr.birth) - T1 for tr in tracked_end if tr.alive]
    initial_stages = [int(tr.stage) for tr in tracked_end if tr.alive]
    n_snap_reg = max(40, int(round(T_regen)))
    snap_reg = np.linspace(0.0, T_regen, n_snap_reg)
    parts, y_cent2, H2 = simulate_regen_from_ss(
        p,
        initial_ys,
        T_regen,
        dt,
        rng,
        snap_reg,
        y_max=hist_y_max(R_disk, p.r_mouth),
        n_bins=130,
        curvature=curvature,
        R_disk=R_disk,
        S1=p.S1,
        max_traj_particles=140,
        maturation_log=mat_reg,
        initial_births=initial_births,
        initial_stages=initial_stages,
    )
    return FlatSsRegenSim(parts=parts, y_cent=y_cent2, H=H2, mat_ss=mat_ss, mat_reg=mat_reg, snap_reg=snap_reg)


def run_ss_regen_sim(p: Params, seed: int, *, curvature: bool = False) -> FlatSsRegenSim:
    """One SS + regen run with maturation logs (flat or curvature)."""
    rng = np.random.default_rng(seed + (424242 if curvature else 0))
    return run_flat_ss_then_regen(p, rng, curvature=curvature)


def plot_homeostasis_variant(p: Params, seed: int, out_path: str, *, curvature: bool) -> None:
    """One figure: trajectories + last-30-snapshot densities, exp fit to mean, matching theory."""
    rng = np.random.default_rng(seed + (31337 if curvature else 0))
    T0, T1 = 0.0, T_HOMEOSTASIS_END
    dt = SIM_DT
    snap_window = 30.0
    n_snap = 30
    snap = np.linspace(T1 - snap_window, T1, n_snap)

    def source(_t: float) -> float:
        return p.S0

    traj_birth_after = T1 - 55.0
    R_disk = float(p.R_disk)
    parts, y_cent, H = simulate_adr(
        p,
        T0,
        T1,
        dt,
        rng,
        source,
        snap,
        y_max=hist_y_max(R_disk, p.r_mouth),
        n_bins=130,
        traj_birth_after=traj_birth_after,
        curvature=curvature,
        R_disk=R_disk,
    )

    gam_flat = gamma_flat(p.c, p.D, p.k)
    gam_curv_R = gamma_curv_at_r(R_disk, p.c, p.D, p.k)
    y_fine = np.linspace(0.0, hist_y_max(R_disk, p.r_mouth), 500)
    mean_H = np.mean(H, axis=0)
    y_max_bin = float(np.max(y_cent))

    peak_emp = float(np.max(mean_H))
    if not curvature:
        u_theory_plot = u_steady_flat(y_fine, p.S0, p.c, p.D, p.k)
        theory_label = rf"flat $u_{{\rm ss}}$ ($\gamma={gam_flat:.3f}$)"
        gam_fit0 = gam_flat
    else:
        shape = np.nan_to_num(
            u_curvature_wkb_shape(y_fine, R_disk, p.c, p.D, p.k), nan=0.0, posinf=0.0
        )
        A_curv = amplitude_curv_wkb(p.S0, R_disk, p.c, p.D, p.k)
        u_theory_plot = A_curv * shape
        theory_label = rf"curv.\ WKB $u_{{\rm ss}}$ ($R={R_disk:g}$)"
        gam_fit0 = max(gam_curv_R, 1e-6)

    def exp_model(y: np.ndarray, A: float, g: float) -> np.ndarray:
        return A * np.exp(-g * y)

    thresh = 0.02 * peak_emp if peak_emp > 0 else 0.0
    mask = mean_H > thresh
    gamma_fit = float("nan")
    y_fit = np.linspace(0.0, y_max_bin, 250)
    if np.count_nonzero(mask) >= 4:
        try:
            popt, _ = curve_fit(
                exp_model,
                y_cent[mask],
                mean_H[mask],
                p0=[peak_emp, gam_fit0],
                bounds=([0.0, 1e-8], [1e4 * max(peak_emp, 1e-12), 500.0]),
                maxfev=20000,
            )
            gamma_fit = float(popt[1])
            u_fit_plot = exp_model(y_fit, float(popt[0]), gamma_fit)
        except (RuntimeError, ValueError):
            u_fit_plot = np.full_like(y_fit, np.nan)
    else:
        u_fit_plot = np.full_like(y_fit, np.nan)

    mode_title = "Curvature drift" if curvature else "Flat drift"
    traj_color = "C4" if curvature else "C0"

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.5))
    ax = axes[0]
    for tr in parts:
        if not tr.record_traj or len(tr.traj_t) == 0:
            continue
        ax.plot(tr.traj_t, tr.traj_y, lw=0.35, alpha=0.22, color=traj_color)
    ax.set_xlim(max(T0, traj_birth_after - 5.0), T1)
    ax.set_xlabel("time")
    ax.set_ylabel(r"inward distance $y = R - r$")
    ax.set_title(rf"{mode_title}: $t \geq {traj_birth_after:.0f}$ (all trajectories in window)")
    ax.set_ylim(0.0, None)

    ax = axes[1]
    n = len(snap)
    for j in range(n):
        ax.plot(
            y_cent,
            H[j, :],
            color=plt.cm.viridis(j / max(n - 1, 1)),
            lw=0.75,
            alpha=0.38,
        )
    ax.plot(y_cent, mean_H, color="k", lw=2.2, label="mean (30 snapshots)")
    if np.all(np.isfinite(u_fit_plot)):
        ax.plot(
            y_fit,
            u_fit_plot,
            color="C3",
            lw=2.0,
            ls="-",
            label=rf"exp fit ($\hat{{\gamma}}={gamma_fit:.3f}$)",
        )
    ax.plot(y_fine, u_theory_plot, "k--", lw=1.9, label=theory_label)
    ax.set_xlabel("y")
    ax.set_ylabel(r"$u(y)$ (particle est.; counts$/\Delta y$)")
    ax.set_title(rf"$u(y,t)$: $t \in [{T1 - snap_window:.0f},\, {T1:.0f}]$; mean, fit, theory")
    style_birth_plot_legend(ax, loc="upper right")

    supt = (
        rf"Homeostasis — {mode_title} sim., $t\in[{T0},{T1}]$: "
        rf"$D_P={p.D}$, $v_P={p.c}$, $c_{{\rm diff}}={p.k}$, $S_0={p.S0}$"
    )
    if curvature:
        supt += rf", $R={R_disk:g}$"
    else:
        supt += rf", $\gamma_{{\rm flat}}={gam_flat:.3f}$"
    if np.isfinite(gamma_fit):
        supt += rf", $\hat{{\gamma}}={gamma_fit:.3f}$"
    fig.suptitle(supt)
    for ax in axes.ravel():
        style_birth_plot_axes(ax)
    finalize_birth_plot_figure(fig)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_homeostasis_flat(p: Params, seed: int, out_path: str) -> None:
    plot_homeostasis_variant(p, seed, out_path, curvature=False)


def plot_homeostasis_curv(p: Params, seed: int, out_path: str) -> None:
    plot_homeostasis_variant(p, seed, out_path, curvature=True)


def compute_excess_front_moments(
    H: np.ndarray,
    y_cent: np.ndarray,
    snap: np.ndarray,
    *,
    tau_fit_max: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float]:
    """
    Excess u vs SS at t=0: excess_j(y) = max(H[j]-H[0], 0). Binned mean/var of y under excess.

    Linear fits on snapshots with 0 < tau <= tau_fit_max:
      mu_excess ≈ mu0 + v_fit * tau,  var_excess ≈ var0 + slope_var * tau.

    Returns (tau, mu_exc, var_exc, v_fit, v_fit_stderr, slope_var, slope_var_stderr).
    Inadequate data → NaNs for fit outputs.
    """
    dy = float(y_cent[1] - y_cent[0])
    H0 = np.asarray(H[0], dtype=float)
    n_snap = H.shape[0]
    mu_exc = np.full(n_snap, np.nan, dtype=float)
    var_exc = np.full(n_snap, np.nan, dtype=float)
    tau = np.asarray(snap, dtype=float)

    for j in range(n_snap):
        excess = np.maximum(np.asarray(H[j], dtype=float) - H0, 0.0)
        w = excess * dy
        sw = float(np.sum(w))
        if sw < 1e-14:
            continue
        mu_j = float(np.sum(y_cent * w) / sw)
        var_j = float(np.sum((y_cent - mu_j) ** 2 * w) / sw)
        mu_exc[j] = mu_j
        var_exc[j] = var_j

    m = np.isfinite(mu_exc) & np.isfinite(var_exc) & (tau > 0.0) & (tau <= tau_fit_max)
    if np.count_nonzero(m) < 4:
        return tau, mu_exc, var_exc, float("nan"), float("nan"), float("nan"), float("nan")

    t_m = tau[m]
    mu_m = mu_exc[m]
    var_m = var_exc[m]
    lr_mu = linregress(t_m, mu_m)
    lr_var = linregress(t_m, var_m)
    return (
        tau,
        mu_exc,
        var_exc,
        float(lr_mu.slope),
        float(lr_mu.stderr) if lr_mu.stderr is not None else float("nan"),
        float(lr_var.slope),
        float(lr_var.stderr) if lr_var.stderr is not None else float("nan"),
    )


def compute_incremental_birth_moments(
    mat_reg: MaturationLog,
    R_disk: float,
    *,
    t_start: float = 0.0,
    t_end: float,
    y_max: float,
    n_y_bins: int,
    dt_bin: float,
    tau_fit_max: float,
    birth_time_min: float = 0.0,
    tau_plot_zero: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float]:
    """
    Bin maturation events into non-overlapping time windows (each row is *new* arrivals in that
    window — same object class as a leading packet in the step response, unlike cumulative COM).

    For each window, compute weighted mean y and var(y) of events with y = R_disk - r
    (log stores r = R_disk - y). Linear regression on 0 < τ <= tau_fit_max gives v_fit and
    d(var)/dτ vs theory c (or c-D/R, the Itô drift near the rim) and 2D, with τ = (bin center) - tau_plot_zero.

    If ``birth_time_min`` is 0 (default), only events with logged birth_time >= 0 are used,
    excluding regeneration SS legacy tracks (negative birth). Observable-birth plots pass
    ``birth_time_min=-inf`` for regeneration so SS legacy maturations are included. Use
    ``t_start`` / ``t_end`` to restrict absolute model time (e.g. late SS window).
    """
    y_edges = np.linspace(0.0, y_max, n_y_bins + 1)
    y_cent = 0.5 * (y_edges[:-1] + y_edges[1:])
    t_edges = np.arange(t_start, t_end + dt_bin, dt_bin)
    n_t = len(t_edges) - 1
    if n_t < 1:
        return (
            np.array([], dtype=float),
            np.array([], dtype=float),
            np.array([], dtype=float),
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
        )
    counts = np.zeros((n_t, n_y_bins), dtype=float)
    Rd = float(R_disk)
    for ev in mat_reg:
        if len(ev) >= 3:
            t_ev, r_ev, b_ev = float(ev[0]), float(ev[1]), float(ev[2])
        else:
            t_ev, r_ev = float(ev[0]), float(ev[1])
            b_ev = birth_time_min
        if b_ev < birth_time_min:
            continue
        if not (t_start < t_ev <= t_end):
            continue
        y_ev = Rd - float(r_ev)
        if not (0.0 <= y_ev <= y_max):
            continue
        jt = int(np.searchsorted(t_edges, t_ev, side="right") - 1)
        jt = int(np.clip(jt, 0, n_t - 1))
        jy = int(np.searchsorted(y_edges, y_ev, side="right") - 1)
        jy = int(np.clip(jy, 0, n_y_bins - 1))
        counts[jt, jy] += 1.0

    tau_c = 0.5 * (t_edges[:-1] + t_edges[1:]) - tau_plot_zero
    mu_y = np.full(n_t, np.nan, dtype=float)
    var_y = np.full(n_t, np.nan, dtype=float)
    for j in range(n_t):
        w = counts[j, :]
        sw = float(np.sum(w))
        if sw < 1e-12:
            continue
        mu_j = float(np.sum(y_cent * w) / sw)
        var_j = float(np.sum((y_cent - mu_j) ** 2 * w) / sw)
        mu_y[j] = mu_j
        var_y[j] = var_j

    m = np.isfinite(mu_y) & np.isfinite(var_y) & (tau_c > 0.0) & (tau_c <= tau_fit_max)
    if np.count_nonzero(m) < 4:
        return tau_c, mu_y, var_y, float("nan"), float("nan"), float("nan"), float("nan")

    lr_mu = linregress(tau_c[m], mu_y[m])
    lr_var = linregress(tau_c[m], var_y[m])
    return (
        tau_c,
        mu_y,
        var_y,
        float(lr_mu.slope),
        float(lr_mu.stderr) if lr_mu.stderr is not None else float("nan"),
        float(lr_var.slope),
        float(lr_var.stderr) if lr_var.stderr is not None else float("nan"),
    )


def plot_regeneration_variant(
    p: Params,
    seed: int,
    out_path: str,
    *,
    curvature: bool,
    flat_cached: Optional[FlatSsRegenSim] = None,
) -> None:
    """
    Regeneration: end homeostasis at T1, use alive y as t=0; then source S1 for T_regen
    model time units (same as homeostasis) with n_snap snapshot densities on [0, T_regen],
    exp fit to mean, and step-response theory.

    If ``flat_cached`` is provided and ``curvature`` is False, reuse its particles / histograms
    (caller must have built it with the same ``p`` and matching flat RNG convention).
    """
    rng = np.random.default_rng(seed + (424242 if curvature else 1))
    T1 = T_HOMEOSTASIS_END
    dt = SIM_DT
    T_regen = T_REGEN_POST_SS
    n_snap = max(40, int(round(T_regen)))
    snap = np.linspace(0.0, T_regen, n_snap)
    R_disk = float(p.R_disk)

    if not curvature and flat_cached is not None:
        parts = flat_cached.parts
        y_cent = flat_cached.y_cent
        H = flat_cached.H
        snap = flat_cached.snap_reg
    else:
        initial_ys = _run_homeostasis_burn(p, rng, T1, dt, curvature, R_disk)
        parts, y_cent, H = simulate_regen_from_ss(
            p,
            initial_ys,
            T_regen,
            dt,
            rng,
            snap,
            y_max=hist_y_max(R_disk, p.r_mouth),
            n_bins=130,
            curvature=curvature,
            R_disk=R_disk,
            S1=p.S1,
            max_traj_particles=140,
        )

    gam_flat = gamma_flat(p.c, p.D, p.k)
    y_fine = np.linspace(0.0, hist_y_max(R_disk, p.r_mouth), 500)
    mean_H = np.mean(H, axis=0)
    y_max_bin = float(np.max(y_cent))
    peak_emp = float(np.max(mean_H))
    dS = p.S1 - p.S0

    u0_flat = u_steady_flat(y_fine, p.S0, p.c, p.D, p.k)
    w_flat = w_step_flat_vec(y_fine, T_regen, dS, p.c1, p.D, p.k)
    raw_theory_flat = u0_flat + w_flat

    if curvature:
        u0_shape = u_curvature_wkb_shape(y_fine, R_disk, p.c, p.D, p.k)
        u0_shape = np.nan_to_num(u0_shape, nan=0.0, posinf=0.0)
        k_r = p.k - p.c1 / R_disk
        if k_r > 1e-8:
            w_c = w_step_curv_frozen_vec(y_fine, T_regen, dS, p.c1, p.D, p.k, R_disk)
        else:
            w_c = w_step_flat_vec(y_fine, T_regen, dS, p.c1, p.D, p.k)
        A_curv = amplitude_curv_wkb(p.S0, R_disk, p.c, p.D, p.k)
        u_theory_plot = A_curv * u0_shape + w_c
        theory_label = rf"WKB $u_{{\rm ss}}^{{(0)}}$ + $w_{{\rm curv}}$ ($\tau={T_regen:g}$)"
        gam_fit0 = max(gamma_curv_at_r(R_disk, p.c, p.D, p.k), 1e-6)
    else:
        u_theory_plot = raw_theory_flat
        theory_label = rf"$u_{{\rm ss}}^{{(0)}}+w$ flat step ($\tau={T_regen:g}$)"
        gam_fit0 = gam_flat

    def exp_model(y: np.ndarray, A: float, g: float) -> np.ndarray:
        return A * np.exp(-g * y)

    thresh = 0.02 * peak_emp if peak_emp > 0 else 0.0
    mask = mean_H > thresh
    gamma_fit = float("nan")
    y_fit = np.linspace(0.0, y_max_bin, 250)
    if np.count_nonzero(mask) >= 4:
        try:
            popt, _ = curve_fit(
                exp_model,
                y_cent[mask],
                mean_H[mask],
                p0=[peak_emp, gam_fit0],
                bounds=([0.0, 1e-8], [1e4 * max(peak_emp, 1e-12), 500.0]),
                maxfev=20000,
            )
            gamma_fit = float(popt[1])
            u_fit_plot = exp_model(y_fit, float(popt[0]), gamma_fit)
        except (RuntimeError, ValueError):
            u_fit_plot = np.full_like(y_fit, np.nan)
    else:
        u_fit_plot = np.full_like(y_fit, np.nan)

    mode = "Curvature" if curvature else "Flat"
    traj_color = "C4" if curvature else "C1"

    # H is counts per Δy (particle line density), whose mean moves with the Itô drift c1 - D/r.
    # The areal front c1 + D/R (eq. curv-front-early) describes P, not this histogram.
    tau_fit_max = float(min(40.0, max(15.0, 0.28 * T_regen)))
    v_theory = (p.c1 - p.D / R_disk) if curvature else p.c1
    dvar_theory = 2.0 * p.D
    tau_m, mu_exc, var_exc, v_fit, v_se, dvar_fit, dvar_se = compute_excess_front_moments(
        H, y_cent, snap, tau_fit_max=tau_fit_max
    )
    mfit = np.isfinite(mu_exc) & np.isfinite(var_exc) & (tau_m > 0.0) & (tau_m <= tau_fit_max)
    rel_err_v = (
        abs(v_fit - v_theory) / max(abs(v_theory), 1e-12) if np.isfinite(v_fit) else float("nan")
    )
    rel_err_dvar = (
        abs(dvar_fit - dvar_theory) / max(abs(dvar_theory), 1e-12)
        if np.isfinite(dvar_fit)
        else float("nan")
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 11.0))
    ax_tr = axes[0, 0]
    ax_den = axes[0, 1]
    ax_mu = axes[1, 0]
    ax_var = axes[1, 1]

    for tr in parts:
        if not tr.record_traj or len(tr.traj_t) == 0:
            continue
        ax_tr.plot(tr.traj_t, tr.traj_y, lw=0.55, alpha=0.28, color=traj_color)
    ax_tr.axvline(0.0, color="k", ls="--", lw=1.0, label=r"$t=0$: SS end $\to S_1$")
    ax_tr.set_xlim(0.0, T_regen)
    ax_tr.set_xlabel(r"time after SS end ($t=0$)")
    ax_tr.set_ylabel(r"$y = R - r$")
    ax_tr.set_title(rf"{mode}: trajectories ($n={n_snap}$, $\Delta t={dt}$)")
    style_birth_plot_legend(ax_tr, loc="upper left")
    ax_tr.set_ylim(0.0, None)

    for j in range(n_snap):
        ax_den.plot(
            y_cent,
            H[j, :],
            color=plt.cm.plasma(j / max(n_snap - 1, 1)),
            lw=0.75,
            alpha=0.42,
        )
    ax_den.plot(y_cent, mean_H, color="k", lw=2.2, label=f"mean ({n_snap} snapshots)")
    if np.all(np.isfinite(u_fit_plot)):
        ax_den.plot(
            y_fit,
            u_fit_plot,
            color="C3",
            lw=2.0,
            ls="-",
            label=rf"exp fit ($\hat{{\gamma}}={gamma_fit:.3f}$)",
        )
    ax_den.plot(y_fine, u_theory_plot, "k--", lw=1.9, label=theory_label)
    ax_den.set_xlabel("y")
    ax_den.set_ylabel(r"$u(y)$ (particle est.; counts$/\Delta y$)")
    ax_den.set_title(rf"$u(y,t)$: $t \in [0,\,{T_regen:g}]$; mean, fit, theory")
    style_birth_plot_legend(ax_den, loc="upper right")

    good = np.isfinite(mu_exc) & np.isfinite(var_exc) & (tau_m >= 0.0)
    ax_mu.scatter(tau_m[good], mu_exc[good], s=SCATTER_SIZE_BINNED, alpha=0.55, c="C0", edgecolors="none")
    ax_var.scatter(tau_m[good], var_exc[good], s=SCATTER_SIZE_BINNED, alpha=0.55, c="C2", edgecolors="none")

    tf = np.linspace(0.0, tau_fit_max, 120)
    if np.isfinite(v_fit) and np.count_nonzero(mfit) >= 4:
        lr_mu = linregress(tau_m[mfit], mu_exc[mfit])
        lr_var = linregress(tau_m[mfit], var_exc[mfit])
        ax_mu.plot(
            tf,
            lr_mu.intercept + lr_mu.slope * tf,
            color="C0",
            lw=2.0,
            label=rf"linear fit $v_{{\rm fit}}={v_fit:.3f}$",
        )
        ax_mu.plot(tf, v_theory * tf, "k--", lw=1.8, label=rf"theory $y\approx v\tau$, $v={v_theory:.3f}$")
        ax_var.plot(
            tf,
            lr_var.intercept + lr_var.slope * tf,
            color="C2",
            lw=2.0,
            label=rf"fit $d\sigma^2/d\tau={dvar_fit:.4f}$",
        )
        ax_var.plot(tf, dvar_theory * tf, "k--", lw=1.8, label=rf"theory $2D={dvar_theory:.4f}$")
    ax_mu.set_xlim(0.0, tau_fit_max * 1.02)
    ax_mu.set_xlabel(r"time $\tau$ after SS end")
    ax_mu.set_ylabel(r"mean $y$ under excess $H-H_0$")
    ax_mu.set_title(rf"Excess front (fit window $\tau \leq {tau_fit_max:g}$)")
    style_birth_plot_legend(ax_mu, loc="lower right")

    ax_var.set_xlim(0.0, tau_fit_max * 1.02)
    ax_var.set_xlabel(r"time $\tau$ after SS end")
    ax_var.set_ylabel(r"var$(y)$ under excess $H-H_0$")
    ax_var.set_title(rf"Excess width ($d\sigma^2/d\tau$ vs $2D$)")
    style_birth_plot_legend(ax_var, loc="lower right")

    fit_txt = (
        rf"$v$: fit={v_fit:.3f} (theory {v_theory:.3f}), "
        rf"rel.\ err.={rel_err_v:.2f}"
        if np.isfinite(v_fit)
        else r"$v$: fit failed (increase $\tau$ window or bins)"
    )
    fit_txt += "\n"
    fit_txt += (
        rf"$d\sigma^2/d\tau$: fit={dvar_fit:.4f} (theory $2D$={dvar_theory:.4f}), "
        rf"rel.\ err.={rel_err_dvar:.2f}"
        if np.isfinite(dvar_fit)
        else r"$d\sigma^2/d\tau$: fit failed"
    )
    fig.text(
        0.5,
        0.01,
        fit_txt,
        ha="center",
        va="bottom",
        fontsize=8,
        family="monospace",
        transform=fig.transFigure,
    )

    fig.suptitle(
        rf"Regeneration — {mode}: SS burn $[0,{T1:g}]$ then $S_1$ on $[0,{T_regen:g}]$ "
        rf"({n_snap} snaps); $\Delta S={dS}$, $D_P={p.D}$, $v_{{P,1}}={p.c1}$, $c_{{\rm diff}}={p.k}$ (SS $v_P={p.c}$)",
        y=0.995,
    )
    for ax in axes.ravel():
        style_birth_plot_axes(ax)
    finalize_birth_plot_figure(fig, rect=(0.0, 0.09, 1.0, 0.95))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_regeneration_flat(
    p: Params, seed: int, out_path: str, *, flat_cached: Optional[FlatSsRegenSim] = None
) -> None:
    plot_regeneration_variant(p, seed, out_path, curvature=False, flat_cached=flat_cached)


def plot_regeneration_curv(p: Params, seed: int, out_path: str) -> None:
    plot_regeneration_variant(p, seed, out_path, curvature=True, flat_cached=None)


def maturation_events_norm(
    log: MaturationLog,
    R_disk: float,
    *,
    t_start: float,
    t_end: float,
    birth_time_min: float = float("-inf"),
) -> Tuple[np.ndarray, np.ndarray]:
    """Model time and mouth-centered r/R_disk (clipped to [0, 1]) for maturation events."""
    Rd = float(R_disk)
    t_out: List[float] = []
    r_out: List[float] = []
    for ev in log:
        if len(ev) >= 3:
            t_ev, r_ev, b_ev = float(ev[0]), float(ev[1]), float(ev[2])
        else:
            t_ev, r_ev = float(ev[0]), float(ev[1])
            b_ev = birth_time_min
        if b_ev < birth_time_min:
            continue
        if not (t_start < t_ev <= t_end):
            continue
        t_out.append(t_ev)
        r_out.append(float(np.clip(r_ev / Rd, 0.0, 1.0)))
    return np.asarray(t_out, dtype=float), np.asarray(r_out, dtype=float)


def maturation_events_disk(
    log: MaturationLog,
    R_disk: float,
    *,
    t_start: float,
    t_end: float,
    birth_time_min: float = float("-inf"),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""
    Maturation times and unit-disk coordinates on $r/R\in[0,1]$.

    Log entries are ``(t, r, birth_time)`` or ``(t, r, birth_time, theta)``; missing theta
    is treated as 0 (legacy logs).
    """
    Rd = float(R_disk)
    t_out: List[float] = []
    x_out: List[float] = []
    y_out: List[float] = []
    r_out: List[float] = []
    for ev in log:
        if len(ev) >= 4:
            t_ev, r_ev, b_ev, th_ev = float(ev[0]), float(ev[1]), float(ev[2]), float(ev[3])
        elif len(ev) >= 3:
            t_ev, r_ev, b_ev = float(ev[0]), float(ev[1]), float(ev[2])
            th_ev = 0.0
        else:
            t_ev, r_ev = float(ev[0]), float(ev[1])
            b_ev = birth_time_min
            th_ev = 0.0
        if b_ev < birth_time_min:
            continue
        if not (t_start < t_ev <= t_end):
            continue
        rr = float(np.clip(r_ev / Rd, 0.0, 1.0))
        t_out.append(t_ev)
        x_out.append(rr * float(np.cos(th_ev)))
        y_out.append(rr * float(np.sin(th_ev)))
        r_out.append(rr)
    return (
        np.asarray(t_out, dtype=float),
        np.asarray(x_out, dtype=float),
        np.asarray(y_out, dtype=float),
        np.asarray(r_out, dtype=float),
    )


def _y_range_for_incremental_panel(
    y_scatter_parts: List[np.ndarray],
    line_fit_t: np.ndarray,
    line_lrs: List[Any],
    *,
    theory_curves: Optional[Tuple[np.ndarray, ...]] = None,
) -> Tuple[float, float]:
    """Y-axis limits from binned scatters, optional linreg lines, optional extra curves (+ margin)."""
    ys: List[float] = []
    for a in y_scatter_parts:
        if getattr(a, "size", 0):
            ys.extend(float(x) for x in np.asarray(a).ravel() if np.isfinite(x))
    for lr in line_lrs:
        if lr is not None:
            yf = lr.intercept + lr.slope * line_fit_t
            ys.extend(float(x) for x in np.asarray(yf).ravel() if np.isfinite(x))
    if theory_curves:
        for arr in theory_curves:
            ys.extend(float(x) for x in np.asarray(arr).ravel() if np.isfinite(x))
    if len(ys) < 1:
        return 0.0, 1.0
    lo, hi = min(ys), max(ys)
    if lo >= hi:
        lo, hi = lo - 0.05, hi + 0.05
    pad = 0.06 * max(hi - lo, 1e-9)
    return lo - pad, hi + pad


def plot_observable_neuron_birth_r_vs_t(
    p: Params,
    seed: int,
    out_path: str,
    *,
    curvature: bool,
    birth_align_replicates: int = 1,
    flat_ss_regen_cache: Optional[FlatSsRegenSim] = None,
    show_incremental_theory: bool = False,
) -> None:
    r"""
    2×2 layout (as in ``particle_observable_births_flat.pdf``): scatters on top; bottom row
    **incremental mean and variance of** ``r/R_{\rm disk}`` **from maturation-time bins** aligned
    with the scatters (late SS shifted to $\tau=0$). Mean bin width matches
    ``real_data_birth_front_plots.default_incremental_dt``: $\Delta t_\mu=\tau_{\rm ss}/100$
    and $\Delta t_\sigma=\max(5\Delta t_\mu,\,\tau_{\rm ss}/30)$ in hours, with
    $\tau_{\rm ss}$ the late-SS window span ($T_1-T_{\rm SS\,late}$). Variance bins require
    $\geq 2$ maturations. Linear fits use the full plotted $\tau$ span. Optional ADR reference
    curves (``--show-incremental-theory``): rim mean and $2D/R^2$ variance slope.

    If ``flat_ss_regen_cache`` is set (flat mode, rep 0), reuse its maturation logs instead of
    re-running the SS burn + regeneration once.
    """
    T1 = T_HOMEOSTASIS_END
    dt = SIM_DT
    T_regen = T_REGEN_POST_SS
    t_ss_lo = T_SS_LATE_START
    R_disk = float(p.R_disk)
    n_rep = max(1, int(birth_align_replicates))

    mat_ss: MaturationLog = []
    mat_reg: MaturationLog = []
    snap_dummy = np.array([T1])
    n_snap_reg = max(40, int(round(T_regen)))
    snap_reg = np.linspace(0.0, T_regen, n_snap_reg)

    def source_ss(_t: float) -> float:
        return p.S0

    for rep in range(n_rep):
        if not curvature and flat_ss_regen_cache is not None and rep == 0:
            mat_ss_rep = list(flat_ss_regen_cache.mat_ss)
            mat_reg_rep = list(flat_ss_regen_cache.mat_reg)
        else:
            rng = np.random.default_rng(seed + (424242 if curvature else 1) + rep * 100_003)
            mat_ss_rep = []
            tracked_end, _, _ = simulate_adr(
                p,
                0.0,
                T1,
                dt,
                rng,
                source_ss,
                snap_dummy,
                y_max=hist_y_max(R_disk, p.r_mouth),
                n_bins=130,
                traj_birth_after=T1 + 1.0,
                curvature=curvature,
                R_disk=R_disk,
                maturation_log=mat_ss_rep if rep == 0 else None,
            )
            initial_ys = [float(tr.y) for tr in tracked_end if tr.alive]
            mat_reg_rep = []
            simulate_regen_from_ss(
                p,
                initial_ys,
                T_regen,
                dt,
                rng,
                snap_reg,
                y_max=hist_y_max(R_disk, p.r_mouth),
                n_bins=130,
                curvature=curvature,
                R_disk=R_disk,
                S1=p.S1,
                max_traj_particles=140,
                maturation_log=mat_reg_rep,
            )
        if rep == 0:
            mat_ss = mat_ss_rep
        mat_reg.extend(mat_reg_rep)

    ss_key = "late SS"
    reg_key = "regeneration"
    t_h, r_h = maturation_events_norm(
        mat_ss, R_disk, t_start=t_ss_lo, t_end=T1, birth_time_min=float("-inf")
    )
    t_r, r_r = maturation_events_norm(
        mat_reg, R_disk, t_start=0.0, t_end=T_regen, birth_time_min=float("-inf")
    )

    ss_span = max(T1 - t_ss_lo, 1.0)
    reg_span = max(T_regen, 1.0)
    overlay_t_max = max(ss_span, reg_span)

    # Same default mean / var bin widths as real_data_birth_front_plots (span → max(3, span/100), etc.).
    dt_bin, dt_var = default_incremental_dt(ss_span, None, None)

    # Overlay axis: SS shifted to t=0; regen already on [0, T_regen].
    t_h0 = t_h - t_ss_lo
    t_r0 = t_r.copy()

    series_overlay = [(t_h0, r_h), (t_r0, r_r)]
    bins_mu = incremental_radial_moments_shared_bins(
        series_overlay, 0.0, overlay_t_max, dt_bin, min_count_for_var=1
    )
    tau_c, mu_h, _ = bins_mu[0]
    _, mu_r, _ = bins_mu[1]

    bins_var = incremental_radial_moments_shared_bins(
        series_overlay, 0.0, overlay_t_max, dt_var, min_count_for_var=2
    )
    tau_cv, _, var_h = bins_var[0]
    _, _, var_r = bins_var[1]

    fit_lo, fit_hi = -1e-6, overlay_t_max + 1e-6
    # Event means follow the particle Itô drift c - D/r near the rim, not the areal front c + D/R.
    v_y_ss = (p.c - p.D / R_disk) if curvature else p.c
    v_rr_ss = -v_y_ss / R_disk
    v_y_reg = (p.c1 - p.D / R_disk) if curvature else p.c1
    v_rr_reg = -v_y_reg / R_disk
    dvar_rr_theory = 2.0 * p.D / (R_disk * R_disk)
    _mu_theory = v_rr_ss if show_incremental_theory else None
    _mu_theory_reg = v_rr_reg if show_incremental_theory else None
    inf_mu_h = incremental_slope_inference(
        tau_c, mu_h, fit_lo, fit_hi, slope_theory=_mu_theory
    )
    inf_mu_r = incremental_slope_inference(
        tau_c, mu_r, fit_lo, fit_hi, slope_theory=_mu_theory_reg
    )
    v_h = inf_mu_h.slope if inf_mu_h is not None else float("nan")
    v_r = inf_mu_r.slope if inf_mu_r is not None else float("nan")
    inf_var_h = incremental_slope_inference(
        tau_cv, var_h, fit_lo, fit_hi, slope_theory=dvar_rr_theory if show_incremental_theory else None
    )
    inf_var_r = incremental_slope_inference(
        tau_cv, var_r, fit_lo, fit_hi, slope_theory=dvar_rr_theory if show_incremental_theory else None
    )
    dvar_h = inf_var_h.slope if inf_var_h is not None else float("nan")
    dvar_r = inf_var_r.slope if inf_var_r is not None else float("nan")

    mode = "curvature" if curvature else "flat"
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5))
    ax0h, ax0r = axes[0, 0], axes[0, 1]
    ax_mu, ax_var = axes[1, 0], axes[1, 1]

    ax0h.scatter(t_h, r_h, s=SCATTER_SIZE_BIRTH, alpha=0.35, c="C0", edgecolors="none")
    ax0h.set_xlim(t_ss_lo, T1)
    ax0h.set_xlabel("time (h)")
    ax0h.set_ylabel(r"$r\,/\,R$ (mouth at $r=0$)")
    ax0h.set_title(f"{ss_key}: births (n={len(t_h)})")
    ax0h.set_ylim(0.0, 1.02)

    ax0r.scatter(t_r, r_r, s=SCATTER_SIZE_BIRTH, alpha=0.35, c="C1", edgecolors="none")
    ax0r.set_xlim(0.0, T_regen)
    ax0r.set_xlabel("time (h)")
    ax0r.set_ylabel(r"$r\,/\,R$ (mouth at $r=0$)")
    ax0r.set_title(f"{reg_key}: births (n={len(t_r)})")
    ax0r.set_ylim(0.0, 1.02)

    gh = np.isfinite(mu_h)
    gr = np.isfinite(mu_r)
    ax_mu.scatter(tau_c[gh], mu_h[gh], s=SCATTER_SIZE_BINNED, alpha=0.7, c="C0", edgecolors="none")
    ax_mu.scatter(tau_c[gr], mu_r[gr], s=SCATTER_SIZE_BINNED, alpha=0.7, c="C1", edgecolors="none")

    tf_fit = np.linspace(0.0, overlay_t_max, max(50, int(overlay_t_max)))
    if inf_mu_h is not None and np.isfinite(v_h):
        ax_mu.plot(
            tf_fit,
            inf_mu_h.intercept + inf_mu_h.slope * tf_fit,
            color="C0",
            lw=2.0,
            ls="-",
            label=format_vbirth_legend(ss_key, inf_mu_h),
        )
    if inf_mu_r is not None and np.isfinite(v_r):
        ax_mu.plot(
            tf_fit,
            inf_mu_r.intercept + inf_mu_r.slope * tf_fit,
            color="C1",
            lw=2.0,
            ls="-",
            label=format_vbirth_legend(reg_key, inf_mu_r),
        )
    if show_incremental_theory:
        tf_theory = np.linspace(0.0, overlay_t_max, max(50, int(overlay_t_max)))
        ax_mu.plot(
            tf_theory,
            1.0 + v_rr_ss * tf_theory,
            "k:",
            lw=1.5,
            label=rf"SS theory ($v_P$), slope $={v_rr_ss:.5f}$",
        )
        ax_mu.plot(
            tf_theory,
            1.0 + v_rr_reg * tf_theory,
            "k--",
            lw=1.5,
            label=rf"regen theory ($v_{{P,1}}$), slope $={v_rr_reg:.5f}$",
        )
    else:
        tf_theory = tf_fit

    gvh = np.isfinite(var_h)
    gvr = np.isfinite(var_r)
    ax_var.scatter(tau_cv[gvh], var_h[gvh], s=SCATTER_SIZE_BINNED, alpha=0.7, c="C0", edgecolors="none")
    ax_var.scatter(tau_cv[gvr], var_r[gvr], s=SCATTER_SIZE_BINNED, alpha=0.7, c="C1", edgecolors="none")

    if inf_var_h is not None and np.isfinite(dvar_h):
        ax_var.plot(
            tf_fit,
            inf_var_h.intercept + inf_var_h.slope * tf_fit,
            color="C0",
            lw=2.0,
            ls="-",
            label=format_var_slope_legend(ss_key, inf_var_h),
        )
    if inf_var_r is not None and np.isfinite(dvar_r):
        ax_var.plot(
            tf_fit,
            inf_var_r.intercept + inf_var_r.slope * tf_fit,
            color="C1",
            lw=2.0,
            ls="-",
            label=format_var_slope_legend(reg_key, inf_var_r),
        )
    if show_incremental_theory:
        ax_var.plot(
            tf_theory,
            dvar_rr_theory * tf_theory,
            "k:",
            lw=1.5,
            label=rf"theory $d\sigma^2/dt={dvar_rr_theory:.6f}$",
        )

    _mu_theory_y: Optional[Tuple[np.ndarray, ...]] = None
    if show_incremental_theory:
        _mu_theory_y = (1.0 + v_rr_ss * tf_theory, 1.0 + v_rr_reg * tf_theory)
    _y_lo, _y_hi = _y_range_for_incremental_panel(
        [mu_h[gh], mu_r[gr]],
        tf_fit,
        [inf_mu_h, inf_mu_r],
        theory_curves=_mu_theory_y,
    )
    ax_mu.set_xlim(0.0, overlay_t_max)
    ax_mu.set_ylim(_y_lo, _y_hi)
    ax_mu.set_xlabel(
        rf"time bin center, $\Delta t={dt_bin:g}$"
    )
    ax_mu.set_ylabel(r"mean $(r/R)$ in bin")
    ax_mu.set_title(r"Incremental mean $r/R$")
    style_birth_plot_legend(ax_mu, loc="best")

    ax_var.set_xlim(0.0, overlay_t_max)
    _var_theory_y: Optional[Tuple[np.ndarray, ...]] = None
    if show_incremental_theory:
        _var_theory_y = (dvar_rr_theory * tf_theory,)
    _vy_lo, _vy_hi = _y_range_for_incremental_panel(
        [var_h[gvh], var_r[gvr]],
        tf_fit,
        [inf_var_h, inf_var_r],
        theory_curves=_var_theory_y,
    )
    ax_var.set_ylim(_vy_lo, _vy_hi)
    ax_var.set_xlabel(rf"time bin center, $\Delta t={dt_var:g}$")
    ax_var.set_ylabel(r"var$(r/R)$ in bin")
    ax_var.set_title(
        rf"Incremental var($r/R$)"
    )
    style_birth_plot_legend(ax_var, loc="best")

    fig.suptitle(
        rf"Simulated births ({mode}): $R={R_disk:g}$, $c_{{\rm diff}}={p.k:g}$, "
        rf"$S_1={p.S1:g}$, $v_P={p.c:g}$, $v_{{P,1}}={p.c1:g}$, replicates={n_rep}",
        y=0.995,
    )
    fig.text(
        0.5,
        0.022,
        format_vbirth_footer(ss_key, inf_mu_h)
        + "  |  "
        + format_vbirth_footer(reg_key, inf_mu_r),
        ha="center",
        va="bottom",
        fontsize=7,
        family="monospace",
        transform=fig.transFigure,
    )
    fig.text(
        0.5,
        0.005,
        format_var_slope_footer(ss_key, inf_var_h)
        + "  |  "
        + format_var_slope_footer(reg_key, inf_var_r)
        + rf"  ($\tau\in[0,{overlay_t_max:g}]$, mean $\Delta t={dt_bin:g}$, var $\Delta t={dt_var:g}$)",
        ha="center",
        va="bottom",
        fontsize=7,
        family="monospace",
        transform=fig.transFigure,
    )
    for ax in axes.ravel():
        style_birth_plot_axes(ax)
    finalize_birth_plot_figure(fig, rect=(0.0, 0.09, 1.0, 0.96))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_observable_neuron_birth_flat(
    p: Params,
    seed: int,
    out_path: str,
    *,
    birth_align_replicates: int = 1,
    flat_ss_regen_cache: Optional[FlatSsRegenSim] = None,
    show_incremental_theory: bool = False,
) -> None:
    plot_observable_neuron_birth_r_vs_t(
        p,
        seed,
        out_path,
        curvature=False,
        birth_align_replicates=birth_align_replicates,
        flat_ss_regen_cache=flat_ss_regen_cache,
        show_incremental_theory=show_incremental_theory,
    )


def plot_observable_neuron_birth_curv(
    p: Params,
    seed: int,
    out_path: str,
    *,
    birth_align_replicates: int = 1,
    show_incremental_theory: bool = False,
) -> None:
    plot_observable_neuron_birth_r_vs_t(
        p,
        seed,
        out_path,
        curvature=True,
        birth_align_replicates=birth_align_replicates,
        show_incremental_theory=show_incremental_theory,
    )


_PATH_DEFAULTS_FLAT: Tuple[Tuple[str, str], ...] = (
    ("out_homeo_flat", "outputs/birth_fan_adr/particle_homeostasis_flat.pdf"),
    ("out_regen_flat", "outputs/birth_fan_adr/particle_regeneration_flat.pdf"),
    ("out_birth_flat", "outputs/birth_fan_adr/particle_observable_births_flat.pdf"),
)
_PATH_DEFAULTS_CURV: Tuple[Tuple[str, str], ...] = (
    ("out_homeo_curv", "outputs/birth_fan_adr/particle_homeostasis_curv.pdf"),
    ("out_regen_curv", "outputs/birth_fan_adr/particle_regeneration_curv.pdf"),
    ("out_birth_curv", "outputs/birth_fan_adr/particle_observable_births_curv.pdf"),
)


def path_with_param_tags(default_path: str, p: Params) -> str:
    """Encode k, S1, c (SS), and c1 (regen) in default output PDF names."""
    stem, ext = os.path.splitext(default_path)
    return f"{stem}_k{p.k:g}_S0_{p.S0:g}_S1_{p.S1:g}_cSS{p.c:g}_c1_{p.c1:g}{ext}"


# ``--sweep`` ranges (endpoints fixed; interior points via ``np.linspace``).
SWEEP_K_BOUNDS: Tuple[float, float] = (0.005, 0.08)
SWEEP_S1_BOUNDS: Tuple[float, float] = (2.0, 10.0)
SWEEP_C_BOUNDS: Tuple[float, float] = (0.3, 3.0)
SWEEP_C1_BOUNDS: Tuple[float, float] = (1.0, 12.0)
SWEEP_N_PER_AXIS_DEFAULT: int = 5


def sweep_parameter_grid(
    n_per_axis: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evenly spaced values on [lo, hi] for each swept parameter (inclusive endpoints)."""
    n = int(n_per_axis)
    if n < 2:
        raise ValueError("sweep n_per_axis must be >= 2")
    k_vals = np.linspace(SWEEP_K_BOUNDS[0], SWEEP_K_BOUNDS[1], n)
    s1_vals = np.linspace(SWEEP_S1_BOUNDS[0], SWEEP_S1_BOUNDS[1], n)
    c_vals = np.linspace(SWEEP_C_BOUNDS[0], SWEEP_C_BOUNDS[1], n)
    c1_vals = np.linspace(SWEEP_C1_BOUNDS[0], SWEEP_C1_BOUNDS[1], n)
    return k_vals, s1_vals, c_vals, c1_vals


def resolve_output_paths(
    p: Params,
    args: argparse.Namespace,
    paths_to_suffix: Tuple[Tuple[str, str], ...],
) -> dict[str, str]:
    """Map CLI dest names to output paths, tagging defaults with (k, S1, c)."""
    resolved: dict[str, str] = {}
    for dest, default_path in paths_to_suffix:
        user_path = getattr(args, dest)
        resolved[dest] = (
            path_with_param_tags(default_path, p) if user_path == default_path else user_path
        )
    return resolved


def run_one_case(
    p: Params,
    *,
    seed: int,
    paths: dict[str, str],
    homeo_only: bool,
    birth_only: bool,
    include_curvature: bool,
    birth_align_replicates: int,
    show_incremental_theory: bool = False,
) -> List[str]:
    """Run one parameter set; return list of PDF paths written."""
    wrote: List[str] = []

    if birth_only:
        os.makedirs(os.path.dirname(paths["out_birth_flat"]), exist_ok=True)
        plot_observable_neuron_birth_flat(
            p,
            seed,
            paths["out_birth_flat"],
            birth_align_replicates=birth_align_replicates,
            show_incremental_theory=show_incremental_theory,
        )
        wrote.append(paths["out_birth_flat"])
        if include_curvature:
            os.makedirs(os.path.dirname(paths["out_birth_curv"]), exist_ok=True)
            plot_observable_neuron_birth_curv(
                p,
                seed,
                paths["out_birth_curv"],
                birth_align_replicates=birth_align_replicates,
                show_incremental_theory=show_incremental_theory,
            )
            wrote.append(paths["out_birth_curv"])
        return wrote

    os.makedirs(os.path.dirname(paths["out_homeo_flat"]), exist_ok=True)
    plot_homeostasis_flat(p, seed, paths["out_homeo_flat"])
    wrote.append(paths["out_homeo_flat"])
    if include_curvature:
        os.makedirs(os.path.dirname(paths["out_homeo_curv"]), exist_ok=True)
        plot_homeostasis_curv(p, seed, paths["out_homeo_curv"])
        wrote.append(paths["out_homeo_curv"])

    if homeo_only:
        return wrote

    if include_curvature:
        for key in ("out_regen_flat", "out_regen_curv", "out_birth_flat", "out_birth_curv"):
            os.makedirs(os.path.dirname(paths[key]), exist_ok=True)
        plot_regeneration_flat(p, seed, paths["out_regen_flat"], flat_cached=None)
        plot_regeneration_curv(p, seed, paths["out_regen_curv"])
        plot_observable_neuron_birth_flat(
            p,
            seed,
            paths["out_birth_flat"],
            birth_align_replicates=birth_align_replicates,
            show_incremental_theory=show_incremental_theory,
        )
        plot_observable_neuron_birth_curv(
            p,
            seed,
            paths["out_birth_curv"],
            birth_align_replicates=birth_align_replicates,
            show_incremental_theory=show_incremental_theory,
        )
        wrote.extend(
            [
                paths["out_regen_flat"],
                paths["out_regen_curv"],
                paths["out_birth_flat"],
                paths["out_birth_curv"],
            ]
        )
        return wrote

    flat_bundle = run_flat_ss_then_regen(p, np.random.default_rng(seed + 1))
    for key in ("out_regen_flat", "out_birth_flat"):
        os.makedirs(os.path.dirname(paths[key]), exist_ok=True)
    plot_regeneration_flat(p, seed, paths["out_regen_flat"], flat_cached=flat_bundle)
    plot_observable_neuron_birth_flat(
        p,
        seed,
        paths["out_birth_flat"],
        birth_align_replicates=birth_align_replicates,
        flat_ss_regen_cache=flat_bundle,
        show_incremental_theory=show_incremental_theory,
    )
    wrote.extend([paths["out_regen_flat"], paths["out_birth_flat"]])
    return wrote


def run_parameter_sweep(args: argparse.Namespace, paths_to_suffix: Tuple[Tuple[str, str], ...]) -> None:
    """Cartesian product of linspace grids for k, S1, and c."""
    n_axis = int(args.sweep_n)
    k_vals, s1_vals, c_vals, c1_vals = sweep_parameter_grid(n_axis)
    p0 = Params()
    all_wrote: List[str] = []
    n_case = int(k_vals.size * s1_vals.size * c_vals.size * c1_vals.size)
    print(
        f"Sweep grid: {n_axis} values per axis → {n_case} cases\n"
        f"  k  ∈ [{SWEEP_K_BOUNDS[0]:g}, {SWEEP_K_BOUNDS[1]:g}]: {np.array2string(k_vals, precision=4, separator=', ')}\n"
        f"  S1 ∈ [{SWEEP_S1_BOUNDS[0]:g}, {SWEEP_S1_BOUNDS[1]:g}]: {np.array2string(s1_vals, precision=4, separator=', ')}\n"
        f"  c  ∈ [{SWEEP_C_BOUNDS[0]:g}, {SWEEP_C_BOUNDS[1]:g}]: {np.array2string(c_vals, precision=4, separator=', ')}\n"
        f"  c1 ∈ [{SWEEP_C1_BOUNDS[0]:g}, {SWEEP_C1_BOUNDS[1]:g}]: {np.array2string(c1_vals, precision=4, separator=', ')}",
        flush=True,
    )
    case_i = 0
    for k in k_vals:
        for s1 in s1_vals:
            for c in c_vals:
                for c1 in c1_vals:
                    case_i += 1
                    p = replace(p0, k=float(k), S1=float(s1), c=float(c), c1=float(c1))
                    paths = resolve_output_paths(p, args, paths_to_suffix)
                    print(
                        f"[{case_i}/{n_case}] c_diff={p.k:g}, S1={p.S1:g}, v_P={p.c:g}, v_P,1={p.c1:g}",
                        flush=True,
                    )
                    wrote = run_one_case(
                        p,
                        seed=args.seed,
                        paths=paths,
                        homeo_only=args.homeo_only,
                        birth_only=args.birth_only,
                        include_curvature=args.include_curvature,
                        birth_align_replicates=args.birth_align_replicates,
                        show_incremental_theory=args.show_incremental_theory,
                    )
                    all_wrote.extend(wrote)
                    print("  Wrote:", *wrote, flush=True)
    print(f"Sweep complete: {n_case} cases, {len(all_wrote)} PDFs under outputs/birth_fan_adr/")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Particle ADR birth-fan simulation (flat boundary layer by default).",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--k",
        type=float,
        default=None,
        metavar="K",
        help="Maturation hazard k (default: Params.k). Tagged in default --out-* PDF names.",
    )
    ap.add_argument(
        "--S1",
        type=float,
        default=None,
        metavar="VAL",
        help="Regeneration source strength S1 (default: Params.S1). Tagged in default --out-* PDF names.",
    )
    ap.add_argument(
        "--c",
        type=float,
        default=None,
        metavar="C",
        help="SS inward drift c (default: Params.c). Tagged in default --out-* PDF names.",
    )
    ap.add_argument(
        "--c1",
        type=float,
        default=None,
        metavar="C1",
        help="Regeneration inward drift c1 in µm/h (default: Params.c1). Tagged in default --out-* PDF names.",
    )
    ap.add_argument(
        "--D",
        type=float,
        default=None,
        metavar="D",
        help="Progenitor diffusivity D in µm^2/h (default: Params.D).",
    )
    ap.add_argument(
        "--S0",
        type=float,
        default=None,
        metavar="S0",
        help="Homeostasis source S0 in 1/h (default: Params.S0).",
    )
    ap.add_argument(
        "--R-disk",
        dest="R_disk",
        type=float,
        default=None,
        metavar="R",
        help="Disk radius in µm (default: Params.R_disk).",
    )
    ap.add_argument(
        "--r-mouth",
        dest="r_mouth",
        type=float,
        default=None,
        metavar="RM",
        help="Mouth-edge radius in µm; inner reflecting wall (default: Params.r_mouth).",
    )
    ap.add_argument(
        "--include-curvature",
        action="store_true",
        help="Also run curvature-drift simulations and write *_curv.pdf figures (slower).",
    )
    ap.add_argument(
        "--out-homeo-flat",
        type=str,
        default="outputs/birth_fan_adr/particle_homeostasis_flat.pdf",
    )
    ap.add_argument(
        "--out-homeo-curv",
        type=str,
        default="outputs/birth_fan_adr/particle_homeostasis_curv.pdf",
    )
    ap.add_argument(
        "--out-regen-flat",
        type=str,
        default="outputs/birth_fan_adr/particle_regeneration_flat.pdf",
    )
    ap.add_argument(
        "--out-regen-curv",
        type=str,
        default="outputs/birth_fan_adr/particle_regeneration_curv.pdf",
    )
    ap.add_argument(
        "--out-birth-flat",
        type=str,
        default="outputs/birth_fan_adr/particle_observable_births_flat.pdf",
    )
    ap.add_argument(
        "--out-birth-curv",
        type=str,
        default="outputs/birth_fan_adr/particle_observable_births_curv.pdf",
    )
    ap.add_argument(
        "--homeo-only",
        action="store_true",
        help="Only generate homeostasis figures (skip regeneration and observable-birth scatters).",
    )
    ap.add_argument(
        "--birth-only",
        action="store_true",
        help="Only regenerate observable-birth PDFs (flat; add --include-curvature for curv too).",
    )
    ap.add_argument(
        "--birth-align-replicates",
        type=int,
        default=1,
        metavar="N",
        help=(
            "Pool maturation events over N independent SS+regen runs for regeneration incremental "
            "panels (late SS overlay uses replicate 0 only)."
        ),
    )
    ap.add_argument(
        "--sweep",
        action="store_true",
        help=(
            "Cartesian sweep: k, S1, c (SS), c1 (regen) on hour/µm ranges "
            "[0.005,0.08]×[2,10]×[0.3,3]×[1,12] "
            "with evenly spaced values per axis (see --sweep-n). Honors --homeo-only, "
            "--birth-only, --include-curvature. Ignores --k/--S1/--c/--c1."
        ),
    )
    ap.add_argument(
        "--sweep-n",
        type=int,
        default=SWEEP_N_PER_AXIS_DEFAULT,
        metavar="N",
        help=(
            "Number of evenly spaced values per swept parameter (endpoints included; "
            f"default {SWEEP_N_PER_AXIS_DEFAULT} → {SWEEP_N_PER_AXIS_DEFAULT**4} cases)."
        ),
    )
    ap.add_argument(
        "--show-incremental-theory",
        action="store_true",
        help=(
            "On observable-birth PDFs, draw ADR reference curves on the incremental mean and "
            "variance panels (default: off; data fits only)."
        ),
    )
    ap.add_argument(
        "--birth-disk-2d",
        action="store_true",
        help=(
            "Also write the 2×2 unit-disk birth scatter (data vs sim; late SS and regen) to "
            "outputs/birth/birth_disk_2d_real_vs_sim_{flat|curv}.pdf (tag matches --include-curvature)."
        ),
    )
    ap.add_argument(
        "--birth-disk-homeo",
        type=str,
        default="homeostasis1",
        help="Homeostasis animal key for --birth-disk-2d (default: homeostasis1).",
    )
    ap.add_argument(
        "--birth-disk-regen",
        type=str,
        default="regen1",
        help="Regeneration animal key for --birth-disk-2d (default: regen1).",
    )
    args = ap.parse_args()

    paths_to_suffix: Tuple[Tuple[str, str], ...] = tuple(_PATH_DEFAULTS_FLAT)
    if args.include_curvature:
        paths_to_suffix = paths_to_suffix + _PATH_DEFAULTS_CURV

    if args.sweep:
        if (
            args.k is not None
            or args.S1 is not None
            or args.c is not None
            or args.c1 is not None
            or args.D is not None
            or args.S0 is not None
            or args.R_disk is not None
            or args.r_mouth is not None
        ):
            ap.error("--sweep uses the built-in grid; do not pass --k, --S1, --c, --c1, --D, --S0, --R-disk, or --r-mouth.")
        run_parameter_sweep(args, paths_to_suffix)
        return

    p0 = Params()
    p = replace(
        p0,
        k=float(args.k) if args.k is not None else p0.k,
        S0=float(args.S0) if args.S0 is not None else p0.S0,
        S1=float(args.S1) if args.S1 is not None else p0.S1,
        c=float(args.c) if args.c is not None else p0.c,
        c1=float(args.c1) if args.c1 is not None else p0.c1,
        D=float(args.D) if args.D is not None else p0.D,
        R_disk=float(args.R_disk) if args.R_disk is not None else p0.R_disk,
        r_mouth=float(args.r_mouth) if args.r_mouth is not None else p0.r_mouth,
    )
    paths = resolve_output_paths(p, args, paths_to_suffix)
    wrote = run_one_case(
        p,
        seed=args.seed,
        paths=paths,
        homeo_only=args.homeo_only,
        birth_only=args.birth_only,
        include_curvature=args.include_curvature,
        birth_align_replicates=args.birth_align_replicates,
        show_incremental_theory=args.show_incremental_theory,
    )
    if args.birth_disk_2d:
        from birth_disk_2d_comparison import birth_disk_2d_out_path, plot_birth_disk_2x2_real_vs_sim

        curv = bool(args.include_curvature)
        disk_out = birth_disk_2d_out_path(curvature=curv)
        sim_disk = run_ss_regen_sim(p, seed=args.seed, curvature=curv)
        plot_birth_disk_2x2_real_vs_sim(
            homeo_key=str(args.birth_disk_homeo),
            reg_key=str(args.birth_disk_regen),
            sim=sim_disk,
            p=p,
            out_path=disk_out,
            curvature=curv,
        )
        wrote.append(str(disk_out))
    print("Wrote:", *wrote)


if __name__ == "__main__":
    main()
