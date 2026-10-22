#!/usr/bin/env python3
r"""
Particle fit of the Sec. 9 homeostatic standing density, replacing the BVP
profile fit in homeostasis_profile_fit.py.

Starting point
  - Empty disk at t=0 (no seeded SS field).
  - Progenitor ADR frozen from the upstream birth-fan particle fit
    (v_P=c, D_P=D, k, S0, optional a0) in fit_best_params.csv.
  - Observed neurons appear at P→N maturation and then follow their own
    SDE (measured or constant inward drift, observed-cell D, position-dependent
    death).
  - With curvature, both compartments use the Itô drift v - D/r
    (tex eq. ito-y, eq. ito-N-y). Killing stays the scalar hazard.

Sources (Sec. 9 anatomy, now as particles)
  - Rim: Poisson injection at y=0 with rate S_R (default S_R=S0, frozen).
  - Gonad: Poisson injection at y_g=R-r_g with rate S_G (fitted, or frozen 0
    for a rim-only variant).

Loss: peak-normalized areal n(r) SSE versus the time-averaged data density,
plus a standing-count term that identifies the death rate.

Outputs: outputs/birth_fan_adr/particle_profile/
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import gaussian_kde

from birth_fan_adr_particle_sim import Params, ito_drift_y
from homeostasis_profile_fit import (
    KDE_BW,
    load_animal,
    peak_table,
    time_averaged_density,
)

OUT_DIR = Path("outputs/birth_fan_adr/particle_profile")
DEFAULT_PARAMS = Path("outputs/birth_fan_adr/fit/pair_flat_slope/fit_best_params.csv")
KEYS = ("homeostasis1", "homeostasis2")
N_GRID = 400
GONAD_SIGMA_UM = 25.0
W_COUNT = 0.25


@dataclass
class StandingParams:
    """Free death / gonad parameters on top of frozen progenitor ADR."""

    S_G: float
    m_0: float
    m_1: float
    r_d: float


@dataclass
class SimStanding:
    r_snap: np.ndarray
    r_birth: np.ndarray
    n_occ: float
    n_P_end: int
    n_N_end: int
    n_grid: np.ndarray
    r_grid: np.ndarray
    r2: float
    loss: float
    count_term: float
    shape_term: float


class LivePool:
    """Growable live-particle pool (y, optional birth time)."""

    def __init__(self, cap: int = 4096, *, with_birth: bool = False) -> None:
        self.y = np.empty(cap, dtype=float)
        self.birth = np.empty(cap, dtype=float) if with_birth else None
        self.n = 0

    def _ensure(self, need: int) -> None:
        if need <= self.y.size:
            return
        cap = max(need, int(self.y.size * 1.7) + 8)
        y = np.empty(cap, dtype=float)
        y[: self.n] = self.y[: self.n]
        self.y = y
        if self.birth is not None:
            b = np.empty(cap, dtype=float)
            b[: self.n] = self.birth[: self.n]
            self.birth = b

    def add(self, y_new: np.ndarray, birth_new: Optional[np.ndarray] = None) -> None:
        k = int(y_new.size)
        if k <= 0:
            return
        self._ensure(self.n + k)
        self.y[self.n : self.n + k] = y_new
        if self.birth is not None and birth_new is not None:
            self.birth[self.n : self.n + k] = birth_new
        self.n += k

    def compact(self, keep: np.ndarray) -> None:
        m = int(np.count_nonzero(keep))
        if m == self.n:
            return
        self.y[:m] = self.y[: self.n][keep]
        if self.birth is not None:
            self.birth[:m] = self.birth[: self.n][keep]
        self.n = m

    def view(self) -> np.ndarray:
        return self.y[: self.n]

    def birth_view(self) -> np.ndarray:
        assert self.birth is not None
        return self.birth[: self.n]


def params_from_csv(path: Path) -> Params:
    row = pd.read_csv(path).iloc[0]
    a0 = 0.0
    if "a0" in row.index and pd.notna(row["a0"]):
        a0 = float(row["a0"])
    r_mouth = 220.0
    if "r_mouth" in row.index and pd.notna(row["r_mouth"]):
        r_mouth = float(row["r_mouth"])
    return Params(
        D=float(row["D"]),
        c=float(row["c"]),
        c1=float(row["c1"]),
        k=float(row["k"]),
        S0=float(row["S0"]),
        S1=float(row["S1"]),
        R_disk=float(row["R_disk"]),
        r_mouth=r_mouth,
        a0=a0,
    )


def reflect_y(y: np.ndarray, y_cap: float) -> np.ndarray:
    """Specular reflection at the rim (y=0) and the mouth edge (y=y_cap, r=r_m)."""
    y = np.where(y < 0.0, -y, y)
    y = np.where(y > y_cap, 2.0 * y_cap - y, y)
    return np.clip(y, 0.0, y_cap)


def hazard_k(p: Params, t: float, birth: np.ndarray) -> np.ndarray:
    a0 = float(getattr(p, "a0", 0.0) or 0.0)
    if a0 <= 1e-12:
        return np.full(birth.shape, float(p.k))
    return np.where((t - birth) >= a0, float(p.k), 0.0)


def areal_from_radii(r: np.ndarray, r_grid: np.ndarray) -> np.ndarray:
    r = r[np.isfinite(r) & (r > 0)]
    if r.size < 8:
        return np.zeros_like(r_grid)
    kde = gaussian_kde(r, bw_method=KDE_BW)
    n = kde(r_grid) / (2.0 * np.pi * np.maximum(r_grid, 1.0))
    peak = float(np.max(n))
    return n / peak if peak > 0 else n


def data_occupancy(key: str) -> float:
    df = pd.read_csv(f"{key}/final_nomouth_processed.csv")
    df = df.dropna(subset=["r", "real_time"])
    counts = df.groupby("t").size()
    return float(counts.mean()) if len(counts) else np.nan


def simulate_empty_disk(
    p: Params,
    animal,
    sp: StandingParams,
    *,
    rng: np.random.Generator,
    dt: float,
    t_burn: float,
    t_obs: float,
    n_snap: int,
    measured_v: bool,
    curvature: bool,
    r_grid: np.ndarray,
    n_data: np.ndarray,
    n_occ_data: float,
) -> SimStanding:
    """Two-compartment ADR from an empty disk. y=0 at the rim, y_m at the mouth."""
    R = float(animal.R)
    y_m = float(R - animal.r_m)
    y_g = float(R - animal.r_g)
    y_d = float(R - sp.r_d)
    eps = max(float(animal.r_m), 1.0)
    S_R = float(p.S0)
    S_G = float(max(sp.S_G, 0.0))
    D_P = float(p.D)
    D_N = float(animal.D)
    c = float(p.c)

    t_end = float(t_burn + t_obs)
    snap_times = np.linspace(t_burn, t_end, int(n_snap))
    snap_r: list[np.ndarray] = []
    birth_r: list[float] = []
    i_snap = 0

    P = LivePool(with_birth=True)
    N = LivePool(with_birth=False)

    t = 0.0
    while t < t_end - 1e-12:
        t_next = t + dt
        n_rim = int(rng.poisson(S_R * dt))
        if n_rim:
            P.add(np.zeros(n_rim), np.full(n_rim, t))
        n_gon = int(rng.poisson(S_G * dt)) if S_G > 0 else 0
        if n_gon:
            yg = y_g + GONAD_SIGMA_UM * rng.standard_normal(n_gon)
            P.add(np.clip(yg, 0.0, y_m), np.full(n_gon, t))

        if P.n:
            y = P.view()
            if curvature:
                drift_p = ito_drift_y(c, D_P, np.maximum(R - y, eps))
            else:
                drift_p = c
            y = y + drift_p * dt + np.sqrt(2.0 * D_P * dt) * rng.standard_normal(P.n)
            y = reflect_y(y, y_m)
            P.y[: P.n] = y
            k = hazard_k(p, t_next, P.birth_view())
            mature = rng.random(P.n) < (1.0 - np.exp(-k * dt))
            if np.any(mature):
                ym = y[mature]
                N.add(ym)
                if t_next > t_burn:
                    birth_r.extend((R - ym).tolist())
                P.compact(~mature)

        if N.n:
            y = N.view()
            r = np.maximum(R - y, eps)
            if measured_v:
                v = np.interp(r, animal.r_bin, animal.v_bin)
            else:
                v = animal.v_mean
            if curvature:
                v = ito_drift_y(v, D_N, r)
            y = y + v * dt + np.sqrt(2.0 * D_N * dt) * rng.standard_normal(N.n)
            y = reflect_y(y, y_m)
            N.y[: N.n] = y
            m = sp.m_0 + sp.m_1 * (y > y_d)
            dead = rng.random(N.n) < (1.0 - np.exp(-np.maximum(m, 0.0) * dt))
            if np.any(dead):
                N.compact(~dead)

        while i_snap < snap_times.size and t < snap_times[i_snap] <= t_next:
            snap_r.append(R - N.view().copy())
            i_snap += 1
        t = t_next

    r_all = np.concatenate(snap_r) if snap_r else np.empty(0)
    n_occ = float(np.mean([s.size for s in snap_r])) if snap_r else 0.0
    n_model = areal_from_radii(r_all, r_grid)
    mask = np.isfinite(n_data) & np.isfinite(n_model)
    if not np.any(mask) or float(np.max(n_model[mask])) <= 0:
        r2 = -np.inf
        shape = 1e3
    else:
        err = n_model[mask] - n_data[mask]
        sst = float(np.sum((n_data[mask] - n_data[mask].mean()) ** 2))
        sse = float(np.sum(err ** 2))
        r2 = 1.0 - sse / sst if sst > 0 else -np.inf
        shape = sse / max(sst, 1e-12)
    if np.isfinite(n_occ_data) and n_occ_data > 0:
        count_term = ((n_occ - n_occ_data) / n_occ_data) ** 2
    else:
        count_term = 0.0
    loss = float(shape + W_COUNT * count_term)
    return SimStanding(
        r_snap=r_all,
        r_birth=np.asarray(birth_r, dtype=float),
        n_occ=n_occ,
        n_P_end=int(P.n),
        n_N_end=int(N.n),
        n_grid=n_model,
        r_grid=r_grid,
        r2=float(r2),
        loss=loss,
        count_term=float(count_term),
        shape_term=float(shape),
    )


def init_standing(animal, p: Params, rim_only: bool) -> StandingParams:
    r_d = float(animal.r_stag) if np.isfinite(animal.r_stag) else 0.5 * (
        animal.r_m + animal.r_g
    )
    r_d = float(np.clip(r_d, animal.r_m + 10.0, animal.r_g - 10.0))
    return StandingParams(
        S_G=0.0 if rim_only else 0.35 * float(p.S0),
        m_0=0.0066,
        m_1=0.005 if not rim_only else 0.003,
        r_d=r_d,
    )


def pack(sp: StandingParams, rim_only: bool, animal) -> np.ndarray:
    frac = (sp.r_d - animal.r_m) / max(animal.r_g - animal.r_m, 1.0)
    frac = float(np.clip(frac, 1e-4, 1.0 - 1e-4))
    logit = np.log(frac / (1.0 - frac))
    if rim_only:
        return np.array([np.log(sp.m_0), np.log(max(sp.m_1, 1e-8)), logit])
    return np.array(
        [np.log(max(sp.S_G, 1e-6)), np.log(sp.m_0), np.log(max(sp.m_1, 1e-8)), logit]
    )


def unpack(x: np.ndarray, rim_only: bool, animal) -> StandingParams:
    x = np.asarray(x, dtype=float)
    if rim_only:
        log_m0, log_m1, logit = x
        S_G = 0.0
    else:
        log_sg, log_m0, log_m1, logit = x
        S_G = float(np.clip(np.exp(log_sg), 0.0, 20.0))
    m_0 = float(np.clip(np.exp(log_m0), 1e-4, 0.2))
    m_1 = float(np.clip(np.exp(log_m1), 1e-8, 1.0))
    frac = 1.0 / (1.0 + np.exp(-logit))
    r_d = float(animal.r_m + frac * (animal.r_g - animal.r_m))
    return StandingParams(S_G=S_G, m_0=m_0, m_1=m_1, r_d=r_d)


def evaluate(
    x: np.ndarray,
    p: Params,
    animal,
    *,
    rim_only: bool,
    seed: int,
    dt: float,
    t_burn: float,
    t_obs: float,
    n_snap: int,
    measured_v: bool,
    curvature: bool,
    r_grid: np.ndarray,
    n_data: np.ndarray,
    n_occ_data: float,
) -> tuple[float, StandingParams, SimStanding]:
    sp = unpack(x, rim_only, animal)
    rng = np.random.default_rng(int(seed))
    sim = simulate_empty_disk(
        p, animal, sp, rng=rng, dt=dt, t_burn=t_burn, t_obs=t_obs,
        n_snap=n_snap, measured_v=measured_v, curvature=curvature,
        r_grid=r_grid, n_data=n_data, n_occ_data=n_occ_data,
    )
    return sim.loss, sp, sim


def fit_variant(
    p: Params,
    animal,
    *,
    rim_only: bool,
    seed: int,
    dt: float,
    maxiter: int,
    t_burn: float,
    t_obs: float,
    n_snap: int,
    measured_v: bool,
    curvature: bool,
    eval_only: bool,
) -> dict:
    r_grid = np.linspace(animal.r_m, min(animal.R, animal.r_max_data), N_GRID)
    n_data = time_averaged_density(animal, r_grid)
    n_occ_data = data_occupancy(animal.key)
    sp0 = init_standing(animal, p, rim_only)
    x0 = pack(sp0, rim_only, animal)
    history: list[dict] = []

    def obj(x: np.ndarray) -> float:
        loss, sp, sim = evaluate(
            x, p, animal, rim_only=rim_only, seed=seed, dt=dt,
            t_burn=t_burn, t_obs=t_obs, n_snap=n_snap, measured_v=measured_v,
            curvature=curvature, r_grid=r_grid, n_data=n_data,
            n_occ_data=n_occ_data,
        )
        history.append(dict(
            loss=loss, r2=sim.r2, n_occ=sim.n_occ, n_P_end=sim.n_P_end,
            n_N_end=sim.n_N_end, **asdict(sp),
            count_term=sim.count_term, shape_term=sim.shape_term,
        ))
        n = len(history)
        if n == 1 or n % 5 == 0:
            print(
                f"  eval {n:3d}  loss={loss:.4g}  R2={sim.r2:.3f}  "
                f"S_G={sp.S_G:.3g} m0={sp.m_0:.4g} m1={sp.m_1:.4g} "
                f"r_d={sp.r_d:.0f}  n_occ={sim.n_occ:.0f} vs {n_occ_data:.0f}  "
                f"P/N end=({sim.n_P_end},{sim.n_N_end})",
                flush=True,
            )
        return loss

    print(
        f"Init ({animal.key}, {'rim' if rim_only else 'rim+gonad'}, "
        f"{'measured_v' if measured_v else 'constant_v'}"
        f"{', curv' if curvature else ''}): {asdict(sp0)}"
    )
    obj(x0)
    if eval_only or maxiter <= 0:
        x_best = x0
        message = "eval-only"
        nfev = 1
        success = True
    else:
        res = minimize(
            obj, x0, method="Nelder-Mead",
            options={"maxiter": int(maxiter), "xatol": 1e-2, "fatol": 1e-3,
                     "disp": True},
        )
        x_best = res.x
        message = str(res.message)
        nfev = int(res.nfev)
        success = bool(res.success)

    loss, sp, sim = evaluate(
        x_best, p, animal, rim_only=rim_only, seed=seed, dt=dt,
        t_burn=t_burn, t_obs=t_obs, n_snap=max(n_snap, 24),
        measured_v=measured_v, curvature=curvature, r_grid=r_grid,
        n_data=n_data, n_occ_data=n_occ_data,
    )
    r_split = 0.5 * (animal.r_m + animal.r_g)
    obs_pk = peak_table(r_grid, n_data, r_split)
    mod_pk = peak_table(r_grid, sim.n_grid, r_split)
    return dict(
        key=animal.key,
        variant="rim" if rim_only else "rim_gonad",
        measured_v=measured_v,
        curvature=curvature,
        S0=float(p.S0), c=float(p.c), k=float(p.k), D_P=float(p.D),
        a0=float(getattr(p, "a0", 0.0) or 0.0),
        D_N=float(animal.D), v_mean=float(animal.v_mean),
        R=float(animal.R), r_m=float(animal.r_m), r_g=float(animal.r_g),
        r_stag=float(animal.r_stag),
        **asdict(sp),
        loss=loss, r2=sim.r2, n_occ_sim=sim.n_occ, n_occ_data=n_occ_data,
        n_P_end=sim.n_P_end, n_N_end=sim.n_N_end,
        n_birth_obs_window=int(sim.r_birth.size),
        r_birth_mean_sim=float(sim.r_birth.mean()) if sim.r_birth.size else np.nan,
        r_birth_mean_data=float(animal.r_birth_mean),
        data_inner_r=obs_pk["inner_r"], data_outer_r=obs_pk["outer_r"],
        model_inner_r=mod_pk["inner_r"], model_outer_r=mod_pk["outer_r"],
        nfev=nfev, success=success, message=message,
        history=history, r_grid=r_grid, n_data=n_data, n_model=sim.n_grid,
        r_snap=sim.r_snap, r_birth_sim=sim.r_birth,
    )


def plot_animal(animal, fits: list[dict], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.4, 4.6))
    ax = axes[0]
    r = fits[0]["r_grid"]
    ax.plot(r, fits[0]["n_data"], color="k", lw=3.0, label="data $n(r)$")
    colors = {"rim": "C1", "rim_gonad": "C0"}
    for f in fits:
        ax.plot(
            f["r_grid"], f["n_model"], color=colors.get(f["variant"], "C3"),
            lw=2.0, label=rf"{f['variant']}: $R^2={f['r2']:.3f}$",
        )
    for x, lab, color in (
        (animal.r_g, r"$r_g$", "C0"),
        (animal.r_stag, r"$r_{\rm stag}$", "C2"),
        (animal.r_birth_mean, r"$\langle r_{\rm birth}\rangle$", "C4"),
    ):
        if np.isfinite(x):
            ax.axvline(x, color=color, lw=1.1, ls="-.", alpha=0.7)
    ax.set_xlabel(r"$r$ ($\mu$m)  —  mouth $\leftarrow$  $\rightarrow$ rim")
    ax.set_ylabel(r"areal density $n(r)$ (peak-normalized)")
    ax.set_title(f"{animal.key}: standing $N$ from empty-disk particles")
    ax.set_ylim(0.0, None)
    ax.legend(loc="upper center", fontsize=8, framealpha=0.9)

    ax = axes[1]
    if animal.r_birth.size:
        kd = gaussian_kde(animal.r_birth, bw_method=0.25)
        ax.plot(r, kd(r) / max(kd(r).max(), 1e-12), color="k", lw=2.5,
                label="data appearances")
    for f in fits:
        rb = np.asarray(f["r_birth_sim"])
        rb = rb[np.isfinite(rb)]
        if rb.size < 8:
            continue
        ks = gaussian_kde(rb, bw_method=0.25)
        ax.plot(
            r, ks(r) / max(ks(r).max(), 1e-12),
            color=colors.get(f["variant"], "C3"), lw=2.0,
            label=rf"{f['variant']} $\langle r\rangle={f['r_birth_mean_sim']:.0f}$",
        )
    ax.set_xlabel(r"$r$ ($\mu$m)")
    ax.set_ylabel("appearance density (peak-normalized)")
    ax.set_title(r"$P\to N$ maturation radii (late window)")
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.errorbar(animal.r_bin, animal.v_bin, yerr=animal.v_bin_se, fmt="o",
                color="C3", ms=4, capsize=2, label="measured $v(r)$")
    ax.axhline(animal.v_mean, color="C1", lw=1.4, ls="--", label=r"constant $\bar v$")
    ax.axhline(0.0, color="k", lw=1.0)
    if np.isfinite(animal.r_stag):
        ax.axvline(animal.r_stag, color="C2", lw=1.2, ls="-.", alpha=0.7)
    ax.set_xlabel(r"$r$ ($\mu$m)")
    ax.set_ylabel(r"inward drift $v$ ($\mu$m/h)")
    ax.set_title("observed-neuron drift (held fixed)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    fig.savefig(out.with_suffix(".png"), dpi=135)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Empty-disk particle fit of the Sec. 9 homeostatic n(r)."
    )
    ap.add_argument("--keys", nargs="+", default=["homeostasis1"])
    ap.add_argument("--init-from", type=str, default=str(DEFAULT_PARAMS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dt", type=float, default=0.1)
    ap.add_argument("--maxiter", type=int, default=25)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--T-burn", type=float, default=180.0)
    ap.add_argument("--T-obs", type=float, default=80.0)
    ap.add_argument("--n-snap", type=int, default=16)
    ap.add_argument(
        "--variants", nargs="+", default=["rim", "rim_gonad"],
        choices=("rim", "rim_gonad"),
    )
    ap.add_argument("--constant-v", action="store_true",
                    help="Use mean inward drift instead of measured v(r).")
    ap.add_argument("--curvature", action="store_true")
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = params_from_csv(Path(args.init_from))
    measured_v = not args.constant_v
    csv_row = pd.read_csv(args.init_from).iloc[0]
    if (not args.curvature) and "curvature" in csv_row.index and bool(csv_row["curvature"]):
        args.curvature = True
        print("Enabling --curvature to match the upstream CSV.")
    print(
        f"Upstream progenitor params from {args.init_from}: "
        f"c={p.c:.4g} um/h, D={p.D:.4g} um^2/h, k={p.k:.4g}/h, "
        f"S0={p.S0:.4g}/h, a0={p.a0:.3g} h, R_disk={p.R_disk:.0f} um, "
        f"r_mouth={p.r_mouth:.0f} um"
    )
    print("Simulation starts from an empty disk (no SS seed). "
          "Inner wall is each animal's mouth edge r_m.")

    rows = []
    meta_runs = []
    for key in args.keys:
        animal = load_animal(key)
        print(f"\n=== {key}  R={animal.R:.0f} r_m={animal.r_m:.0f} "
              f"r_g={animal.r_g:.0f} r_stag={animal.r_stag:.0f} "
              f"D_N={animal.D:.1f} v_bar={animal.v_mean:+.2f} ===")
        fits = []
        for variant in args.variants:
            rec = fit_variant(
                p, animal, rim_only=(variant == "rim"), seed=args.seed,
                dt=args.dt, maxiter=args.maxiter, t_burn=args.T_burn,
                t_obs=args.T_obs, n_snap=args.n_snap, measured_v=measured_v,
                curvature=args.curvature, eval_only=args.eval_only,
            )
            hist = rec.pop("history")
            r_grid = rec.pop("r_grid")
            n_data = rec.pop("n_data")
            n_model = rec.pop("n_model")
            rec.pop("r_snap")
            r_birth_sim = rec.pop("r_birth_sim")
            scalar = {k: v for k, v in rec.items() if np.ndim(v) == 0}
            rows.append(scalar)
            meta_runs.append(scalar)
            pd.DataFrame(hist).to_csv(
                out_dir / f"fit_history_{key}_{variant}.csv", index=False
            )
            pd.DataFrame(dict(
                r_um=r_grid, n_data=n_data, n_model=n_model,
            )).to_csv(out_dir / f"curves_{key}_{variant}.csv", index=False)
            rec["r_grid"] = r_grid
            rec["n_data"] = n_data
            rec["n_model"] = n_model
            rec["r_birth_sim"] = r_birth_sim
            fits.append(rec)
            print(
                f"  [{variant}] R2={rec['r2']:.3f} loss={rec['loss']:.4g} "
                f"S_G={rec['S_G']:.3g} m0={rec['m_0']:.4g} m1={rec['m_1']:.4g} "
                f"r_d={rec['r_d']:.0f}  peaks data "
                f"{rec['data_inner_r']:.0f}/{rec['data_outer_r']:.0f} vs "
                f"sim {rec['model_inner_r']:.0f}/{rec['model_outer_r']:.0f}"
            )
        plot_animal(animal, fits, out_dir / f"fit_data_vs_sim_{key}.pdf")

    new = pd.DataFrame(rows)
    combined_path = out_dir / "fit_best_params.csv"
    if combined_path.exists() and not new.empty:
        old = pd.read_csv(combined_path)
        keep = ~old["key"].astype(str).isin(set(args.keys))
        new = pd.concat([old.loc[keep], new], ignore_index=True)
    new.to_csv(combined_path, index=False)
    meta = dict(
        init_from=args.init_from,
        empty_disk=True,
        frozen=("c", "D", "k", "S0", "a0", "r_mouth"),
        measured_v=measured_v,
        curvature=args.curvature,
        ito_drift="v-D/r" if args.curvature else "flat",
        T_burn=args.T_burn, T_obs=args.T_obs, dt=args.dt,
        eval_only=args.eval_only, maxiter=args.maxiter, seed=args.seed,
        runs=meta_runs,
    )
    (out_dir / "fit_meta.json").write_text(json.dumps(meta, indent=2, default=float))
    print("\nWrote", out_dir)


if __name__ == "__main__":
    main()
