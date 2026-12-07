#!/usr/bin/env python3
r"""
Fit the particle-ADR progenitor model (hours, µm) to observed P→N births.

Primary pair: homeostasis1 vs regen1 (regen2 is a held-out check). Use ``--pool`` to
optimize against pooled homeostasis1+2 vs regen1+2. The default geometry is the
curvature Itô SDE, ``dY = (v_P - D_P/(R-y)) dt`` (tex eq. ito-y; ``--flat`` for Cartesian
drift). Ablation keeps the homeostatic progenitor pool; regeneration is a joint step
in source $S$ and inward drift $c$ (see birth_fan_adr_derivation.tex). Pooled curvature
runs start from ``moment_init`` unless ``--init-from`` is set.

Notation follows the tex (code name -> tex symbol): ``c`` -> $v_P$, ``c1`` -> $v_{P,1}$,
``k`` -> $c_{\rm diff}$, ``k1`` -> $c_{{\rm diff},1}$, ``D`` -> $D_P$, ``a0`` -> $a_0$,
``a0_1`` -> $a_{0,1}$, ``f_surv`` -> $f_{\rm surv}$, ``n_stages`` -> $n_{\rm st}$. Variable and CSV
column names keep the code names; plot labels and printed output use the tex symbols.

Free parameters (always): $v_P$, $v_{P,1}$, $c_{\rm diff}$, $D_P$, $S_0$, $S_1$.
With ``--delay-k``, also fit the maturation delay $a_0$ ($c_{\rm diff}=0$ until age $a_0$).
With ``--tie-c1``, regeneration uses the same drift as homeostasis ($v_{P,1}=v_P$).
With ``--tie-s1``, regeneration uses the same source as homeostasis ($S_1=S_0$).
With ``--density-speed``, inward speed is $v/(1+\beta\rho_N)$. Ablation clears neurons, so the speed starts at the bare $v_P$ or $v_{P,1}$ and falls as they return. $\beta$ is fitted; neuron removal $m_N=0.02\,\mathrm{h}^{-1}$ is fixed.
With ``--fsurv``, each progenitor survives ablation with probability $f_{\rm surv}$ (fitted).
With ``--niche``, maturation is $c_{\rm diff}(1+\alpha_N)/(1+\alpha_N N/N_{\rm target})$ with $N$ the total
neuron count ($\alpha_N$ fitted; ablation sets $N=0$). ``--gap-weight`` scores the number of cells matured
in the unobserved post-ablation gap (present at the first regen frame) as a Poisson half-deviance.
With ``--stages n``, maturation is $n_{\rm st}=n$ sequential stages at hazard $n\,c_{\rm diff}$ each.

Loss (weighted):
  - Poisson NLL of a $(t, r/R)$ histogram (homeostasis + regeneration)
  - squared error on birth counts (per-animal mean when ``--pool``)
  - squared error on incremental $v_{\rm birth}$ and $d\sigma^2/dt$ (pooled cells)
  - squared error on the OLS intercept of mean $r/R$ (pooled cells)

The inner wall is always the mouth edge (the center-wall variant was removed 2026-10-21).

Scoring (2026-10-21 harness, see journals/2026-10-21.md):
  - Each simulated replicate is matched to one animal (replicates cycle over the pooled animals)
    and scored on that animal's imaging clock: a maturation is first seen at the next imaged
    frame (the four 8 h overnight gaps are honored), and only frames in (0, last birth] count.
    Cells present at the first frame are not births, in homeostasis and after ablation.
  - The objective averages ``--n-rep-fit`` replicates (default 32) with fixed seeds; the final
    loss is re-scored on held-out seeds.
  - The homeostasis burn is ``max(80, a0 + 6/k)`` h (≥ 5 neuron lifetimes with β or γ).

Each run writes to ``outputs/birth_fan_adr/fit_v2/<model>/``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from birth_fan_adr_particle_sim import (
    NeuronSpec,
    Params,
    hist_y_max,
    simulate_births_fast,
    simulate_births_neurons,
)
import agent2d_fast
_DEFAULT_NEURON_DIR = agent2d_fast.NEURON_DIR
from agent2d_fast import first_frame_neurons, sim2d_rep, simulate_births_2d_fast

# --sim2d --niche: reference neuron count N_target of the local feedback, set in main() to the mean
# neurons per frame of the pooled homeostasis animals (homeostasis1+2: 241.6, Params default; 1-4: 273.7).
N_TARGET: Optional[float] = None


def mean_neuron_count(animals) -> float:
    """Mean neurons per imaged frame, averaged over animals (the definition behind Params.n_target)."""
    return float(np.mean([load_processed_tracks(a).groupby("real_time").size().mean() for a in animals]))


# --workers: replicates of a --sim2d evaluation run in a process pool (same seeds, same results).
N_WORKERS = 1
_POOL = None


def _pool():
    global _POOL
    if _POOL is None:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
        _POOL = ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=ctx)
    return _POOL

_FIRST_FRAMES: dict = {}


def _first_frame(animal: str) -> np.ndarray:
    """Cached observed first-frame neuron positions (units of R) for the 2D neuron feedback."""
    if animal not in _FIRST_FRAMES:
        _FIRST_FRAMES[animal] = first_frame_neurons(animal)
    return _FIRST_FRAMES[animal]
from real_data_birth_front_plots import (
    PIXEL_TO_MICRONS,
    load_processed_tracks,
    default_incremental_dt,
    infer_disk_radius_px_from_bulbs,
    incremental_radial_moments_shared_bins,
    incremental_slope_inference,
    format_var_slope_legend,
    format_vbirth_legend,
    load_birth_events,
    SCATTER_SIZE_BIRTH,
    SCATTER_SIZE_BINNED,
    style_birth_plot_axes,
    style_birth_plot_legend,
    finalize_birth_plot_figure,
)

OUT_DIR = Path("outputs/birth_fan_adr/fit_v2")
FIT_ROOT = Path("outputs/birth_fan_adr/fit_v2")
N_T_BINS = 18
N_R_BINS = 14
BURN_H = 80.0  # minimum hours of SS burn before the observed homeostasis window
BURN_K_LIFETIMES = 6.0  # burn covers a0 + 6/k so the progenitor pool is within e^-6 of SS
BURN_NEURON_LIFETIMES = 5.0  # with beta/gamma, the neuron pool also needs ~5/m_n
DEFAULT_PRE_IMAGE_H = 8.0  # unobserved hours between ablation and the first regen frame
HELDOUT_SEED = 1_000_003
# Histogram likelihood. "per-event": 0.35 * NLL / N (pre-2026-10-22 default; nearly blind to the
# overall rate). "full": un-normalized Poisson log-likelihood ratio against the saturated model
# (half the deviance) on the pooled data counts, so counts and the (t, r/R) shape carry their
# real statistical weight. Set from ``--nll``.
NLL_MODE = "full"
FULL_NLL_FLOOR = 1e-2  # expected count floor per bin in "full" mode
# Regeneration front term: Gaussian half-chi^2 of mean r/R per FRONT_BIN_H time bin, each bin
# weighted by its own sampling SE (data + sim). Multiplied by FRONT_WEIGHT (``--front-weight``,
# 0 = off). Weight 1 counts the front at its sampling uncertainty; it partly re-uses information
# already in the histogram, so the weight is a modeling choice that up-weights the fan shape.
FRONT_WEIGHT = 1.0
FRONT_BIN_H = 10.0
# Neuron agents (``--neurons``): measured neuron compartment, set in ``main``. None = the
# progenitor-only model (simulate_births_fast). SIGMA_FIXED is the exclusion radius (µm) when
# ``--fit-sigma`` is off.
NEURON_SPEC: Optional[NeuronSpec] = None
SIGMA_FIXED = 0.0
# ``--stages n``: number of maturation stages (Erlang maturation age, mean 1/k). Fixed, not fitted.
N_STAGES = 1
# ``--niche``: fit alpha_n (niche-filling maturation, Params.alpha_n). ``--alpha-start`` is its start.
NICHE = False
ALPHA_START = 1.0
# ``--gap-weight``: weight on the Poisson half-deviance of the count matured in the post-ablation gap
# (cells present at the first regen frame; pooled data vs sim per animal). 0 = off.
GAP_WEIGHT = 0.0
# ``--sim2d``: simulate with the 2D agent twin (agent2d_fast.simulate_births_2d_fast: x, y, 12 rim
# bulbs) instead of the 1D radial model. Fixed rule there: neurons maturing in the post-ablation gap
# are wiped (2026-12-04), so the gap score is not used with it.
SIM2D = False
NEURON_BURN_LIFETIMES = 3.0  # burn also covers 3 neuron lifetimes n_target / S0
NEURON_PARAMS_DIR = Path("outputs/birth_fan_adr/neuron_params")
NEURON_CONDITIONS = {"homeostasis": ("homeostasis1", "homeostasis2"), "regen": ("regen1", "regen2")}
FRONT_MIN_COUNT = 5


@dataclass
class DataTarget:
    homeo_key: str
    regen_key: str
    t_h: np.ndarray
    r_h: np.ndarray
    t_r: np.ndarray
    r_r: np.ndarray
    R_px_h: float
    R_px_r: float
    R_um: float
    r_mouth_um: float
    span_h: float
    span_r: float
    n_h: float  # per-animal mean count (pooled runs: avg over datasets)
    n_r: float
    frames_h: Tuple[np.ndarray, ...]  # imaged frame times per animal (h from first frame)
    frames_r: Tuple[np.ndarray, ...]
    end_h: Tuple[float, ...]  # scored window end per animal: its last birth (late-birth censoring)
    end_r: Tuple[float, ...]
    v_h: float
    v_r: float
    dvar_h: float
    dvar_r: float
    b_h: float
    b_r: float
    mu_h: float
    mu_r: float
    t_edges_h: np.ndarray
    t_edges_r: np.ndarray
    r_edges: np.ndarray
    hist_h: np.ndarray  # pooled counts summed over animals
    hist_r: np.ndarray
    n_rep: int = 1
    homeo_ids: Tuple[str, ...] = field(default_factory=tuple)
    regen_ids: Tuple[str, ...] = field(default_factory=tuple)
    t_h_parts: Tuple[np.ndarray, ...] = field(default_factory=tuple)
    r_h_parts: Tuple[np.ndarray, ...] = field(default_factory=tuple)
    t_r_parts: Tuple[np.ndarray, ...] = field(default_factory=tuple)
    r_r_parts: Tuple[np.ndarray, ...] = field(default_factory=tuple)
    n_gap_r: float = 0.0  # pooled count of cells at the first regen frame (matured in the post-ablation gap)


@dataclass
class SimSummary:
    t_h: np.ndarray
    r_h: np.ndarray
    t_r: np.ndarray
    r_r: np.ndarray
    n_h: int
    n_r: int
    v_h: float
    v_r: float
    dvar_h: float
    dvar_r: float
    b_h: float
    b_r: float
    mu_h: float
    mu_r: float
    hist_h: np.ndarray
    hist_r: np.ndarray
    n_rep: int = 1
    neurons: Dict[str, float] = field(default_factory=dict)  # neuron-agent diagnostics (means over replicates)
    n_gap_r: int = 0  # pooled sim maturations in the post-ablation gap (first regen frame)


def _finite_ols(tau: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Return (slope, intercept) of incremental mean/var vs time, or (nan, nan)."""
    if tau.size == 0 or y.size == 0:
        return float("nan"), float("nan")
    inf = incremental_slope_inference(tau, y, float(np.min(tau)) - 1e-9, float(np.max(tau)) + 1e-9)
    if inf is None:
        return float("nan"), float("nan")
    return float(inf.slope), float(inf.intercept)


def _finite_slope(tau: np.ndarray, y: np.ndarray) -> float:
    return _finite_ols(tau, y)[0]


def _as_keys(keys: str | Tuple[str, ...] | list[str]) -> Tuple[str, ...]:
    if isinstance(keys, str):
        return (keys,)
    return tuple(keys)


def _unpool_label(label: str) -> Tuple[str, ...]:
    """Inverse of ``_pool_label``: "homeostasis1+2+4" -> ("homeostasis1", "homeostasis2", "homeostasis4")."""
    parts = str(label).split("+")
    prefix = parts[0].rstrip("0123456789")
    return tuple(parts[0:1] + [prefix + q if q.isdigit() else q for q in parts[1:]])


def _pool_label(keys: Tuple[str, ...]) -> str:
    if len(keys) == 1:
        return keys[0]
    prefix = keys[0].rstrip("0123456789")
    if prefix and all(k.startswith(prefix) for k in keys):
        nums = "+".join(k[len(prefix) :] for k in keys)
        return f"{prefix}{nums}"
    return "+".join(keys)


def infer_mouth_radius_um(animal: str) -> float:
    """Mouth-edge radius: 1% quantile of standing-cell r (same convention as Sec. 9)."""
    path = Path(animal) / "final_nomouth_processed.csv"
    if not path.exists():
        return 220.0
    df = pd.read_csv(path, usecols=["r"])
    r = df["r"].to_numpy(float) * PIXEL_TO_MICRONS
    r = r[np.isfinite(r) & (r > 0.0)]
    if r.size < 20:
        return 220.0
    return float(np.quantile(r, 0.01))


def _animal_births(animal: str) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Births on the imaging clock (h after the first frame), r/R, R_disk (µm), frame times.

    Tracks already present at the first frame are not births. Homeostasis files drop them in
    ``first_detection_table``; after ablation they are the neurons that matured during the
    unobserved gap, so they are dropped here as well.
    """
    R_px = infer_disk_radius_px_from_bulbs(animal)
    t, r, _ = load_birth_events(animal, R_px)
    frames = np.unique(load_processed_tracks(animal)["real_time"].to_numpy(float))
    frame0 = float(frames[0])
    t = t - frame0
    keep = t > 1e-9
    return t[keep], r[keep], float(R_px) * PIXEL_TO_MICRONS, frames - frame0


def first_frame_count(animal: str) -> int:
    """Cells present at the first imaged frame (after ablation: matured in the unobserved gap)."""
    df = load_processed_tracks(animal)
    return int((df["real_time"] == df["real_time"].min()).sum())


def observe_on_frames(t: np.ndarray, frames: np.ndarray, t_end: float) -> Tuple[np.ndarray, np.ndarray]:
    """First imaged frame at or after each maturation time; keep frames in ``(0, t_end]``.

    Returns ``(t_obs, keep_mask)``. A maturation inside an imaging gap is first seen at the next
    frame. One before the first frame is a pre-existing cell, not a birth.
    """
    t = np.asarray(t, dtype=float)
    idx = np.searchsorted(frames, t - 1e-9, side="left")
    ok = idx < frames.size
    t_obs = np.full(t.shape, np.inf)
    t_obs[ok] = frames[idx[ok]]
    keep = ok & (t_obs > 1e-9) & (t_obs <= float(t_end) + 1e-9)
    return t_obs, keep


def load_targets(
    homeo_key: str | Tuple[str, ...] | list[str],
    regen_key: str | Tuple[str, ...] | list[str],
) -> DataTarget:
    homeo_keys = _as_keys(homeo_key)
    regen_keys = _as_keys(regen_key)
    h_events = [_animal_births(k) for k in homeo_keys]
    r_events = [_animal_births(k) for k in regen_keys]
    t_h0 = np.concatenate([e[0] for e in h_events])
    r_h = np.concatenate([e[1] for e in h_events])
    t_r0 = np.concatenate([e[0] for e in r_events])
    r_r = np.concatenate([e[1] for e in r_events])
    n_h = float(np.mean([e[0].size for e in h_events]))
    n_r = float(np.mean([e[0].size for e in r_events]))
    R_h = np.array([e[2] for e in h_events], dtype=float)
    R_r = np.array([e[2] for e in r_events], dtype=float)
    end_h = tuple(float(np.max(e[0])) for e in h_events)
    end_r = tuple(float(np.max(e[0])) for e in r_events)
    span_h = float(max(end_h))
    span_r = float(max(end_r))
    dt_mu, dt_var = default_incremental_dt(span_h, None, None)
    bins_mu = incremental_radial_moments_shared_bins(
        [(t_h0, r_h), (t_r0, r_r)], 0.0, max(span_h, span_r), dt_mu, min_count_for_var=1
    )
    bins_var = incremental_radial_moments_shared_bins(
        [(t_h0, r_h), (t_r0, r_r)], 0.0, max(span_h, span_r), dt_var, min_count_for_var=2
    )
    t_edges_h = np.linspace(0.0, span_h, N_T_BINS + 1)
    t_edges_r = np.linspace(0.0, span_r, N_T_BINS + 1)
    r_edges = np.linspace(0.0, 1.0, N_R_BINS + 1)
    hist_h, _, _ = np.histogram2d(t_h0, r_h, bins=[t_edges_h, r_edges])
    hist_r, _, _ = np.histogram2d(t_r0, r_r, bins=[t_edges_r, r_edges])
    R_um = float(np.mean(np.concatenate([R_h, R_r])))
    mouths = [infer_mouth_radius_um(k) for k in (*homeo_keys, *regen_keys)]
    r_mouth_um = float(np.mean(mouths)) if mouths else 220.0
    v_h, b_h = _finite_ols(bins_mu[0][0], bins_mu[0][1])
    v_r, b_r = _finite_ols(bins_mu[1][0], bins_mu[1][1])
    return DataTarget(
        homeo_key=_pool_label(homeo_keys),
        regen_key=_pool_label(regen_keys),
        t_h=t_h0,
        r_h=r_h,
        t_r=t_r0,
        r_r=r_r,
        R_px_h=float(np.mean(R_h) / PIXEL_TO_MICRONS),
        R_px_r=float(np.mean(R_r) / PIXEL_TO_MICRONS),
        R_um=R_um,
        r_mouth_um=r_mouth_um,
        span_h=span_h,
        span_r=span_r,
        n_h=n_h,
        n_r=n_r,
        frames_h=tuple(e[3] for e in h_events),
        frames_r=tuple(e[3] for e in r_events),
        end_h=end_h,
        end_r=end_r,
        v_h=v_h,
        v_r=v_r,
        dvar_h=_finite_slope(bins_var[0][0], bins_var[0][2]),
        dvar_r=_finite_slope(bins_var[1][0], bins_var[1][2]),
        b_h=b_h,
        b_r=b_r,
        mu_h=float(np.mean(r_h)) if r_h.size else float("nan"),
        mu_r=float(np.mean(r_r)) if r_r.size else float("nan"),
        t_edges_h=t_edges_h,
        t_edges_r=t_edges_r,
        r_edges=r_edges,
        hist_h=hist_h,
        hist_r=hist_r,
        n_rep=int(np.lcm(len(homeo_keys), len(regen_keys))),
        homeo_ids=homeo_keys,
        regen_ids=regen_keys,
        t_h_parts=tuple(e[0] for e in h_events),
        r_h_parts=tuple(e[1] for e in h_events),
        t_r_parts=tuple(e[0] for e in r_events),
        r_r_parts=tuple(e[1] for e in r_events),
        n_gap_r=float(sum(first_frame_count(k) for k in regen_keys)),
    )


def moment_init(tgt: DataTarget) -> Params:
    """Physical starting point: SS drift from the appearance depth (c ~ k y_mean),
    regen drift inflated so the leftover progenitor pool does not wash out the fan."""
    R = tgt.R_um
    k = 0.028
    y_mean = float((1.0 - tgt.mu_h) * R) if np.isfinite(tgt.mu_h) else 200.0
    c = float(np.clip(k * y_mean, 1.0, 15.0))
    c1_front = float(abs(tgt.v_r) * R) if np.isfinite(tgt.v_r) else 2.5
    c1 = float(np.clip(max(2.5 * c1_front, 1.8 * c), 3.0, 35.0))
    dvar = tgt.dvar_r if np.isfinite(tgt.dvar_r) and tgt.dvar_r > 0 else tgt.dvar_h
    D = float(np.clip(0.5 * dvar * R * R, 20.0, 400.0)) if np.isfinite(dvar) else 100.0
    S0 = float(np.clip(tgt.n_h / max(tgt.span_h, 1.0), 0.5, 8.0))
    S1 = float(np.clip(tgt.n_r / max(tgt.span_r, 1.0), 1.0, 15.0))
    return Params(D=D, c=c, c1=c1, k=k, S0=S0, S1=S1, R_disk=R, r_mouth=float(tgt.r_mouth_um))


def load_neuron_spec() -> NeuronSpec:
    """Measured neuron compartment from ``neuron_params.py`` outputs and the homeostasis tracks.

    ``v_N, D_N``: condition-pooled (neuron_params.csv). Loss: condition-pooled ``m_N(r/R)``
    (losses / exposure summed over the condition's animals). ``n_target``: mean neuron count per
    imaged frame, averaged over the homeostasis animals. ``seed_rR``: the homeostasis first-frame r/R.
    """
    par = pd.read_csv(NEURON_PARAMS_DIR / "neuron_params.csv").set_index("condition")
    prof = pd.read_csv(NEURON_PARAMS_DIR / "neuron_loss_profile.csv")
    rates = {}
    for cond, animals in NEURON_CONDITIONS.items():
        q = prof[prof.animal.isin(animals)].groupby(["rR_lo", "rR_hi"], as_index=False)[["losses", "exposure_h"]].sum()
        edges = np.r_[q.rR_lo.to_numpy(float), q.rR_hi.to_numpy(float)[-1]]
        rates[cond] = (q.losses / q.exposure_h.clip(lower=1.0)).to_numpy(float)
    counts, seed_rR = [], []
    for animal in NEURON_CONDITIONS["homeostasis"]:
        df = load_processed_tracks(animal)
        counts.append(float(df.groupby("real_time").size().mean()))
        f0 = df[df.real_time == df.real_time.min()]
        seed_rR.append(f0.r.to_numpy(float) / infer_disk_radius_px_from_bulbs(animal))
    return NeuronSpec(
        v_h=float(par.loc["homeostasis", "v_N"]), D_h=float(par.loc["homeostasis", "D_N"]),
        v_r=float(par.loc["regen", "v_N"]), D_r=float(par.loc["regen", "D_N"]),
        m_edges=edges, m_shape_h=rates["homeostasis"], m_r=rates["regen"],
        n_target=float(np.mean(counts)), seed_rR=np.clip(np.concatenate(seed_rR), 0.0, 1.0),
    )


def burn_hours(p: Params) -> float:
    """Homeostasis burn before scoring: the progenitor pool (and neuron pool) must be settled."""
    a0 = float(getattr(p, "a0", 0.0) or 0.0)
    burn = max(BURN_H, a0 + BURN_K_LIFETIMES / max(float(p.k), 1e-6))
    if float(getattr(p, "beta", 0.0) or 0.0) > 0.0 or float(getattr(p, "gamma", 0.0) or 0.0) > 0.0:
        burn = max(burn, BURN_NEURON_LIFETIMES / max(float(getattr(p, "m_n", 0.02) or 0.02), 1e-6))
    if NEURON_SPEC is not None:
        burn = max(burn, NEURON_BURN_LIFETIMES * NEURON_SPEC.n_target / max(float(p.S0), 1e-6))
    if float(getattr(p, "alpha_n", 0.0) or 0.0) > 0.0 and not SIM2D:  # 2D: neurons frozen at the first frame, no neuron burn
        burn = max(burn, NEURON_BURN_LIFETIMES * float(p.n_target) / max(float(p.S0), 1e-6))
    return float(burn)


def summarize_sim(
    p: Params,
    tgt: DataTarget,
    *,
    seed: int,
    dt: float,
    curvature: bool = False,
    n_rep: Optional[int] = None,
    pre_image_h: float = DEFAULT_PRE_IMAGE_H,
) -> SimSummary:
    """Score births on the imaging clocks.

    Replicate ``rep`` is matched to homeostasis animal ``rep % n_h`` and regeneration animal
    ``rep % n_r``, and scored on that animal's frames and window (``observe_on_frames``).
    ``pre_image_h`` is unobserved time after the ablation switch and before the first regen
    frame; maturations in it map to the first frame and are not births.
    """
    n_h_an = len(tgt.frames_h)
    n_r_an = len(tgt.frames_r)
    step = int(np.lcm(n_h_an, n_r_an))
    n_rep_use = max(int(n_rep if n_rep is not None else tgt.n_rep), 1)
    n_rep_use = int(np.ceil(n_rep_use / step) * step)
    burn = burn_hours(p)
    pre = float(pre_image_h)
    t_h_parts: list[np.ndarray] = []
    r_h_parts: list[np.ndarray] = []
    t_r_parts: list[np.ndarray] = []
    r_r_parts: list[np.ndarray] = []
    if NEURON_SPEC is None and float(getattr(p, "sigma", 0.0) or 0.0) > 0.0:
        raise ValueError("sigma > 0 needs the neuron-agent model (--neurons)")
    infos: list[dict] = []
    n_gap = 0
    sim2d_out = None
    if SIM2D:
        fb = float(getattr(p, "alpha_n", 0.0) or 0.0) > 0.0
        kws = [dict(p=p, seed=seed + 10007 * rep, T1=burn + tgt.end_h[rep % n_h_an],
                    T_regen=pre + tgt.end_r[rep % n_r_an], dt=dt, curvature=curvature, pre_image_h=pre,
                    neurons0=_first_frame(tgt.homeo_ids[rep % n_h_an]) if fb else None, T_burn=burn)
               for rep in range(n_rep_use)]
        if N_WORKERS > 1:
            if _POOL is None:  # compile once here so the forked workers inherit it (no concurrent compiles)
                sim2d_rep({**kws[0], "T1": 4 * dt, "T_regen": 4 * dt, "T_burn": 2 * dt})
            sim2d_out = list(_pool().map(sim2d_rep, kws, chunksize=max(1, n_rep_use // (4 * N_WORKERS))))
        else:
            sim2d_out = [sim2d_rep(kw) for kw in kws]
    for rep in range(n_rep_use):
        ah = rep % n_h_an
        ar = rep % n_r_an
        if SIM2D:
            ss, reg, info = sim2d_out[rep]
            infos.append(info)
        elif NEURON_SPEC is None:
            info = {} if float(getattr(p, "alpha_n", 0.0) or 0.0) > 0.0 else None
            ss, reg = simulate_births_fast(
                p, seed + 10007 * rep, T1=burn + tgt.end_h[ah], T_regen=pre + tgt.end_r[ar],
                dt=dt, curvature=curvature, info=info,
            )
            if info is not None:
                infos.append(info)
        else:
            ss, reg, info = simulate_births_neurons(
                p, NEURON_SPEC, seed + 10007 * rep, T_burn=burn, T1=burn + tgt.end_h[ah],
                T_regen=pre + tgt.end_r[ar], dt=dt, curvature=curvature,
            )
            infos.append(info)
        t_obs, keep = observe_on_frames(ss[0] - burn, tgt.frames_h[ah], tgt.end_h[ah])
        t_h_parts.append(t_obs[keep])
        r_h_parts.append(np.clip(ss[1][keep] / p.R_disk, 0.0, 1.0))
        t_obs, keep = observe_on_frames(reg[0] - pre, tgt.frames_r[ar], tgt.end_r[ar])
        n_gap += int(np.sum(reg[0] - pre <= 1e-9))
        t_r_parts.append(t_obs[keep])
        r_r_parts.append(np.clip(reg[1][keep] / p.R_disk, 0.0, 1.0))
    t_h0 = np.concatenate(t_h_parts)
    r_h = np.concatenate(r_h_parts)
    t_r = np.concatenate(t_r_parts)
    r_r = np.concatenate(r_r_parts)
    span = max(tgt.span_h, tgt.span_r)
    dt_mu, dt_var = default_incremental_dt(tgt.span_h, None, None)
    bins_mu = incremental_radial_moments_shared_bins(
        [(t_h0, r_h), (t_r, r_r)], 0.0, span, dt_mu, min_count_for_var=1
    )
    bins_var = incremental_radial_moments_shared_bins(
        [(t_h0, r_h), (t_r, r_r)], 0.0, span, dt_var, min_count_for_var=2
    )
    hist_h, _, _ = np.histogram2d(t_h0, r_h, bins=[tgt.t_edges_h, tgt.r_edges])
    hist_r, _, _ = np.histogram2d(t_r, r_r, bins=[tgt.t_edges_r, tgt.r_edges])
    v_h, b_h = _finite_ols(bins_mu[0][0], bins_mu[0][1])
    v_r, b_r = _finite_ols(bins_mu[1][0], bins_mu[1][1])
    return SimSummary(
        t_h=t_h0,
        r_h=r_h,
        t_r=t_r,
        r_r=r_r,
        n_h=int(t_h0.size),
        n_r=int(t_r.size),
        v_h=v_h,
        v_r=v_r,
        dvar_h=_finite_slope(bins_var[0][0], bins_var[0][2]),
        dvar_r=_finite_slope(bins_var[1][0], bins_var[1][2]),
        b_h=b_h,
        b_r=b_r,
        mu_h=float(np.mean(r_h)) if r_h.size else float("nan"),
        mu_r=float(np.mean(r_r)) if r_r.size else float("nan"),
        hist_h=hist_h,
        hist_r=hist_r,
        n_rep=n_rep_use,
        neurons={k: float(np.mean([d[k] for d in infos])) for k in infos[0]} if infos else {},
        n_gap_r=int(n_gap),
    )


def poisson_nll(h_sim: np.ndarray, h_data: np.ndarray) -> float:
    lam = np.clip(h_sim, 1e-6, None)
    return float(np.sum(lam - h_data * np.log(lam)))


def poisson_half_deviance(lam: np.ndarray, n: np.ndarray) -> float:
    """Poisson NLL minus its saturated value (``lam = n``): 0 at a perfect fit, ~bins/2 at a good one."""
    lam = np.clip(np.asarray(lam, dtype=float), FULL_NLL_FLOOR, None)
    n = np.asarray(n, dtype=float)
    pos = n > 0
    log_ratio = np.zeros_like(n)
    log_ratio[pos] = n[pos] * np.log(n[pos] / lam[pos])
    return float(np.sum(lam - n + log_ratio))


def front_half_chi2(
    t_sim: np.ndarray, r_sim: np.ndarray, t_data: np.ndarray, r_data: np.ndarray, span: float,
) -> float:
    """Sum over time bins of 0.5 * (mean r/R sim - data)^2 / (SE_data^2 + SE_sim^2)."""
    edges = np.arange(0.0, float(span) + FRONT_BIN_H, FRONT_BIN_H)
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        md = (t_data > a) & (t_data <= b)
        ms = (t_sim > a) & (t_sim <= b)
        nd, ns = int(md.sum()), int(ms.sum())
        if nd < FRONT_MIN_COUNT or ns < FRONT_MIN_COUNT:
            continue
        se2 = r_data[md].var(ddof=1) / nd + r_sim[ms].var(ddof=1) / ns
        total += 0.5 * (r_sim[ms].mean() - r_data[md].mean()) ** 2 / max(se2, 1e-12)
    return float(total)


def loss_from_summary(sim: SimSummary, tgt: DataTarget) -> Dict[str, float]:
    # Counts / histogram: each animal's data is matched by sim.n_rep / n_animals replicates.
    # r/R slopes, intercepts, and means: all pooled data cells vs the sim events.
    scale_h = float(sim.n_rep) / float(len(tgt.frames_h))
    scale_r = float(sim.n_rep) / float(len(tgt.frames_r))
    hist_h = tgt.hist_h * scale_h
    hist_r = tgt.hist_r * scale_r
    n_h = tgt.n_h * float(sim.n_rep)
    n_r = tgt.n_r * float(sim.n_rep)
    nll_h = poisson_nll(sim.hist_h, hist_h)
    nll_r = poisson_nll(sim.hist_r, hist_r)
    cnt_h = ((sim.n_h - n_h) / max(n_h, 1.0)) ** 2
    cnt_r = ((sim.n_r - n_r) / max(n_r, 1.0)) ** 2

    def _rel(a: float, b: float, scale: float) -> float:
        if not np.isfinite(a) or not np.isfinite(b):
            return 2.0
        return float(((a - b) / scale) ** 2)

    v_scale = max(abs(tgt.v_r), 5e-4)
    dvar_scale = max(abs(tgt.dvar_r), abs(tgt.dvar_h), 5e-5)
    v_h = 0.25 * _rel(sim.v_h, tgt.v_h, v_scale)
    v_r = 2.5 * _rel(sim.v_r, tgt.v_r, v_scale)
    dv_h = 0.5 * _rel(sim.dvar_h, tgt.dvar_h, dvar_scale)
    dv_r = 1.5 * _rel(sim.dvar_r, tgt.dvar_r, dvar_scale)
    # Mean r/R intercept of the same OLS line as v_birth (appearance-band level).
    int_scale = 0.05
    int_h = 3.0 * _rel(sim.b_h, tgt.b_h, int_scale)
    int_r = 1.5 * _rel(sim.b_r, tgt.b_r, int_scale)
    if NLL_MODE == "full":
        # Expected counts for the pooled data (sum over animals): sim pooled / replicates per animal.
        nll_h = poisson_half_deviance(sim.hist_h / scale_h, tgt.hist_h)
        nll_r = poisson_half_deviance(sim.hist_r / scale_r, tgt.hist_r)
        hist_term = nll_h + nll_r
    else:
        hist_term = 0.35 * ((nll_h + nll_r) / max(float(n_h + n_r), 1.0))
    front_r = front_half_chi2(sim.t_r, sim.r_r, tgt.t_r, tgt.r_r, tgt.span_r) if FRONT_WEIGHT > 0.0 else 0.0
    gap_r = 0.0
    if GAP_WEIGHT > 0.0:
        gap_r = poisson_half_deviance(np.array([sim.n_gap_r / scale_r]), np.array([tgt.n_gap_r]))
    total = (
        hist_term
        + FRONT_WEIGHT * front_r
        + GAP_WEIGHT * gap_r
        + 1.5 * (cnt_h + cnt_r)
        + 2.0 * (v_h + v_r)
        + 1.0 * (dv_h + dv_r)
        + 1.0 * (int_h + int_r)
    )
    return {
        "loss": float(total),
        "nll_h": nll_h,
        "nll_r": nll_r,
        "cnt_h": cnt_h,
        "cnt_r": cnt_r,
        "v_h": v_h,
        "v_r": v_r,
        "dvar_h": dv_h,
        "dvar_r": dv_r,
        "int_h": int_h,
        "int_r": int_r,
        "front_r": front_r,
        "gap_r": gap_r,
    }


def unpack_x(
    x: np.ndarray,
    R_um: float,
    r_mouth: float = 220.0,
    *,
    delay_k: bool = False,
    split_k: bool = False,
    tie_c1: bool = False,
    tie_s1: bool = False,
    density_speed: bool = False,
    source_count: bool = False,
    fsurv: bool = False,
    split_a0: bool = False,
    fit_sigma: bool = False,
) -> Params:
    vals = np.exp(np.asarray(x, dtype=float))
    i = 0
    c = float(vals[i]); i += 1
    if tie_c1:
        c1 = c
    else:
        c1 = float(vals[i]); i += 1
    k = float(vals[i]); i += 1
    D = float(vals[i]); i += 1
    S0 = float(vals[i]); i += 1
    if tie_s1 or source_count:
        S1 = S0
    else:
        S1 = float(vals[i]); i += 1
    a0 = 0.0
    if delay_k:
        a0 = float(np.clip(vals[i], 1.0, 250.0)); i += 1
    a0_1 = -1.0
    if split_a0:
        a0_1 = float(np.clip(vals[i], 0.1, 250.0)); i += 1
    k_ratio = 1.0
    if split_k:
        k_ratio = float(vals[i]); i += 1
    beta = 0.0
    if density_speed:
        beta = float(np.clip(vals[i], 0.5, 400.0)); i += 1
    gamma = 0.0
    if source_count:
        gamma = float(np.clip(vals[i], 1.0, 1.0e8)); i += 1
    f_surv = 1.0
    if fsurv:
        f_surv = float(np.clip(vals[i], 0.01, 1.0)); i += 1
    sigma = SIGMA_FIXED
    if fit_sigma:
        sigma = float(np.clip(vals[i], 1.0, 80.0)); i += 1
    alpha_n = 0.0
    if NICHE:
        alpha_n = float(np.clip(vals[i], 1e-3, 1e3)); i += 1
    k = float(np.clip(k, 0.003, 0.12))
    c = float(np.clip(c, 0.2, 20.0))
    c1 = float(np.clip(c1, 0.5, 40.0))
    D = float(np.clip(D, 20.0, 500.0))
    S0 = float(np.clip(S0, 0.4, 10.0))
    if tie_s1 or source_count:
        S1 = S0
    else:
        S1 = float(np.clip(S1, 0.8, 18.0))
    if tie_c1 or c1 < c:
        c1 = c
    k1 = 0.0
    if split_k:
        k_ratio = float(np.clip(k_ratio, 1.0, 8.0))
        k1 = float(k * k_ratio)
    return Params(
        D=D, c=c, c1=c1, k=k, k1=k1, S0=S0, S1=S1,
        R_disk=float(R_um), r_mouth=float(r_mouth), a0=a0, a0_1=a0_1, beta=beta, gamma=gamma, f_surv=f_surv,
        sigma=sigma, n_stages=N_STAGES, alpha_n=alpha_n,
        **({"n_target": float(N_TARGET)} if N_TARGET is not None else {}),
    )


def _logspace_simplex(x0: np.ndarray, step: float = 0.25, bounds=None) -> np.ndarray:
    """Nelder–Mead simplex with a fixed log-step. Needed because log(c)=0 when c=1,
    so scipy's default (scale by 5%) never moves c. A coordinate whose +step would cross its
    upper bound steps down instead (e.g. f_surv started at its parent value 1)."""
    x0 = np.asarray(x0, dtype=float)
    n = int(x0.size)
    simp = np.tile(x0, (n + 1, 1))
    for i in range(n):
        d = float(step)
        if bounds is not None and x0[i] + d > bounds[i][1]:
            d = -d
        simp[i + 1, i] = x0[i] + d
    return simp


def pack_p(
    p: Params, *, delay_k: bool = False, split_k: bool = False, tie_c1: bool = False,
    tie_s1: bool = False, density_speed: bool = False, source_count: bool = False, fsurv: bool = False,
    split_a0: bool = False, fit_sigma: bool = False,
) -> np.ndarray:
    vals = [p.c] if tie_c1 else [p.c, p.c1]
    vals.extend([p.k, p.D, p.S0])
    if not tie_s1 and not source_count:
        vals.append(p.S1)
    if delay_k:
        a0 = max(float(getattr(p, "a0", 0.0) or 1.0), 1.0)
        vals.append(a0)
        if split_a0:
            a0_1 = float(getattr(p, "a0_1", -1.0))
            vals.append(a0_1 if a0_1 >= 0.1 else a0)  # start at the nested a0_1 = a0 model
    if split_k:
        k1 = float(getattr(p, "k1", 0.0) or 0.0)
        ratio = k1 / float(p.k) if k1 > 0.0 else 1.0  # start at the nested k1 = k model
        vals.append(ratio)
    if density_speed:
        beta = float(getattr(p, "beta", 0.0) or 0.0)
        vals.append(beta if beta > 0.0 else 2.0)
    if source_count:
        gamma = float(getattr(p, "gamma", 0.0) or 0.0)
        vals.append(gamma if gamma > 0.0 else 1.0)
    if fsurv:
        vals.append(float(getattr(p, "f_surv", 1.0)))  # 1 = the parent model without loss
    if fit_sigma:
        sigma = float(getattr(p, "sigma", 0.0) or 0.0)
        vals.append(sigma if sigma >= 1.0 else 20.0)
    if NICHE:
        alpha_n = float(getattr(p, "alpha_n", 0.0) or 0.0)
        vals.append(alpha_n if alpha_n > 0.0 else ALPHA_START)
    return np.log(np.array(vals, dtype=float))


def seed_a0(p: Params) -> Params:
    """Start a0 at one waiting time 1/k (fitted, not frozen)."""
    a0 = float(np.clip(1.0 / max(float(p.k), 0.005), 5.0, 80.0))
    p.a0 = a0
    return p


def evaluate(
    x: np.ndarray,
    tgt: DataTarget,
    seed: int,
    dt: float,
    *,
    curvature: bool = False,
    n_rep: Optional[int] = None,
    delay_k: bool = False,
    pre_image_h: float = DEFAULT_PRE_IMAGE_H,
    split_k: bool = False,
    tie_c1: bool = False,
    tie_s1: bool = False,
    density_speed: bool = False,
    source_count: bool = False,
    fsurv: bool = False,
    split_a0: bool = False,
    fit_sigma: bool = False,
) -> Tuple[float, SimSummary, Dict[str, float]]:
    p = unpack_x(
        x, tgt.R_um, tgt.r_mouth_um, delay_k=delay_k, split_k=split_k, tie_c1=tie_c1,
        tie_s1=tie_s1, density_speed=density_speed, source_count=source_count, fsurv=fsurv,
        split_a0=split_a0, fit_sigma=fit_sigma,
    )
    sim = summarize_sim(
        p, tgt, seed=seed, dt=dt, curvature=curvature, n_rep=n_rep, pre_image_h=pre_image_h,
    )
    parts = loss_from_summary(sim, tgt)
    if not tie_c1 and p.c1 < 1.05 * p.c:
        parts["loss"] = float(parts["loss"] + 0.5)  # prefer a true drift jump
    return float(parts["loss"]), sim, parts


def heldout_losses(
    p: Params,
    tgt: DataTarget,
    *,
    dt: float,
    curvature: bool,
    n_rep: int,
    pre_image_h: float,
    tie_c1: bool = False,
    n_blocks: int = 8,
) -> np.ndarray:
    """Loss on ``n_blocks`` independent seed blocks never used by the optimizer."""
    out = []
    for b in range(int(n_blocks)):
        sim = summarize_sim(
            p, tgt, seed=HELDOUT_SEED + 7_919_311 * b, dt=dt, curvature=curvature, n_rep=n_rep,
            pre_image_h=pre_image_h,
        )
        loss = loss_from_summary(sim, tgt)["loss"]
        if not tie_c1 and p.c1 < 1.05 * p.c:
            loss += 0.5
        out.append(float(loss))
    return np.asarray(out, dtype=float)


def fit(
    tgt: DataTarget,
    *,
    seed: int,
    dt: float,
    maxiter: int,
    curvature: bool = False,
    n_rep: Optional[int] = None,
    p0: Optional[Params] = None,
    delay_k: bool = False,
    pre_image_h: float = DEFAULT_PRE_IMAGE_H,
    split_k: bool = False,
    tie_c1: bool = False,
    tie_s1: bool = False,
    density_speed: bool = False,
    source_count: bool = False,
    fsurv: bool = False,
    split_a0: bool = False,
    fit_sigma: bool = False,
) -> Tuple[Params, Dict]:
    if p0 is None:
        p0 = moment_init(tgt)
    p0.sigma = SIGMA_FIXED
    p0.n_stages = N_STAGES
    if delay_k and float(getattr(p0, "a0", 0.0) or 0.0) < 1.0:
        p0 = seed_a0(p0)
    if tie_c1:
        p0.c1 = float(p0.c)
    if tie_s1 or source_count:
        p0.S0 = max(float(p0.S0), float(p0.S1))
        p0.S1 = float(p0.S0)
    if density_speed and float(getattr(p0, "beta", 0.0) or 0.0) <= 0.0:
        p0.beta = 2.0
    if source_count:
        area = float(np.pi * max(p0.R_disk ** 2 - p0.r_mouth ** 2, 1.0))
        # Occupied-ring density is higher than N over the whole annulus, so a γ
        # fit to that whole-annulus density (≈5.7e4 µm²) starts too strong.
        gamma0 = float(getattr(p0, "gamma", 0.0) or 0.0)
        # The whole-annulus fit stored γ≈5.7e4. Occupied rings are a smaller area,
        # so start below that value; the initial simplex only steps upward in log γ.
        if gamma0 < 1.0 or gamma0 > area / 120.0:
            p0.gamma = area / 180.0
    x0 = pack_p(
        p0, delay_k=delay_k, split_k=split_k, tie_c1=tie_c1, tie_s1=tie_s1,
        density_speed=density_speed, source_count=source_count, fsurv=fsurv, split_a0=split_a0,
        fit_sigma=fit_sigma,
    )
    restart_steps = (0.25, 0.12, 0.25, 0.06)
    n_rep_fit = 32 if n_rep is None else int(n_rep)
    bounds = [(np.log(0.2), np.log(20.0))]
    if not tie_c1:
        bounds.append((np.log(0.5), np.log(40.0)))
    bounds.extend([
        (np.log(0.003), np.log(0.12)),
        (np.log(20.0), np.log(500.0)),
        (np.log(0.4), np.log(10.0)),
    ])
    if not tie_s1 and not source_count:
        bounds.append((np.log(0.8), np.log(18.0)))
    if delay_k:
        bounds.append((np.log(1.0), np.log(250.0)))
        if split_a0:
            bounds.append((np.log(0.1), np.log(250.0)))  # a0_1, regen delay
    if split_k:
        bounds.append((0.0, np.log(8.0)))  # log(k1/k): k <= k1 <= 8k (k1 < k judged unphysical, 2026-10-22)
    if density_speed:
        bounds.append((np.log(0.5), np.log(400.0)))  # beta, µm
    if source_count:
        area = float(np.pi * max(tgt.R_um ** 2 - tgt.r_mouth_um ** 2, 1.0))
        bounds.append((np.log(area / 5000.0), np.log(area / 5.0)))  # gamma, µm²
    if fsurv:
        bounds.append((np.log(0.01), 0.0))  # f_surv in [0.01, 1]
    if fit_sigma:
        bounds.append((0.0, np.log(80.0)))  # sigma in [1, 80] µm
    if NICHE:
        bounds.append((np.log(1e-3), np.log(1e3)))  # alpha_n
    history = []
    mode = "curv" if curvature else "flat"
    if delay_k:
        mode = mode + ",a0"
    if split_k:
        mode = mode + ",k1"
    if tie_c1:
        mode = mode + ",c1=c"
    if tie_s1:
        mode = mode + ",S1=S0"
    if density_speed:
        mode = mode + ",rho"
    if source_count:
        mode = mode + ",S(rho)"
    if fsurv:
        mode = mode + ",fsurv"
    if split_a0:
        mode = mode + ",a0_1"
    if NEURON_SPEC is not None:
        mode = mode + (",neurons,sigma" if fit_sigma else f",neurons(sigma={SIGMA_FIXED:g})")
    if NICHE:
        mode = mode + ",niche"
    if GAP_WEIGHT > 0.0:
        mode = mode + f",gap(w={GAP_WEIGHT:g})"

    def obj(x: np.ndarray) -> float:
        loss, sim, parts = evaluate(
            x, tgt, seed, dt, curvature=curvature, n_rep=n_rep_fit, delay_k=delay_k,
            pre_image_h=pre_image_h, split_k=split_k, tie_c1=tie_c1, tie_s1=tie_s1,
            density_speed=density_speed, source_count=source_count, fsurv=fsurv, split_a0=split_a0,
            fit_sigma=fit_sigma,
        )
        p = unpack_x(
            x, tgt.R_um, tgt.r_mouth_um, delay_k=delay_k, split_k=split_k, tie_c1=tie_c1,
            tie_s1=tie_s1, density_speed=density_speed, source_count=source_count, fsurv=fsurv,
            split_a0=split_a0, fit_sigma=fit_sigma,
        )
        history.append(
            {
                "loss": loss,
                **{k: float(v) for k, v in asdict(p).items() if k != "R"},
                "n_h_sim": sim.n_h,
                "n_r_sim": sim.n_r,
                "v_h_sim": sim.v_h,
                "v_r_sim": sim.v_r,
                "b_h_sim": sim.b_h,
                "b_r_sim": sim.b_r,
                "mu_h_sim": sim.mu_h,
                "mu_r_sim": sim.mu_r,
                **{f"term_{k}": float(v) for k, v in parts.items() if k != "loss"},
            }
        )
        n = len(history)
        if n == 1 or n % 5 == 0:
            a0_txt = f" a_0={p.a0:.3g}" if delay_k else ""
            a0_txt += f" a_0,1={p.a0_1:.3g}" if split_a0 else ""
            k1_txt = f" c_diff,1={p.k1:.3g}" if split_k else ""
            beta_txt = f" beta={p.beta:.3g}" if density_speed else ""
            gamma_txt = f" gamma={p.gamma:.3g}" if source_count else ""
            gamma_txt += f" f_surv={p.f_surv:.3g}" if fsurv else ""
            gamma_txt += f" sigma={p.sigma:.3g}" if fit_sigma else ""
            gamma_txt += f" alpha_N={p.alpha_n:.3g}" if NICHE else ""
            print(
                f"  [{mode}] eval {n:3d}  loss={loss:.4g}  v_P={p.c:.3g} v_P,1={p.c1:.3g} "
                f"c_diff={p.k:.3g}{k1_txt}{a0_txt}{beta_txt}{gamma_txt} D_P={p.D:.3g} S0={p.S0:.3g} S1={p.S1:.3g}  "
                f"n=({sim.n_h},{sim.n_r}) v=({sim.v_h:.4g},{sim.v_r:.4g}) "
                f"mu=({sim.mu_h:.3f},{sim.mu_r:.3f}) b=({sim.b_h:.3f},{sim.b_r:.3f}) gap={sim.n_gap_r / sim.n_rep:.2f}",
                flush=True,
            )
        return loss

    print(
        f"Init ({mode}):",
        {k: getattr(p0, k) for k in ("c", "c1", "k", "k1", "a0", "a0_1", "beta", "gamma", "D", "S0", "S1", "f_surv", "sigma", "n_stages", "alpha_n", "R_disk", "r_mouth")},
    )
    f_best = obj(x0)
    x_best = np.asarray(x0, dtype=float)
    n_rounds = 0
    res = None
    # Nelder–Mead restarted from its own best point with a fresh simplex until a round stops
    # improving. A single run collapses its simplex early and stalls (2026-10-21 review).
    for step in restart_steps:
        n_rounds += 1
        res = minimize(
            obj,
            x_best,
            method="Nelder-Mead",
            bounds=bounds,
            options={
                "maxiter": int(maxiter),
                "maxfev": int(maxiter) * 2,
                "xatol": 1e-3,
                "fatol": 1e-4,
                "disp": True,
                "initial_simplex": _logspace_simplex(x_best, step=step, bounds=bounds),
            },
        )
        gain = f_best - float(res.fun)
        if float(res.fun) < f_best:
            f_best, x_best = float(res.fun), np.asarray(res.x, dtype=float)
        print(f"  [{mode}] round {n_rounds} (step {step}): loss {f_best:.4g} (gain {gain:.3g})", flush=True)
        if n_rounds >= 2 and gain < 1e-3 * max(abs(f_best), 1.0):
            break
    res.x = x_best
    p_best = unpack_x(
        res.x, tgt.R_um, tgt.r_mouth_um, delay_k=delay_k, split_k=split_k, tie_c1=tie_c1,
        tie_s1=tie_s1, density_speed=density_speed, source_count=source_count, fsurv=fsurv,
        split_a0=split_a0, fit_sigma=fit_sigma,
    )
    loss_best, sim_best, parts_best = evaluate(
        res.x, tgt, seed, dt, curvature=curvature, n_rep=n_rep_fit, delay_k=delay_k,
        pre_image_h=pre_image_h, split_k=split_k, tie_c1=tie_c1, tie_s1=tie_s1,
        density_speed=density_speed, source_count=source_count, fsurv=fsurv, split_a0=split_a0,
        fit_sigma=fit_sigma,
    )
    heldout = heldout_losses(
        p_best, tgt, dt=dt, curvature=curvature, n_rep=n_rep_fit, pre_image_h=pre_image_h,
        tie_c1=tie_c1,
    )
    keys = ("c", "c1", "k", "k1", "a0", "a0_1", "beta", "gamma", "D", "S0", "S1", "f_surv", "sigma", "n_stages", "alpha_n", "R_disk", "r_mouth")
    meta = {
        "success": bool(res.success),
        "message": str(res.message),
        "nfev": int(len(history)),
        "rounds": int(n_rounds),
        "n_rep_fit": int(n_rep_fit),
        "burn_h": burn_hours(p_best),
        "loss": float(loss_best),
        "loss_heldout_mean": float(np.mean(heldout)),
        "loss_heldout_sd": float(np.std(heldout, ddof=1)),
        "loss_heldout_blocks": [float(v) for v in heldout],
        "curvature": bool(curvature),
        "ito_drift": "c-D/r" if curvature else "flat",
        "delay_k": bool(delay_k),
        "split_k": bool(split_k),
        "tie_c1": bool(tie_c1),
        "tie_s1": bool(tie_s1),
        "density_speed": bool(density_speed),
        "source_count": bool(source_count),
        "fsurv": bool(fsurv),
        "split_a0": bool(split_a0),
        "neurons": NEURON_SPEC is not None,
        "fit_sigma": bool(fit_sigma),
        "n_stages": int(N_STAGES),
        "niche": bool(NICHE),
        "gap_weight": float(GAP_WEIGHT),
        "sim2d": bool(SIM2D),
        "pre_image_h": float(pre_image_h),
        "nll_mode": NLL_MODE,
        "front_weight": FRONT_WEIGHT,
        "nll_mode": NLL_MODE,
        "mouth_edge": float(tgt.r_mouth_um) > 0.5,
        "parts": parts_best,
        "init": {k: float(getattr(p0, k)) for k in keys},
        "best": {k: float(getattr(p_best, k)) for k in keys},
        "data": {
            "n_h": tgt.n_h,
            "n_r": tgt.n_r,
            "v_h": tgt.v_h,
            "v_r": tgt.v_r,
            "dvar_h": tgt.dvar_h,
            "dvar_r": tgt.dvar_r,
            "b_h": tgt.b_h,
            "b_r": tgt.b_r,
            "mu_h": tgt.mu_h,
            "mu_r": tgt.mu_r,
            "span_h": tgt.span_h,
            "span_r": tgt.span_r,
            "R_um": tgt.R_um,
            "r_mouth_um": tgt.r_mouth_um,
            "n_rep": tgt.n_rep,
            "n_gap_r": tgt.n_gap_r,
        },
        "sim": {
            "n_h": sim_best.n_h,
            "n_r": sim_best.n_r,
            "v_h": sim_best.v_h,
            "v_r": sim_best.v_r,
            "dvar_h": sim_best.dvar_h,
            "dvar_r": sim_best.dvar_r,
            "b_h": sim_best.b_h,
            "b_r": sim_best.b_r,
            "mu_h": sim_best.mu_h,
            "mu_r": sim_best.mu_r,
            "n_rep": sim_best.n_rep,
            "neurons": sim_best.neurons,
            "n_gap_r_per_rep": sim_best.n_gap_r / max(float(sim_best.n_rep), 1.0),
        },
    }
    return p_best, {"meta": meta, "history": history, "sim": sim_best}


def _binned_pair(
    t: np.ndarray,
    r: np.ndarray,
    *,
    t_max: float,
    dt: float,
    min_count_for_var: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    bins = incremental_radial_moments_shared_bins(
        [(t, r)], 0.0, float(t_max), float(dt), min_count_for_var=min_count_for_var
    )
    return bins[0]


def _draw_fit_lines(
    ax,
    tau_d: np.ndarray,
    y_d: np.ndarray,
    tau_s: np.ndarray,
    y_s: np.ndarray,
    *,
    t_max: float,
    data_color: str,
    legend_fn,
) -> None:
    fit_lo, fit_hi = -1e-6, float(t_max) + 1e-6
    inf_d = incremental_slope_inference(tau_d, y_d, fit_lo, fit_hi)
    inf_s = incremental_slope_inference(tau_s, y_s, fit_lo, fit_hi)
    md = np.isfinite(y_d)
    ms = np.isfinite(y_s)
    ax.scatter(tau_d[md], y_d[md], s=SCATTER_SIZE_BINNED, c=data_color, marker="o", alpha=0.75, zorder=3)
    ax.scatter(tau_s[ms], y_s[ms], s=SCATTER_SIZE_BINNED, c="0.35", marker="s", alpha=0.75, zorder=3)
    tf = np.linspace(0.0, float(t_max), max(50, int(t_max)))
    if inf_d is not None and np.isfinite(inf_d.slope):
        ax.plot(
            tf,
            inf_d.intercept + inf_d.slope * tf,
            color=data_color,
            lw=2.0,
            ls="-",
            label=legend_fn("data", inf_d),
            zorder=4,
        )
    if inf_s is not None and np.isfinite(inf_s.slope):
        ax.plot(
            tf,
            inf_s.intercept + inf_s.slope * tf,
            color="0.25",
            lw=2.0,
            ls="-",
            label=legend_fn("sim", inf_s),
            zorder=4,
        )
    ax.set_xlim(0.0, float(t_max))
    ax.set_xlabel("time (h)")
    style_birth_plot_legend(ax)


def _related_shades(base: str, n: int) -> list:
    """Darker → lighter variants of a single hue."""
    rgb = np.array(mcolors.to_rgb(base), dtype=float)
    if n <= 1:
        return [tuple(rgb)]
    dark = rgb * 0.70
    light = rgb + (1.0 - rgb) * 0.42
    return [tuple(dark * (1.0 - i / (n - 1)) + light * (i / (n - 1))) for i in range(n)]


def _scatter_fit_panel(
    ax,
    *,
    ids: Tuple[str, ...],
    t_parts: Tuple[np.ndarray, ...],
    r_parts: Tuple[np.ndarray, ...],
    t_all: np.ndarray,
    r_all: np.ndarray,
    t_sim: np.ndarray,
    r_sim: np.ndarray,
    n_sim: float,
    sim_n_rep: int,
    base_color: str,
    title: str,
    t_max: float,
) -> None:
    if ids and t_parts:
        shades = _related_shades(base_color, len(ids))
        for key, t, r, c in zip(ids, t_parts, r_parts, shades):
            ax.scatter(
                t, r, s=SCATTER_SIZE_BIRTH, alpha=0.45, c=[c], edgecolors="none",
                label=f"{key}  n={int(t.size)}", zorder=3,
            )
    else:
        ax.scatter(
            t_all, r_all, s=SCATTER_SIZE_BIRTH, alpha=0.45, c=base_color, edgecolors="none",
            label=f"data  n={int(t_all.size)}", zorder=3,
        )
    sim_n = rf"sim  $\bar n$={n_sim:.0f}" if sim_n_rep > 1 else f"sim  n={n_sim:.0f}"
    ax.scatter(
        t_sim, r_sim, s=SCATTER_SIZE_BIRTH, alpha=0.22, c="0.25", edgecolors="none",
        label=sim_n, zorder=2,
    )
    ax.set_title(title)
    ax.set_xlim(0.0, t_max)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("time (h)")
    ax.set_ylabel(r"$r/R$")
    ax.legend(frameon=False, fontsize=8, markerscale=1.4, loc="lower left")


def plot_fit_comparison(
    tgt: DataTarget,
    sim: SimSummary,
    p: Params,
    out_path: Path,
    *,
    curvature: bool = False,
) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(13.5, 14.5))
    ax0h, ax0r = axes[0]
    ax_mu_h, ax_mu_r = axes[1]
    ax_var_h, ax_var_r = axes[2]

    n_h_sim = sim.n_h / max(float(sim.n_rep), 1.0)
    n_r_sim = sim.n_r / max(float(sim.n_rep), 1.0)
    _scatter_fit_panel(
        ax0h,
        ids=tgt.homeo_ids,
        t_parts=tgt.t_h_parts,
        r_parts=tgt.r_h_parts,
        t_all=tgt.t_h,
        r_all=tgt.r_h,
        t_sim=sim.t_h,
        r_sim=sim.r_h,
        n_sim=n_h_sim,
        sim_n_rep=sim.n_rep,
        base_color="C0",
        title=tgt.homeo_key,
        t_max=tgt.span_h,
    )
    _scatter_fit_panel(
        ax0r,
        ids=tgt.regen_ids,
        t_parts=tgt.t_r_parts,
        r_parts=tgt.r_r_parts,
        t_all=tgt.t_r,
        r_all=tgt.r_r,
        t_sim=sim.t_r,
        r_sim=sim.r_r,
        n_sim=n_r_sim,
        sim_n_rep=sim.n_rep,
        base_color="C1",
        title=tgt.regen_key,
        t_max=tgt.span_r,
    )

    dt_mu, dt_var = default_incremental_dt(tgt.span_h, None, None)
    tau_mu_dh, mu_dh, _ = _binned_pair(tgt.t_h, tgt.r_h, t_max=tgt.span_h, dt=dt_mu, min_count_for_var=1)
    tau_mu_sh, mu_sh, _ = _binned_pair(sim.t_h, sim.r_h, t_max=tgt.span_h, dt=dt_mu, min_count_for_var=1)
    tau_mu_dr, mu_dr, _ = _binned_pair(tgt.t_r, tgt.r_r, t_max=tgt.span_r, dt=dt_mu, min_count_for_var=1)
    tau_mu_sr, mu_sr, _ = _binned_pair(sim.t_r, sim.r_r, t_max=tgt.span_r, dt=dt_mu, min_count_for_var=1)
    tau_va_dh, _, var_dh = _binned_pair(tgt.t_h, tgt.r_h, t_max=tgt.span_h, dt=dt_var, min_count_for_var=2)
    tau_va_sh, _, var_sh = _binned_pair(sim.t_h, sim.r_h, t_max=tgt.span_h, dt=dt_var, min_count_for_var=2)
    tau_va_dr, _, var_dr = _binned_pair(tgt.t_r, tgt.r_r, t_max=tgt.span_r, dt=dt_var, min_count_for_var=2)
    tau_va_sr, _, var_sr = _binned_pair(sim.t_r, sim.r_r, t_max=tgt.span_r, dt=dt_var, min_count_for_var=2)

    _draw_fit_lines(
        ax_mu_h, tau_mu_dh, mu_dh, tau_mu_sh, mu_sh, t_max=tgt.span_h, data_color="C0", legend_fn=format_vbirth_legend
    )
    _draw_fit_lines(
        ax_mu_r, tau_mu_dr, mu_dr, tau_mu_sr, mu_sr, t_max=tgt.span_r, data_color="C1", legend_fn=format_vbirth_legend
    )
    ax_mu_h.set_ylabel(r"mean $r/R$")
    ax_mu_r.set_ylabel(r"mean $r/R$")

    _draw_fit_lines(
        ax_var_h, tau_va_dh, var_dh, tau_va_sh, var_sh, t_max=tgt.span_h, data_color="C0", legend_fn=format_var_slope_legend
    )
    _draw_fit_lines(
        ax_var_r, tau_va_dr, var_dr, tau_va_sr, var_sr, t_max=tgt.span_r, data_color="C1", legend_fn=format_var_slope_legend
    )
    ax_var_h.set_ylabel(r"var$(r/R)$")
    ax_var_r.set_ylabel(r"var$(r/R)$")

    mode = r"curvature Itô ADR ($v_P-D_P/r$)" if curvature else "flat ADR"
    a0 = float(getattr(p, "a0", 0.0) or 0.0)
    a0_txt = rf", $a_0={a0:.3g}$ h" if a0 > 0.5 else ""
    k1 = float(getattr(p, "k1", 0.0) or 0.0)
    k1_txt = rf", $c_{{{{\rm diff}},1}}={k1:.3g}$" if abs(k1 - float(p.k)) > 1e-8 and k1 > 0.0 else ""
    n_st = int(getattr(p, "n_stages", 1) or 1)
    if n_st > 1:
        a0_txt += rf", $n_{{\rm st}}={n_st}$"
    beta = float(getattr(p, "beta", 0.0) or 0.0)
    beta_txt = rf", $\beta={beta:.3g}$ µm" if beta > 0.0 else ""
    gamma = float(getattr(p, "gamma", 0.0) or 0.0)
    gamma_txt = rf", $\gamma={gamma:.3g}$" if gamma > 0.0 else ""
    wall_txt = rf", $r_{{\rm mouth}}={float(p.r_mouth):.0f}$ µm"
    f_surv = float(getattr(p, "f_surv", 1.0))
    if f_surv < 0.999:
        wall_txt += rf", $f_{{\rm surv}}={f_surv:.2f}$"
    fig.suptitle(
        rf"{mode} fit: $v_P={p.c:.3g}$, $v_{{P,1}}={p.c1:.3g}$ µm/h, $c_{{\rm diff}}={p.k:.3g}${k1_txt} h$^{{-1}}${a0_txt}{beta_txt}{gamma_txt}, "
        rf"$D_P={p.D:.3g}$ µm$^2$/h, $S_0={p.S0:.3g}$, $S_1={p.S1:.3g}$ h$^{{-1}}$, "
        rf"$R={p.R_disk:.0f}$ µm{wall_txt}",
        y=0.995,
        fontsize=11,
    )
    for ax in axes.ravel():
        style_birth_plot_axes(ax)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    finalize_birth_plot_figure(fig, rect=(0.0, 0.02, 1.0, 0.96), h_pad=3.0, w_pad=4.0)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def fit_run_dir(
    *,
    pool: bool,
    curvature: bool,
    delay_k: bool = False,
    split_k: bool = False,
    tie_c1: bool = False,
    tie_s1: bool = False,
    density_speed: bool = False,
    source_count: bool = False,
    fsurv: bool = False,
    split_a0: bool = False,
    neurons: bool = False,
    fit_sigma: bool = False,
    n_stages: int = 1,
    niche: bool = False,
    gap: bool = False,
    sim2d: bool = False,
) -> Path:
    """``outputs/birth_fan_adr/fit_v2/{pooled|pair}_{curv|flat}_{immediate|delayk}[_k1][_tiec][_ties][_density][_source]``."""
    name = f"{'pooled' if pool else 'pair'}_{'curv' if curvature else 'flat'}_{'delayk' if delay_k else 'immediate'}"
    for flag, tag in ((split_k, "k1"), (tie_c1, "tiec"), (tie_s1, "ties"), (density_speed, "density"), (source_count, "source"), (fsurv, "fsurv"), (split_a0, "a01"), (neurons, "nrn"), (fit_sigma, "sig")):
        if flag:
            name += "_" + tag
    if n_stages > 1:
        name += f"_n{n_stages}"
    if niche:
        name += "_niche"
    if gap:
        name += "_gap"
    if sim2d:
        name += "_2d"
    return FIT_ROOT / name


def params_from_csv(path: Path, R_um: float, r_mouth: float) -> Params:
    row = pd.read_csv(path).iloc[0]
    if "r_mouth" in row.index and pd.notna(row["r_mouth"]):
        r_mouth = float(row["r_mouth"])
    a0 = 0.0
    if "a0" in row.index and pd.notna(row["a0"]):
        a0 = float(row["a0"])
    return Params(
        D=float(row["D"]),
        c=float(row["c"]),
        c1=float(row["c1"]),
        k=float(row["k"]),
        k1=float(row["k1"]) if "k1" in row.index and pd.notna(row["k1"]) else 0.0,
        S0=float(row["S0"]),
        S1=float(row["S1"]),
        R_disk=float(R_um),
        r_mouth=float(r_mouth),
        a0=a0,
        a0_1=float(row["a0_1"]) if "a0_1" in row.index and pd.notna(row["a0_1"]) else -1.0,
        beta=float(row["beta"]) if "beta" in row.index and pd.notna(row["beta"]) else 0.0,
        gamma=float(row["gamma"]) if "gamma" in row.index and pd.notna(row["gamma"]) else 0.0,
        f_surv=float(row["f_surv"]) if "f_surv" in row.index and pd.notna(row["f_surv"]) else 1.0,
        sigma=float(row["sigma"]) if "sigma" in row.index and pd.notna(row["sigma"]) else 0.0,
        n_stages=int(row["n_stages"]) if "n_stages" in row.index and pd.notna(row["n_stages"]) else 1,
        alpha_n=float(row["alpha_n"]) if "alpha_n" in row.index and pd.notna(row["alpha_n"]) else 0.0,
        **({"n_target": float(row["n_target"])} if "n_target" in row.index and pd.notna(row["n_target"]) else {}),
    )


def plot_birth_disk(tgt: DataTarget, sim: SimSummary, run_dir: Path, *, curvature: bool, seed: int = 0) -> Path:
    """2×2 unit-disk birth scatter (data vs this sim) as ``<run_dir>/birth_disk_2d_data_vs_sim.pdf``."""
    from birth_disk_2d_fit_runs import OUT_NAME, fit_label, plot_birth_disk_from_sim

    return plot_birth_disk_from_sim(
        tgt, sim, run_dir / OUT_NAME, curvature=curvature,
        label=fit_label(run_dir), seed=seed,
    )


def replot_saved_fits(*, only: Optional[Path] = None, seed: int = 0, dt: float = 0.08) -> None:
    """Redraw fit_data_vs_sim.pdf and the birth disk from saved params. Does not overwrite csv/json."""
    dirs = [only] if only is not None else sorted(p for p in FIT_ROOT.iterdir() if p.is_dir())
    for run_dir in dirs:
        csv = run_dir / "fit_best_params.csv"
        if not csv.exists():
            continue
        name = run_dir.name
        row = pd.read_csv(csv).iloc[0]
        # pooled: by folder name, or by the saved animal label (ORCD start folders are named a<start>)
        pool = name.startswith("pooled") or ("+" in str(row.get("homeo", "")))
        curvature = "curv" in name.split("_") or bool(row.get("curvature", False))
        global SIM2D
        SIM2D = bool(row["sim2d"]) if "sim2d" in row.index and pd.notna(row["sim2d"]) else False
        agent2d_fast.NEURON_DIR = (Path(str(row["neuron_params_dir"])) if "neuron_params_dir" in row.index
                                   and pd.notna(row["neuron_params_dir"]) else _DEFAULT_NEURON_DIR)
        if pool:
            homeo_pool = _unpool_label(row["homeo"]) if "homeo" in row.index and pd.notna(row["homeo"]) else ("homeostasis1", "homeostasis2")
            tgt = load_targets(homeo_pool, ("regen1", "regen2"))
        else:
            homeo = str(row["homeo"]) if "homeo" in row.index else "homeostasis1"
            regen = str(row["regen"]) if "regen" in row.index else "regen1"
            tgt = load_targets(homeo, regen)
        R_um = float(row["R_disk"]) if "R_disk" in row.index else tgt.R_um
        p = params_from_csv(csv, R_um, tgt.r_mouth_um)
        if "r_mouth" in row.index and pd.notna(row["r_mouth"]):
            tgt.r_mouth_um = float(p.r_mouth)
        n_rep_plot = max(int(tgt.n_rep), 1)
        pre = float(row["pre_image_h"]) if "pre_image_h" in row.index and pd.notna(row["pre_image_h"]) else DEFAULT_PRE_IMAGE_H
        print(f"Replot {run_dir.name}: pool={pool} curv={curvature} n_rep={n_rep_plot}")
        sim = summarize_sim(p, tgt, seed=seed, dt=dt, curvature=curvature, n_rep=n_rep_plot, pre_image_h=pre)
        out_pdf = run_dir / "fit_data_vs_sim.pdf"
        plot_fit_comparison(tgt, sim, p, out_pdf, curvature=curvature)
        print(f"  wrote {out_pdf}")
        print(f"  wrote {plot_birth_disk(tgt, sim, run_dir, curvature=curvature, seed=seed)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit particle ADR birth fan to real_time (h) data.")
    ap.add_argument("--homeo", type=str, default="homeostasis1")
    ap.add_argument("--regen", type=str, default="regen1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dt", type=float, default=0.08, help="Sim dt during fit (h).")
    ap.add_argument("--maxiter", type=int, default=300, help="Nelder–Mead iterations per restart round.")
    ap.add_argument("--eval-only", action="store_true", help="Evaluate init params, skip optimize.")
    ap.add_argument(
        "--replot",
        action="store_true",
        help="Redraw PDFs for saved fit folders (all of outputs/birth_fan_adr/fit/, or --out-dir). Does not overwrite csv/json.",
    )
    ap.add_argument(
        "--pool",
        action="store_true",
        help="Optimize against pooled homeostasis1+2 vs regen1+2 (S0,S1 are per-animal rates).",
    )
    ap.add_argument(
        "--flat",
        action="store_true",
        help="Use flat ADR (default is the curvature Itô SDE, drift mu = c - D/(R-y)).",
    )
    ap.add_argument(
        "--curvature",
        action="store_true",
        help="Deprecated no-op: curvature-corrected dynamics are the default (use --flat to disable).",
    )
    ap.add_argument(
        "--init-from",
        type=str,
        default="",
        help="CSV of previous best params to warm-start. Default for pooled curvature is moment_init.",
    )
    ap.add_argument(
        "--out-dir",
        type=str,
        default="",
        help="Directory for this run's csv/pdf/json (default: fit/{pooled|pair}_{curv|flat}_intercept).",
    )
    ap.add_argument(
        "--n-rep-fit",
        type=int,
        default=32,
        help="Sim replicates averaged in the objective (cycled over the pooled animals).",
    )
    ap.add_argument(
        "--delay-k",
        action="store_true",
        help="Also fit maturation delay a0 (k=0 until age a0). k remains free.",
    )
    ap.add_argument(
        "--pre-image",
        type=float,
        default=DEFAULT_PRE_IMAGE_H,
        help="Unobserved hours after ablation and before the first regen frame (default 8).",
    )
    ap.add_argument(
        "--split-k",
        action="store_true",
        help="Fit a regen maturation hazard k1 in [k, 8k]. Homeostasis keeps k.",
    )
    ap.add_argument(
        "--tie-c1",
        action="store_true",
        help="Hold regeneration drift equal to homeostasis (c1 = c). No drift jump.",
    )
    ap.add_argument(
        "--tie-s1",
        action="store_true",
        help="Hold regeneration source equal to homeostasis (S1 = S0). No source jump.",
    )
    ap.add_argument(
        "--density-speed",
        action="store_true",
        help="Fit beta: progenitor speed v/(1+beta*rho_N). Ablation clears neurons.",
    )
    ap.add_argument(
        "--source-count",
        action="store_true",
        help="Fit one bare source S and gamma: S/(1+gamma*rho) with rho = N/area on occupied rings. No separate S1. Speed is not density-dependent.",
    )
    ap.add_argument(
        "--nll",
        choices=("per-event", "full"),
        default="full",
        help="Histogram likelihood: full (un-normalized Poisson, default since 2026-10-22) or per-event (0.35*NLL/N, old).",
    )
    ap.add_argument(
        "--fsurv",
        action="store_true",
        help="Fit f_surv: fraction of hidden progenitors that survive ablation (each kept independently). Starts at the warm-start value (1 = parent model).",
    )
    ap.add_argument(
        "--front-weight",
        type=float,
        default=1.0,
        help="Weight on the regen front term (mean r/R per 10 h bin, SE-weighted half-chi^2). Default 1; 0 = off.",
    )
    ap.add_argument(
        "--a0-init",
        type=float,
        default=0.0,
        help="Starting a0 (h) for --delay-k; overrides the warm-start value. 0 keeps the default.",
    )
    ap.add_argument(
        "--split-a0",
        action="store_true",
        help="With --delay-k: fit a separate post-ablation maturation delay a0_1 in [0.1, 250] h (all progenitors after ablation). Starts at a0.",
    )
    ap.add_argument(
        "--neurons",
        action="store_true",
        help="Neuron agents: matured progenitors become neurons that move and are lost with measured parameters (neuron_params.py), with mean-field exclusion of radius --sigma.",
    )
    ap.add_argument(
        "--sigma",
        type=float,
        default=0.0,
        help="With --neurons: exclusion radius (µm). Fixed, or the start value with --fit-sigma. 0 = no exclusion. Overrides the warm-start CSV.",
    )
    ap.add_argument(
        "--fit-sigma",
        action="store_true",
        help="With --neurons: fit sigma in [1, 80] µm (starts at --sigma, or 20 if 0).",
    )
    ap.add_argument(
        "--stages",
        type=int,
        default=1,
        help="Maturation stages n (fixed): each at hazard n*k, so the maturation age is Erlang with mean 1/k and CV 1/sqrt(n). 1 = the old model. Overrides the warm-start CSV.",
    )
    ap.add_argument(
        "--niche",
        action="store_true",
        help="Fit alpha_n: niche-filling maturation c_diff(1+alpha_n)/(1+alpha_n N/n_target), N = total neuron count (ablation sets N=0). With --sim2d the feedback is local: N/n_target -> rho_N(x)/rho_target, neurons within 200 um of the progenitor; neurons start as the animal's observed first frame (frozen during the burn), then measured movement and loss m_N(r/R) (agent2d_fast).",
    )
    ap.add_argument(
        "--alpha-start",
        type=float,
        default=None,
        help="With --niche: starting alpha_n. Given explicitly, it overrides the warm-start CSV's alpha_n; "
             "otherwise the CSV's value is used, or 1 when it has none.",
    )
    ap.add_argument(
        "--gap-weight",
        type=float,
        default=0.0,
        help="Weight on the Poisson half-deviance of the count matured in the post-ablation gap (first regen frame). Default 0 = off.",
    )
    ap.add_argument(
        "--homeo-pool",
        nargs="+",
        default=["homeostasis1", "homeostasis2"],
        help="Homeostasis animals pooled with --pool (homeostasis3/4 added 2026-12-06).",
    )
    ap.add_argument(
        "--neuron-params-dir",
        default="outputs/birth_fan_adr/neuron_params",
        help="neuron_params.py output used by the 2D neuron feedback (v_N, D_N, m_N(r/R)); "
             "outputs/birth_fan_adr/neuron_params_h1234 pools homeostasis1-4.",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=1,
        help="With --sim2d: run the replicates of each evaluation in this many processes (results unchanged).",
    )
    ap.add_argument(
        "--sim2d",
        action="store_true",
        help="Simulate with the 2D agent twin (agent2d_fast; 12 rim bulbs, x-y motion). Neurons maturing in the post-ablation gap are wiped (fixed rule). Immediate/delayed, --split-k, --tie-s1, --tie-c1, --split-a0, --niche (local neuron density) only.",
    )
    args = ap.parse_args()
    global NLL_MODE, FRONT_WEIGHT, NEURON_SPEC, SIGMA_FIXED, N_STAGES, NICHE, ALPHA_START, GAP_WEIGHT, SIM2D, N_WORKERS, N_TARGET
    NLL_MODE = str(args.nll)
    FRONT_WEIGHT = float(args.front_weight)
    if (args.sigma > 0.0 or args.fit_sigma) and not args.neurons:
        ap.error("--sigma and --fit-sigma need --neurons")
    if args.neurons:
        NEURON_SPEC = load_neuron_spec()
        SIGMA_FIXED = float(args.sigma)
    fit_sigma = bool(args.fit_sigma)
    if args.split_a0 and not args.delay_k:
        ap.error("--split-a0 needs --delay-k")
    if args.stages < 1:
        ap.error("--stages must be >= 1")
    if args.stages > 1 and args.neurons:
        ap.error("--stages > 1 is not implemented for --neurons")
    N_STAGES = int(args.stages)
    NICHE = bool(args.niche)
    ALPHA_START = float(args.alpha_start) if args.alpha_start is not None else 1.0
    GAP_WEIGHT = float(args.gap_weight)
    if NICHE and args.neurons:
        ap.error("--niche is not implemented for --neurons")
    SIM2D = bool(args.sim2d)
    N_WORKERS = max(1, int(args.workers))
    if SIM2D:
        bad = [n for n, on in (("--flat", args.flat), ("--neurons", args.neurons),
                               ("--gap-weight", GAP_WEIGHT > 0.0), ("--fsurv", args.fsurv), ("--stages>1", N_STAGES > 1),
                               ("--density-speed", args.density_speed), ("--source-count", args.source_count)) if on]
        if bad:
            ap.error(f"--sim2d does not support {', '.join(bad)}")
    if args.replot:
        only = Path(args.out_dir) if args.out_dir else None
        replot_saved_fits(only=only, seed=args.seed, dt=args.dt)
        return
    curvature = not bool(args.flat)
    delay_k = bool(args.delay_k)
    split_k = bool(args.split_k)
    tie_c1 = bool(args.tie_c1)
    tie_s1 = bool(args.tie_s1)
    density_speed = bool(args.density_speed)
    source_count = bool(args.source_count)
    fsurv = bool(args.fsurv)
    split_a0 = bool(args.split_a0)
    pre_image_h = float(args.pre_image)

    agent2d_fast.NEURON_DIR = Path(args.neuron_params_dir)
    if args.pool:
        tgt = load_targets(tuple(args.homeo_pool), ("regen1", "regen2"))
    else:
        tgt = load_targets(args.homeo, args.regen)
    if SIM2D and NICHE:
        N_TARGET = mean_neuron_count(tgt.homeo_ids)
        print(f"N_target (mean neurons per frame, {tgt.homeo_key}) = {N_TARGET:.1f}")

    run_dir = Path(args.out_dir) if args.out_dir else fit_run_dir(
        pool=bool(args.pool),
        curvature=curvature,
        delay_k=delay_k,
        split_k=split_k,
        tie_c1=tie_c1,
        tie_s1=tie_s1,
        density_speed=density_speed,
        source_count=source_count, fsurv=fsurv, split_a0=split_a0,
        neurons=bool(args.neurons), fit_sigma=fit_sigma, n_stages=N_STAGES,
        niche=NICHE, gap=GAP_WEIGHT > 0.0, sim2d=SIM2D,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = run_dir / "fit_data_vs_sim.pdf"
    out_params = run_dir / "fit_best_params.csv"
    out_hist = run_dir / "fit_history.csv"
    out_meta = run_dir / "fit_meta.json"

    nrn_txt = f"  [neurons, sigma={args.sigma:g}{' (fit)' if fit_sigma else ''}]" if args.neurons else ""
    print(
        f"Data {tgt.homeo_key} vs {tgt.regen_key}"
        f"{'  [curvature]' if curvature else '  [flat]'}"
        f"{'  [delay-k]' if delay_k else ''}"
        f"{'  [k1>=k]' if split_k else ''}"
        f"{'  [v_P,1=v_P]' if tie_c1 else ''}"
        f"{'  [S1=S0]' if tie_s1 else ''}"
        f"{'  [rho]' if density_speed else ''}"
        f"{'  [S(rho)]' if source_count else ''}"
        f"{'  [f_surv]' if fsurv else ''}"
        f"{'  [a0_1]' if split_a0 else ''}"
        f"{nrn_txt}"
        f"{f'  [n_stages={N_STAGES}]' if N_STAGES > 1 else ''}"
        f"{'  [niche]' if NICHE else ''}"
        f"{'  [2D agents, gap wipe]' if SIM2D else ''}"
        f"{f'  [gap w={GAP_WEIGHT:g}, data {tgt.n_gap_r:g}]' if GAP_WEIGHT > 0.0 else ''}"
        f"  [mouth]: "
        f"n̄=({tgt.n_h:.1f},{tgt.n_r:.1f}) pooled=({tgt.t_h.size},{tgt.t_r.size}) "
        f"span=({tgt.span_h:.1f},{tgt.span_r:.1f}) h  "
        f"v_birth=({tgt.v_h:.4g},{tgt.v_r:.4g})  "
        f"intercept=({tgt.b_h:.3f},{tgt.b_r:.3f})  mean r/R=({tgt.mu_h:.3f},{tgt.mu_r:.3f})  "
        f"dvar=({tgt.dvar_h:.4g},{tgt.dvar_r:.4g})  R={tgt.R_um:.0f} µm  r_mouth={tgt.r_mouth_um:.0f} µm  "
        f"pre_image={pre_image_h:.3g} h  n_rep={tgt.n_rep}"
    )
    print(f"Writing to {run_dir}")

    p0: Optional[Params] = None
    init_path = Path(args.init_from) if args.init_from else None
    if init_path is not None:
        p0 = params_from_csv(init_path, tgt.R_um, tgt.r_mouth_um)
        p0.r_mouth = tgt.r_mouth_um
        p0.R_disk = tgt.R_um
        print(f"Warm-start from {init_path}")
    if p0 is not None:
        p0.sigma = SIGMA_FIXED
        p0.n_stages = N_STAGES
    else:
        print("Fit starts from moment_init.")
    if delay_k and float(args.a0_init) > 0.0:
        if p0 is None:
            p0 = moment_init(tgt)
        p0.a0 = float(args.a0_init)

    n_rep_fit = max(int(args.n_rep_fit), 1)
    n_rep_plot = max(int(tgt.n_rep), 1)
    param_keys = ("c", "c1", "k", "k1", "a0", "a0_1", "beta", "gamma", "D", "S0", "S1", "f_surv", "sigma", "n_stages", "alpha_n", "R_disk", "r_mouth")
    if p0 is not None and NICHE and args.alpha_start is not None:
        p0.alpha_n = float(args.alpha_start)  # explicit start overrides the warm-start CSV
    if p0 is not None and N_TARGET is not None:
        p0.n_target = float(N_TARGET)  # warm-start CSVs may lack it or carry another animal set's
    if args.eval_only:
        p = p0 if p0 is not None else moment_init(tgt)
        p.sigma = SIGMA_FIXED
        p.n_stages = N_STAGES
        if N_TARGET is not None:
            p.n_target = float(N_TARGET)
        if delay_k and float(getattr(p, "a0", 0.0) or 0.0) < 1.0:
            p = seed_a0(p)
        if tie_c1:
            p.c1 = float(p.c)
        if tie_s1:
            p.S1 = float(p.S0)
        if density_speed and float(getattr(p, "beta", 0.0) or 0.0) <= 0.0:
            p.beta = 2.0
        if source_count:
            p.S0 = max(float(p.S0), float(p.S1))
            p.S1 = float(p.S0)
            area = float(np.pi * max(p.R_disk ** 2 - p.r_mouth ** 2, 1.0))
            if float(getattr(p, "gamma", 0.0) or 0.0) < 1.0:
                p.gamma = area / 100.0
        sim = summarize_sim(
            p, tgt, seed=args.seed, dt=args.dt, curvature=curvature, n_rep=n_rep_plot,
            pre_image_h=pre_image_h,
        )
        parts = loss_from_summary(sim, tgt)
        meta = {
            "best": {k: float(getattr(p, k)) for k in param_keys},
            "parts": parts,
            "curvature": bool(curvature),
            "ito_drift": "c-D/r" if curvature else "flat",
            "delay_k": bool(delay_k),
            "split_k": bool(split_k),
            "tie_c1": bool(tie_c1),
            "tie_s1": bool(tie_s1),
            "density_speed": bool(density_speed),
            "source_count": bool(source_count),
            "fsurv": bool(fsurv),
            "split_a0": bool(split_a0),
            "pre_image_h": pre_image_h,
            "loss": float(parts["loss"]),
        }
        bundle = {"meta": meta, "history": [], "sim": sim}
    else:
        p, bundle = fit(
            tgt,
            seed=args.seed,
            dt=args.dt,
            maxiter=args.maxiter,
            curvature=curvature,
            n_rep=n_rep_fit,
            p0=p0,
            delay_k=delay_k,
            pre_image_h=pre_image_h,
            split_k=split_k,
            tie_c1=tie_c1,
            tie_s1=tie_s1,
            density_speed=density_speed,
            source_count=source_count, fsurv=fsurv, split_a0=split_a0, fit_sigma=fit_sigma,
        )
        sim = summarize_sim(
            p, tgt, seed=args.seed, dt=args.dt, curvature=curvature, n_rep=n_rep_plot,
            pre_image_h=pre_image_h,
        )
        bundle["meta"]["sim_plot"] = {
            "n_h": sim.n_h,
            "n_r": sim.n_r,
            "v_h": sim.v_h,
            "v_r": sim.v_r,
            "dvar_h": sim.dvar_h,
            "dvar_r": sim.dvar_r,
            "b_h": sim.b_h,
            "b_r": sim.b_r,
            "mu_h": sim.mu_h,
            "mu_r": sim.mu_r,
            "n_rep": sim.n_rep,
        }

    plot_fit_comparison(tgt, sim, p, out_pdf, curvature=curvature)
    disk_pdf = plot_birth_disk(tgt, sim, run_dir, curvature=curvature, seed=args.seed)
    hist_df =pd.DataFrame(bundle.get("history", []))
    if not hist_df.empty:
        hist_df.to_csv(out_hist, index=False)
    params_row = {
        "homeo": tgt.homeo_key,
        "neuron_params_dir": str(agent2d_fast.NEURON_DIR),
        "regen": tgt.regen_key,
        "curvature": bool(curvature),
        "ito_drift": "c-D/r" if curvature else "flat",
        "delay_k": bool(delay_k),
        "split_k": bool(split_k),
        "tie_c1": bool(tie_c1),
        "tie_s1": bool(tie_s1),
        "density_speed": bool(density_speed),
        "source_count": bool(source_count),
        "fsurv": bool(fsurv),
        "split_a0": bool(split_a0),
        "neurons": bool(args.neurons),
        "fit_sigma": fit_sigma,
        "n_stages": N_STAGES,
        "niche": NICHE,
        "gap_weight": GAP_WEIGHT,
        "sim2d": SIM2D,
        "n_target": float(N_TARGET) if N_TARGET is not None else Params().n_target,
        "n_gap_r_data": tgt.n_gap_r,
        "n_gap_r_sim": sim.n_gap_r / max(float(sim.n_rep), 1.0) * len(tgt.frames_r),
        **{f"{k}_sim": v for k, v in sim.neurons.items()},
        "loss_heldout_mean": bundle["meta"].get("loss_heldout_mean", float("nan")),
        "pre_image_h": pre_image_h,
        "nll_mode": NLL_MODE,
        "front_weight": FRONT_WEIGHT,
        "n_rep_data": tgt.n_rep,
        "n_rep_fit": n_rep_fit,
        "n_rep_plot": sim.n_rep,
        **bundle["meta"].get("best", {}),
        "loss": bundle["meta"].get("loss", float("nan")),
        "n_h_data": tgt.n_h,
        "n_r_data": tgt.n_r,
        "n_h_data_pooled": int(tgt.t_h.size),
        "n_r_data_pooled": int(tgt.t_r.size),
        "n_h_sim": sim.n_h / max(float(sim.n_rep), 1.0),
        "n_r_sim": sim.n_r / max(float(sim.n_rep), 1.0),
        "v_h_data": tgt.v_h,
        "v_r_data": tgt.v_r,
        "v_h_sim": sim.v_h,
        "v_r_sim": sim.v_r,
        "dvar_h_data": tgt.dvar_h,
        "dvar_r_data": tgt.dvar_r,
        "dvar_h_sim": sim.dvar_h,
        "dvar_r_sim": sim.dvar_r,
        "b_h_data": tgt.b_h,
        "b_r_data": tgt.b_r,
        "b_h_sim": sim.b_h,
        "b_r_sim": sim.b_r,
        "mu_h_data": tgt.mu_h,
        "mu_r_data": tgt.mu_r,
        "mu_h_sim": sim.mu_h,
        "mu_r_sim": sim.mu_r,
        "span_h": tgt.span_h,
        "span_r": tgt.span_r,
    }
    pd.DataFrame([params_row]).to_csv(out_params, index=False)
    with open(out_meta, "w") as f:
        json.dump({k: v for k, v in bundle["meta"].items() if k != "history"}, f, indent=2, default=float)
    print("Best params:", params_row)
    print("Wrote:", out_pdf, disk_pdf, out_params)


if __name__ == "__main__":
    main()
