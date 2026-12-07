"""Numba twin of the 2D agent simulation for fitting; births are logged.

Same model and step order as agent2d_helpers.simulate driven by agent2d_sim.run:
  [ablation at T1: remove all neurons] -> move/reflect progenitors and neurons (x, y; specular at
  rim and mouth edge) -> mature (hazard once age >= a0; new neurons placed at the progenitor) ->
  neuron loss -> inject Poisson(S dt) at n_bulbs rim points.
Progenitors do not die and all survive ablation (f_surv = 1). Fixed post-ablation gap rule
(2026-12-04): cells that mature within ``pre_image_h`` after ablation are wiped (not logged, not
made neurons; counted in ``info``).

Neuron feedback (local niche filling, 2026-12-06), on when ``p.alpha_n > 0``: the maturation hazard
of a progenitor at x is

    c_diff (1 + alpha_N) / (1 + alpha_N rho_N(x) / rho_target),

rho_N(x) = neurons within ``niche_radius`` of x divided by the area of that disk inside the annulus,
rho_target = n_target / annulus area (a fixed density scale). No steady state is imposed on the
neurons (revised 2026-12-06): during the progenitor burn (t <= T_burn) the neurons are an animal's
observed first frame, frozen (no movement, no loss, maturations do not add neurons). From imaging
start (T_burn) they move with the measured v_N, D_N, are lost at the measured m_N(r/R)
(neuron_loss_profile.csv, pooled per condition), and every maturation adds a neuron. After
ablation: regen v_N, D_N, m_N(r/R). With alpha_N = 0 neurons are not simulated (births do not depend
on them).

``simulate_births_2d_fast`` has the call signature and return value of
birth_fan_adr_particle_sim.simulate_births_fast, so fit_birth_fan_adr.py can use either
(``--sim2d``): ``((t, r, birth) homeostasis, (t, r, birth) regeneration)``, regeneration times
measured from ablation and carried-over birth times shifted by -T1.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from numba import njit

from birth_fan_adr_particle_sim import Params, params_r_mouth, regen_maturation_delay, regen_maturation_hazard

N_BULBS = 12
NICHE_RADIUS_UM = 200.0  # kernel radius for the local neuron density (about 6 neurons at the target density)
# Neuron movement/loss measurements (neuron_params.py output). The fitter sets this with
# --neuron-params-dir (neuron_params_h1234 = homeostasis1-4 pooled, 2026-12-06).
NEURON_DIR = Path(__file__).resolve().parent / "outputs/birth_fan_adr/neuron_params"


def neuron_motion() -> Tuple[float, float, float, float]:
    """(v_N, D_N) for homeostasis and regeneration, measured from the tracks (µm/h, µm²/h), from NEURON_DIR."""
    return _neuron_motion(str(NEURON_DIR))


@lru_cache(maxsize=None)
def _neuron_motion(d: str) -> Tuple[float, float, float, float]:
    n = pd.read_csv(Path(d) / "neuron_params.csv").set_index("condition")
    return (float(n.loc["homeostasis", "v_N"]), float(n.loc["homeostasis", "D_N"]),
            float(n.loc["regen", "v_N"]), float(n.loc["regen", "D_N"]))


def neuron_loss_profiles() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(r/R edges, homeostasis m_N, regen m_N), 1/h: losses / exposure pooled over each condition's animals in NEURON_DIR."""
    return _neuron_loss_profiles(str(NEURON_DIR))


@lru_cache(maxsize=None)
def _neuron_loss_profiles(d: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    prof = pd.read_csv(Path(d) / "neuron_loss_profile.csv")
    out = []
    for cond in ("homeostasis", "regen"):
        q = prof[prof.animal.str.startswith(cond)].groupby(["rR_lo", "rR_hi"], as_index=False)[["losses", "exposure_h"]].sum()
        edges = np.r_[q.rR_lo.to_numpy(float), q.rR_hi.to_numpy(float)[-1]]
        out.append((q.losses / q.exposure_h.clip(lower=1.0)).to_numpy(float))
    return edges, out[0], out[1]


def first_frame_neurons(animal: str) -> np.ndarray:
    """Observed first-frame neuron positions of ``animal``, mouth-centred, in units of its disk radius R."""
    from real_data_birth_front_plots import infer_disk_radius_px_from_bulbs, load_processed_tracks

    df = load_processed_tracks(animal)
    f0 = df[df.real_time == df.real_time.min()]
    return np.column_stack((f0.x_norm.to_numpy(float), f0.y_norm.to_numpy(float))) / infer_disk_radius_px_from_bulbs(animal)


def disk_annulus_overlap(r, ell: float, R: float, rm: float, n_quad: int = 400) -> np.ndarray:
    """Area of the disk of radius ``ell`` centred at distance ``r`` from the origin, inside rm <= |x| <= R."""
    r = np.atleast_1d(np.asarray(r, dtype=float))
    out = np.zeros(r.size)
    for i, ri in enumerate(r):
        lo, hi = max(rm, ri - ell), min(R, ri + ell)
        if hi <= lo:
            continue
        rho = np.linspace(lo, hi, n_quad)
        with np.errstate(invalid="ignore", divide="ignore"):
            cosphi = (rho**2 + ri**2 - ell**2) / (2.0 * rho * ri)
        phi = np.arccos(np.clip(np.nan_to_num(cosphi, nan=-1.0), -1.0, 1.0))
        out[i] = np.trapz(2.0 * rho * phi, rho)
    return out


@lru_cache(maxsize=16)
def _overlap_table(ell: float, R: float, rm: float) -> Tuple[np.ndarray, np.ndarray]:
    """(r grid, A_ell(r)) on 513 points from rm to R, cached: it is the same for every replicate."""
    A_r = np.linspace(rm, R, 513)
    return A_r, disk_annulus_overlap(A_r, ell, R, rm)


@njit(cache=True)
def _seed(seed):
    np.random.seed(seed)


@njit(cache=True)
def _reflect(sx, sy, dx, dy, R, rm):
    """Endpoint of the step (dx, dy) from (sx, sy) with specular reflection in rm <= r <= R."""
    ex = sx + dx
    ey = sy + dy
    for _ in range(50):
        d2 = ex * ex + ey * ey
        if d2 <= R * R and d2 >= rm * rm:
            return ex, ey
        inner = d2 < rm * rm
        rb = rm if inner else R
        rx = ex - sx
        ry = ey - sy
        a = rx * rx + ry * ry
        b = 2.0 * (sx * rx + sy * ry)
        c = sx * sx + sy * sy - rb * rb
        disc = max(b * b - 4.0 * a * c, 0.0)
        sq = np.sqrt(disc)
        s = (-b - sq) / (2.0 * a) if inner else (-b + sq) / (2.0 * a)
        s = min(max(s, 0.0), 1.0)
        hx = sx + s * rx
        hy = sy + s * ry
        nx = hx / rb
        ny = hy / rb
        resx = (1.0 - s) * rx
        resy = (1.0 - s) * ry
        nm = resx * nx + resy * ny
        sx = hx
        sy = hy
        ex = hx + resx - 2.0 * nm * nx
        ey = hy + resy - 2.0 * nm * ny
    # Fallback (grazing hits, round-off): put the point back inside radially.
    d = np.sqrt(ex * ex + ey * ey)
    tgt = min(max(d, rm * (1.0 + 1e-12)), R * (1.0 - 1e-12))
    return ex * tgt / d, ey * tgt / d


@njit(cache=True)
def _move(x, y, n, v, sd, dt, R, rm):
    for i in range(n):
        r = np.sqrt(x[i] * x[i] + y[i] * y[i])
        dx = -v * x[i] / r * dt + sd * np.random.standard_normal()
        dy = -v * y[i] / r * dt + sd * np.random.standard_normal()
        x[i], y[i] = _reflect(x[i], y[i], dx, dy, R, rm)


@njit(cache=True)
def _build_cells(nx, ny, nn, R, h, G, head, nxt):
    """Linked-list cell index of the neurons on a G x G grid of side h covering [-R, R]^2."""
    head[:] = -1
    for i in range(nn):
        cx = min(max(int((nx[i] + R) / h), 0), G - 1)
        cy = min(max(int((ny[i] + R) / h), 0), G - 1)
        c = cx * G + cy
        nxt[i] = head[c]
        head[c] = i


@njit(cache=True)
def _count_near(px, py, nx, ny, R, h, G, head, nxt, ell2):
    cx = min(max(int((px + R) / h), 0), G - 1)
    cy = min(max(int((py + R) / h), 0), G - 1)
    cnt = 0
    for gx in range(max(cx - 1, 0), min(cx + 2, G)):
        for gy in range(max(cy - 1, 0), min(cy + 2, G)):
            j = head[gx * G + gy]
            while j >= 0:
                ddx = nx[j] - px
                ddy = ny[j] - py
                if ddx * ddx + ddy * ddy < ell2:
                    cnt += 1
                j = nxt[j]
    return cnt


@njit(cache=True)
def _run(x, y, birth, n, nx, ny, nn, T1, n1, n2, dt, S0, S1, v0, v1, D, k0, k1, a00, a01, R, rm, n_bulbs, pre,
         alpha, ell, rho_tgt, A_r, A_tab, vN0, DN0, vN1, DN1, m_edges, m_h, m_r, nb,
         log_t, log_r, log_b, log_seg, nn_out):
    """Steps 1..n1+n2; ablation after step n1; neurons frozen for steps <= nb. Returns (n_alive, n_logged, n_wiped, overflow)."""
    nlog = 0
    n_wiped = 0
    sd = np.sqrt(2.0 * D * dt)
    cap = x.size
    ncap = nx.size
    feedback = alpha > 0.0
    G = int(np.ceil(2.0 * R / ell)) if feedback else 1
    head = np.empty(G * G, dtype=np.int64)
    nxt = np.empty(ncap, dtype=np.int64)
    ell2 = ell * ell
    dA = (A_r[-1] - A_r[0]) / (A_r.size - 1)
    for step in range(1, n1 + n2 + 1):
        t = step * dt
        regen = step > n1
        v = v1 if regen else v0
        k = k1 if regen else k0
        a0 = a01 if regen else a00
        S = S1 if regen else S0
        p_mat = 1.0 - np.exp(-k * dt)
        wipe = regen and (t - T1) <= pre + 1e-9
        if step == n1 + 1:
            nn_out[0] = nn  # neurons just before ablation
            nn = 0  # ablation removes every neuron
        # move / reflect
        _move(x, y, n, v, sd, dt, R, rm)
        frozen = step <= nb
        if feedback:
            if not frozen:
                _move(nx, ny, nn, vN1 if regen else vN0, np.sqrt(2.0 * (DN1 if regen else DN0) * dt), dt, R, rm)
            _build_cells(nx, ny, nn, R, ell, G, head, nxt)
        nn_old = nn
        # mature (swap-remove); the density uses neurons present before this step's maturations
        i = 0
        while i < n:
            if t - birth[i] >= a0:
                if feedback:
                    rr = np.sqrt(x[i] * x[i] + y[i] * y[i])
                    u = (rr - A_r[0]) / dA
                    j0 = min(max(int(u), 0), A_r.size - 2)
                    w = min(max(u - j0, 0.0), 1.0)
                    area = A_tab[j0] * (1.0 - w) + A_tab[j0 + 1] * w
                    cnt = _count_near(x[i], y[i], nx, ny, R, ell, G, head, nxt, ell2) if nn_old > 0 else 0
                    fac = (1.0 + alpha) / (1.0 + alpha * (cnt / area) / rho_tgt)
                    pm = 1.0 - np.exp(-k * fac * dt)
                else:
                    pm = p_mat
                if np.random.random() < pm:
                    if wipe:
                        n_wiped += 1
                    else:
                        log_t[nlog] = t
                        log_r[nlog] = np.sqrt(x[i] * x[i] + y[i] * y[i])
                        log_b[nlog] = birth[i]
                        log_seg[nlog] = 1 if regen else 0
                        nlog += 1
                        if feedback and not frozen:
                            if nn >= ncap:
                                return n, nlog, n_wiped, True
                            nx[nn] = x[i]
                            ny[nn] = y[i]
                            nn += 1
                    n -= 1
                    x[i] = x[n]
                    y[i] = y[n]
                    birth[i] = birth[n]
                    continue
            i += 1
        # neuron loss
        if feedback and not frozen:
            mprof = m_r if regen else m_h
            j = 0
            for i in range(nn):
                rr = np.sqrt(nx[i] * nx[i] + ny[i] * ny[i]) / R
                b = np.searchsorted(m_edges, rr, side="right") - 1
                b = min(max(b, 0), mprof.size - 1)
                if np.random.random() >= 1.0 - np.exp(-mprof[b] * dt):
                    nx[j] = nx[i]
                    ny[j] = ny[i]
                    j += 1
            nn = j
        # inject at bulbs
        m = np.random.poisson(S * dt)
        for _ in range(m):
            if n >= cap:
                return n, nlog, n_wiped, True
            jb = np.random.randint(0, n_bulbs)
            ang = 2.0 * np.pi * jb / n_bulbs
            x[n] = R * np.cos(ang)
            y[n] = R * np.sin(ang)
            birth[n] = t
            n += 1
    nn_out[1] = nn
    return n, nlog, n_wiped, False


def simulate_births_2d_fast(
    p: Params,
    seed: int,
    *,
    T1: float,
    T_regen: float,
    dt: float,
    curvature: bool = True,
    info: Optional[dict] = None,
    pre_image_h: float = 8.0,
    n_bulbs: int = N_BULBS,
    niche_radius: float = NICHE_RADIUS_UM,
    neurons0: Optional[np.ndarray] = None,
    T_burn: float = 0.0,
) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    if not curvature:
        raise ValueError("the 2D model has no flat variant")
    for name, plain in (("f_surv", 1.0), ("n_stages", 1), ("beta", 0.0), ("gamma", 0.0), ("sigma", 0.0)):
        if float(getattr(p, name, plain)) != float(plain):
            raise ValueError(f"2D fast sim does not support {name}={getattr(p, name)}")
    alpha = float(getattr(p, "alpha_n", 0.0) or 0.0)
    R, rm = float(p.R_disk), float(params_r_mouth(p))
    n1 = int(round(float(T1) / dt))
    n2 = int(round(float(T_regen) / dt))
    T1_grid = n1 * dt
    Smax = max(p.S0, p.S1)
    total = Smax * (n1 + n2) * dt
    cap = int(total * 1.5 + 50.0 * np.sqrt(total) + 500)
    x = np.zeros(cap)
    y = np.zeros(cap)
    birth = np.zeros(cap)
    log_t = np.zeros(cap)
    log_r = np.zeros(cap)
    log_b = np.zeros(cap)
    log_seg = np.zeros(cap, dtype=np.int64)
    n_target = float(p.n_target)
    _seed(int(seed) % (2**32))
    if alpha > 0.0:
        if neurons0 is None:
            raise ValueError("neuron feedback needs neurons0 (first-frame positions in units of R)")
        vN0, DN0, vN1, DN1 = neuron_motion()
        m_edges, m_h, m_r = neuron_loss_profiles()
        A_r, A_tab = _overlap_table(float(niche_radius), R, rm)
        rho_tgt = n_target / (np.pi * (R * R - rm * rm))
        q = np.asarray(neurons0, float) * R
        d = np.hypot(q[:, 0], q[:, 1])
        q *= (np.clip(d, rm * (1.0 + 1e-9), R * (1.0 - 1e-9)) / np.maximum(d, 1e-12))[:, None]  # into the annulus
        n0 = q.shape[0]
        ncap = cap + n0 + 10
        nx = np.zeros(ncap)
        ny = np.zeros(ncap)
        nx[:n0] = q[:, 0]
        ny[:n0] = q[:, 1]
    else:
        vN0 = DN0 = vN1 = DN1 = rho_tgt = 0.0
        m_edges, m_h, m_r = np.array([0.0, 2.0]), np.zeros(1), np.zeros(1)
        A_r = np.linspace(0.0, 1.0, 3)
        A_tab = np.ones(3)
        n0 = 0
        nx = np.zeros(1)
        ny = np.zeros(1)
    nb = int(round(float(T_burn) / dt))
    nn_out = np.zeros(2, dtype=np.int64)
    n, nlog, n_wiped, overflow = _run(
        x, y, birth, 0, nx, ny, n0, T1_grid, n1, n2, float(dt), float(p.S0), float(p.S1), float(p.c), float(p.c1),
        float(p.D), float(p.k), float(regen_maturation_hazard(p)), float(getattr(p, "a0", 0.0) or 0.0),
        float(regen_maturation_delay(p)), R, rm, int(n_bulbs), float(pre_image_h),
        alpha, float(niche_radius), float(rho_tgt), A_r, A_tab, vN0, DN0, vN1, DN1, m_edges, m_h, m_r, nb,
        log_t, log_r, log_b, log_seg, nn_out,
    )
    if overflow:
        raise RuntimeError("simulate_births_2d_fast: preallocated capacity exceeded")
    if info is not None:
        info["n_wiped_gap"] = int(n_wiped)
        if alpha > 0.0:
            info["n_neurons_T1"] = int(nn_out[0])
            info["n_neurons_start"] = int(n0)
            info["n_neurons_end"] = int(nn_out[1])
    t, r, b, seg = log_t[:nlog], log_r[:nlog], log_b[:nlog], log_seg[:nlog]
    h = seg == 0
    g = ~h
    return (t[h].copy(), r[h].copy(), b[h].copy()), (t[g] - T1_grid, r[g].copy(), b[g] - T1_grid)


def sim2d_rep(kw: dict):
    """One replicate for a process pool: ``simulate_births_2d_fast(**kw)`` plus its ``info`` dict."""
    info: dict = {}
    ss, reg = simulate_births_2d_fast(info=info, **kw)
    return ss, reg, info
