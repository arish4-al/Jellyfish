"""2D agent-based simulation of progenitors and neurons, in µm and hours.

Driver for agent2d_helpers.simulate (copied from lienkaemper/JellySims, see that file).
Parameters come from a 1D birth-fan fit (fit_best_params.csv: c -> v_P, k -> c_diff,
D -> D_P, S0, R_disk, r_mouth), so the 2D and 1D models use the same units. Neuron
movement and loss default to the pooled homeostasis measurements in
outputs/birth_fan_adr/neuron_params/neuron_params.csv (v_N, D_N, m_N).

Regeneration (run(..., T1=...)): at T1 all neurons are removed, and S0, v_P, c_diff, a0 switch to
S1, v_P1, c_diff1, a0_1. Neurons that mature in the 8 h post-ablation gap are wiped (fixed rule).
Rate laws depend on cell type (journals/2026-12-04_agent2d.md):
- death: progenitors at c_death_P (default 0, as in the 1D model), neurons at m_N;
- drift: inward at v_P (progenitors) or v_N (neurons);
- diffusion: D_P (progenitors) or D_N (neurons).
Progenitors are injected at n_bulbs points on the rim, total rate S0.
Neuron movement switches to the regen measurements (v_N1, D_N1) after ablation.

Neuron feedback (local niche filling, 2026-12-06; on when alpha_N > 0, same model as
agent2d_fast): maturation hazard c_diff (1 + alpha_N) / (1 + alpha_N rho_N(x) / rho_target), with
rho_N(x) = neurons within niche_radius of x over that disk's area inside the annulus and
rho_target = n_target / annulus area. During the burn (t <= T_burn) the neurons are an observed
first frame, frozen; from T_burn they move with measured v_N, D_N and are lost at the measured
m_N(r/R), and maturations add neurons. After ablation: regen v_N, D_N, m_N(r/R).

Example:
  python3 agent2d_sim.py --T 2000 --out-dir outputs/agent2d/homeostasis_tiec
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", ".mplconfig")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from agent2d_fast import NICHE_RADIUS_UM, disk_annulus_overlap, neuron_loss_profiles
from agent2d_helpers import simulate

PROGENITOR = 0
NEURON = 1
DEFAULT_FIT = "outputs/birth_fan_adr/fit_v2_full/pooled_curv_immediate_tiec/fit_best_params.csv"
NEURON_PARAMS = "outputs/birth_fan_adr/neuron_params/neuron_params.csv"


# --- rate laws (same call signatures as JellySims) ------------------------------------------

# Regeneration: every rate law switches at ablation (time > T1) to its post-ablation value
# (S0 -> S1, v_P -> v_P1, c_diff -> c_diff1, a0 -> a0_1), as in the 1D model. T1 = inf: homeostasis only.

def source_rate(bulb_positions, positions, cell_types, time, *, progenitor_type, neuron_type, S0, S1, T1):
    """One injection hazard per bulb; total S0 (S1 after ablation) per hour."""
    S = S1 if time > T1 else S0
    return np.full(len(bulb_positions), S / len(bulb_positions))


def delayed_differentiation_rate(progenitor_positions, progenitor_ages, neuron_positions, time, *,
                                 progenitor_type, neuron_type, c_diff, c_diff1, a0, a0_1, T1):
    """Hazard c_diff once a progenitor is at least a0 h old, 0 before (a0 = 0: immediate)."""
    k, a = (c_diff1, a0_1) if time > T1 else (c_diff, a0)
    return np.where(progenitor_ages >= a, k, 0.0)


def niche_differentiation_rate(progenitor_positions, progenitor_ages, neuron_positions, time, *,
                               progenitor_type, neuron_type, c_diff, c_diff1, a0, a0_1, T1,
                               alpha_N, niche_radius, rho_target, A_r, A_tab):
    """Delayed hazard times (1 + alpha_N) / (1 + alpha_N rho_N(x) / rho_target), rho_N local (see module doc)."""
    base = delayed_differentiation_rate(progenitor_positions, progenitor_ages, neuron_positions, time,
                                        progenitor_type=progenitor_type, neuron_type=neuron_type,
                                        c_diff=c_diff, c_diff1=c_diff1, a0=a0, a0_1=a0_1, T1=T1)
    if alpha_N <= 0.0 or len(progenitor_positions) == 0:
        return base
    if len(neuron_positions):
        d2 = ((progenitor_positions[:, None, :] - neuron_positions[None, :, :]) ** 2).sum(-1)
        cnt = (d2 < niche_radius**2).sum(1)
    else:
        cnt = np.zeros(len(progenitor_positions))
    area = np.interp(np.linalg.norm(progenitor_positions, axis=1), A_r, A_tab)
    return base * (1.0 + alpha_N) / (1.0 + alpha_N * (cnt / area) / rho_target)


def death_rate_by_type(positions, ages, cell_types, time, *, progenitor_type, neuron_type, c_death_P, m_N, m_N1, T1,
                       T_burn=-np.inf, m_edges=None, R=None):
    """Progenitors die at c_death_P (0 = never), neurons at m_N (m_N1 after ablation); 0 while frozen (t <= T_burn).

    With ``m_edges`` the neuron rates are profiles in r/R (bins ``m_edges``), otherwise constants."""
    if time <= T_burn:
        mn = np.zeros(len(positions))
    else:
        m = m_N1 if time > T1 else m_N
        if m_edges is not None:
            b = np.clip(np.searchsorted(m_edges, np.linalg.norm(positions, axis=1) / R, side="right") - 1, 0, len(m) - 1)
            mn = np.asarray(m)[b]
        else:
            mn = np.full(len(positions), m)
    return np.where(cell_types == neuron_type, mn, c_death_P)


def diffusion_by_type(positions, cell_types, time, *, progenitor_type, neuron_type, D_P, D_N, D_N1, T1, T_burn=-np.inf):
    dn = 0.0 if time <= T_burn else (D_N1 if time > T1 else D_N)
    return np.where(cell_types == neuron_type, dn, D_P)


def radial_drift_by_type(positions, cell_types, time, *, progenitor_type, neuron_type, v_P, v_P1, v_N, v_N1, T1,
                         T_burn=-np.inf):
    """Inward drift; r >= r_mouth > 0 after every reflected step, so the division is safe."""
    r = np.linalg.norm(positions, axis=1, keepdims=True)
    vn = 0.0 if time <= T_burn else (v_N1 if time > T1 else v_N)
    v = np.where(cell_types == neuron_type, vn, v_P1 if time > T1 else v_P)[:, None]
    return -v * positions / r


# --- parameters ------------------------------------------------------------------------------

def load_params(fit_csv: str = DEFAULT_FIT, neuron_csv: str | None = None) -> dict:
    """1D fit (homeostasis values) + measured pooled homeostasis neuron parameters, in µm and h."""
    f = pd.read_csv(fit_csv).iloc[0]
    def get(name, default):
        return float(f[name]) if name in f and pd.notna(f[name]) else default
    k = float(f["k"])
    a0 = get("a0", 0.0)
    p = dict(v_P=float(f["c"]), v_P1=get("c1", float(f["c"])), c_diff=k,
             c_diff1=get("k1", 0.0) or k, a0=a0, a0_1=a0 if get("a0_1", -1.0) < 0 else get("a0_1", a0),
             D_P=float(f["D"]), S0=float(f["S0"]), S1=get("S1", float(f["S0"])),
             R=float(f["R_disk"]), r_mouth=float(f["r_mouth"]), c_death_P=0.0,
             alpha_N=get("alpha_n", 0.0), n_target=get("n_target", 241.6), m_n_regen=get("m_n_regen", 3.5e-4))
    unsupported = {"n_stages": 1.0, "beta": 0.0, "gamma": 0.0, "f_surv": 1.0, "sigma": 0.0}
    for name, plain in unsupported.items():
        if name in f and float(f[name]) != plain:
            raise ValueError(f"{fit_csv}: {name}={f[name]} is not in the 2D model (constant hazard only)")
    if neuron_csv is None:  # same folder as the loss profile (agent2d_fast.NEURON_DIR)
        import agent2d_fast

        neuron_csv = str(agent2d_fast.NEURON_DIR / "neuron_params.csv")
    if Path(neuron_csv).exists():
        nt = pd.read_csv(neuron_csv).set_index("condition")
        n, g = nt.loc["homeostasis"], nt.loc["regen"]
        p.update(v_N=float(n["v_N"]), D_N=float(n["D_N"]), m_N=float(n["m_N"]),
                 v_N1=float(g["v_N"]), D_N1=float(g["D_N"]), m_N1=float(g["m_N"]))
    else:
        p.update(v_N=0.0, D_N=0.0, m_N=0.0, v_N1=0.0, D_N1=0.0, m_N1=0.0)
    return p


def run(p: dict, *, T: float, dt: float, seed: int, n_bulbs: int = 12, save_every: int = 200,
        show_progress: bool = False, T1: float = np.inf, pre_image_h: float = 8.0,
        niche_radius: float = NICHE_RADIUS_UM, neurons0=None, T_burn: float = 0.0):
    """Simulate from an empty disk for T hours; ablation at T1 (inf = homeostasis only).

    Neurons that mature in (T1, T1 + pre_image_h] are wiped (fixed post-ablation gap rule).
    With p["alpha_N"] > 0 (neuron feedback) the disk starts with ``neurons0`` (first-frame positions
    in units of R), frozen until T_burn, then measured movement and m_N(r/R) (see module doc).
    Returns (snapshots, differentiation events); events carry a ``wiped`` flag.
    """
    R, rm = p["R"], p["r_mouth"]
    alpha = float(p.get("alpha_N", 0.0) or 0.0)
    m_N, m_N1, init, m_edges, tb = p["m_N"], p.get("m_N1", p["m_N"]), None, None, -np.inf
    A_r = np.linspace(rm, R, 513)
    A_tab = disk_annulus_overlap(A_r, niche_radius, R, rm) if alpha > 0.0 else np.ones_like(A_r)
    if alpha > 0.0:
        if neurons0 is None:
            raise ValueError("neuron feedback needs neurons0 (first-frame positions in units of R)")
        m_edges, m_N, m_N1 = neuron_loss_profiles()
        tb = float(T_burn)
        init = np.asarray(neurons0, float) * R
        d = np.hypot(init[:, 0], init[:, 1])
        init = init * (np.clip(d, rm * (1.0 + 1e-9), R * (1.0 - 1e-9)) / np.maximum(d, 1e-12))[:, None]
    rho_target = p.get("n_target", 241.6) / (np.pi * (R * R - rm * rm))
    return simulate(
        N_initial=0, initial_neurons=init, n_bulbs=n_bulbs, radius=p["R"], r_mouth=p["r_mouth"],
        progenitor_type=PROGENITOR, neuron_type=NEURON, T_max=T, dt=dt,
        diffusion_fn=diffusion_by_type, diffusion_parameters={"D_P": p["D_P"], "D_N": p["D_N"], "D_N1": p.get("D_N1", p["D_N"]), "T1": T1, "T_burn": tb},
        drift_fn=radial_drift_by_type,
        drift_parameters={"v_P": p["v_P"], "v_P1": p["v_P1"], "v_N": p["v_N"], "v_N1": p.get("v_N1", p["v_N"]), "T1": T1, "T_burn": tb},
        birth_rate_fn=source_rate, birth_rate_parameters={"S0": p["S0"], "S1": p["S1"], "T1": T1},
        differentiation_rate_fn=niche_differentiation_rate,
        differentiation_rate_parameters={k: p[k] for k in ("c_diff", "c_diff1", "a0", "a0_1")} | {
            "T1": T1, "alpha_N": alpha, "niche_radius": niche_radius, "rho_target": rho_target,
            "A_r": A_r, "A_tab": A_tab},
        death_rate_fn=death_rate_by_type,
        death_rate_parameters={"c_death_P": p["c_death_P"], "m_N": m_N, "m_N1": m_N1, "T1": T1,
                               "T_burn": tb, "m_edges": m_edges, "R": R},
        save_every=save_every, seed=seed, show_progress=show_progress, return_events=True,
        ablation_time=None if not np.isfinite(T1) else T1, wipe_h=pre_image_h,
        neuron_start=tb if alpha > 0.0 else None,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", default=DEFAULT_FIT, help="1D fit_best_params.csv to take v_P, c_diff, D_P, S0, R, r_mouth from")
    ap.add_argument("--T", type=float, default=2000.0, help="simulated hours (from an empty disk)")
    ap.add_argument("--burn", type=float, default=400.0, help="hours dropped before summarizing")
    ap.add_argument("--dt", type=float, default=0.05, help="time step (h); the 1D fitter uses 0.05")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-bulbs", type=int, default=12)
    ap.add_argument("--c-death-p", type=float, default=0.0, help="progenitor death hazard (1/h); 0 as in the 1D model")
    ap.add_argument("--save-every", type=int, default=200, help="snapshot every this many steps")
    ap.add_argument("--out-dir", default="outputs/agent2d/homeostasis")
    a = ap.parse_args()

    p = load_params(a.fit)
    p["c_death_P"] = a.c_death_p
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    snaps, ev = run(p, T=a.T, dt=a.dt, seed=a.seed, n_bulbs=a.n_bulbs, save_every=a.save_every, show_progress=True)
    ev["r"] = np.hypot(ev.x, ev.y)
    ev.to_csv(out / "neuron_births.csv", index=False)
    pd.Series(p).to_csv(out / "params.csv", header=["value"])

    late = ev[ev.time >= a.burn]
    counts = snaps[snaps.time >= a.burn].groupby(["time", "cell_type"]).size().unstack(fill_value=0)
    print("params (µm, h):", {k: round(v, 5) for k, v in p.items()})
    print(f"births/h {len(late) / (a.T - a.burn):.3f}; mean r/R {np.mean(late.r / p['R']):.3f}, "
          f"var {np.var(late.r / p['R']):.4f}; mean counts P {counts.get(PROGENITOR, pd.Series([0])).mean():.1f}, "
          f"N {counts.get(NEURON, pd.Series([0])).mean():.1f}")

    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    last = snaps[snaps.time == snaps.time.max()]
    for ct, col, lab in ((NEURON, "0.6", "neuron"), (PROGENITOR, "C3", "progenitor")):
        s = last[last.cell_type == ct]
        ax[0].scatter(s.x, s.y, s=4, c=col, label=lab)
    th = np.linspace(0, 2 * np.pi, 200)
    for rr in (p["R"], p["r_mouth"]):
        ax[0].plot(rr * np.cos(th), rr * np.sin(th), "k-", lw=0.6)
    ax[0].set_aspect("equal"); ax[0].legend(fontsize=8); ax[0].set_title(f"cells at t = {snaps.time.max():.0f} h")
    ax[0].set_xlabel("x (µm)"); ax[0].set_ylabel("y (µm)")
    ax[1].hist(late.r / p["R"], bins=30, range=(p["r_mouth"] / p["R"], 1), color="C0")
    ax[1].set_xlabel("r/R at differentiation"); ax[1].set_ylabel("neuron births")
    ax[1].set_title(f"births after {a.burn:.0f} h (n={len(late)})")
    fig.tight_layout()
    fig.savefig(out / "agent2d_summary.png", dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
