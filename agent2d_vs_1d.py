"""Check the 2D agent simulation against the 1D birth-fan model (homeostasis steady state).

Both are run with the same fit parameters (µm, h; constant maturation hazard, curvature on):
- 2D: agent2d_sim.run (Cartesian x, y; injection at 12 rim bulbs; reflecting rim and mouth edge);
- 1D: birth_fan_adr_particle_sim.simulate_births_fast (y = R - r, Itô drift c - D/(R-y), uniform rim injection);
- PDE: steady radial finite-volume solution of the progenitor density with the same walls.
Compared: births per hour, mean progenitor count, and the r/R distribution of births (KS test).

  python3 agent2d_vs_1d.py --out-dir outputs/agent2d/check_vs_1d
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
from scipy.stats import ks_2samp

from agent2d_sim import DEFAULT_FIT, PROGENITOR, load_params, run
from birth_fan_adr_particle_sim import Params, simulate_births_fast


def radial_pde_births(p: dict, edges_rR: np.ndarray, n: int = 3000) -> np.ndarray:
    """Expected births per bin of r/R at steady state: c_diff * progenitor count per bin."""
    R, rm, D, v, S, k = p["R"], p["r_mouth"], p["D_P"], p["v_P"], p["S0"], p["c_diff"] + p["c_death_P"]
    e = np.linspace(rm, R, n + 1)
    dr = e[1] - e[0]
    rc = 0.5 * (e[1:] + e[:-1])
    area = np.pi * (e[1:] ** 2 - e[:-1] ** 2)
    M = np.zeros((n, n))
    for f in range(1, n):  # inward flux across face f: 2πr (v p_outer + D (p_outer - p_inner)/dr)
        co_o = 2 * np.pi * e[f] * (v + D / dr)
        co_i = 2 * np.pi * e[f] * D / dr
        M[f - 1, f] += co_o; M[f - 1, f - 1] -= co_i
        M[f, f] -= co_o; M[f, f - 1] += co_i
    M[np.arange(n), np.arange(n)] -= k * area
    src = np.zeros(n); src[-1] = S  # rim injection
    dens = np.linalg.solve(M, -src)  # progenitors per µm²
    count = dens * area
    idx = np.clip(np.digitize(rc / R, edges_rR) - 1, 0, len(edges_rR) - 2)
    return p["c_diff"] * np.bincount(idx, weights=count, minlength=len(edges_rR) - 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", default=DEFAULT_FIT)
    ap.add_argument("--T", type=float, default=4000.0)
    ap.add_argument("--burn", type=float, default=400.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--out-dir", default="outputs/agent2d/check_vs_1d")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    p = load_params(a.fit)
    f = pd.read_csv(a.fit).iloc[0]
    p1 = Params(D=p["D_P"], c=p["v_P"], c1=float(f["c1"]), k=p["c_diff"], S0=p["S0"], S1=float(f["S1"]),
                R_disk=p["R"], r_mouth=p["r_mouth"])
    T_obs = a.T - a.burn

    r2, r1, nP2 = [], [], []
    for s in a.seeds:
        snaps, ev = run(p, T=a.T, dt=a.dt, seed=s, save_every=200)
        r2.append(np.hypot(ev.x, ev.y)[ev.time >= a.burn].to_numpy() / p["R"])
        late = snaps[(snaps.time >= a.burn) & (snaps.cell_type == PROGENITOR)]
        nP2.append(late.groupby("time").size().reindex(snaps.time[snaps.time >= a.burn].unique(), fill_value=0).mean())
        (t, r, _), _ = simulate_births_fast(p1, s, T1=a.T, T_regen=0.0, dt=a.dt, curvature=True)
        r1.append(r[t >= a.burn] / p["R"])
    r2, r1 = np.concatenate(r2), np.concatenate(r1)
    nrep = len(a.seeds)

    edges = np.linspace(p["r_mouth"] / p["R"], 1.0, 26)
    pde = radial_pde_births(p, edges)
    ks = ks_2samp(r2, r1)
    rows = [
        ("births per h", len(r2) / (nrep * T_obs), len(r1) / (nrep * T_obs), pde.sum()),
        ("mean r/R of births", r2.mean(), r1.mean(), np.sum(pde * 0.5 * (edges[1:] + edges[:-1])) / pde.sum()),
        ("var r/R of births", r2.var(), r1.var(), np.nan),
        ("fraction of births r/R < 0.6", np.mean(r2 < 0.6), np.mean(r1 < 0.6), np.nan),
        ("mean progenitor count", np.mean(nP2), np.nan, p["S0"] / (p["c_diff"] + p["c_death_P"])),
    ]
    tab = pd.DataFrame(rows, columns=["quantity", "2D agents", "1D model", "radial PDE"])
    tab.to_csv(out / "summary.csv", index=False)
    print(pd.Series(p).round(5).to_string())
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"KS 2D vs 1D births: n = {len(r2)} / {len(r1)}, D = {ks.statistic:.4f}, p = {ks.pvalue:.3f}")
    with open(out / "summary.csv", "a") as fh:
        fh.write(f"KS 2D vs 1D,{ks.statistic},{ks.pvalue},\n")

    c = 0.5 * (edges[1:] + edges[:-1]); w = np.diff(edges)
    h2, _ = np.histogram(r2, edges); h1, _ = np.histogram(r1, edges)
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for h, lab, col, off in ((h2, "2D agents", "C0", -0.002), (h1, "1D model", "C1", 0.002)):
        ax[0].errorbar(c + off, h / (nrep * T_obs * w), np.sqrt(h) / (nrep * T_obs * w), fmt="o", ms=3, color=col, label=lab)
    ax[0].plot(c, pde / w, "k-", lw=1, label="radial PDE")
    ax[0].set_xlabel("r/R at maturation"); ax[0].set_ylabel("births per h per unit r/R"); ax[0].legend(fontsize=8)
    ax[0].set_title("steady-state homeostasis births")
    x = np.linspace(edges[0], 1, 400)
    ax[1].plot(x, np.searchsorted(np.sort(r2), x) / len(r2), label="2D agents")
    ax[1].plot(x, np.searchsorted(np.sort(r1), x) / len(r1), "--", label="1D model")
    ax[1].set_xlabel("r/R"); ax[1].set_ylabel("cumulative fraction of births")
    ax[1].set_title(f"KS p = {ks.pvalue:.2f}"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "agent2d_vs_1d.png", dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
