"""Check the numba 2D twin (agent2d_fast) against the numpy 2D reference (agent2d_sim.run) and the 1D model.

One delayed parameter set with a regeneration switch in S, v_P and c_diff (default: the
fit_v2_full delayed fit with c_diff,1 set to 0.5 c_diff, to exercise every knob), homeostasis
for T1 h, ablation, then T_regen h with the fixed post-ablation gap wipe (pre_image_h).
Compared over many seeds: births per h in homeostasis and regeneration, regeneration births
per 10 h bin, r/R distributions (KS), and the count wiped in the gap.

With --alpha > 0 the check runs with local neuron feedback (niche filling, 2026-12-06) and also
compares the neuron count at the end; the 1D model then uses its global-count niche (a different
feedback with steady-state loss, shown for scale only). With feedback, neurons are homeostasis1's
first frame, frozen until --burn, then measured movement and loss m_N(r/R).

  python3 agent2d_twin_check.py --out-dir outputs/agent2d/twin_check
  python3 agent2d_twin_check.py --alpha 3 --out-dir outputs/agent2d/twin_check_niche
"""
from __future__ import annotations

import argparse
import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", ".mplconfig")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from agent2d_fast import first_frame_neurons, simulate_births_2d_fast
from agent2d_sim import load_params, run
from birth_fan_adr_particle_sim import Params, simulate_births_fast

FIT = "outputs/birth_fan_adr/fit_v2_full/pooled_curv_delayk_k1/fit_best_params.csv"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", default=FIT)
    ap.add_argument("--k1-ratio", type=float, default=0.5, help="c_diff,1 / c_diff used in the check")
    ap.add_argument("--T1", type=float, default=300.0)
    ap.add_argument("--T-regen", type=float, default=128.0)
    ap.add_argument("--pre", type=float, default=8.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--n-ref", type=int, default=40, help="seeds for the slow numpy reference")
    ap.add_argument("--n-fast", type=int, default=400, help="seeds for the numba twin and the 1D model")
    ap.add_argument("--burn", type=float, default=200.0, help="homeostasis hours dropped before counting")
    ap.add_argument("--alpha", type=float, default=0.0, help="alpha_N of the local neuron feedback (0 = off)")
    ap.add_argument("--out-dir", default="outputs/agent2d/twin_check")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    p = load_params(a.fit)
    p["c_diff1"] = a.k1_ratio * p["c_diff"]
    p["alpha_N"] = a.alpha
    p1 = Params(D=p["D_P"], c=p["v_P"], c1=p["v_P1"], k=p["c_diff"], k1=p["c_diff1"], a0=p["a0"],
                S0=p["S0"], S1=p["S1"], R_disk=p["R"], r_mouth=p["r_mouth"], alpha_n=a.alpha,
                n_target=p["n_target"], m_n_regen=p["m_n_regen"])
    print({k: round(v, 4) for k, v in p.items()})

    def collect(fn, n):
        H, G, W = [], [], []
        for s in range(n):
            (th, rh, _), (tr, rr, _), w = fn(s)
            H.append(rh[th >= a.burn] / p["R"]); G.append(np.column_stack((tr, rr / p["R"]))); W.append(w)
        return np.concatenate(H), np.concatenate(G), np.array(W, float)

    NEND = {"2D reference": [], "2D numba twin": []}
    n0 = first_frame_neurons("homeostasis1") if a.alpha > 0 else None  # frozen until T_burn = --burn

    def ref(s):
        snaps, ev = run(p, T=a.T1 + a.T_regen, dt=a.dt, seed=1000 + s, T1=a.T1, pre_image_h=a.pre, save_every=10**9,
                       neurons0=n0, T_burn=a.burn)
        last = snaps[snaps.time == snaps.time.max()]
        NEND["2D reference"].append(int((last.cell_type == 1).sum()))
        r = np.hypot(ev.x, ev.y).to_numpy(); t = ev.time.to_numpy(); w = ev.wiped.to_numpy(bool)
        h = t <= a.T1 + 1e-9
        g = ~h & ~w
        return (t[h], r[h], None), (t[g] - a.T1, r[g], None), w.sum()

    def fast(s):
        info = {}
        hs, rg = simulate_births_2d_fast(p1, 2000 + s, T1=a.T1, T_regen=a.T_regen, dt=a.dt, info=info, pre_image_h=a.pre,
                                         neurons0=n0, T_burn=a.burn)
        NEND["2D numba twin"].append(info.get("n_neurons_end", np.nan))
        return hs, rg, info["n_wiped_gap"]

    def oned(s):
        hs, (tr, rr, br) = simulate_births_fast(p1, 3000 + s, T1=a.T1, T_regen=a.T_regen, dt=a.dt, curvature=True)
        keep = tr > a.pre + 1e-9
        return hs, (tr[keep], rr[keep], None), int(np.sum(~keep))

    res = {"2D reference": collect(ref, a.n_ref), "2D numba twin": collect(fast, a.n_fast), "1D model": collect(oned, a.n_fast)}
    nseed = {"2D reference": a.n_ref, "2D numba twin": a.n_fast, "1D model": a.n_fast}
    Th = a.T1 - a.burn
    rows = []
    for name, (H, G, W) in res.items():
        n = nseed[name]
        rows.append({
            "sim": name, "seeds": n,
            "homeo births/h": len(H) / (n * Th),
            "regen births/h after gap": len(G) / (n * (a.T_regen - a.pre)),
            "wiped in gap per run": W.mean(),
            "homeo mean r/R": H.mean(), "regen mean r/R": G[:, 1].mean(),
            "neurons at end": np.mean(NEND[name]) if NEND.get(name) else np.nan,
            "se neurons at end": np.std(NEND[name], ddof=1) / np.sqrt(len(NEND[name])) if NEND.get(name) else np.nan,
            "KS p homeo vs twin": ks_2samp(H, res["2D numba twin"][0]).pvalue,
            "KS p regen vs twin": ks_2samp(G[:, 1], res["2D numba twin"][1][:, 1]).pvalue,
        })
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "summary.csv", index=False)
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    edges = np.arange(a.pre, a.T_regen + 1e-9, 10.0)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for (name, (H, G, W)), col in zip(res.items(), ("k", "C0", "C1")):
        n = nseed[name]
        h, _ = np.histogram(G[:, 0], edges)
        c = 0.5 * (edges[1:] + edges[:-1])
        ax[0].errorbar(c, h / (n * 10), np.sqrt(h) / (n * 10), fmt="o-", ms=3, color=col, label=name)
        m = [G[(G[:, 0] >= lo) & (G[:, 0] < hi), 1].mean() for lo, hi in zip(edges[:-1], edges[1:])]
        ax[1].plot(c, m, "o-", ms=3, color=col, label=name)
        x = np.linspace(p["r_mouth"] / p["R"], 1, 300)
        ax[2].plot(x, np.searchsorted(np.sort(H), x) / len(H), color=col, label=f"{name}, homeostasis")
        ax[2].plot(x, np.searchsorted(np.sort(G[:, 1]), x) / len(G), "--", color=col, label=f"{name}, regen")
    ax[0].set_xlabel("h after ablation"); ax[0].set_ylabel("births per h")
    ax[0].set_title(f"regeneration (gap {a.pre:g} h wiped)" + (f", $\\alpha_N$={a.alpha:g}" if a.alpha > 0 else ""))
    ax[1].set_xlabel("h after ablation"); ax[1].set_ylabel("mean r/R of births"); ax[1].set_title("regeneration front")
    ax[2].set_xlabel("r/R"); ax[2].set_ylabel("cumulative fraction"); ax[2].set_title("birth radii")
    ax[0].legend(fontsize=7); ax[2].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out / "twin_check.png", dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
