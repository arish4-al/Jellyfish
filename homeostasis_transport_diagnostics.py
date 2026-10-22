#!/usr/bin/env python3
r"""
Diagnostics for the fixed inputs of the Sec. 9.9 fitting recipe.

Two questions the flat constant-coefficient model depends on:
  1. Is the observed-cell radial drift v actually constant in r, or does it have
     a stagnation radius (the degenerate alternative flagged in Sec. 9.9)?
  2. How robust is the time-averaged areal density n(r) and its band structure
     to the KDE bandwidth and to pooled vs. per-window averaging?

Also reports the effect of excluding jump-flagged frames on v and D.
Output: outputs/birth_fan_adr/homeostasis_transport_diagnostics.{pdf,png,csv}
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde, linregress

PIXEL_TO_MICRONS = 0.6239270976616231
OUT_DIR = "outputs/birth_fan_adr"
KEYS = ("homeostasis1", "homeostasis2")
RIM_FILE = {"homeostasis1": "bulbs.csv", "homeostasis2": "tentacle_bulbs.csv"}
N_RBINS = 14


def load(key: str) -> pd.DataFrame:
    df = pd.read_csv(f"{key}/final_nomouth_processed.csv")
    df = df.dropna(subset=["r", "real_time"]).copy()
    df["r_um"] = df["r"].astype(float) * PIXEL_TO_MICRONS
    return df


def geometry(key: str, df: pd.DataFrame) -> dict:
    m = pd.read_csv(f"{key}/mouth.csv")
    mx, my = m["x"].mean(), m["y"].mean()

    def ring(fname: str) -> np.ndarray:
        g = pd.read_csv(f"{key}/{fname}")
        return np.hypot(g["x"] - mx, g["y"] - my).to_numpy(float) * PIXEL_TO_MICRONS

    return dict(
        R=float(np.median(ring(RIM_FILE[key]))),
        r_g=float(np.median(ring("gonads.csv"))),
        r_m=float(np.quantile(df["r_um"], 0.01)),
    )


def step_table(df: pd.DataFrame, drop_jumps: bool) -> pd.DataFrame:
    """One-frame radial increments with the starting radius."""
    d = df.sort_values(["track_id", "t"]).copy()
    if drop_jumps and "jump" in d.columns:
        d = d[~d["jump"].astype(bool)]
    g = d.groupby("track_id")
    out = pd.DataFrame(dict(
        r0=d["r_um"],
        dr=g["r_um"].diff().shift(-1),
        dt=g["real_time"].diff().shift(-1),
        dframe=g["t"].diff().shift(-1),
    ))
    out = out[(out["dframe"] == 1) & out["dr"].notna() & (out["dt"] > 0)]
    return out


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0))

    for col, key in enumerate(KEYS):
        df = load(key)
        geo = geometry(key, df)

        for drop in (False, True):
            st = step_table(df, drop_jumps=drop)
            v = -float((st["dr"] / st["dt"]).mean())
            D = 0.5 * float((st["dr"] ** 2 / st["dt"]).mean())
            print(f"[{key}] drop_jumps={drop!s:5s}  n={len(st):6d}  "
                  f"v={v:+.2f} um/h (inward+)  D_1step={D:8.0f} um^2/h")

        st = step_table(df, drop_jumps=True)

        # 1. Drift and diffusivity vs radius.
        edges = np.linspace(geo["r_m"], min(geo["R"], st["r0"].quantile(0.995)), N_RBINS + 1)
        centers, v_r, v_se, D_r, counts = [], [], [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = st[(st["r0"] >= lo) & (st["r0"] < hi)]
            if len(s) < 60:
                continue
            rate = (s["dr"] / s["dt"]).to_numpy()
            centers.append(0.5 * (lo + hi))
            v_r.append(-rate.mean())
            v_se.append(rate.std(ddof=1) / np.sqrt(len(s)))
            D_r.append(0.5 * float((s["dr"] ** 2 / s["dt"]).mean()))
            counts.append(len(s))
        centers = np.asarray(centers)
        v_r = np.asarray(v_r)
        v_se = np.asarray(v_se)
        D_r = np.asarray(D_r)

        ax = axes[0, col]
        ax.errorbar(centers, v_r, yerr=v_se, fmt="o-", color="C3", lw=1.6, capsize=3)
        ax.axhline(0.0, color="k", lw=1.0)
        ax.axvline(geo["r_g"], color="C0", lw=1.0, alpha=0.6)
        ax.text(geo["r_g"] + 8, ax.get_ylim()[0], r"$r_g$", color="C0", fontsize=9)
        ax.set_xlabel(r"radius $r$ ($\mu$m)")
        ax.set_ylabel(r"inward drift $v(r)$ ($\mu$m/h)")
        ax.set_title(f"{key}: radial drift vs radius")

        # stagnation radius: sign change of v(r)
        stag = np.nan
        sgn = np.sign(v_r)
        flip = np.where(np.diff(sgn) != 0)[0]
        if flip.size:
            i = int(flip[0])
            stag = float(np.interp(0.0, [v_r[i], v_r[i + 1]], [centers[i], centers[i + 1]]))
        lr = linregress(centers, v_r)
        print(f"  v(r): linear fit v = {lr.intercept:+.2f} {lr.slope:+.4f} r  "
              f"(p={lr.pvalue:.2g}); sign change at r = {stag:.0f} um; "
              f"range {v_r.min():+.2f} .. {v_r.max():+.2f} um/h")
        print(f"  D(r): {D_r.min():.0f} .. {D_r.max():.0f} um^2/h (1-step, noise-inflated)")

        # 2. Band structure vs KDE bandwidth, pooled over time.
        ax = axes[1, col]
        r_grid = np.linspace(geo["r_m"], min(geo["R"], st["r0"].quantile(0.995)), 500)
        band_report = []
        for bw in (0.08, 0.12, 0.18, 0.25):
            kde = gaussian_kde(df["r_um"].to_numpy(float), bw_method=bw)
            n = kde(r_grid) / (2.0 * np.pi * r_grid)
            n = n / n.max()
            pk, props = find_peaks(n, prominence=0.02)
            ax.plot(r_grid, n, lw=1.6, label=f"bw={bw}")
            ax.plot(r_grid[pk], n[pk], "v", ms=5)
            band_report.append((bw, [round(float(x)) for x in r_grid[pk]]))
            print(f"  pooled n(r) bw={bw}: peaks at {[round(float(x)) for x in r_grid[pk]]} um")
        ax.axvline(geo["r_g"], color="C0", lw=1.0, alpha=0.6, ls="--")
        ax.set_xlabel(r"radius $r$ ($\mu$m)")
        ax.set_ylabel("time-averaged $n(r)$")
        ax.set_title(f"{key}: pooled areal density, bandwidth sweep")
        ax.legend(fontsize=8)

        rows.append(dict(
            key=key, R_um=geo["R"], r_m_um=geo["r_m"], r_g_um=geo["r_g"],
            v_mean_um_per_h=float(-(st["dr"] / st["dt"]).mean()),
            v_min_um_per_h=float(v_r.min()), v_max_um_per_h=float(v_r.max()),
            v_slope_per_h=float(lr.slope), v_intercept_um_per_h=float(lr.intercept),
            v_slope_p=float(lr.pvalue), stagnation_r_um=stag,
            bands_bw018=str(dict(band_report)[0.18]),
        ))

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "homeostasis_transport_diagnostics.pdf")
    fig.savefig(out, dpi=180)
    fig.savefig(out.replace(".pdf", ".png"), dpi=130)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out.replace(".pdf", ".csv"), index=False)
    print("\nWrote", out)


if __name__ == "__main__":
    main()
