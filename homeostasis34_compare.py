"""Homeostasis3/4 vs 1/2: overnight-gap check and data comparison (2026-12-06).

1. gap_boundaries.png: per-frame median step between consecutive frames (overnight gaps show as spikes) and
   cells per frame, with the boundaries used in processing (1/2: as in their processed files; 3/4: detected
   by process_raw_tracks.py / functions.detect_global_motion_jump_boundaries), read from the raw tracks.
2. homeostasis_1to4_compare.png / homeostasis_1to4_summary.csv: birth radii, births over time and neuron
   counts per animal, from the fitter's birth tables (first detections, first-frame tracks dropped).

  python3 homeostasis34_compare.py
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", ".mplconfig")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

import fit_birth_fan_adr as F
import real_data_birth_front_plots as D

OUT = Path("outputs/homeostasis34")
H = ("homeostasis1", "homeostasis2", "homeostasis3", "homeostasis4")
RAW = {
    "homeostasis1": ("homeostasis1/final_nomouth.csv", [44, 92, 143, 194]),
    "homeostasis2": ("homeostasis2/final_nomouth.csv", [54, 101, 148, 195]),
    "homeostasis3": ("homeostasis3/homeostasis3_results.csv", [47, 94, 142, 190]),
    "homeostasis4": ("homeostasis4/homeostasis4_results.csv", [48, 97, 142, 190]),
}
PX_TO_UM = getattr(D, "PIXEL_TO_MICRONS", 0.6239)


def gap_figure() -> None:
    fig, ax = plt.subplots(2, 4, figsize=(16, 6), sharex="col")
    for j, (a, (f, gap)) in enumerate(RAW.items()):
        df = pd.read_csv(f).sort_values(["track_id", "t"])
        g = df.groupby("track_id")
        step = np.hypot(g.x.diff(), g.y.diff())
        ok = g.t.diff() == 1
        med = step[ok].groupby(df.t[ok]).median()
        ax[0, j].plot(med.index - 1, med.values, "k.", ms=3)
        ax[0, j].set_yscale("log")
        ax[0, j].set_title(a + ("  (boundaries detected)" if a in ("homeostasis3", "homeostasis4") else "  (boundaries as processed)"), fontsize=9)
        c = df.groupby("t").size()
        ax[1, j].plot(c.index, c.values, "C0.", ms=3)
        for b in gap:
            for k in (0, 1):
                ax[k, j].axvline(b + 0.5, color="r", lw=0.8, alpha=0.6)
        ax[1, j].set_xlabel("frame")
    ax[0, 0].set_ylabel("median step between\nconsecutive frames (px)")
    ax[1, 0].set_ylabel("cells per frame")
    fig.tight_layout()
    fig.savefig(OUT / "gap_boundaries.png", dpi=120)


def compare() -> None:
    tgt = F.load_targets(H, ("regen1", "regen2"))
    rows, rR = [], {}
    for i, a in enumerate(H):
        df = D.load_processed_tracks(a)
        Rpx = D.infer_disk_radius_px_from_bulbs(a)
        c = df.groupby("real_time").size()
        t, r = np.asarray(tgt.t_h_parts[i]), np.asarray(tgt.r_h_parts[i])
        rR[a] = r
        imaged_h = len(tgt.frames_h[i]) / 3.0
        rows.append(dict(animal=a, R_um=Rpx * PX_TO_UM, frames=len(tgt.frames_h[i]), window_h=tgt.end_h[i],
                         cells_first=int(c.iloc[0]), cells_max=int(c.max()), cells_last=int(c.iloc[-1]),
                         cells_mean=float(c.mean()), births=len(t), births_per_imaged_h=len(t) / imaged_h,
                         birth_rR_mean=r.mean(), birth_rR_q25=np.quantile(r, 0.25), birth_rR_q75=np.quantile(r, 0.75),
                         neuron_rR_mean=float((df.r / Rpx).mean())))
    tab = pd.DataFrame(rows)
    r12 = np.concatenate([rR["homeostasis1"], rR["homeostasis2"]])
    tab["ks_p_vs_1and2"] = [ks_2samp(rR[a], r12).pvalue if a in ("homeostasis3", "homeostasis4") else np.nan for a in H]
    tab["ks_p_1_vs_2"] = [ks_2samp(rR["homeostasis1"], rR["homeostasis2"]).pvalue if a == "homeostasis1" else np.nan for a in H]
    tab.to_csv(OUT / "homeostasis_1to4_summary.csv", index=False)
    print(tab.round(3).to_string(index=False))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for i, a in enumerate(H):
        x = np.sort(rR[a])
        ax[0].plot(x, np.arange(1, len(x) + 1) / len(x), color=f"C{i}", label=f"{a} (n={len(x)})")
        t = np.sort(np.asarray(tgt.t_h_parts[i]))
        ax[1].plot(t, np.arange(1, len(t) + 1), ".", ms=2, color=f"C{i}", label=a)
        c = D.load_processed_tracks(a).groupby("real_time").size()
        ax[2].plot(c.index, c.values, ".", ms=2, color=f"C{i}", label=a)
    ax[0].set_xlabel("birth r/R"); ax[0].set_ylabel("cumulative fraction"); ax[0].set_title("birth radii"); ax[0].legend(fontsize=8)
    ax[1].set_xlabel("real time (h)"); ax[1].set_ylabel("cumulative births"); ax[1].set_title("births over time (gaps are flat)")
    ax[2].set_xlabel("real time (h)"); ax[2].set_ylabel("neurons per frame"); ax[2].set_title("neuron count")
    fig.tight_layout()
    fig.savefig(OUT / "homeostasis_1to4_compare.png", dpi=120)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gap_figure()
    compare()
    print("wrote", OUT)


if __name__ == "__main__":
    main()
