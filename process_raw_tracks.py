"""Build ``final_nomouth_processed.csv`` from raw tracks (track_id, t, y, x), as for homeostasis1/2.

Columns, reverse-engineered from the existing processed files (homeostasis1/2 reproduced exactly
for x_norm, y_norm, r, theta, dx, dy, motion, real_time):
- ``x_norm, y_norm`` = position minus the mouth (px); ``r, theta`` their polar form;
- ``dx, dy, motion``: step from the track's previous row and its length;
- ``real_time`` (h) = t/3 plus (8 - 1/3) h for each overnight boundary already passed (each boundary
  is one 8 h step between frames ``b`` and ``b+1``), rounded to 0.01 h;
- ``jump``: the step from the previous row crosses a boundary (matches the old flag on ~98.5% of rows;
  the fitter and neuron-parameter scripts do not use it).
Boundaries are found with functions.detect_global_motion_jump_boundaries (n=4, min_tracks=8,
min_jump_z=4, min_frame_separation=30), unless given. Check them against
outputs/homeostasis34/gap_boundaries.png.

  python3 process_raw_tracks.py homeostasis3/homeostasis3_results.csv homeostasis3/homeostasis3_mouth.csv \
      --drop-frames 237 --out homeostasis3/final_nomouth_processed.csv
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("MPLCONFIGDIR", ".mplconfig")

import numpy as np
import pandas as pd

GAP_H = 8.0
FRAME_H = 1.0 / 3.0


def process(raw: pd.DataFrame, mouth_xy: tuple[float, float], boundaries: list[int]) -> pd.DataFrame:
    df = raw.sort_values(["track_id", "t"]).reset_index(drop=True)
    gap = np.sort(np.asarray(boundaries, dtype=float))
    df["x_norm"] = df.x - mouth_xy[0]
    df["y_norm"] = df.y - mouth_xy[1]
    df["r"] = np.hypot(df.x_norm, df.y_norm)
    df["theta"] = np.arctan2(df.y_norm, df.x_norm)
    g = df.groupby("track_id")
    df["dx"] = g.x.diff()
    df["dy"] = g.y.diff()
    df["motion"] = np.hypot(df.dx, df.dy)
    prev_t = g.t.shift()
    n_passed = np.searchsorted(gap, df.t.to_numpy() - 1, side="right")
    n_prev = np.searchsorted(gap, prev_t.fillna(np.inf).to_numpy(), side="right")
    df["jump"] = prev_t.notna() & (n_passed > n_prev)
    df["real_time"] = np.round(df.t * FRAME_H + n_passed * (GAP_H - FRAME_H), 2)
    return df[["track_id", "t", "y", "x", "x_norm", "y_norm", "r", "theta", "dx", "dy", "motion", "jump", "real_time"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw")
    ap.add_argument("mouth")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boundaries", type=int, nargs="*", help="frames b with an overnight gap between b and b+1")
    ap.add_argument("--drop-frames", type=int, nargs="*", default=[], help="frames to remove (tracking artifacts)")
    a = ap.parse_args()
    raw = pd.read_csv(a.raw)
    raw = raw[~raw.t.isin(a.drop_frames)]
    m = pd.read_csv(a.mouth).iloc[0]
    if a.boundaries:
        b = sorted(a.boundaries)
    else:
        from functions import detect_global_motion_jump_boundaries

        det = detect_global_motion_jump_boundaries(raw, n_boundaries=4, min_tracks=8, min_jump_z=4.0, min_frame_separation=30)
        b = sorted(det["t_before"].astype(int).tolist())
    out = process(raw, (float(m.x), float(m.y)), b)
    out.to_csv(a.out, index=False)
    print(f"{a.out}: {len(out)} rows, {out.track_id.nunique()} tracks, boundaries {b}, real_time 0-{out.real_time.max():.1f} h")


if __name__ == "__main__":
    main()
