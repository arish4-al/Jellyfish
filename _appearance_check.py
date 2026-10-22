#!/usr/bin/env python3
"""What is the 'birth radius' actually measuring, and is the band robust?

The quantity is the radius at which each track is first detected, i.e. the
P -> N appearance (maturation) event, not a progenitor division. Checks:
  1. is the appearance distribution distinguishable from the standing density?
     (if track fragmentation dominated, re-detections would sample the density)
  2. does the band survive requiring the track to persist, which removes short
     spurious fragments?
  3. does it survive raising the start-frame cutoff?
  4. is it at the rim (a detection-edge artifact) or interior?
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

import homeostasis_profile_fit as F

for key in F.KEYS:
    df = pd.read_csv(f"{key}/final_nomouth_processed.csv")
    df = df.dropna(subset=["r", "real_time"]).copy()
    df["r_um"] = df["r"].astype(float) * F.PIXEL_TO_MICRONS
    R = float(np.median(F._ring_radius(key, F.RIM_FILE[key])))
    print(f"\n=== {key} (R = {R:.0f} um) ===")
    print(f"  columns: {sorted(df.columns.tolist())}")

    g = df.sort_values("t").groupby("track_id")
    first = g.first().reset_index()
    first["nframes"] = g.size().to_numpy()
    n_track = len(first)
    t_max = int(df["t"].max())

    app = first.loc[first["t"] > 2]
    print(f"  {n_track} tracks over {t_max} frames; "
          f"{len(app)} appear after frame 2 ({len(app)/n_track:.1%})")

    # 1. appearance radii vs standing density radii
    ks = ks_2samp(app["r_um"], df["r_um"])
    print(f"  appearance radius {app['r_um'].mean():.0f} +/- {app['r_um'].std(ddof=1):.0f} um"
          f"  vs standing density {df['r_um'].mean():.0f} +/- {df['r_um'].std(ddof=1):.0f} um"
          f"   KS D = {ks.statistic:.3f}, p = {ks.pvalue:.1e}")
    print(f"  appearance band sits {R - app['r_um'].mean():.0f} um inside the rim; "
          f"{(app['r_um'] > R - 50).mean():.1%} of appearances are within 50 um of it")

    # 2. persistence filter
    for nmin in (1, 5, 10, 20, 40):
        s = app.loc[app["nframes"] >= nmin, "r_um"]
        if len(s) < 20:
            continue
        print(f"    tracks lasting >= {nmin:2d} frames: n = {len(s):4d}, "
              f"radius {s.mean():.0f} +/- {s.std(ddof=1):.0f} um "
              f"(R - {R - s.mean():.0f})")

    # 3. start-frame cutoff
    for tmin in (2, 10, 30, 60):
        s = first.loc[first["t"] > tmin, "r_um"]
        if len(s) < 20:
            continue
        print(f"    first frame > {tmin:2d}: n = {len(s):4d}, "
              f"radius {s.mean():.0f} +/- {s.std(ddof=1):.0f} um "
              f"(R - {R - s.mean():.0f})")

    # 4. do appearances also happen inside, where the density peaks?
    lo = app["r_um"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(0).tolist()
    print(f"    appearance radius quantiles (5/25/50/75/95%): {lo}")
