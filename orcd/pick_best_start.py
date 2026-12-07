"""Keep the best start per model: lowest held-out loss (loss_heldout_mean, same 8 seed blocks for every start).

Reads outputs/birth_fan_adr/fit_2d_niche/starts/<model>/a<start>/fit_best_params.csv, writes a table of
all starts (starts_summary.csv) and copies each model's winning folder to fit_2d_niche/<model>/.

  python3 orcd/pick_best_start.py --root outputs/birth_fan_adr/fit_2d_niche_h1234
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path("outputs/birth_fan_adr/fit_2d_niche")
COLS = ["c", "c1", "k", "k1", "a0", "D", "S0", "S1", "alpha_n", "loss", "loss_heldout_mean"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args()
    rows = []
    for f in sorted((a.root / "starts").glob("*/a*/fit_best_params.csv")):
        d = pd.read_csv(f).iloc[0]
        rows.append({"model": f.parent.parent.name, "alpha_start": float(f.parent.name[1:]), "dir": str(f.parent),
                     **{c: d.get(c, float("nan")) for c in COLS}})
    if not rows:
        raise SystemExit(f"no finished starts under {a.root / 'starts'}")
    tab = pd.DataFrame(rows).sort_values(["model", "loss_heldout_mean"])
    started = {d.parent.name + "/" + d.name for d in (a.root / "starts").glob("*/a*") if d.is_dir()}
    finished = {Path(x).parent.name + "/" + Path(x).name for x in tab["dir"]}
    for miss in sorted(started - finished):
        print(f"WARNING: no fit_best_params.csv in starts/{miss} (job still running, failed, or preempted)")
    tab.to_csv(a.root / "starts_summary.csv", index=False)
    print(tab.drop(columns="dir").to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    for model, g in tab.groupby("model"):
        best = g.iloc[0]
        dst = a.root / model
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(best["dir"], dst)
        print(f"{model}: alpha_N start {best.alpha_start:g} (held-out {best.loss_heldout_mean:.1f}) -> {dst}")
    print("wrote", a.root / "starts_summary.csv")


if __name__ == "__main__":
    main()
