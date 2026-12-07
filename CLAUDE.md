# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A research analysis repo (not a package) for a jellyfish neuron birth/regeneration project. Tracked neurons in imaged animals (homeostasis vs. post-ablation regeneration) are compared with an advection–diffusion–reaction (ADR) model of progenitors that are injected at the rim, drift inward toward the mouth, and mature into observable neurons ("births"). The math lives in `birth_fan_adr_derivation.tex`; the code cites its equation labels (e.g. `eq:ito-y`, `eq:fit-loss`), so read the matching tex section before changing model logic.

## Environment and commands

- Run scripts with the Anaconda `python3` on PATH. The `.venv` (Python 3.9) has no `numba`, which `birth_fan_adr_particle_sim.py` needs.
- Set `MPLCONFIGDIR=.mplconfig` (the launch scripts do this).
- There are no tests, linter, or build. The only pre-commit hook is `nbstripout` on notebooks.
- Every script runs standalone with argparse, e.g.:
  - `python3 fit_birth_fan_adr.py --pool --out-dir outputs/birth_fan_adr/fit_v2/<name>`. Model variants are flags: `--delay-k`, `--split-k`, `--tie-c1`, `--tie-s1`, `--density-speed`, `--source-count`, `--flat`, `--fsurv`, `--split-a0` (separate post-ablation delay, with `--delay-k`), `--neurons` (neuron agents with measured movement/loss; exclusion radius `--sigma` µm, or `--fit-sigma`). `--niche` fits niche-filling maturation (hazard scaled by the total neuron count, \(\alpha_N\)), and `--gap-weight` scores the count matured in the post-ablation gap. `--sim2d` simulates with the 2D agent twin (gap maturations wiped; no `--gap-weight`, `--neurons`, `--fsurv`, `--stages`). `--homeo-pool` picks the pooled homeostasis animals (default 1 and 2) and `--neuron-params-dir` the neuron measurements (`neuron_params_h1234` pools 1–4). `--workers N` runs the replicates of each `--sim2d` evaluation in N processes (identical results). `--sim2d --niche` uses local neuron feedback: the hazard is scaled by the neuron density within 200 µm of each progenitor. Use `--init-from <fit_best_params.csv>` to warm-start, `--eval-only` to score without optimizing, and `--replot` to regenerate figures.
  - `python3 birth_fan_adr_particle_sim.py` writes the simulation/theory figures.
  - `python3 real_data_birth_front_plots.py` writes data-only birth-front figures.
- ORCD (Slurm cluster) runs live in `orcd/`: `run_fit_slurm.sh` (one fit per job, `FIT_ARGS`/`OUT_DIR`), `submit_*.sh` (source `orcd/sbatch_defaults.sh` after `PARTITION`, pass `$SBATCH_EXTRA` to every `sbatch`), `pick_best_start.py` (best start per model by held-out loss). Code reaches ORCD by git (`$HOME/jellyfish`); gitignored inputs under `outputs/` must be copied. **Agents never ssh to ORCD, run Slurm commands, or write there**: print the commands for the user (same rule as prior-mech-analysis).
- Long fits run in the background through `logs/run_fit_*.sh`, logging to `logs/YYYY-MM-DD_*.log`. Stage 2 takes the stage-1 base CSV as `$1`.
- LaTeX: `pdflatex birth_fan_adr_derivation.tex`. Build artifacts and PDFs are gitignored.

## Data

`homeostasis{1,2,3,4}/` and `regen{1,2}/` each hold one animal (homeostasis3/4 added 2026-12-06: raw `homeostasisN_results.csv`, `homeostasisN_mouth.csv`, bulbs; `final_nomouth_processed.csv` built by `process_raw_tracks.py`, which reproduces 1/2's processed columns; homeostasis3's last frame, 237, is dropped because it holds one cell; file names are in `ANIMAL_CONFIG`):
- `final_nomouth_processed.csv`: per-frame tracks (`track_id, t, x, y, r, theta, real_time`, …). `r` is mouth-centered in px, and `real_time` is in hours.
- `mouth.csv`: the mouth position. `bulbs.csv`, `tentacle_bulbs.csv`, or `gonad(s).csv` give landmarks. The disk radius `R` is the median mouth-to-bulb distance.

The datasets are independent animals: homeostasis1 and regen1 (and 2 and 2) are not paired. The fitter's replicate cycling (`rep % n`) is bookkeeping only; simulate pooled per condition and score against pooled data.

Notation: write parameters with the tex symbols in journals, plot labels and printed output: `c`→\(v_P\), `c1`→\(v_{P,1}\), `k`→\(c_{\rm diff}\), `k1`→\(c_{{\rm diff},1}\), `D`→\(D_P\), `f_surv`→\(f_{\rm surv}\), `n_stages`→\(n_{\rm st}\). Python variables and CSV columns keep the code names.

Conventions: px→µm uses `PIXEL_TO_MICRONS = 0.6239…`; one frame is 20 min. A birth is the first row of a `track_id`, and tracks present at the first frame are not births. Every animal has four 8 h overnight imaging gaps and an 8 h post-ablation gap. The fitter models these gaps; any new comparison with data must also account for them.

## Code architecture

- `functions.py`: a large legacy toolbox used by `analysis.ipynb` (polar conversion, overnight-jump correction, MSD, angular/velocity autocorrelation, NHPP birth-intensity fits, death analysis).
- `real_data_birth_front_plots.py`: the shared data layer for the ADR work (`load_processed_tracks`, `infer_disk_radius_px_from_bulbs`, birth tables, incremental mean/var moments and slopes, shared plot styling). Other modules import from here.
- `birth_fan_adr_particle_sim.py`: the particle model. `Params` dataclass; `y = R − r` is inward distance from the rim. In curvature mode the drift is the Itô form `c − D/(R−y)`, not `c + D/(R−y)` (see journal 2026-09-27). Reflecting walls sit at the rim and at the **mouth edge**; the center-wall option was removed 2026-10-21. `simulate_adr` / `simulate_regen_from_ss` are the readable reference loops. `simulate_births_fast` is a numba twin used by the fitter. A change to the dynamics must go into both, kept in the same step order: kill neurons → density → inject → move/reflect → mature. The neuron-agent model (`--neurons`) has its own pair, `simulate_births_neurons_ref` (numpy reference) and `simulate_births_neurons` (numba), with order kill neurons → move neurons → ring occupancy → inject → move/reflect/accept → mature.
- `fit_birth_fan_adr.py`: fits `c, c1, k, D, S0, S1` (plus optional `a0`, `k1 ≥ k`, `β`, `γ`, `f_surv`) by repeated Nelder–Mead restarts. The default loss is the full (un-normalized) Poisson likelihood plus a regeneration front term (`--nll full --front-weight 1`). Fit `f_surv` from both a 0.5 and a 1.0 start: started at 1, the optimizer rarely leaves it. Each replicate is matched to one animal and scored on that animal's imaging frames. The objective averages `--n-rep-fit` fixed-seed replicates, then the result is re-scored on held-out seeds. The burn is `max(80, a0 + 6/k)` h. Outputs go to `outputs/birth_fan_adr/fit_v2/<model>/fit_best_params.csv` etc.
- `neuron_transport.py` → `neuron_params.py` → `neuron_replay.py`: neuron movement (\(v_N, D_N\)), loss and exclusion radii from the tracks, then a replay of observed births through that neuron model, checked against the observed density. Outputs go to `outputs/birth_fan_adr/neuron_{transport,params,replay}/`.
- `agent2d_helpers.py` → `agent2d_sim.py`: 2D agent-based sim in x, y (from lienkaemper/JellySims, see `journals/2026-12-04_agent2d.md`), in µm and h with parameters read from a 1D fit CSV, with ablation and the fixed post-ablation gap rule (neurons maturing in the 8 h gap are wiped). `agent2d_fast.simulate_births_2d_fast` is its numba twin (same step order: [ablate] → move/reflect → differentiate → death/wipe → inject), used by `fit_birth_fan_adr.py --sim2d`. With \(\alpha_N>0\) both simulate neuron positions in both phases (no neuron steady state: during the progenitor burn the neurons are the animal's observed first frame, frozen; from imaging start they move and are lost at the measured \(v_N, D_N, m_N(r/R)\) from `neuron_params/`, homeostasis then regen) and use the local-density hazard. Checks: `agent2d_vs_1d.py`, `agent2d_twin_check.py`, `agent2d_rescore.py`. Outputs go to `outputs/agent2d/` and `outputs/birth_fan_adr/fit_2d/`.
- `homeostasis_*.py`, `fit_homeostasis_particle.py`, `progenitor_boundary_kernel.py`: homeostasis-only radial profile and transport analyses. `homeostasis_profile_fit.py` is imported by several of them.
- `outputs/` is gitignored generated results. Treat everything in it as reproducible from the scripts.

## Research journal

`journals/YYYY-MM-DD.md` records each work session's objectives, code changes, fit tables, findings, and open issues. `journals/INDEX.md` lists them with a one-line summary each. Read the latest entry before working on the fits, because it records decisions not visible in code: for example, which fit folders are obsolete, and the open loss-design question (Poisson NLL normalized by `N` is nearly blind to overall birth counts). When a session changes code or produces fits, add or update that day's entry and its INDEX line in the same style. Snapshot code before large edits under `outputs/birth_fan_adr/code_snapshot_<date>/`. `ari_notes.tex` holds the user's own notes.
