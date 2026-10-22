# Jellyfish Neuron Regeneration Project Guide

## Project Goal

Build an analytic and statistical framework for neuron regeneration and migration in a 2D disk after complete ablation, separating:

1. **Birth/first-detection events** as a spatiotemporal point process.
2. **Post-detection motion** as stochastic dynamics in polar coordinates.
3. **Ablated vs intact-control comparison**, including explicit analysis and modeling of the intact control animal.

This decomposition is central for reconciling the observed radial-time birth trend ("fan" pattern) with near-null nearest-neighbor birth statistics.

## Data Context and Core Facts

- Multi-animal imaging over multiple days.
- Domain is a disk of radius `R`.
- Two populations:
  - Hidden progenitors originating near four gonad sites: `(0, +-R)` and `(+-R, 0)`.
  - Mature neurons observed as trajectories (`~250` time steps per track).
- Operational "birth time" is the **first detection time**.
- Cell death is observed and should be modeled explicitly (notably frequent in intact control data).
- Each frame/time step in tracking data is on the order of **10 minutes**.

## Motion Correction (Required Preprocessing)

Motion correction is a prerequisite before fitting birth/motion models, because obvious global shifts can contaminate displacement and MSD-based inference.

### Immediate practical correction

- Correct large step-like jumps associated with the approximately **10-hour overnight imaging gap** between days.
- Treat these discontinuities as acquisition/frame-registration offsets rather than biological motion.
- Apply day-to-day alignment transforms before computing increments, MSD/TAMSD, ACF, or fitting SDEs.

### Ongoing method development

- Continue discussion/evaluation of stronger motion-correction algorithms with collaborators.
- Prioritize methods that preserve local single-cell trajectories while removing global drift and frame shifts.
- Re-run core diagnostics after correction to quantify sensitivity of fitted parameters and model selection conclusions.

## Empirical Statistics (Multi-Animal Results)

These results are from the standardized per-animal pipeline with:

- Motion-jump correction on trajectories (overnight gap in imaging).
- Birth-process parametric fits run on no-mouth data for each animal.
- `homeostasis1` birth fitting excludes preexisting-at-start cells.


### MSD Slope Comparison (first 40 lags, jump-corrected)

- `regen1 / no_mouth`: radial `1.148`, detrended radial `0.960`, tangential `0.872`, angular raw `0.882`, total `1.111`.
- `regen1 / gonads`: radial `1.036`, detrended radial `0.857`, tangential `1.030`, angular raw `0.989`, total `1.035`.
- `regen2 / no_mouth`: radial `1.092`, detrended radial `0.838`, tangential `0.910`, angular raw `0.902`, total `1.048`.
- `regen2 / gonads`: radial `1.053`, detrended radial `0.993`, tangential `0.943`, angular raw `0.932`, total `1.024`.
- `homeostasis1 / no_mouth`: radial `1.094`, detrended radial `0.901`, tangential `0.959`, angular raw `0.851`, total `1.062`.
- `homeostasis1 / gonads`: radial `0.683`, detrended radial `0.664`, tangential `0.948`, angular raw `0.939`, total `0.797`.

### Motion-Jump Boundary Frames (no-mouth data; need to double-check!)

- `regen1`: `47`, `96`, `146`, `186`
- `regen2`: `50`, `99`, `140`, `187`
- `homeostasis1`: `44`, `92`, `143`, `194`

### Birth-Process Parametric Fit Summary (no-mouth data)

- `regen1`: `n_events=318`, `sigma=345.761`, optimizer success `True`.
- `regen2`: `n_events=364`, `sigma=327.520`, optimizer success `True`.
- `homeostasis1`: `exclude_initial_births=True`, `n_excluded_initial=123`, `n_events=238`, `sigma=194.343`, optimizer success `True`.


## Modeling Framework

## 1) Birth Process: Inhomogeneous Poisson Point Process (PPP)

Model observed births `((r_i, theta_i, t_i))` in:

`W = {(r, theta, t): 0 <= r <= R, 0 <= theta < 2*pi, 0 <= t <= T}`

with intensity `lambda(r, theta, t)` in units events/(area*time).

### PPP Likelihood (polar coordinates)

- Area element: `dA = r dr dtheta`.
- Log-likelihood:
  - `sum_i log lambda(r_i, theta_i, t_i)`
  - minus `integral_W lambda(r, theta, t) dA dt`.

Interpretation:

- The event-sum term rewards high intensity at observed births.
- The integral term penalizes over-predicting total births.

### Moving Radial-Front Intensity

A practical parametric form:

`lambda(r, theta, t) = lambda0(t) * exp(-(r - r*(t))^2 / (2 sigma^2)) * h(theta, t)`

where:

- `lambda0(t)` is overall birth rate.
- `r*(t)` is the front radius (often hypothesized to move inward).
- `sigma` is front thickness.
- `h(theta, t)` captures angular structure (start with `h = 1`; extend later).

### Typical Fitted Components

- `log lambda0(t)` via basis expansion (splines/B-splines).
- `r*(t)` via basis expansion.
- Constant or time-varying `sigma`.
- Optional angular term (e.g., von Mises mixture centered near gonad angles).

### Null Model for Birth Spatial Statistics

Nearest-neighbor diagnostics should use an **inhomogeneous null**:

1. Simulate births from fitted `lambda_hat(r, theta, t)`.
2. Compare nearest-neighbor and inhomogeneous `K`-function behavior between data and simulations.

This is the key test for "trend + local independence."

## 2) Motion Process: Polar Stochastic Differential Equation (SDE)

Use anisotropic drift-diffusion in polar coordinates:

- `dr_t = v_r(r_t, t) dt + sqrt(2 D_r) dW_r(t)`
- `dtheta_t = omega(r_t, t) dt + (sqrt(2 D_theta)/r_t) dW_theta(t)`

Common initial model forms:

- `v_r(r, t) = a` or `a + b r`.
- `omega(r, t) = 0` or constant.

### Discrete-Time Likelihood (Euler-Maruyama)

With frame interval `Delta t`:

- `Delta r_n ~ N(v_r(r_n, t_n) Delta t, 2 D_r Delta t)`
- `Delta theta_n ~ N(omega(r_n, t_n) Delta t, 2 D_theta Delta t / r_n^2)`

Use wrapped or carefully unwrapped angle increments and build Gaussian log-likelihood over all tracks.

### Interpretation from Current MSD Results

- Raw radial slope `1.15` dropping to detrended `0.97` suggests drift + near-Brownian diffusion rather than true superdiffusion.
- Angular/tangential subdiffusive slopes (`~0.7`) suggest slower angular dynamics and/or coordinate or boundary effects.

## 3) Mechanistic Coupling: Hidden Progenitors -> Observed Births

Introduce hidden progenitor density `u(r, theta, t)` driven by advection-diffusion-reaction:

- Source injection at four gonad sites.
- Transport via drift field `v` and diffusion `D`.
- Maturation/visibility hazard `k_mat(r, t)`.

Observed birth intensity is:

`lambda(r, theta, t) = k_mat(r, t) * u(r, theta, t)`

This supports mechanistic attribution:

- transport-driven fan (`v`, `D`) vs
- maturation-driven fan (`k_mat`) vs
- mixed effects.

## Inference Roadmap

1. **Fit birth intensity** `lambda(r, theta, t)` from first-detection events (nonparametric or parametric PPP).
2. **Fit motion parameters** (`v`, `D`, and extensions) from mature trajectories.
3. **Solve inverse mechanistic problem** for source terms `S_k(t)` and `k_mat(r, t)` to reconcile fitted `lambda` with hidden-density transport model.

Possible inference modes:

- Maximum likelihood.
- Bayesian hierarchical models.
- Particle MCMC if latent `u` is represented explicitly.

## Diagnostics and Model Selection

### ACF and Localization Noise

Observed angular increment ACF:

- `ACF(1) ~ -0.156`
- `ACF(k > 1) ~ 0`

This pattern favors lag-1 localization noise effects over long-memory dynamics (e.g., fBm).

### Subdiffusion and Ergodicity Breaking

- Ensemble angular MSD exponent: `alpha ~ 0.82`.
- TAMSD exponent median: `~0.594` with broad IQR (`~0.29` to `~0.84`).
- Ergodicity breaking: `EB ~ 0.55` (at `Delta = 10`).

These indicate strong heterogeneity/non-ergodicity.

### Candidate-Model Interpretation

- **fBm**: disfavored (would expect multi-lag ACF tails and lower EB).
- **SBM**: disfavored (often gives near-linear TAMSD lag scaling).
- **CTRW**: plausible (naturally gives trapping-driven subdiffusion and EB).
- **Switching/diffusing diffusivity**: highly plausible (near-zero multi-lag ACF + strong heterogeneity).

### High-Value Next Diagnostics

1. **Aging test**: TAMSD amplitude vs trajectory length `T`.
2. **Non-Gaussianity**: displacement kurtosis and tail behavior.
3. **MSD curvature/plateau checks**: distinguish true subdiffusion from confinement/caging artifacts.

## Practical Implementation Notes

- Keep birth-process and motion-process fits modular so each can be diagnosed independently.
- Use inhomogeneous null simulations whenever evaluating spatial clustering claims.
- Treat angular analyses carefully near small `r` due to variance scaling by `1/r^2`.
- Prefer reporting uncertainty intervals for intensity fronts, drift parameters, and diffusion coefficients.

## Suggested Milestone Plan

1. Build robust event extraction for `((r_i, theta_i, t_i))`.
2. Fit baseline PPP with moving radial front and validate with simulation diagnostics.
3. Fit baseline polar SDE and residual diagnostics.
4. Add anomalous-motion alternatives (CTRW/switching) and compare by predictive diagnostics.
5. Implement mechanistic hidden-density model and perform attribution analysis (`v,D` vs `k_mat` effects).

## Deliverables to Track

- Fitted intensity surfaces `lambda_hat(r, theta, t)` and associated null-simulation checks.
- Motion parameter estimates with confidence/credible intervals.
- ACF, MSD, TAMSD, EB diagnostic panels.
- Comparative evidence table for candidate stochastic models.
- Mechanistic decomposition of fan-shape drivers.
