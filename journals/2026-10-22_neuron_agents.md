# Neuron agents in the birth-fan ADR model (topic journal, started 2026-10-22)

Topic journal for putting mature neurons into the birth model as agents that share space with progenitors. The dated entries (`2026-10-22.md` and later) point here. Prerequisites in `2026-10-22.md`: "Neuron movement from tracks…" and "Neuron agents, steps 1–2" (`neuron_transport.py`, `neuron_params.py`, `neuron_replay.py`).

## Objective

Add mature neurons as simulated agents, so that progenitors and neurons share space, and refit the birth fan. The motivation: the homeostatic rim has far fewer births than any fit predicts (rim depletion), while the post-ablation rim does not. The candidate reading is that neurons occupying the rim in homeostasis suppress progenitors there, and ablation removes them.

## Agreed design (2026-10-22; do not change without asking)

- **Run structure (unchanged, sequential):** each replicate runs a homeostasis burn, then the observed homeostasis window. It then ablates that same state and runs regeneration. Geometry and fitted parameters are pooled and shared. The four animals are independent and never paired; replicate `rep` is scored against homeostasis animal `rep % 2` and regen animal `rep % 2`, which is bookkeeping only.
- **Curvature-corrected 1D model** in \(y=R-r\), with reflecting walls at the rim and the mouth edge.
- **Neurons:** a progenitor that matures becomes a neuron at its position. Neurons move by `eq:ito-N-y`, \(dY=(v_N-D_N/(R-Y))\,dt+\sqrt{2D_N}\,dW\), and are lost at hazard \(m_N(r/R)\). Every value is **measured, not fitted**, and condition-pooled from `outputs/birth_fan_adr/neuron_params/`:

  | | \(v_N\) (µm/h) | \(D_N\) (µm²/h) | \(m_N(r/R)\), \(10^{-3}\)/h, bins 0–.3/.3–.45/.45–.6/.6–.7/.7–.8/.8–.9/.9–1.2 |
  |---|---:|---:|---|
  | homeostasis | 2.71 | 76.9 | 14.6 / 3.2 / 1.7 / 3.0 / 2.4 / 1.3 / 0.4 (shape; rescaled, below) |
  | regeneration | 3.62 | 66.6 | 3.7 / 0.3 / 0.2 / 0.6 / 0 / 0.3 / 0.2 (used as measured) |

  Pooled loss = losses / exposure summed over the condition's two animals (`neuron_loss_profile.csv`).
- **Ablation** removes all neurons. Each progenitor survives with probability \(f_{\rm surv}\).
- **Exclusion (mean-field):** per 10 µm ring in \(r\), \(\phi=(\text{neurons}+\text{progenitors})\cdot\pi\sigma^2/\text{ring area}\), clipped at 1. \(\sigma\) is the exclusion **radius**. Every progenitor step, same-ring steps included, is accepted with probability \(1-\phi\) of its **target** ring. A rejected progenitor stays put and can still mature that step. Neuron steps are always accepted, because their measured motion already includes crowding. Injection at the rim is never blocked. \(\sigma=0\) must reproduce the old model.
- **Neuron count in homeostasis:** the burn rescales \(m_N\) so that the model holds the observed count, then freezes it (below).

## Simulation process (one replicate)

All in `birth_fan_adr_particle_sim.py::simulate_births_neurons` (numba). The numpy reference `simulate_births_neurons_ref` is the same model and step order on different random streams.

1. **Start of burn (\(t=0\)):** no progenitors. \(N_{\rm target}=242\) neurons are placed at \(r/R\) drawn with replacement from the observed first-frame neurons of both homeostasis animals (281 cells). \(N_{\rm target}=241.6\) is the mean neuron count per imaged frame (homeostasis1 229.2, homeostasis2 254.1). Starting at the target shortens the transient. Started empty, the burn would need ~600 h.
2. **Burn, \(t\in[0,T_{\rm burn}]\):** source \(S_0\), drift \(c\), hazard \(k\), delay \(a_0\). Each step:
   1. **Loss scale (feedback):** \(m_N(r)=s\,m_{\rm shape}(r)\), with \(s=S_0/(N_{\rm target}\,\langle m_{\rm shape}\rangle_{\text{current neurons}})\). Progenitors leave only by maturing, so the stationary birth rate is \(S_0\). The total loss is then \(S_0N/N_{\rm target}\), so \(dN/dt=\text{births}-S_0N/N_{\rm target}\) relaxes to \(N_{\rm target}\) on a timescale \(N_{\rm target}/S_0\approx110\) h.
   2. **Kill neurons:** each is removed with probability \(1-e^{-s\,m_{\rm shape}(r)\,dt}\).
   3. **Move neurons:** Itô step with \(v_N, D_N\), then reflect.
   4. **Ring occupancy:** count neurons and progenitors in 10 µm rings (the last ring is partial, at the mouth edge) to get \(\phi\). It is computed once per step.
   5. **Inject:** Poisson(\(S_0\,dt\)) progenitors at \(y=0\), never blocked.
   6. **Move progenitors:** Itô step \(dY=(c-D/(R-Y))dt+\sqrt{2D}\,dW\), reflect, then accept with probability \(1-\phi(\text{target ring})\).
   7. **Mature:** with hazard \(k\) once the age is at least \(a_0\). The maturation is logged as \((t, r, \text{birth time})\), and the cell becomes a neuron at its current position.
3. **Homeostasis window, \(t\in(T_{\rm burn},T_1]\):** the same steps with \(s\) frozen at its last burn value. \(T_1=T_{\rm burn}+\) that animal's scored window (its last birth).
4. **Ablation at \(T_1\):** all neurons are removed. Each progenitor is kept with probability \(f_{\rm surv}\). Survivors keep their real ages (birth times shifted by \(-T_1\)).
5. **Regeneration, \(t\in[0,T_{\rm pre}+\text{window}_r]\):** source \(S_1\), drift \(c_1\), hazard \(k_1\) (or \(k\)), delay \(a_{0,1}\) (or \(a_0\)), regeneration \(v_N, D_N\), and the measured regen \(m_N\) (\(s=1\), no feedback). Same steps. \(T_{\rm pre}=8\) h is the unobserved time between ablation and the first regen frame.

- **Burn length:** \(T_{\rm burn}=\max(80\text{ h},\ a_0+6/k,\ 3N_{\rm target}/S_0)\). The last term is new (3 neuron relaxation times) and gives ≈ 300–340 h for the current fits; the old rule gave 140–185 h.
- **Random streams:** progenitor draws (injection, step noise, maturation, ablation thinning) use the global numba stream in exactly the order of `simulate_births_fast`. Neuron kills, neuron moves and acceptance draws use a second generator, seeded from the same seed. So at \(\sigma=0\) the births are bit-identical to `simulate_births_fast` at the same seed and burn. Progenitor noise is also shared across \(\sigma\) values, which reduces noise in \(\sigma\) comparisons.
- `dt` = 0.08 h in fits and scoring.

## Observation and scoring (unchanged from the progenitor-only fits)

`fit_birth_fan_adr.py::summarize_sim` and `loss_from_summary`; `NLL_MODE="full"`, `FRONT_WEIGHT=1`.

- **Replicates:** 32 per objective evaluation, with seeds `seed + 10007·rep` fixed over the optimization (common random numbers). Replicate `rep` uses animal `rep % 2` in each condition: that animal's window length, frames, and end.
- **Observation on the imaging clock:** homeostasis maturation times are shifted by \(-T_{\rm burn}\). Regen maturation times are shifted by \(-T_{\rm pre}\). Each maturation is assigned to the first imaged frame at or after it, so maturations inside the four 8 h overnight gaps appear at the next frame. A maturation before the first frame is a pre-existing cell, not a birth. Births after the animal's last observed birth are dropped (late-birth censoring). Radii are \(r/R\), clipped to [0, 1].
- **Data:** births are the first row of each `track_id` after the first frame, in (h since first frame, \(r/R\)), pooled over the two animals per condition.

### Loss (lower is better)

\[
L=\underbrace{H_h+H_r}_{\text{histograms}}+w\,F_r+1.5\,(C_h+C_r)+2\,(V_h+V_r)+(W_h+W_r)+(I_h+I_r)\;[+0.5\text{ if }c_1<1.05c]
\]

- **Histograms \(H\)** (dominant): an 18 time bins × 14 \(r/R\) bins grid on \([0,\text{span}]\times[0,1]\) per condition. \(H\) is the Poisson half-deviance \(\sum[\lambda-n+n\ln(n/\lambda)]\) of the pooled data counts \(n\) against the expected counts \(\lambda\) = pooled sim counts / (replicates per animal), with \(\lambda\) floored at \(10^{-2}\). This is the full (un-normalized) likelihood, so both overall counts and \((t,r/R)\) shape carry their real weight.
- **Regeneration front \(F_r\)**, \(w=1\): in each 10 h bin with ≥ 5 events in both data and sim, \(\tfrac12(\bar r_{\rm sim}-\bar r_{\rm data})^2/(\mathrm{SE}^2_{\rm data}+\mathrm{SE}^2_{\rm sim})\), summed. It up-weights the fan shape, which the histogram also partly sees.
- **Counts \(C\):** \(((n_{\rm sim}-n_{\rm data})/n_{\rm data})^2\), using pooled sim events against the per-animal data count × replicates.
- **Fan slopes \(V\):** incremental mean \(r/R\) in bins of span/100 h, then an OLS slope \(v_{\rm birth}\). \(V_h=0.25\,\rho_h\), \(V_r=2.5\,\rho_r\), with \(\rho=((v_{\rm sim}-v_{\rm data})/\max(|v_{r,\rm data}|,5\times10^{-4}))^2\).
- **Variance slopes \(W\):** the slope of the incremental \(r/R\) variance (bins \(\max(5\cdot\text{span}/100,\text{span}/30)\)); weights 0.5 (h) and 1.5 (r), scale \(\max(|d\mathrm{var}|,5\times10^{-5})\).
- **Intercepts \(I\):** the intercept of the same OLS line (appearance-band level); weights 3 (h) and 1.5 (r), scale 0.05.

### Optimizer and held-out score

- Nelder–Mead in log-parameters, within bounds. Rounds restart from the best point with a fresh simplex of log-step 0.25, 0.12, 0.25, 0.06; each round allows 300 iterations / 600 evaluations. The fit stops after ≥ 2 rounds when a round gains < \(10^{-3}\) relative.
- With `--fit-sigma`, \(\sigma\) joins the vector in \([1,80]\) µm, starting at `--sigma` (20 if 0). With a fixed `--sigma`, it is held at that value; `--sigma` overrides any value in the warm-start CSV.
- **Held-out:** the best point is re-scored on 8 independent seed blocks × 32 replicates (`HELDOUT_SEED + 7919311·b`) never seen by the optimizer. Reported as mean ± SE over blocks. This is the number used to compare models.

## Changes Made (2026-10-22)

Code snapshot before this work: `outputs/birth_fan_adr/code_snapshot_2026-10-22c/`. Existing functions are unchanged.

- **`birth_fan_adr_particle_sim.py`**: `Params.sigma` (µm, default 0); `NeuronSpec`; `exclusion_rings`; `neuron_burn_scale`; `_fast_phase_neurons` + `simulate_births_neurons` (numba); `simulate_births_neurons_ref` (numpy reference). They do not support `beta`/`gamma`.
- **`fit_birth_fan_adr.py`**: `--neurons`, `--sigma <µm>`, `--fit-sigma`; `load_neuron_spec()`; burn rule above; folder tags `_nrn` / `_sig`; `sigma`, `neurons` and `fit_sigma` in `fit_best_params.csv`; neuron diagnostics in `SimSummary.neurons` and `fit_meta.json`.
- **New `neuron_rescore.py <fit_dir>... --sigma none 0 15 35`**: held-out loss (8 × 32) and diagnostics per setting → `outputs/birth_fan_adr/neuron_rescore/neuron_rescore.csv`; log `logs/2026-10-22_neuron_rescore.log`. `none` means the progenitor-only model.
- `CLAUDE.md`: new flags and the neuron simulator pair.

## Tests (stage 0)

- **\(\sigma=0\)**: births identical to `simulate_births_fast` (5 seeds, all arrays equal).
- **Reference vs numba at \(\sigma=35\)** (`fit_v3/pooled_curv_immediate_k1_fsurv` parameters; fresh seeds, 360 ref / 2000 numba replicates):

  | | ref | numba |
  |---|---:|---:|
  | homeostasis births in window (expected \(S_0T=207.0\)) | 208.1 ± 0.7 | 206.8 ± 0.3 |
  | rim births (\(r/R\ge0.93\)) | 87.4 ± 0.5 | 87.2 ± 0.2 |
  | regen births | 359.1 ± 1.0 | 360.8 ± 0.4 |
  | mean \(r/R\) homeostasis / regen | 0.8691 / 0.8290 | 0.8694 / 0.8302 |
  | neurons at window end | 240.9 ± 0.9 | 239.3 ± 0.4 |

  All \(|z|\le1.7\). An earlier batch with a smaller reference sample gave \(z\approx2.5\) on homeostasis births. It reversed sign with fresh seeds, so it was noise. At \(\sigma=0\), 360 ref / 2000 numba replicates gave 206.8 / 206.8.
- **Runtime** (one 32-replicate objective, pooled, `dt` 0.08): 0.42 s (old) → 3.95 s (\(\sigma=0\)) → 4.22 s (\(\sigma=35\)). The cost comes from ~240 neuron agents per step and the ~1.8× longer burn.

## Stages 1–2: re-score of the best fits at fixed \(\sigma\) (no refitting)

Loss = full likelihood + front term (\(w=1\)). Held-out = 8 × 32 (± SE of the mean). Rim bin = homeostasis births **per animal** at \(r/R\ge0.93\). The short-delay scan in `2026-10-22.md` summed the two animals, about 2× these values. Spread = sd of homeostasis birth \(r/R\). \(v_{\rm birth,r}\) in \(10^{-3}\)/h.

| fit (`outputs/birth_fan_adr/…`) | \(\sigma\) (µm) | held-out | hist h | hist r | `front_r` | rim bin | spread | mean \(r/R\) h | \(v_{\rm birth,r}\) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **data** | | | | | | 26.5 | 0.114 | 0.813 | \(-1.76\) |
| `fit_v3/pooled_curv_immediate_k1_fsurv` | no neurons | 493.4 ± 2.8 | 247 | 230 | 14.6 | 67.6 | 0.168 | 0.822 | \(-1.15\) |
| | 0 | 492.5 ± 2.0 | 245 | 231 | 14.5 | 68.6 | 0.168 | 0.823 | \(-1.16\) |
| | 15 | 499.6 ± 2.3 | 249 | 233 | 15.6 | 71.5 | 0.163 | 0.830 | \(-1.06\) |
| | 35 | 629.2 ± 3.3 | 290 | 286 | 48.2 | 90.4 | 0.134 | 0.870 | \(-0.46\) |
| `fit_v2_fsurv/w1/pooled_curv_delayk_from_immediate_fsurv` | no neurons | 484.4 ± 3.6 | 240 | 227 | 15.3 | 69.7 | 0.158 | 0.829 | \(-1.16\) |
| | 0 | 488.1 ± 1.9 | 241 | 230 | 14.7 | 70.3 | 0.158 | 0.830 | \(-1.13\) |
| | 15 | 493.2 ± 2.7 | 245 | 232 | 15.2 | 73.6 | 0.153 | 0.837 | \(-1.03\) |
| | 35 | 640.4 ± 2.7 | 309 | 281 | 45.0 | 96.2 | 0.125 | 0.877 | \(-0.47\) |
| `fit_v2_full/pooled_curv_delayk_mi` (no \(f_{\rm surv}\)) | no neurons | 528.2 ± 3.9 | 184 | 265 | 63.9 | 38.9 | 0.138 | 0.792 | \(-0.19\) |
| | 0 | 532.4 ± 4.1 | 181 | 270 | 65.6 | 38.7 | 0.139 | 0.791 | \(-0.17\) |
| | 15 | 527.9 ± 3.2 | 179 | 272 | 61.9 | 41.1 | 0.134 | 0.800 | \(-0.09\) |
| | 35 | 618.8 ± 3.1 | 198 | 336 | 71.8 | 60.1 | 0.112 | 0.846 | \(+0.25\) |

Neurons: ~236–240 at the end of the homeostasis window and 357–376 at the end of regeneration (data 306 / 354).

- **\(\sigma=0\) reproduces the old model** within seed noise (≤ 4 held-out, ~1 SE). It is not bit-identical here because the longer burn shifts every replicate's state.
- **Exclusion as specified makes all three fits worse.** At \(\sigma=15\) the change is small (−4 to +7). At \(\sigma=35\) the held-out loss rises by 90–150.
- **It moves births toward the rim, the wrong way for the rim problem.** The rim bin rises (68 → 90 per animal vs data 26.5) and the mean \(r/R\) rises. The fan slows (\(-1.15\to-0.46\), data \(-1.76\)). Reason: progenitor density peaks at the rim, where they are injected, so rejected steps hold progenitors there and they mature there. The spread narrows toward the data (0.168 → 0.134, data 0.114), but by stacking births at the rim, not by forming the band.
- The burn-fitted loss scale is \(s\approx4.0\)–4.8: to hold 242 neurons at its own birth rate (\(S_0\approx2.1\)–2.4/h), the model needs ~4× the measured homeostasis loss. The measured loss would let the count grow, as the data count does (123–158 → 236–324 over the movie).
- Not refit. Whether a refit at \(\sigma>0\) can recover (e.g. larger \(c\)) is open. These numbers do not suggest exclusion of progenitor steps fixes the homeostatic rim depletion.


## Stage 3: refits with neurons and fitted \(\sigma\) (`fit_v5_neurons`)

`logs/run_fit_v5_neurons.sh` → `outputs/birth_fan_adr/fit_v5_neurons/fs{05,10}/<fit>/`, logs `logs/2026-10-22_fitv5_fs*_*.log`. Each run uses `--pool --fsurv --neurons --fit-sigma --sigma 15`, with the default loss. \(\sigma\) starts at 15 µm, about the measured core size. The starts are the three best progenitor-only fits with \(f_{\rm surv}\) overwritten to 0.5 or 1.0 (`fit_v5_neurons/starts/`). Model flags as their parents: `immediate_k1` = `--split-k`, `delayk_from_immediate` and `delayk_mi` = `--delay-k`. `delayk_mi` gains \(f_{\rm surv}\), which its parent did not have. The runs took 17:40–19:37 locally in parallel: 3–4 restart rounds, 1100–1500 evaluations each. Diagnostics are from `neuron_rescore.py --sigma fit` on the same 8 × 32 held-out blocks.

| fit | \(f_{\rm surv}\) start | held-out | train | `front_r` | rim bin | spread | \(v_{\rm birth,r}\) | \(\sigma\) | \(f_{\rm surv}\) | \(c\) | \(c_1\) | \(k\) | \(a_0\) | \(D\) | \(S_0\) | \(S_1\) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **data** | | | | | 26.5 | 0.114 | \(-1.76\) | | | | | | | | | |
| `immediate_k1` | 0.5 | 506.0 ± 2.1 | 463.6 | 17.8 | 68.3 | 0.168 | \(-1.00\) | 15.5 | 0.52 | 6.72 | 12.07 | 0.0326 | 0 | 343 | 2.12 | 3.81 |
| | 1.0 | 521.2 ± 2.0 | 483.3 | 25.3 | 71.2 | 0.163 | \(-0.81\) | 15.1 | 0.80 | 6.47 | 11.79 | 0.0328 | 0 | 332 | 2.15 | 3.86 |
| `delayk_from_immediate` | 0.5 | **492.8 ± 2.8** | 463.0 | 19.2 | 71.1 | 0.159 | \(-0.97\) | 15.8 | 0.44 | 6.53 | 11.67 | 0.0338 | 1.19 | 310 | 2.28 | 3.61 |
| | 1.0 | 507.3 ± 4.5 | 468.7 | 27.2 | 61.3 | 0.164 | \(-0.67\) | 16.5 | 0.79 | 5.97 | 9.88 | 0.0302 | 1.24 | 340 | 2.02 | 3.56 |
| `delayk_mi` | 0.5 | 534.1 ± 2.8 | 499.6 | 51.2 | 53.6 | 0.127 | \(-0.19\) | 13.1 | 0.61 | 2.68 | 4.29 | 0.0644 | 36.9 | 480 | 2.74 | 3.85 |
| | 1.0 | 522.8 ± 2.9 | 483.7 | 54.9 | 47.0 | 0.128 | \(-0.16\) | 14.3 | 0.90 | 2.80 | 4.38 | 0.0655 | 37.0 | 490 | 2.47 | 3.91 |

The same parents re-scored without refitting (stages 1–2): neurons at \(\sigma=0\) give 492.5 / 488.1 / 532.4, and at \(\sigma=15\) 499.6 / 493.2 / 527.9 (`immediate_k1` / `delayk_from_immediate` / `delayk_mi`). The best progenitor-only model is 484.4 ± 3.6.

- **No improvement.** The best refit (`delayk_from_immediate`, \(f_{\rm surv}\) 0.5 start) scores 492.8 held-out. That equals its own parent re-scored at \(\sigma=15\) (493.2) and is worse than the parent without exclusion (488.1 at \(\sigma=0\); 484.4 progenitor-only). The `immediate_k1` refit got worse on held-out than its starting point (506.0 vs 499.6) while its training loss fell (491.5 → 463.6), which is seed overfitting. The train–held-out gap is 30–43, as in the earlier fits (e.g. 449 vs 493).
- **\(\sigma\) is not identified upward.** All six end within 2 µm of the 15 µm start (13.1–16.5), although the initial simplex probed ±4 µm. Together with the re-score (\(\sigma=35\) is much worse), the data prefer \(\sigma\lesssim15\) µm, where exclusion does almost nothing.
- **The rim and the fan are not fixed.** The rim bin is 47–71 per animal (data 26.5). The best fan is \(-1.0\times10^{-3}\), vs \(-1.15\) for the parents and data \(-1.76\).
- **\(f_{\rm surv}\):** the 1.0 starts stop at 0.79–0.90 and lose to the 0.5 starts by 14–15, except `delayk_mi`, where the 1.0 start wins (522.8 vs 534.1). That is consistent with the earlier finding that both starts are needed. `delayk_mi` with \(f_{\rm surv}\) and neurons (522.8) beats its parent re-scored with neurons (532.4), but it is still far behind the short-delay models.
- **Conclusion:** step-blocking exclusion, fixed or fitted, does not explain the homeostatic rim depletion and does not speed the fan. The next candidates are crowding that acts on **maturation** (niche filling) or exclusion from neurons only. Both need agreement before coding.

## Next steps / open

- Refits with fitted \(\sigma\) are done (stage 3): no gain, and \(\sigma\) stays at ~15 µm.
- **Alternatives to step blocking** (need agreement before coding): crowding that acts on maturation (niche filling, \(k\to k(1-\phi)\) or \(k/(1+\alpha\rho_N)\)), or exclusion from neurons only (progenitors not counted in \(\phi\)).
- **Compute:** a refit is ~10× the old cost: ≈ 850 evaluations × 4 s ≈ 1 h per run, plus ~1 min held-out. This Mac has 8 cores and no saved SSH hosts. A batch of ≤ 7 parallel runs takes ≈ 1–1.5 h wall locally.
