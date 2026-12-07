# Regeneration onset vs end of homeostasis (topic journal, started 2026-10-25)

Topic journal for how births change at the ablation switch: data vs the current best model. Dated entry: [2026-10-25](./2026-10-25.md).

## Objective

Compare the end of homeostasis with the beginning of regeneration, in the data and in the best fit (`fit_v6_stages/fs05/pooled_curv_immediate_fsurv_n2`: \(n_{\rm st}=2\), \(f_{\rm surv}=0.50\), held-out 465.4). Question behind it: is \(f_{\rm surv}<1\) a stand-in for something else (e.g. a source-rate mismatch between the unpaired animals)?

## Note: \(f_{\rm surv}\) vs a pre-ablation source mismatch

In the linear models (immediate, delay, \(c_{{\rm diff},1}\) split, \(n_{\rm st}\)) the steady pool is linear in \(S_0\), and Poisson thinning of a Poisson pool is again Poisson. So \(f_{\rm surv}\) is exactly equivalent to the regen animals having a pre-ablation source \(f_{\rm surv}S_0\). The data cannot tell these apart: the regen animals are scored only after ablation. Lowering the shared \(S_0\) is not equivalent, because \(S_0\) also sets the homeostatic birth count, and by Little's law (pool ≈ \(S_0/c_{\rm diff}\)) the pool cannot shrink without losing homeostatic births or depth. The equivalence breaks for the density-source (\(\gamma\)) and neuron-agent models.

## Changes Made

- New `regen_start_vs_homeo_end.py <fit_dir> [--windows 25] [--n-rep 64]`. Homeostasis births in the last \(W\) h before each animal's last birth vs regeneration births in the first \(W\) h of imaging. The model is simulated pooled (replicate `rep` on animal `rep % 2`) and observed on the animals' frames (`observe_on_frames`), as in `summarize_sim`. Outputs: `outputs/birth_fan_adr/regen_start_vs_homeo_end/<fit>/r_dist_<W>h.{pdf,png}`, `stats.csv`.
- No model or fitter changes.

## Results

Best fit, 64 replicates, seed 777. n is per animal; mean and var of \(r/R\).

| | | data n | mean | var | model n | mean | var |
|---|---|---:|---:|---:|---:|---:|---:|
| first regen frame (matured in the 8 h post-ablation gap) | | **1** (1/1) | 0.93 | — | **9.1 ± 2.9** | 0.819 | 0.018 |
Legacy share (progenitors alive at ablation) of the model's gap cells: 89%.

The 10 h and 20 h window comparisons first made here cut the overnight gaps unevenly and were removed (2026-10-26). Only gap-matched 25 h windows are kept: see "Gap-matched 25 h windows" below.

Whole windows: homeostasis \(r/R<0.5\) data 1.8% vs model 3.6% (\(<0.4\): 0.7% vs 1.7%). Regeneration \(r/R<0.5\) 8.4% vs 8.0% (real inner births, partly gonad-associated; see 2026-10-22).

## Findings

- **Gap count.** Almost nothing matures in the 8 h gap in the data (1 per animal); the model puts 9.1 there, 89% from the legacy pool.
- **None of this is in the loss.** Maturations in the post-ablation gap are dropped as pre-existing cells, so the gap count of 1 is unscored.
- **Caveat:** the 8 h post-ablation gap is the fitter's assumption (`DEFAULT_PRE_IMAGE_H`). If the real gap is shorter, the expected gap count shrinks in proportion and the "pause" reading weakens.

## Open / proposed next steps (not implemented; need agreement)

1. **Score the first-regen-frame count**: a Poisson term on the number matured in the gap (data 1/animal). No new parameter; it directly constrains the legacy pool. Refit \(n_{\rm st}=2\) with \(f_{\rm surv}\) from 0.1 and 0.5 starts.
2. **Post-ablation maturation pause on the clock** (all progenitors, legacy included, for \(T_{\rm pause}\) h after ablation). `--split-a0` is an age gate and does not block old legacy cells.
3. **Fast early rim maturation that slows as the rim refills** (niche filling, \(c_{\rm diff}\to c_{\rm diff}/(1+\alpha\rho_N)\), option 3 of 2026-10-22). After ablation \(\rho_N=0\) gives a rim burst; refilling moves maturation inward (a fan) and would also give the homeostatic rim depletion. It needs the deep legacy pool gone (small \(f_{\rm surv}\)), or the legacy pool would burst at depth.
4. **Homeostatic inner tail (2× data below 0.5)**: re-check after 1–3. If it remains, try a progenitor loss hazard \(\mu_P\) (old unmatured progenitors die, which truncates the age tail), before more stages (\(n_{\rm st}\ge4\) cut the tail but broke regeneration).
5. Confirm the real ablation-to-first-frame time from the imaging metadata.

## Gap-count score and niche-filling maturation (2026-10-25)

Agreed design (do not change without asking):

- **Niche filling, global count.** Maturation hazard \(c_{\rm diff}\,(1+\alpha_N)/(1+\alpha_N N/N_{\rm target})\), with \(N\) the total neuron count in the disk (no positions) and \(N_{\rm target}=241.6\) (observed mean homeostasis count per frame). So \(c_{\rm diff}\) is the homeostatic value, and right after ablation (\(N=0\)) maturation is \((1+\alpha_N)\times\) faster. It applies to every progenitor (legacy included) and to every one of the \(n_{\rm st}\) stages. \(\alpha_N\) is fitted in \([10^{-3},10^3]\); \(\alpha_N=0\) is the old model.
- **Neuron count.** Each maturation adds one neuron. In homeostasis each neuron is lost at \(S_0/N_{\rm target}\), so \(N\) holds at \(N_{\rm target}\); the burn starts at \(N=N_{\rm target}\) and covers \(3N_{\rm target}/S_0\) (≈ 350 h). Ablation sets \(N=0\). In regeneration each neuron is lost at the measured pooled regen rate \(m_{N,1}=3.5\times10^{-4}\)/h (12 losses / 34 080 neuron-h, `neuron_loss_profile.csv`).
- **Gap-count score.** `--gap-weight w` adds \(w\) × the Poisson half-deviance of the pooled count matured in the post-ablation gap (cells present at the first regen frame: data 1 + 1 = 2) against the sim expectation (pooled sim count / replicates per animal).

Changes Made (snapshot before the edits: `outputs/birth_fan_adr/code_snapshot_2026-10-25/`):

- `birth_fan_adr_particle_sim.py`: `Params.alpha_n`, `n_target`, `m_n_regen`; `niche_alpha`, `niche_factor`, `niche_kill`. The count is in both reference loops (`simulate_adr`, `simulate_regen_from_ss`) and in `_fast_phase` / `simulate_births_fast` (new `info=` dict returns the counts at the end of each segment), in the step order kill neurons → density (count → hazard factor) → inject → move/reflect → mature. `_fast_phase` now also returns the count. The neuron-agent simulators raise if \(\alpha_N>0\).
- `fit_birth_fan_adr.py`: `--niche` (fit \(\alpha_N\), start `--alpha-start`, default 1), `--gap-weight` (default 0 = off); `first_frame_count`; `DataTarget.n_gap_r`, `SimSummary.n_gap_r`; loss part `gap_r`; burn rule above; `alpha_n` in the parameter CSV/meta, plus `n_gap_r_data`, `n_gap_r_sim` (pooled per data animal set) and `n_neurons_{h,r}_end_sim`; folder tags `_niche`, `_gap`.

Tests:

- \(\alpha_N=0\): births bit-identical to the snapshot `simulate_births_fast` (5 seeds, all arrays).
- Reference vs numba at \(\alpha_N=3\) (best-fit parameters, \(f_{\rm surv}=0.5\), \(T_1=350\) h, 40 h regen; 120 ref / 2000 numba replicates): homeostasis births in the last 100 h 207.8 vs 207.6 (z=+0.16); mean \(r/R\) 0.823 vs 0.823; regen births 0–8 h 27.6 vs 27.5 (+0.31); 8–40 h 92.6 vs 92.9 (−0.50); mean \(r/R\) 8–40 h 0.883 vs 0.884 (−0.84). At \(\alpha_N=0\): 8.9 and 71.2 regen births, mean 0.815.
- Starting point re-scored with the gap term (32 replicates, seed 0): \(\alpha_N=0\) loss 458.0 (gap term 11.4, 8.9 gap cells per animal); \(\alpha_N=1\) 497.9 (17.4 per animal; fan \(-1.16\times10^{-3}\)); \(\alpha_N=3\) 566.4 (27.6 per animal; fan \(-1.49\times10^{-3}\); regen-end \(N\) 346 vs data 318–349). Faster post-ablation maturation also matures the legacy pool in the gap, so \(f_{\rm surv}\) must fall.

Fits: `logs/run_fit_v8_niche_gap.sh` → `outputs/birth_fan_adr/fit_v8_niche_gap/{fs01,fs05}/pooled_curv_immediate_fsurv_n2{_gap,_niche_gap}/`, logs `logs/2026-10-25_fitv8_*.log`. \(n_{\rm st}=2\), \(f_{\rm surv}\) free, warm-started from `fit_v6_stages/fs05/pooled_curv_immediate_fsurv_n2` with \(f_{\rm surv}\) set to 0.1 or 0.5; default loss + gap term (w=1).

### Results (`fit_v8_niche_gap`, finished 2026-10-26)

Held-out = 8 × 32 replicates, mean ± SE, **including the gap term**. Reference: the previous best (`fit_v6_stages/fs05/pooled_curv_immediate_fsurv_n2`) re-scored with the gap term is **477.9 ± 2.7** (465.4 without it). NLL / `front_r` / gap are fit-seed loss parts; gap cells and \(v_{\rm birth,r}\) (10^{-3}/h, data −1.76) from the fit summary.

| model | start | held-out | \(f_{\rm surv}\) | \(\alpha_N\) | \(v_P\) | \(v_{P,1}\) | \(c_{\rm diff}\) | \(D_P\) | \(S_0\) | \(S_1\) | NLL h | NLL r | `front_r` | gap term | gap cells / animal (data 1) | \(v_{\rm birth,r}\) | births h / r | \(N\) h end / r end |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **niche + gap** | 0.1 | **447.3 ± 2.5** | 0.112 | 1.02 | 6.69 | 12.03 | 0.0296 | 338 | 2.14 | 3.85 | 189 | 214 | 7.0 | 5.9 | 5.7 | −1.55 | 220 / 316 | 242 / 332 |
| gap only | 0.1 | 457.1 ± 2.6 | 0.103 | — | 6.44 | 10.26 | 0.0328 | 426 | 2.09 | 3.69 | 182 | 232 | 7.4 | 1.1 | 2.4 | −1.49 | 216 / 350 | — |
| gap only | 0.5 | 470.4 ± 3.8 | 0.490 | — | 6.53 | 10.24 | 0.0330 | 353 | 2.10 | 3.76 | 179 | 222 | 19.5 | 10.8 | 8.6 | −0.67 | 208 / 358 | — |
| niche + gap | 0.5 | 481.1 ± 2.5 | 0.463 | 0.885 | 6.78 | 11.42 | 0.0319 | 374 | 2.52 | 3.99 | 186 | 218 | 19.5 | 26.3 | 17.0 | −1.10 | 244 / 347 | 244 / 372 |

Data: births 222 / 340, regen-end neurons 318 / 349.

Findings:

- **New best: niche + gap from \(f_{\rm surv}=0.1\), held-out 447.3**, vs 477.9 for the previous best under the same loss (−31), and 457.1 for the gap term alone (niche worth −10).
- **The gap count drives \(f_{\rm surv}\) to ≈ 0.1** in both models started there. From 0.5 both stay near 0.5 and lose by 13–34: the two basins again, and only the low start finds the better one.
- **The fan is now 85–90% of data:** \(-1.49\) (gap only) and \(-1.55\times10^{-3}\) (niche), vs −0.93 before; `front_r` 7 (was 23). Most of it comes from removing the legacy pool (gap-only run); niche filling adds a further gain in NLL r (232 → 214).
- **The onset switch now appears:** regen-beginning births sit at the rim while homeostasis-end births stay at 0.79 (25 h windows below).
- **Niche filling with \(\alpha_N\approx1\)** (2× faster maturation right after ablation) reproduces the regen neuron refill (332 vs data 318–349) without fitting it.
- **The gap is still over-filled in the niche model** (5.7 per animal vs 1), the price of faster post-ablation maturation; the gap-only model gets 2.4.
- **The homeostatic inner tail is unchanged** (model density below 0.6 visible in the 25 h panel; data none): next item (open step 4).

## Are the inner progenitors wiped out? Inner-birth counts (2026-10-26)

`regen_start_vs_homeo_end.py` now has `--counts` (births per animal per 0.05 \(r/R\) bin: `r_counts_<W>h.{pdf,png}`) and `--inner` (inner-birth counts per animal, the homeostasis whole-window rate as a baseline, and the model's legacy share of regen inner births). Counts use the gap-matched 25 h windows (next sections); "baseline" = homeostasis births in the band over the whole scored window, scaled to 25 h. Per animal; model 64 replicates.

| band | data baseline | data homeo end | **data regen begin** | old best (\(f_{\rm surv}\) 0.50) | niche + gap (0.11) | gap only (0.10) |
|---|---:|---:|---:|---:|---:|---:|
| \(r/R<0.7\) | 7.8 | 4.0 | **7.0** | 7.9 (84% legacy) | 4.1 (47%) | 3.1 (48%) |
| \(0.7\le r/R<0.8\) | 14.8 | 9.0 | **3.0** | 9.0 | 9.4 | 6.7 |

Poisson checks (pooled over the two animals): deep births observed 14; niche + gap predicts 8.2 (\(P(X\ge14)=0.04\)), gap only 6.3 (\(P=0.005\)), old best 15.8 (\(P=0.71\)). The 0.7–0.8 band: observed 6 vs 29.6 at the homeostatic rate (\(P(X\le6)=2\times10^{-7}\)), vs 18.1 / 18.7 / 13.5 for old best / niche + gap / gap only (\(P=0.001\), 0.0006, 0.02).

Findings:

- **Deep births are not wiped out.** In the first 25 h of regeneration the data have 7.0 deep (\(r/R<0.7\)) births per animal, about 90% of the homeostatic rate (7.8). The old best (\(f_{\rm surv}=0.5\)) matches them (7.9, mostly legacy); the \(f_{\rm surv}\approx0.1\) fits under-predict about 2× (\(P=0.04\) and 0.005). Caveat: small numbers (14 pooled), the two homeostasis animals differ a lot, and some regen inner births are gonad-associated (2026-10-22).
- **The 0.7–0.8 band is strongly depleted** (3.0 vs 14.8 per animal; the homeostatic lump at 0.70–0.80), and every model over-predicts it (6.7–9.4).
- **So the data do not support a uniform \(f_{\rm surv}\).** The gap count (1 per animal) and the empty 0.7–0.8 band ask for few legacy maturations, while the deep births ask for most deep progenitors to survive. A uniform thinning cannot do both. Candidates (not tested; need agreement): (a) survival that depends on depth (loss in the mid-disk, deep pool kept); (b) the legacy pool survives but maturation pauses for the first hours after ablation; (c) the gap count itself is off (the real ablation-to-first-frame time may be shorter than 8 h, or cells matured in the gap may not be tracked at the first frame).

## Correction: the onset count comparison is a window artifact (2026-10-26)

Short windows placed by hand cut the overnight gaps unevenly. A homeostasis-end window that contains the frame right after the last overnight gap (95.7 / 96.0 h) holds that gap's ~8 h of model maturations, while a regen-beginning window that ends before the first regen pile-up (22.3 / 24.3 h) holds none. The 10 h and 20 h comparisons made earlier had this bias and were removed.

Rates per imaged hour, excluding births at the first frame after each overnight gap (per-replicate frames for the model, 64 replicates):

| | homeostasis, whole window | regen, first 14 h | regen, whole window | births at the post-gap frame, per gap per animal (homeo / regen) |
|---|---:|---:|---:|---:|
| data | 2.86/h | 2.86/h | 3.40/h | 6.2 / 15.0 |
| old best (\(S_0\) 2.09, \(S_1\) 3.69) | 2.04/h | 1.76/h | 3.05/h | 16.4 / 25.9 |
| niche + gap (\(S_0\) 2.14, \(S_1\) 3.85) | 2.13/h | 2.06/h | 2.86/h | 16.8 / 24.9 |

- **The data show no jump in birth rate at regeneration onset**: 2.86/h in the first 14 h, the same as homeostasis. An earlier "3× more births after ablation" compared a regen window without a pile-up to a homeostasis-end window where the data have almost no births (homeostasis1 has none between 96.3 h and the movie end at 118 h; homeostasis2 has 2 in its last 15 h); it was wrong. The \(r/R\) shift at onset is unaffected.
- **The data's post-gap pile-ups are much smaller than the model's** (6 vs 16 per gap in homeostasis, 15 vs 25 in regeneration), while the data's rate between gaps is higher (2.86 vs 2.1/h). Total counts match, so the data spread births that the model puts at the first post-gap frame over the following hours (e.g. homeostasis1 has 29, 42, 39 births in the 5 h bins after its 22.7 h gap end). This looks like a detection lag after the overnight gaps (or births missed in them), which the fitter does not model.
- **Late-movie births are missing in homeostasis.** Tracks need ≥ 12–24 rows (shortest 3.7–9.7 h), which explains only the last few hours, not homeostasis1's 22 h without births. The fitter censors at the last birth, but the end windows used above are inside that low stretch.
- Next checks: births per frame vs hours since each gap ended (a detection-lag profile), and whether homeostasis1's late stretch is a processing artifact.

### Gap-matched 25 h windows

25 h windows hold exactly one whole overnight gap in every animal (homeostasis-end: gaps ending 95.7 / 96.0 h inside, the previous pile-ups at 71.0 / 72.7 h just outside; regen-beginning: pile-ups at 22.3 / 24.3 h inside), so each counts 25 h of maturations. `--windows 25`; per animal; inner = \(r/R<0.7\); homeostasis whole-window data rate scaled to 25 h = 55.8 per animal.

| | homeo end n | mean | var | inner | regen begin n | mean | var | inner (legacy share) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| data | 27.0 | 0.804 | 0.014 | 4.0 | 56.0 | 0.892 | 0.014 | 7.0 |
| old best (\(f_{\rm surv}\) 0.50) | 52.0 | 0.819 | 0.019 | 9.1 | 51.6 | 0.824 | 0.018 | 7.9 (84%) |
| niche + gap (0.11) | 54.3 | 0.791 | 0.025 | 13.0 | 59.7 | 0.862 | 0.010 | 4.1 (47%) |

- Data regen onset (56) equals the homeostatic whole-movie rate (55.8); the data homeostasis-end window (27) is half of it, the late-movie depletion. Neither model changes rate at onset, which matches the data once the depleted end window is set aside.
- The \(r/R\) shift at onset (data 0.80 → 0.89) is reproduced by niche + gap (0.79 → 0.86), not by the old best (0.82 → 0.82).
- Deep births at onset: data 7.0, old best 7.9, niche + gap 4.1 (inner-birth section above).

## Birth rate over time in gap-aligned bins (2026-10-26)

New `birth_rate_by_cycle.py <fit_dir> [--n-rep 64]` → `outputs/birth_fan_adr/birth_rate_by_cycle/<fit>/birth_rate_by_cycle.{pdf,png,csv}`. Bins are cut at the last frame before each overnight gap, so each bin holds one whole gap (its maturations appear at the first frame after it) plus the following imaged stretch, and no bin starts or ends inside a gap. Per animal (own gap times); first bin = first frame → first gap (≈ 14–18 h, no gap); last bin ends at the last birth (fitter censoring). Rate = births / bin length. Model = niche + gap best (`fit_v8_niche_gap/fs01/pooled_curv_immediate_fsurv_n2_niche_gap`), 64 replicates on each animal's frames.

Births / h / animal (mean of the two animals), by cycle (bins ≈ 0–16, 16–40, 40–64, 64–87, 87–end h):

| | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| data homeostasis | 1.01 | 3.35 | 3.50 | 1.43 | 0.80 |
| model homeostasis | 2.13 | 2.11 | 2.13 | 2.20 | 2.20 |
| data regeneration | 2.69 | 2.17 | 3.93 | 4.12 | 2.26 |
| model regeneration | 2.05 | 2.98 | 3.13 | 3.10 | 3.23 |

- **The data's birth rate is not stationary in either condition.** Homeostasis rises from 1.0 to 3.4–3.5/h at 16–64 h, then falls to 1.4 and 0.8/h. Regeneration is 2.2–2.7/h in the first day, 3.9–4.1/h at 40–87 h, then 2.3/h in the last bin. Both conditions fall in the last ~1–2 cycles. That is consistent with a movie-end effect (bleaching, tracking or processing; tracks need ≥ 3.7–9.7 h), and/or real slowing; this test cannot tell which.
- **The model is flat in homeostasis (2.1/h) and steps up once in regeneration** (2.05 → ~3.1/h after the first day, as the new cohort matures). Its totals match the data (regen births 316 vs 340 per animal; regen-end neurons 332 vs 318–349) because it averages over the data's mid-movie peak and its late drop. Per cycle it is too high in the first regen day and the last cycle and too low at 40–87 h.
- **Regen onset is not low in the data relative to homeostasis**: 2.7/h in the first regen bin vs 1.0/h in the first homeostasis bin and 2.1/h averaged over homeostasis.
- Open: is the rise and fall over the movie biological or imaging? Check per-frame detections (all tracks, not only births) and the neuron count over time in each movie, and whether homeostasis1's 22 h without births at the end is a processing cut.

## Tex update (2026-10-26)

`birth_fan_adr_derivation.tex`, Sec. "Pooled particle fits":

- Scoring harness: the gap term `eq:fit-gap` (\(G_r=\lambda_g-n_g+n_g\log(n_g/\lambda_g)\), \(n_g=2\)), the loss `eq:fit-loss` now \(+\,w_g G_r\) (\(w_g=1\) in the new table, 0 in the earlier ones; split over two lines), and the burn rule for niche filling (\(\ge3N_{\rm target}/S_0\)).
- New paragraph "Niche-filling maturation": `eq:niche-hazard` (\(c_{\rm diff}(1+\alpha_N)/(1+\alpha_N N/N_{\rm target})\)), `eq:niche-count` (\(dN/dt=\int\lambda\,dy-m(t)N\), \(m=S_0/N_{\rm target}\) in homeostasis, \(m_{N,1}=3.5\times10^{-4}\)/h in regeneration, \(N=0\) at ablation), and the particle step order.
- New `tab:niche-fits` (the four `fit_v8_niche_gap` runs plus the previous best re-scored with the gap term) and two results paragraphs: the gap term drives \(f_{\rm surv}\to0.1\); niche filling adds −10; the 25 h onset shift; the deep-birth / 0.7–0.8-band conflict with a uniform \(f_{\rm surv}\); the within-movie rate variation.
- Compiles (41 pages, no undefined references). The only overfull box over 5 pt is the pre-existing `eq:fit-loss-old` (69 pt).

