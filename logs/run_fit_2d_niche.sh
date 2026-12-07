#!/bin/zsh
# 2026-12-06: 2D agent-twin fits with local neuron feedback (--sim2d --niche; alpha_N fitted, started at 1).
# Neurons: matched animal's observed first frame, frozen during the progenitor burn; from imaging
# start measured v_N, D_N, m_N(r/R); ablation removes them; regen v_N, D_N, m_N(r/R) after.
# Hazard c_diff (1+alpha_N)/(1+alpha_N rho_N(x)/rho_target), rho_N within 200 um. S0 free.
# Same grid as run_fit_2d_grid.sh (immediate/delayed x S1 free/tied x c_diff,1 tied/free), each
# warm-started from its no-feedback 2D fit in fit_2d. Defaults: --nll full --front-weight 1, dt 0.08, 32 replicates.
cd /Users/ariliu/jellyfish
export MPLCONFIGDIR=.mplconfig
F=outputs/birth_fan_adr/fit_2d_niche
I=outputs/birth_fan_adr/fit_2d
run() { name=$1; shift 1
  nice -n 10 python3 fit_birth_fan_adr.py --pool --sim2d --niche --init-from $I/${name}_2d/fit_best_params.csv "$@" \
    --out-dir $F/${name}_niche_2d > logs/2026-12-06_fit2dn_$name.log 2>&1 & }
run pooled_curv_immediate
run pooled_curv_immediate_k1       --split-k
run pooled_curv_immediate_ties     --tie-s1
run pooled_curv_immediate_ties_k1  --tie-s1 --split-k
run pooled_curv_delayk             --delay-k
run pooled_curv_delayk_k1          --delay-k --split-k
run pooled_curv_delayk_ties        --delay-k --tie-s1
run pooled_curv_delayk_ties_k1     --delay-k --tie-s1 --split-k
wait
