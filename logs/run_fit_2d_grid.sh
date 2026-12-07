#!/bin/zsh
# 2026-12-04: 2D agent-twin fits (--sim2d; neurons maturing in the 8 h post-ablation gap wiped, fixed rule).
# Grid: immediate vs delayed (a0) x S1 free vs S1=S0 (--tie-s1) x c_diff,1 = c_diff vs free (--split-k, c_diff,1 >= c_diff).
# v_P,1 free, f_surv = 1, n_st = 1. Each fit warm-starts from its 1D counterpart in fit_v2_full
# (delayed + S1=S0 + c_diff,1 free has none; it starts from delayed + S1=S0).
# Defaults: --nll full --front-weight 1, dt 0.08, 32 fit replicates.
cd /Users/ariliu/jellyfish
export MPLCONFIGDIR=.mplconfig
F=outputs/birth_fan_adr/fit_2d
V=outputs/birth_fan_adr/fit_v2_full
run() { name=$1; init=$2; shift 2
  nice -n 10 python3 fit_birth_fan_adr.py --pool --sim2d --init-from $V/$init/fit_best_params.csv "$@" \
    --out-dir $F/$name > logs/2026-12-04_fit2d_$name.log 2>&1 & }
run pooled_curv_immediate_2d          pooled_curv_immediate_from_v2
run pooled_curv_immediate_k1_2d       pooled_curv_immediate_k1          --split-k
run pooled_curv_immediate_ties_2d     pooled_curv_immediate_ties        --tie-s1
run pooled_curv_immediate_ties_k1_2d  pooled_curv_immediate_ties_k1     --tie-s1 --split-k
run pooled_curv_delayk_2d             pooled_curv_delayk_mi             --delay-k
run pooled_curv_delayk_k1_2d          pooled_curv_delayk_k1             --delay-k --split-k
run pooled_curv_delayk_ties_2d        pooled_curv_delayk_ties           --delay-k --tie-s1
run pooled_curv_delayk_ties_k1_2d     pooled_curv_delayk_ties           --delay-k --tie-s1 --split-k
wait
