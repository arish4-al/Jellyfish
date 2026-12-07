#!/bin/zsh
# 2026-10-22: clean immediate-maturation refits with f_surv (defaults: --nll full --front-weight 1),
# warm-started from the best f_surv point (a delayed fit whose a0 sat at its 1 h floor).
cd /Users/ariliu/jellyfish
export MPLCONFIGDIR=.mplconfig
B=outputs/birth_fan_adr/fit_v2_fsurv/w1/pooled_curv_delayk_from_immediate_fsurv/fit_best_params.csv
F=outputs/birth_fan_adr/fit_v3
run() { name=$1; shift; python3 fit_birth_fan_adr.py --pool --fsurv "$@" --out-dir $F/$name > logs/2026-10-22_fitv3_$name.log 2>&1 & }
run pooled_curv_immediate_fsurv --init-from $B
run pooled_curv_immediate_k1_fsurv --split-k --init-from $B
run pooled_curv_immediate_tiec_fsurv --tie-c1 --init-from $B
run pooled_curv_immediate_ties_fsurv --tie-s1 --init-from $B
run pooled_curv_immediate_source_fsurv --source-count --init-from $B
run pooled_curv_immediate_source_fsurv_prev --source-count --init-from outputs/birth_fan_adr/fit_v2_fsurv/w1/pooled_curv_immediate_source_fsurv/fit_best_params.csv
wait
