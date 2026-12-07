#!/bin/zsh
# 2026-10-22: fit f_surv , started at f_surv=1 (the parent), --nll full.
cd /Users/ariliu/jellyfish
export MPLCONFIGDIR=.mplconfig
S=outputs/birth_fan_adr/fit_v2_front/w1
run() { w=$1; name=$2; shift 2; F=outputs/birth_fan_adr/fit_v2_fsurv_s1/w$w
  python3 fit_birth_fan_adr.py --pool --nll full --front-weight $w --fsurv "$@" --out-dir $F/$name > logs/2026-10-22_fitv2fsurvs1_w${w}_$name.log 2>&1 & }
run 1 pooled_curv_immediate_fsurv --init-from $S/pooled_curv_immediate/fit_best_params.csv
run 1 pooled_curv_immediate_k1_fsurv --split-k --init-from $S/pooled_curv_immediate/fit_best_params.csv
run 1 pooled_curv_immediate_tiec_fsurv --tie-c1 --init-from $S/pooled_curv_immediate/fit_best_params.csv
run 1 pooled_curv_immediate_ties_fsurv --tie-s1 --init-from $S/pooled_curv_immediate/fit_best_params.csv
run 1 pooled_curv_immediate_source_fsurv --source-count --init-from $S/pooled_curv_immediate_source/fit_best_params.csv
run 1 pooled_curv_delayk_from_immediate_fsurv --delay-k --a0-init 1.0 --init-from $S/pooled_curv_immediate/fit_best_params.csv
run 1 pooled_curv_delayk_fsurv --delay-k --init-from $S/pooled_curv_delayk/fit_best_params.csv
run 0 pooled_curv_immediate_fsurv --init-from outputs/birth_fan_adr/fit_v2_full/pooled_curv_immediate_from_v2/fit_best_params.csv
run 0 pooled_curv_delayk_fsurv --delay-k --init-from outputs/birth_fan_adr/fit_v2_full/pooled_curv_delayk_mi/fit_best_params.csv
wait
