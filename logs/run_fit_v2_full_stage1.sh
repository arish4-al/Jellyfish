#!/bin/zsh
# 2026-10-22 refit with the un-normalized Poisson likelihood (--nll full), stage 1: base models.
cd /Users/ariliu/jellyfish
export MPLCONFIGDIR=.mplconfig
F=outputs/birth_fan_adr/fit_v2_full
V2=outputs/birth_fan_adr/fit_v2
run() { name=$1; shift; python3 fit_birth_fan_adr.py --pool --nll full "$@" --out-dir $F/$name > logs/2026-10-22_fitv2full_$name.log 2>&1 & }
run pooled_curv_immediate_mi
run pooled_curv_immediate_from_v2 --init-from $V2/pooled_curv_immediate_mi/fit_best_params.csv
run pooled_curv_delayk_mi --delay-k
run pooled_curv_immediate_source_from_v2 --source-count --init-from $V2/pooled_curv_immediate_source/fit_best_params.csv
wait
