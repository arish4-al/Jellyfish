#!/bin/zsh
# 2026-10-22 refit with --nll full, stage 3: delayed-model variants from the stage-1 delayed fit.
cd /Users/ariliu/jellyfish
export MPLCONFIGDIR=.mplconfig
F=outputs/birth_fan_adr/fit_v2_full
DB=$F/pooled_curv_delayk_mi/fit_best_params.csv
run() { name=$1; shift; python3 fit_birth_fan_adr.py --pool --nll full --delay-k "$@" --out-dir $F/$name > logs/2026-10-22_fitv2full_$name.log 2>&1 & }
run pooled_curv_delayk_k1 --split-k --init-from $DB
run pooled_curv_delayk_tiec --tie-c1 --init-from $DB
run pooled_curv_delayk_ties --tie-s1 --init-from $DB
wait
