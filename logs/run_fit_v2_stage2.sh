#!/bin/zsh
# 2026-10-21 refit, stage 2: variants warm-started from the best base fits.
# Usage: run_fit_v2_stage2.sh <immediate base csv> <delayk base csv>
cd /Users/ariliu/jellyfish
export MPLCONFIGDIR=.mplconfig
F=outputs/birth_fan_adr/fit_v2
IB=$1
DB=$2
run() { name=$1; shift; python3 fit_birth_fan_adr.py --pool "$@" --out-dir $F/$name > logs/2026-10-21_fitv2_$name.log 2>&1 & }
run pooled_curv_immediate_k1 --split-k --init-from $IB
run pooled_curv_immediate_tiec --tie-c1 --init-from $IB
run pooled_curv_immediate_ties --tie-s1 --init-from $IB
run pooled_curv_immediate_density --density-speed --init-from $IB
run pooled_curv_immediate_source --source-count --init-from $IB
run pooled_curv_delayk_from_immediate --delay-k --a0-init 1.0 --init-from $IB
run pooled_curv_delayk_k1 --delay-k --split-k --init-from $DB
wait
run pooled_curv_immediate_tiec_k1 --tie-c1 --split-k --init-from $F/pooled_curv_immediate_tiec/fit_best_params.csv
run pooled_curv_immediate_ties_k1 --tie-s1 --split-k --init-from $F/pooled_curv_immediate_ties/fit_best_params.csv
run pooled_curv_delayk_tiec --delay-k --tie-c1 --init-from $DB
run pooled_curv_delayk_ties --delay-k --tie-s1 --init-from $DB
wait
