#!/bin/zsh
# 2026-10-22: --nll full plus a regeneration front term (--front-weight w), warm-started from fit_v2_full.
cd /Users/ariliu/jellyfish
export MPLCONFIGDIR=.mplconfig
S=outputs/birth_fan_adr/fit_v2_full
for w in 1 3; do
  F=outputs/birth_fan_adr/fit_v2_front/w$w
  run() { name=$1; shift; python3 fit_birth_fan_adr.py --pool --nll full --front-weight $w "$@" --out-dir $F/$name > logs/2026-10-22_fitv2front_w${w}_$name.log 2>&1 & }
  run pooled_curv_immediate --init-from $S/pooled_curv_immediate_from_v2/fit_best_params.csv
  run pooled_curv_immediate_k1 --split-k --init-from $S/pooled_curv_immediate_from_v2/fit_best_params.csv
  run pooled_curv_immediate_source --source-count --init-from $S/pooled_curv_immediate_source_from_v2/fit_best_params.csv
  run pooled_curv_delayk --delay-k --init-from $S/pooled_curv_delayk_mi/fit_best_params.csv
  run pooled_curv_delayk_from_immediate --delay-k --a0-init 1.0 --init-from $S/pooled_curv_immediate_from_v2/fit_best_params.csv
done
wait
