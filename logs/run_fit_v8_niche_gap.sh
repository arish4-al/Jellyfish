#!/bin/zsh
# 2026-10-25: gap-count score (--gap-weight 1) with and without niche-filling maturation (--niche,
# global neuron count, alpha_n started at 1). n_st=2, f_surv free, warm-started from the best fit
# (fit_v6_stages/fs05/pooled_curv_immediate_fsurv_n2) with f_surv set to 0.1 or 0.5.
cd /Users/ariliu/jellyfish
export MPLCONFIGDIR=.mplconfig
F=outputs/birth_fan_adr/fit_v8_niche_gap
run() { model=$1; fs=$2; shift 2
  python3 fit_birth_fan_adr.py --pool --fsurv --stages 2 --gap-weight 1 "$@" --init-from $F/starts/best_$fs.csv \
    --out-dir $F/$fs/$model > logs/2026-10-25_fitv8_${model}_$fs.log 2>&1 & }
for fs in fs01 fs05; do
  run pooled_curv_immediate_fsurv_n2_gap $fs
  run pooled_curv_immediate_fsurv_n2_niche_gap $fs --niche
done
wait
