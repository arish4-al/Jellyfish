#!/bin/zsh
# 2026-10-25: n-stage (Erlang) maturation refits without f_surv (f_surv=1: no progenitors removed at ablation),
# --stages n in {2,4,6}, immediate (a0=0). Two starts per n: the best f_surv fit's parameters (start "best"),
# and the matching fit_v6_stages/fs10 n-stage fit (start "v6"); f_surv in the start CSV is ignored without --fsurv.
# Defaults: --nll full --front-weight 1.
cd /Users/ariliu/jellyfish
export MPLCONFIGDIR=.mplconfig
F=outputs/birth_fan_adr/fit_v7_stages_nofsurv
V6=outputs/birth_fan_adr/fit_v6_stages
run() { n=$1; s=$2; init=$3
  python3 fit_birth_fan_adr.py --pool --stages $n --init-from $init \
    --out-dir $F/$s/pooled_curv_immediate_n$n > logs/2026-10-25_fitv7_n${n}_$s.log 2>&1 & }
for n in 2 4 6; do
  run $n best $V6/starts/best_fs10.csv
  run $n v6 $V6/fs10/pooled_curv_immediate_fsurv_n$n/fit_best_params.csv
done
wait
