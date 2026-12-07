#!/bin/zsh
# 2026-10-22: n-stage (Erlang) maturation refits, --stages n in {2,4,6}, immediate (a0=0) + f_surv,
# warm-started from the best f_surv fit with f_surv set to 0.5 or 1.0 (defaults: --nll full --front-weight 1).
# Run at nice 10: the neuron-agent fits (fit_v5_neurons) share the machine.
cd /Users/ariliu/jellyfish
export MPLCONFIGDIR=.mplconfig
F=outputs/birth_fan_adr/fit_v6_stages
run() { n=$1; fs=$2
  nice -n 10 python3 fit_birth_fan_adr.py --pool --fsurv --stages $n --init-from $F/starts/best_$fs.csv \
    --out-dir $F/$fs/pooled_curv_immediate_fsurv_n$n > logs/2026-10-22_fitv6_n${n}_$fs.log 2>&1 & }
for n in 2 4 6; do for fs in fs05 fs10; do run $n $fs; done; done
wait
