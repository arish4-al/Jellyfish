#!/bin/zsh
# 2026-10-22: refits with neuron agents and fitted exclusion radius (--neurons --fit-sigma, sigma
# started at 15 µm), from the three best progenitor-only fits, f_surv started at 0.5 and at 1.0.
# Loss: defaults (--nll full --front-weight 1). See journals/2026-10-22_neuron_agents.md.
cd /Users/ariliu/jellyfish
export MPLCONFIGDIR=.mplconfig
F=outputs/birth_fan_adr/fit_v5_neurons
run() { fs=$1; name=$2; shift 2
  python3 fit_birth_fan_adr.py --pool --fsurv --neurons --fit-sigma --sigma 15 "$@" \
    --init-from $F/starts/${name}_fs$fs.csv --out-dir $F/fs$fs/$name > logs/2026-10-22_fitv5_fs${fs}_$name.log 2>&1 & }
for fs in 05 10; do
  run $fs immediate_k1 --split-k
  run $fs delayk_from_immediate --delay-k
  run $fs delayk_mi --delay-k
done
wait
