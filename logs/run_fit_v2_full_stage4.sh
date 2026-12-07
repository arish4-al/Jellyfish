#!/bin/zsh
# 2026-10-22, --nll full: k1 < k with S1 raised, a joint move the stage-2/3 simplex never tried.
cd /Users/ariliu/jellyfish
export MPLCONFIGDIR=.mplconfig
F=outputs/birth_fan_adr/fit_v2_full
python3 fit_birth_fan_adr.py --pool --nll full --split-k --init-from $F/start_immediate_k1low.csv --out-dir $F/pooled_curv_immediate_k1low > logs/2026-10-22_fitv2full_immediate_k1low.log 2>&1 &
python3 fit_birth_fan_adr.py --pool --nll full --split-k --delay-k --init-from $F/start_delayk_k1low.csv --out-dir $F/pooled_curv_delayk_k1low > logs/2026-10-22_fitv2full_delayk_k1low.log 2>&1 &
wait
