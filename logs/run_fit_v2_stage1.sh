#!/bin/zsh
# 2026-10-21 refit, stage 1: base models (pooled, curvature, mouth wall, 8 h pre-image gap).
cd /Users/ariliu/jellyfish
export MPLCONFIGDIR=.mplconfig
F=outputs/birth_fan_adr/fit_v2
OLD=outputs/birth_fan_adr/fit/pooled_curv_intercept_mouth_pre8/fit_best_params.csv
python3 fit_birth_fan_adr.py --pool --out-dir $F/pooled_curv_immediate_mi > logs/2026-10-21_fitv2_immediate_mi.log 2>&1 &
python3 fit_birth_fan_adr.py --pool --init-from $OLD --out-dir $F/pooled_curv_immediate_old > logs/2026-10-21_fitv2_immediate_old.log 2>&1 &
python3 fit_birth_fan_adr.py --pool --delay-k --out-dir $F/pooled_curv_delayk_mi > logs/2026-10-21_fitv2_delayk_mi.log 2>&1 &
wait
