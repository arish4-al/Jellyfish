#!/bin/zsh
# 2026-10-22: Sec. 9 empty-disk standing-density check (fit_homeostasis_particle.py) at the
# free-transport birth-fan bests, as the baseline for the fit_v4_transport validation.
cd /Users/ariliu/jellyfish
export MPLCONFIGDIR=.mplconfig
P=outputs/birth_fan_adr/particle_profile_v4
prof() { name=$1; csv=$2; burn=$3; nice -n 10 python3 fit_homeostasis_particle.py --keys homeostasis1 homeostasis2 --curvature --init-from $csv --T-burn $burn --out-dir $P/$name > logs/2026-10-22_profilev4_$name.log 2>&1 & }
prof free_immediate outputs/birth_fan_adr/fit_v3/pooled_curv_immediate_k1_fsurv/fit_best_params.csv 220
prof free_delayk_long outputs/birth_fan_adr/fit_v2_full/pooled_curv_delayk_mi/fit_best_params.csv 220
wait
