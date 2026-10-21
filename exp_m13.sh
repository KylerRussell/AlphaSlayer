#!/usr/bin/env bash
# M13 = M12 + the fixes for "act-1 clears up, wins flat" (run-level-search memory, 2026-10-19):
#  1+2 whole-run leaf: A + 0.5 (1-A) x boss hp share removed + 0.5 x P(clear each later act)
#      (V's extra heads refit online; used after 3 refit iterations)
#  3   act-2/3 boss fights: turn search 8 candidates x 4 worlds (others 4 x 2); needs the probe
#      with --probe-search-boss-k (logs/.probe_bossk.dll) installed in sts2_testgame4
#  4   searches half of the eligible decisions (was a quarter); KL anchor 0.03 (was 0.1)
#  5   evals every 20 iterations on 1,440 runs (the first 480 are the old eval seeds), with fights
#  6   from it80 (2026-10-21), speed: card_reward/card_select searched in act 1 only (their act-2/3
#      values were noise, split-half), 10 live seats, recycle every 100 runs, the trainer on 4
#      physical cores (collect ~1200 -> ~620 s with the server fixes in python/)
# Starts from M12 it20 (its best eval: a2 0.415; it30 slipped to 0.375, wins 40->32), its run critic replay and its refit V.
set -e
cd /home/kyler/Documents/AlphaSlayer
strings -e l python/data/sts2_testgame4/mods/alphaslayer_probe/alphaslayer_probe.dll | grep -q probe-search-boss-k \
  || { echo "install logs/.probe_bossk.dll into sts2_testgame4 first"; exit 1; }
cd python
[ -e unified_m4_m13.pt.critic.pt ] || cp unified_m4_m12.pt.critic.pt unified_m4_m13.pt.critic.pt
[ -e unified_m4_m13.pt.value.pt ] || cp unified_m4_m12.pt.value.pt unified_m4_m13.pt.value.pt
cd ..
export ALPHASLAYER_SWITCH_INTERVAL=0.0005
# the compile cache on disk: in /tmp (RAM) it held 7.8 GB
export TORCHINDUCTOR_CACHE_DIR=/home/kyler/.cache/torchinductor_alphaslayer
# crash evidence (RunPool): perf maps of crashed games, dotnet-dumps of the first 3 stalls
export ALPHASLAYER_CRASH_DIR=/home/kyler/Documents/AlphaSlayer/logs/crash_evidence
TAG=m13 INIT=unified_m4_m12_it20.pt ITERS=${ITERS:-100} EXTRA="--lam-step 0.5 --seed-prefix M13_ \
 --run-critic --pool 22 --trainer-cpus 0,1,2,3,16,17,18,19 --recycle-runs 100 --eval-every 20 --eval-iters 15 --game-dir data/sts2_testgame4 \
 --search-rooms Elite,Boss --search-k 4 --search-samples 2 --search-tau 0.01 \
 --probe-arg=--probe-search-boss-k=8 --probe-arg=--probe-search-boss-samples=4 \
 --run-search card_reward,shop,travel,event,card_select --run-frac 0.5 --run-max-live 10 --run-max-act card_reward:0,card_select:0 --run-z 3 \
 --run-acts 1,1 --run-worlds 2 --run-deck-worlds 2 --run-rounds 8 --run-min-units 4 --run-futility 0.7 \
 --run-value-model value_ft.pt --run-floors 2 --run-value-refit --run-v-dmg 0.5 --run-v-future 0.5 --run-v-heads-after 3 \
 --kl-coef 0.03 --rs-threads 2 --graph-compile default \
 --collect-timeout 3600 --run-dump ../logs/m13_run.jsonl \
 --probe-arg=--probe-block-wait --probe-arg=--probe-encode --probe-arg=--probe-enc-only-rollouts" ./exp_m4.sh
